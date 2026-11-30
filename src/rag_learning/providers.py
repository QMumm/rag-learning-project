"""Model adapters. The rest of the application depends only on these small interfaces."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import httpx

from .config import Settings


class EmbeddingProvider(Protocol):
    fingerprint: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class GenerationProvider(Protocol):
    def generate(self, question: str, context: str) -> str: ...


class Reranker(Protocol):
    def score(self, query: str, documents: Sequence[str]) -> list[float]: ...


class ProviderError(RuntimeError):
    pass


class OllamaEmbeddings:
    def __init__(self, base_url: str, model: str):
        self.base_url, self.model = base_url, model
        self.fingerprint = f"ollama:{base_url}:{model}"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            response = httpx.post(
                f"{self.base_url}/api/embed", json={"model": self.model, "input": list(texts)}, timeout=120
            )
            response.raise_for_status()
            vectors = response.json()["embeddings"]
            if len(vectors) != len(texts):
                raise ProviderError("Ollama returned a different number of embeddings than requested")
            return vectors
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            raise ProviderError(f"Ollama embeddings failed ({self.model}): {exc}") from exc


class OpenAIEmbeddings:
    def __init__(self, base_url: str, api_key: str, model: str):
        self.base_url, self.api_key, self.model = base_url, api_key, model
        self.fingerprint = f"openai:{base_url}:{model}"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            response = httpx.post(
                f"{self.base_url}/embeddings",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"model": self.model, "input": list(texts)},
                timeout=120,
            )
            response.raise_for_status()
            data = sorted(response.json()["data"], key=lambda item: item["index"])
            vectors = [item["embedding"] for item in data]
            if len(vectors) != len(texts):
                raise ProviderError("OpenAI-compatible API returned a different number of embeddings")
            return vectors
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            raise ProviderError(f"Embedding API failed ({self.model}): {exc}") from exc


class OllamaGenerator:
    def __init__(self, base_url: str, model: str):
        self.base_url, self.model = base_url, model

    def generate(self, question: str, context: str) -> str:
        prompt = (
            "仅根据下面提供的资料回答问题。资料不足时请明确说无法从资料中回答。"
            "请勿编造资料中没有的事实。\n\n"
            f"资料：\n{context}\n\n问题：{question}"
        )
        try:
            response = httpx.post(
                f"{self.base_url}/api/chat",
                json={"model": self.model, "messages": [{"role": "user", "content": prompt}], "stream": False},
                timeout=180,
            )
            response.raise_for_status()
            return response.json()["message"]["content"].strip()
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            raise ProviderError(f"Ollama generation failed ({self.model}): {exc}") from exc


class OpenAIGenerator:
    def __init__(self, base_url: str, api_key: str, model: str):
        self.base_url, self.api_key, self.model = base_url, api_key, model

    def generate(self, question: str, context: str) -> str:
        messages = [
            {"role": "system", "content": "仅依据用户提供的资料回答；资料不足时明确说明，不要编造。"},
            {"role": "user", "content": f"资料：\n{context}\n\n问题：{question}"},
        ]
        try:
            response = httpx.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"model": self.model, "messages": messages, "temperature": 0.1},
                timeout=180,
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"].strip()
        except (httpx.HTTPError, KeyError, ValueError, IndexError) as exc:
            raise ProviderError(f"Generation API failed ({self.model}): {exc}") from exc


class NoOpReranker:
    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        return [0.0] * len(documents)


class CrossEncoderReranker:
    def __init__(self, model_name: str):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ProviderError(
                "CrossEncoder requires the optional dependency. Install with: pip install -e .[local-reranker]"
            ) from exc
        self.model = CrossEncoder(model_name)

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        return [float(value) for value in self.model.predict([(query, text) for text in documents])]


class CohereReranker:
    def __init__(self, base_url: str, api_key: str, model: str):
        self.base_url, self.api_key, self.model = base_url, api_key, model

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        try:
            response = httpx.post(
                f"{self.base_url}/rerank",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json={"model": self.model, "query": query, "documents": list(documents), "top_n": len(documents)},
                timeout=120,
            )
            response.raise_for_status()
            result = response.json()["results"]
            scores = [0.0] * len(documents)
            for row in result:
                scores[int(row["index"])] = float(row["relevance_score"])
            return scores
        except (httpx.HTTPError, KeyError, ValueError, IndexError) as exc:
            raise ProviderError(f"Cohere reranking failed ({self.model}): {exc}") from exc


def create_providers(settings: Settings) -> tuple[EmbeddingProvider, GenerationProvider, Reranker]:
    if settings.embedding_provider == "ollama":
        embedder: EmbeddingProvider = OllamaEmbeddings(settings.ollama_base_url, settings.embedding_model)
    else:
        embedder = OpenAIEmbeddings(
            settings.openai_base_url, settings.openai_api_key, settings.openai_embedding_model
        )

    if settings.generation_provider == "ollama":
        generator: GenerationProvider = OllamaGenerator(settings.ollama_base_url, settings.generation_model)
    else:
        generator = OpenAIGenerator(
            settings.openai_base_url, settings.openai_api_key, settings.openai_generation_model
        )

    if settings.rerank_provider == "cross_encoder":
        reranker: Reranker = CrossEncoderReranker(settings.rerank_model)
    elif settings.rerank_provider == "cohere":
        reranker = CohereReranker(settings.cohere_base_url, settings.cohere_api_key, settings.rerank_model)
    else:
        reranker = NoOpReranker()
    return embedder, generator, reranker
