from __future__ import annotations

import httpx
import pytest

from rag_learning.providers import OllamaEmbeddings, OpenAIGenerator, ProviderError


def test_ollama_embedding_http_error_is_wrapped(monkeypatch):
    request = httpx.Request("POST", "http://ollama.test/api/embed")

    def fail(*args, **kwargs):
        raise httpx.ConnectError("connection refused", request=request)

    monkeypatch.setattr("rag_learning.providers.httpx.post", fail)

    with pytest.raises(ProviderError, match="Ollama embeddings failed"):
        OllamaEmbeddings("http://ollama.test", "bge-m3").embed(["lesson"])


def test_openai_generation_http_status_is_wrapped(monkeypatch):
    request = httpx.Request("POST", "https://api.test/v1/chat/completions")
    response = httpx.Response(503, request=request, text="temporarily unavailable")
    monkeypatch.setattr("rag_learning.providers.httpx.post", lambda *args, **kwargs: response)

    with pytest.raises(ProviderError, match="Generation API failed"):
        OpenAIGenerator("https://api.test/v1", "test-key", "test-model").generate(
            "question", "context"
        )
