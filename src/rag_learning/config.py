"""Environment-based configuration; values are intentionally explicit for learners."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


@dataclass(frozen=True)
class Settings:
    data_dir: Path = Path("data")
    max_upload_bytes: int = 20 * 1024 * 1024
    chunk_size: int = 800
    chunk_overlap: int = 120
    retrieval_candidates: int = 20
    default_top_k: int = 5
    rrf_k: int = 60
    generation_provider: str = "ollama"
    generation_model: str = "qwen2.5:3b"
    embedding_provider: str = "ollama"
    embedding_model: str = "bge-m3"
    rerank_provider: str = "none"
    rerank_model: str = "BAAI/bge-reranker-base"
    ollama_base_url: str = "http://localhost:11434"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str = ""
    openai_generation_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    cohere_base_url: str = "https://api.cohere.com/v2"
    cohere_api_key: str = ""

    @classmethod
    def from_env(cls) -> Settings:
        try:
            from dotenv import load_dotenv

            load_dotenv(override=False)
        except ImportError:
            pass
        return cls(
            data_dir=Path(os.getenv("DATA_DIR", "./data")).expanduser(),
            max_upload_bytes=_int_env("MAX_UPLOAD_BYTES", 20 * 1024 * 1024),
            chunk_size=_int_env("CHUNK_SIZE", 800),
            chunk_overlap=_int_env("CHUNK_OVERLAP", 120),
            retrieval_candidates=_int_env("RETRIEVAL_CANDIDATES", 20),
            default_top_k=_int_env("DEFAULT_TOP_K", 5),
            rrf_k=_int_env("RRF_K", 60),
            generation_provider=os.getenv("GENERATION_PROVIDER", "ollama").lower(),
            generation_model=os.getenv("GENERATION_MODEL", "qwen2.5:3b"),
            embedding_provider=os.getenv("EMBEDDING_PROVIDER", "ollama").lower(),
            embedding_model=os.getenv("EMBEDDING_MODEL", "bge-m3"),
            rerank_provider=os.getenv("RERANK_PROVIDER", "none").lower(),
            rerank_model=os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base"),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
            openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
            openai_api_key=os.getenv("OPENAI_API_KEY", ""),
            openai_generation_model=os.getenv("OPENAI_GENERATION_MODEL", "gpt-4o-mini"),
            openai_embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
            cohere_base_url=os.getenv("COHERE_BASE_URL", "https://api.cohere.com/v2").rstrip("/"),
            cohere_api_key=os.getenv("COHERE_API_KEY", ""),
        )

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def sqlite_path(self) -> Path:
        return self.data_dir / "rag.sqlite3"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def embedding_fingerprint(self) -> str:
        if self.embedding_provider == "openai":
            return f"openai:{self.openai_base_url}:{self.openai_embedding_model}"
        else:
            return f"ollama:{self.ollama_base_url}:{self.embedding_model}"

    def validate(self) -> None:
        if self.max_upload_bytes <= 0:
            raise ValueError("MAX_UPLOAD_BYTES must be positive")
        if self.chunk_size < 100:
            raise ValueError("CHUNK_SIZE must be at least 100 characters")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be at least 0 and smaller than CHUNK_SIZE")
        if self.retrieval_candidates < 1 or self.default_top_k < 1:
            raise ValueError("RETRIEVAL_CANDIDATES and DEFAULT_TOP_K must be positive")
        if self.generation_provider not in {"ollama", "openai"}:
            raise ValueError("GENERATION_PROVIDER must be 'ollama' or 'openai'")
        if self.embedding_provider not in {"ollama", "openai"}:
            raise ValueError("EMBEDDING_PROVIDER must be 'ollama' or 'openai'")
        if self.rerank_provider not in {"none", "cross_encoder", "cohere"}:
            raise ValueError("RERANK_PROVIDER must be 'none', 'cross_encoder', or 'cohere'")
        if self.generation_provider == "openai" and not self.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when a generation or embedding provider uses OpenAI")
        if self.embedding_provider == "openai" and not self.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when a generation or embedding provider uses OpenAI")
        if self.rerank_provider == "cohere" and not self.cohere_api_key:
            raise ValueError("COHERE_API_KEY is required when RERANK_PROVIDER=cohere")
