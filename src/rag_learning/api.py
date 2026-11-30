"""FastAPI application and HTTP interface."""

from __future__ import annotations

from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from .config import Settings
from .chunking import chunk_pages
from .ingestion import parse_document
from .providers import ProviderError, create_providers
from .service import RAGService
from .storage import ChromaVectorStore, SQLiteRepository


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    include_debug: bool = False


def create_service(settings: Settings | None = None) -> RAGService:
    settings = settings or Settings.from_env()
    settings.validate()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    embedder, generator, reranker = create_providers(settings)
    return RAGService(
        settings=settings,
        repository=SQLiteRepository(settings.sqlite_path),
        vector_store=ChromaVectorStore(settings.chroma_dir, embedder.fingerprint),
        embedder=embedder,
        generator=generator,
        reranker=reranker,
    )


def create_app(service: RAGService | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = service or create_service()
        yield

    app = FastAPI(
        title="RAG 学习项目",
        description="一个可拆解学习的检索增强生成服务：BM25、向量检索、RRF 与重排。",
        version="0.1.0",
        lifespan=lifespan,
    )
    cors_origins = [
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS", "http://127.0.0.1:5173,http://localhost:5173"
        ).split(",")
        if origin.strip()
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type"],
    )

    def get_service() -> RAGService:
        current = getattr(app.state, "service", None)
        if current is None:
            raise HTTPException(status_code=503, detail="RAG service is not ready")
        return current

    @app.get("/health")
    def health():
        return get_service().health()

    @app.post("/api/v1/documents", status_code=201)
    async def upload_document(file: Annotated[UploadFile, File()]):
        contents = await file.read(get_service().settings.max_upload_bytes + 1)
        if len(contents) > get_service().settings.max_upload_bytes:
            raise HTTPException(status_code=413, detail="Uploaded file exceeds the configured size limit")
        try:
            document = await run_in_threadpool(get_service().ingest, file.filename or "upload", contents)
            return {
                "document_id": document.document_id,
                "filename": document.filename,
                "size_bytes": document.size_bytes,
                "chunk_count": document.chunk_count,
                "created_at": document.created_at,
            }
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ProviderError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/v1/chunk-preview")
    async def chunk_preview(
        file: Annotated[UploadFile, File()],
        strategy: Literal["paragraph", "fixed", "markdown_heading"] = "paragraph",
        max_chars: int = Query(default=800, ge=80, le=4000),
        overlap: int = Query(default=120, ge=0, le=3999),
    ):
        contents = await file.read(get_service().settings.max_upload_bytes + 1)
        if len(contents) > get_service().settings.max_upload_bytes:
            raise HTTPException(status_code=413, detail="Uploaded file exceeds the configured size limit")
        if overlap >= max_chars:
            raise HTTPException(status_code=422, detail="overlap must be smaller than max_chars")
        try:
            pages = await run_in_threadpool(
                parse_document, file.filename or "preview.txt", contents
            )
            pieces = await run_in_threadpool(
                chunk_pages,
                pages,
                max_chars=max_chars,
                overlap=overlap,
                strategy=strategy,
            )
            return {
                "filename": file.filename or "preview.txt",
                "strategy": strategy,
                "max_chars": max_chars,
                "overlap": overlap,
                "chunk_count": len(pieces),
                "chunks": [
                    {"index": index, "text": text, "page_number": page}
                    for index, (text, page) in enumerate(pieces)
                ],
            }
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/v1/documents")
    def list_documents():
        return [
            {
                "document_id": document.document_id,
                "filename": document.filename,
                "size_bytes": document.size_bytes,
                "chunk_count": document.chunk_count,
                "created_at": document.created_at,
            }
            for document in get_service().list_documents()
        ]

    @app.delete("/api/v1/documents/{document_id}", status_code=204)
    def delete_document(document_id: str):
        if not get_service().delete_document(document_id):
            raise HTTPException(status_code=404, detail="Document not found")
        return None

    @app.post("/api/v1/query")
    def query(request: QueryRequest):
        try:
            return get_service().query(
                request.question, top_k=request.top_k, include_debug=request.include_debug
            )
        except (ValueError, ProviderError) as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/v1/index/rebuild")
    def rebuild_index():
        try:
            count = get_service().rebuild_index()
            return {"status": "ok", "chunks_reembedded": count}
        except (ValueError, ProviderError) as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    return app


app = create_app()
