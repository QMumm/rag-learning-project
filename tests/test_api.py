import pytest
from fastapi.testclient import TestClient

from rag_learning.api import create_app
from test_service import make_service


def test_document_and_query_api(tmp_path):
    service, _, _ = make_service(tmp_path)
    app = create_app(service)

    with TestClient(app) as client:
        uploaded = client.post(
            "/api/v1/documents", files={"file": ("lesson.txt", "RAG 使用检索增强生成。".encode())}
        )
        assert uploaded.status_code == 201
        document_id = uploaded.json()["document_id"]
        assert client.get("/api/v1/documents").json()[0]["document_id"] == document_id

        response = client.post("/api/v1/query", json={"question": "RAG 是什么？", "include_debug": True})
        assert response.status_code == 200
        assert response.json()["sources"][0]["filename"] == "lesson.txt"
        assert response.json()["debug"]["rerank_enabled"] is False
        assert list(response.json()["debug"]["stages"]) == ["bm25", "vector", "rrf", "rerank"]
        assert response.json()["debug"]["stages"]["rerank"] == []

        regular = client.post("/api/v1/query", json={"question": "RAG 是什么？"})
        assert regular.status_code == 200
        assert regular.json()["debug"] is None

        deleted = client.delete(f"/api/v1/documents/{document_id}")
        assert deleted.status_code == 204
        assert client.get("/health").json()["chunks"] == 0


def test_api_rejects_invalid_file_extension(tmp_path):
    service, _, _ = make_service(tmp_path)
    with TestClient(create_app(service)) as client:
        response = client.post("/api/v1/documents", files={"file": ("data.csv", b"a,b")})

    assert response.status_code == 400
    assert "Unsupported file type" in response.json()["detail"]


def test_chunk_preview_supports_markdown_heading_strategy(tmp_path):
    service, _, _ = make_service(tmp_path)
    with TestClient(create_app(service)) as client:
        response = client.post(
            "/api/v1/chunk-preview?strategy=markdown_heading&max_chars=200&overlap=0",
            files={"file": ("lesson.md", b"# Intro\nAlpha\n\n## Retrieval\nBeta")},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["strategy"] == "markdown_heading"
    assert body["chunk_count"] == 2
    assert body["chunks"][0]["text"].startswith("# Intro")
    assert service.list_documents() == []
    assert service.health()["chunks"] == 0


@pytest.mark.parametrize("parameters", [
    "max_chars=79", "max_chars=4001", "max_chars=80&overlap=80",
    "overlap=-1", "strategy=unknown",
])
def test_chunk_preview_rejects_invalid_parameters(tmp_path, parameters):
    service, _, _ = make_service(tmp_path)
    with TestClient(create_app(service)) as client:
        result = client.post(
            f"/api/v1/chunk-preview?{parameters}",
            files={"file": ("lesson.txt", b"example")},
        )
    assert result.status_code == 422
