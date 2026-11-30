import io

import pytest
from docx import Document as DocxDocument
from pypdf import PdfWriter

from rag_learning.ingestion import DocumentParseError, parse_document


def test_parse_utf8_text_and_markdown():
    for filename in ("notes.txt", "notes.md"):
        assert parse_document(filename, "学习 RAG".encode())[0].text == "学习 RAG"


def test_rejects_unsupported_and_empty_files():
    with pytest.raises(DocumentParseError, match="Unsupported"):
        parse_document("notes.csv", b"a,b")
    with pytest.raises(DocumentParseError, match="empty"):
        parse_document("notes.txt", b"")


def test_parse_docx():
    document = DocxDocument()
    document.add_paragraph("DOCX 教学内容")
    buffer = io.BytesIO()
    document.save(buffer)

    assert "DOCX 教学内容" in parse_document("lesson.docx", buffer.getvalue())[0].text


def test_parse_pdf_retains_page_number():
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    buffer = io.BytesIO()
    writer.write(buffer)

    with pytest.raises(DocumentParseError, match="No searchable text"):
        parse_document("scan.pdf", buffer.getvalue())
