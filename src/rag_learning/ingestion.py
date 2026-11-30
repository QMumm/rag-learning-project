"""Safe parsing for a deliberately small set of common learning-document formats."""

from __future__ import annotations

from pathlib import Path

from .models import TextPage

SUPPORTED_SUFFIXES = {".txt", ".md", ".pdf", ".docx"}


class DocumentParseError(ValueError):
    pass


def parse_document(filename: str, content: bytes) -> list[TextPage]:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise DocumentParseError(f"Unsupported file type. Allowed extensions: {', '.join(sorted(SUPPORTED_SUFFIXES))}")
    if not content:
        raise DocumentParseError("The uploaded file is empty")

    if suffix in {".txt", ".md"}:
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise DocumentParseError("Text files must be encoded as UTF-8") from exc
        pages = [TextPage(text=text)]
    elif suffix == ".pdf":
        try:
            from pypdf import PdfReader

            import io

            reader = PdfReader(io.BytesIO(content))
            pages = [TextPage(text=page.extract_text() or "", page_number=index + 1) for index, page in enumerate(reader.pages)]
        except Exception as exc:
            raise DocumentParseError(f"Could not read PDF: {exc}") from exc
    else:
        try:
            from docx import Document as DocxDocument

            import io

            document = DocxDocument(io.BytesIO(content))
            paragraphs = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
            pages = [TextPage(text="\n\n".join(paragraphs))]
        except Exception as exc:
            raise DocumentParseError(f"Could not read DOCX: {exc}") from exc

    if not any(page.text.strip() for page in pages):
        raise DocumentParseError("No searchable text was found in the uploaded file")
    return pages
