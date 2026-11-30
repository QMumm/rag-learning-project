from rag_learning.chunking import chunk_pages
from rag_learning.models import TextPage


def test_chunks_respect_size_and_keep_page_metadata():
    pages = [TextPage("甲" * 250, page_number=3), TextPage("乙" * 80, page_number=4)]
    chunks = chunk_pages(pages, max_chars=100, overlap=20)

    assert chunks
    assert all(len(text) <= 100 for text, _ in chunks)
    assert {page for _, page in chunks} == {3, 4}
    assert any(text[-20:] == next_text[:20] for (text, page), (next_text, next_page) in zip(chunks, chunks[1:]) if page == next_page)


def test_paragraphs_are_grouped_until_limit():
    chunks = chunk_pages([TextPage("alpha\n\nbeta\n\ngamma")], max_chars=12, overlap=0)

    assert chunks == [("alpha\n\nbeta", None), ("gamma", None)]
