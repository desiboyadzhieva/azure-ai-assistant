from ingestion.chunker import chunk_text, load_and_chunk
from pathlib import Path
import tempfile


def test_chunk_text_basic():
    text = " ".join([f"word{i}" for i in range(100)])
    chunks = chunk_text(text, size=20, overlap=5)
    assert len(chunks) > 1
    assert all(len(c.split()) <= 20 for c in chunks)


def test_chunk_text_overlap():
    text = " ".join([f"word{i}" for i in range(50)])
    chunks = chunk_text(text, size=20, overlap=5)
    # Last word of chunk N should appear in chunk N+1
    last_word = chunks[0].split()[-1]
    assert last_word in chunks[1]


def test_chunk_text_short_input():
    text = "only five words here"
    chunks = chunk_text(text, size=100, overlap=10)
    assert len(chunks) == 1
    assert chunks[0] == text


def test_load_and_chunk(tmp_path):
    (tmp_path / "manual.txt").write_text("word " * 200, encoding="utf-8")
    chunks = load_and_chunk(tmp_path, size=50, overlap=10)
    assert len(chunks) > 1
    assert chunks[0].source == "manual.txt"
    assert chunks[0].id == "manual_0"
