"""
Split text files into overlapping chunks ready for embedding.

Why overlap? A sentence at the end of chunk N often gives context for
the start of chunk N+1 — overlap prevents losing that context during retrieval.
"""

from pathlib import Path
from dataclasses import dataclass


@dataclass
class Chunk:
    id: str          # "<filename>_<chunk_index>"
    source: str      # original filename
    content: str
    chunk_index: int


def chunk_text(text: str, size: int = 512, overlap: int = 64) -> list[str]:
    """Split text into word-based chunks with overlap."""
    words = text.split()
    chunks, start = [], 0
    while start < len(words):
        end = min(start + size, len(words))
        chunks.append(" ".join(words[start:end]))
        start += size - overlap
    return chunks


def load_and_chunk(folder: Path, size: int = 512, overlap: int = 64) -> list[Chunk]:
    """Load every .txt file in folder and return a flat list of Chunks."""
    result = []
    for path in sorted(folder.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        pieces = chunk_text(text, size, overlap)
        for i, piece in enumerate(pieces):
            result.append(
                Chunk(
                    id=f"{path.stem}_{i}",
                    source=path.name,
                    content=piece,
                    chunk_index=i,
                )
            )
        print(f"  {path.name}: {len(pieces)} chunks")
    return result
