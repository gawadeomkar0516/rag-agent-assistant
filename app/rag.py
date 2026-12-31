"""Document loading, section-aware chunking, embeddings and vector search.

Heavy dependencies (sentence-transformers, faiss) are imported lazily so the
rest of the code base (and the tests) work without them. FAISS is used when
installed; otherwise a NumPy cosine-similarity fallback is used.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from app.config import CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_MODEL, TOP_K

# ---------------------------------------------------------------- loading
def load_documents(data_dir: Path) -> list[dict]:
    from pypdf import PdfReader

    docs = []
    for path in sorted(Path(data_dir).glob("*")):
        suffix = path.suffix.lower()
        if suffix == ".txt":
            text = path.read_text(encoding="utf-8", errors="ignore")
        elif suffix == ".pdf":
            reader = PdfReader(str(path))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        else:
            continue
        docs.append({"source": path.name, "text": text})
    return docs


# --------------------------------------------------------------- chunking
def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    if overlap >= size:
        raise ValueError("overlap must be smaller than chunk size")
    text = " ".join(text.split())
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + size])
        if start + size >= len(text):
            break
        start += size - overlap
    return chunks


def _is_header(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 60:
        return False
    letters = [c for c in s if c.isalpha()]
    return bool(letters) and all(c.isupper() for c in letters) and len(s.split()) <= 8


def split_into_sections(text: str) -> list[dict]:
    sections, header, buf = [], "HEADER", []
    for line in text.split("\n"):
        if _is_header(line):
            if buf:
                sections.append({"section": header, "text": " ".join(buf).strip()})
                buf = []
            header = line.strip()
        else:
            buf.append(line)
    if buf:
        sections.append({"section": header, "text": " ".join(buf).strip()})
    return [s for s in sections if s["text"]]


# ------------------------------------------------------------- embeddings
def default_embedder() -> Callable[[list[str]], np.ndarray]:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBEDDING_MODEL)

    def embed(texts: list[str]) -> np.ndarray:
        return np.asarray(model.encode(texts, show_progress_bar=False), dtype="float32")

    return embed


def _normalize(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype="float32")
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


# ------------------------------------------------------------------ index
@dataclass
class RAGIndex:
    chunks: list[str]
    metadata: list[dict]
    embed: Callable[[list[str]], np.ndarray]
    _matrix: np.ndarray = field(repr=False, default=None)
    _faiss: object = field(repr=False, default=None)

    @classmethod
    def build(cls, data_dir: Path, embed: Callable | None = None) -> "RAGIndex":
        embed = embed or default_embedder()
        chunks, meta = [], []
        for doc in load_documents(data_dir):
            for sec in split_into_sections(doc["text"]):
                for i, c in enumerate(chunk_text(sec["text"])):
                    chunks.append(c)
                    meta.append({"source": doc["source"], "section": sec["section"], "chunk_index": i})
        return cls.from_chunks(chunks, meta, embed)

    @classmethod
    def from_chunks(cls, chunks: list[str], meta: list[dict], embed: Callable) -> "RAGIndex":
        if not chunks:
            raise ValueError("No text found to index. Add .pdf/.txt files to the data directory.")
        matrix = _normalize(embed(chunks))
        idx = cls(chunks, meta, embed, matrix)
        try:
            import faiss
            fi = faiss.IndexFlatIP(matrix.shape[1])
            fi.add(matrix)
            idx._faiss = fi
        except ImportError:
            pass
        return idx

    def __len__(self) -> int:
        return len(self.chunks)

    def retrieve(self, query: str, top_k: int = TOP_K) -> list[dict]:
        q = _normalize(self.embed([query]))
        k = min(top_k, len(self.chunks))
        if self._faiss is not None:
            scores, ids = self._faiss.search(q, k)
            pairs = [(float(s), int(i)) for s, i in zip(scores[0], ids[0]) if i != -1]
        else:
            sims = (self._matrix @ q[0])
            order = np.argsort(-sims)[:k]
            pairs = [(float(sims[i]), int(i)) for i in order]
        return [{"text": self.chunks[i], "score": s, **self.metadata[i]} for s, i in pairs]
