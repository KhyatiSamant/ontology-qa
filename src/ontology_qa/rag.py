"""Chroma-backed RAG index over course markdown descriptions."""

import hashlib
import math
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, cast

import chromadb
import httpx
from chromadb.config import Settings
from pydantic import BaseModel

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    """Minimal embedding interface so tests run offline without model downloads."""

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one L2-normalized embedding vector per input string."""
        ...


class DeterministicHashEmbedder:
    """Offline feature-hashing embedder for deterministic tests and zero-setup runs.

    Maps unigrams and character trigrams into a fixed-dimension L2-normalized vector.
    This avoids downloading external weights during CI while preserving lexical and
    subword similarity.
    """

    def __init__(self, dimensions: int = 256) -> None:
        self._dimensions = dimensions

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dimensions
        tokens = _TOKEN_RE.findall(text.lower())
        features: list[str] = list(tokens)
        for token in tokens:
            if len(token) >= 3:
                for i in range(len(token) - 2):
                    features.append(token[i : i + 3])

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self._dimensions
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec


class OllamaEmbedder:
    """Local neural embedder backed by Ollama's `/api/embeddings` endpoint."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "nomic-embed-text",
        timeout_seconds: float = 30.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout = timeout_seconds

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            response = httpx.post(
                f"{self._base_url}/api/embeddings",
                json={"model": self._model, "prompt": text},
                timeout=self._timeout,
            )
            response.raise_for_status()
            payload = response.json()
            raw_vec = payload.get("embedding")
            if not isinstance(raw_vec, list):
                raise RuntimeError("Ollama embeddings response missing 'embedding' list.")
            vectors.append([float(x) for x in raw_vec])
        return vectors


def build_embedder_from_env() -> Embedder:
    """Select OllamaEmbedder when OLLAMA_EMBED_MODEL is set, else offline hash embedder."""
    embed_model = os.environ.get("OLLAMA_EMBED_MODEL", "").strip()
    if embed_model:
        base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
        return OllamaEmbedder(base_url=base_url, model=embed_model)
    return DeterministicHashEmbedder()


class CourseChunk(BaseModel):
    """Single markdown section indexed for retrieval."""

    chunk_id: str
    course_code: str
    course_title: str
    section: str
    source_file: str
    text: str


class RetrievedPassage(BaseModel):
    """Ranked passage returned by the RAG retriever with citation metadata."""

    chunk_id: str
    course_code: str
    section: str
    source_file: str
    text: str
    distance: float


def _parse_markdown_file(md_path: Path) -> list[CourseChunk]:
    """Split a single course markdown file into section-level chunks."""
    content = md_path.read_text(encoding="utf-8").strip()
    if not content:
        return []

    lines = content.splitlines()
    title_line = lines[0].lstrip("#").strip() if lines[0].startswith("#") else md_path.stem
    course_code = md_path.stem.upper()

    chunks: list[CourseChunk] = []
    current_section = "Overview"
    buffer: list[str] = []

    def append_chunk(sec: str, buf: list[str]) -> None:
        body = "\n".join(buf).strip()
        if body:
            chunks.append(
                CourseChunk(
                    chunk_id=f"{md_path.name}#{sec}",
                    course_code=course_code,
                    course_title=title_line,
                    section=sec,
                    source_file=md_path.name,
                    text=f"{title_line} ({sec}): {body}",
                )
            )

    for line in lines[1:]:
        if line.startswith("## "):
            append_chunk(current_section, buffer)
            current_section = line[3:].strip()
            buffer = []
        else:
            buffer.append(line)
    append_chunk(current_section, buffer)
    return chunks


def load_course_chunks(courses_dir: Path) -> list[CourseChunk]:
    """Parse course markdown files into section-level chunks for citation."""
    if not courses_dir.exists() or not courses_dir.is_dir():
        raise FileNotFoundError(f"Courses directory not found: {courses_dir}")

    chunks: list[CourseChunk] = []
    for md_path in sorted(courses_dir.glob("*.md")):
        chunks.extend(_parse_markdown_file(md_path))
    return chunks


class CourseRAGIndex:
    """In-memory Chroma vector index over course markdown descriptions."""

    def __init__(
        self,
        courses_dir: Path,
        embedder: Embedder | None = None,
        collection_name: str = "course_descriptions",
    ) -> None:
        self._embedder = embedder or DeterministicHashEmbedder()
        self._chunks = load_course_chunks(courses_dir)
        self._client = chromadb.EphemeralClient(Settings(anonymized_telemetry=False))
        # Recreate collection cleanly so repeated instantiations in tests stay isolated.
        existing = {str(c) for c in self._client.list_collections()}
        if collection_name in existing:
            self._client.delete_collection(collection_name)
        self._collection = self._client.create_collection(name=collection_name)

        if self._chunks:
            texts = [c.text for c in self._chunks]
            embeddings: Sequence[Sequence[float]] = self._embedder.embed(texts)
            self._collection.add(
                ids=[c.chunk_id for c in self._chunks],
                documents=texts,
                embeddings=cast(Any, embeddings),
                metadatas=[
                    {
                        "course_code": c.course_code,
                        "section": c.section,
                        "source_file": c.source_file,
                    }
                    for c in self._chunks
                ],
            )

    @property
    def chunk_count(self) -> int:
        """Number of indexed markdown sections."""
        return len(self._chunks)

    def search(
        self,
        query: str,
        top_k: int = 3,
        course_code: str | None = None,
    ) -> list[RetrievedPassage]:
        """Retrieve the top-k most relevant course description sections."""
        cleaned = query.strip()
        if not cleaned or self.chunk_count == 0:
            return []

        query_vec = self._embedder.embed([cleaned])[0]
        where_filter: dict[str, Any] | None = (
            {"course_code": course_code.upper()} if course_code else None
        )
        limit = min(top_k, self.chunk_count)
        raw = self._collection.query(
            query_embeddings=cast(Any, [query_vec]),
            n_results=limit,
            where=where_filter,
        )

        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]

        passages: list[RetrievedPassage] = []
        for cid, doc, meta, dist in zip(ids, docs, metas, dists, strict=True):
            passages.append(
                RetrievedPassage(
                    chunk_id=str(cid),
                    course_code=str(meta["course_code"]),
                    section=str(meta["section"]),
                    source_file=str(meta["source_file"]),
                    text=str(doc),
                    distance=float(dist),
                )
            )
        return passages
