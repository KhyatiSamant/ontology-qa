"""Tests for Stage 4 markdown chunking and Chroma RAG retrieval."""

from pathlib import Path

import pytest

from ontology_qa.rag import CourseRAGIndex, DeterministicHashEmbedder, load_course_chunks

COURSES_DIR = Path(__file__).resolve().parent.parent / "courses"


def test_load_course_chunks_covers_all_15_courses() -> None:
    chunks = load_course_chunks(COURSES_DIR)
    course_codes = {c.course_code for c in chunks}

    assert len(course_codes) == 15
    assert len(chunks) == 45  # 3 sections per course markdown file


def test_load_course_chunks_missing_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_course_chunks(tmp_path / "missing_courses")


def test_rag_index_retrieves_relevant_course_passages() -> None:
    index = CourseRAGIndex(COURSES_DIR, embedder=DeterministicHashEmbedder())
    assert index.chunk_count == 45

    ml_results = index.search("scikit-learn bias-variance tradeoff tabular classifier", top_k=2)
    assert len(ml_results) == 2
    assert ml_results[0].course_code == "CS410"

    dl_results = index.search("PyTorch backpropagation transformers GPU", top_k=2)
    assert len(dl_results) == 2
    assert dl_results[0].course_code == "CS415"


def test_rag_index_filters_by_course_code() -> None:
    index = CourseRAGIndex(COURSES_DIR, embedder=DeterministicHashEmbedder())
    results = index.search("grading projects", top_k=3, course_code="PHIL210")

    assert len(results) >= 1
    assert all(r.course_code == "PHIL210" for r in results)
