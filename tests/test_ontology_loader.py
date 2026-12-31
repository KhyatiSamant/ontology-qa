"""Tests for Stage 1 Turtle ontology loading and statistics."""

from pathlib import Path

import pytest

from ontology_qa.cli import main
from ontology_qa.ontology_loader import compute_stats, load_graph

ONTOLOGY_PATH = Path(__file__).resolve().parent.parent / "ontology" / "university.ttl"


def test_load_university_ontology_stats() -> None:
    graph = load_graph(ONTOLOGY_PATH)
    stats = compute_stats(graph)

    assert stats.classes == 5
    assert stats.object_properties == 5
    assert stats.datatype_properties == 2
    assert stats.courses == 15
    assert stats.departments == 4
    assert stats.instructors == 6
    assert stats.programmes == 2
    assert stats.semesters == 2
    assert stats.individuals == 29


def test_load_graph_missing_file_raises(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.ttl"
    with pytest.raises(FileNotFoundError):
        load_graph(missing)


def test_cli_stats_prints_counts(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(["stats", "--ontology", str(ONTOLOGY_PATH)])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Classes:             5" in captured.out
    assert "Courses:           15" in captured.out
    assert "Departments:       4" in captured.out
    assert "Instructors:       6" in captured.out
    assert "Programmes:        2" in captured.out
