"""Tests for Stage 2 SHACL validation and custom ontology integrity checks."""

from pathlib import Path

import pytest
from rdflib import Graph, Literal

from ontology_qa.cli import main
from ontology_qa.ontology_loader import UNI, load_graph
from ontology_qa.validator import validate_graph

ROOT = Path(__file__).resolve().parent.parent
ONTOLOGY_PATH = ROOT / "ontology" / "university.ttl"
SHAPES_PATH = ROOT / "ontology" / "shapes.ttl"


def _clone_valid_graph() -> tuple[Graph, Graph]:
    return load_graph(ONTOLOGY_PATH), load_graph(SHAPES_PATH)


def test_valid_university_ontology_has_no_violations() -> None:
    data_graph, shapes_graph = _clone_valid_graph()
    report = validate_graph(data_graph, shapes_graph)

    assert report.valid is True
    assert report.violations == []


def test_missing_credits_triggers_shacl_violation() -> None:
    data_graph, shapes_graph = _clone_valid_graph()
    data_graph.remove((UNI.CS101, UNI.credits, None))

    report = validate_graph(data_graph, shapes_graph)

    assert report.valid is False
    assert any(
        v.source == "shacl" and v.focus_node == "CS101" and "credits" in v.message
        for v in report.violations
    )


def test_missing_department_triggers_shacl_violation() -> None:
    data_graph, shapes_graph = _clone_valid_graph()
    data_graph.remove((UNI.CS201, UNI.offeredBy, None))

    report = validate_graph(data_graph, shapes_graph)

    assert report.valid is False
    assert any(
        v.source == "shacl" and v.focus_node == "CS201" and "Department" in v.message
        for v in report.violations
    )


def test_prerequisite_cycle_triggers_cycle_check() -> None:
    data_graph, shapes_graph = _clone_valid_graph()
    # CS101 -> CS201 -> CS310 -> CS410 already exists; adding CS410 -> CS101 creates a cycle.
    data_graph.add((UNI.CS410, UNI.prerequisiteOf, UNI.CS101))

    report = validate_graph(data_graph, shapes_graph)

    assert report.valid is False
    assert any(
        v.source == "cycle_check" and "Prerequisite cycle detected" in v.message
        for v in report.violations
    )


def test_idle_instructor_triggers_instructor_check() -> None:
    data_graph, shapes_graph = _clone_valid_graph()
    idle = UNI.InstIdle
    data_graph.add((idle, UNI.taughtBy, Literal("unused")))  # noise not matching taughtBy -> idle
    data_graph.remove((idle, UNI.taughtBy, None))
    from rdflib import OWL, RDF, RDFS

    data_graph.add((idle, RDF.type, OWL.NamedIndividual))
    data_graph.add((idle, RDF.type, UNI.Instructor))
    data_graph.add((idle, RDFS.label, Literal("Dr. Idle")))

    report = validate_graph(data_graph, shapes_graph)

    assert report.valid is False
    assert any(
        v.source == "instructor_check" and v.focus_node == "InstIdle" for v in report.violations
    )


def test_cli_validate_passes_on_valid_and_fails_on_broken_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ok_code = main(["validate", "--ontology", str(ONTOLOGY_PATH), "--shapes", str(SHAPES_PATH)])
    ok_out = capsys.readouterr().out
    assert ok_code == 0
    assert "VALID:" in ok_out

    broken_ttl = tmp_path / "broken.ttl"
    data_graph, _ = _clone_valid_graph()
    data_graph.remove((UNI.CS101, UNI.credits, None))
    data_graph.add((UNI.CS410, UNI.prerequisiteOf, UNI.CS101))
    data_graph.serialize(destination=broken_ttl, format="turtle")

    bad_code = main(["validate", "--ontology", str(broken_ttl), "--shapes", str(SHAPES_PATH)])
    bad_out = capsys.readouterr().out
    assert bad_code == 1
    assert "INVALID:" in bad_out
    assert "CS101" in bad_out
    assert "Prerequisite cycle detected" in bad_out
