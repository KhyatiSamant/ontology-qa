"""Tests for Stage 3 parameterised SPARQL query templates."""

from pathlib import Path

import pytest

from ontology_qa.ontology_loader import load_graph
from ontology_qa.sparql_queries import (
    get_course_details,
    get_courses_by_instructor,
    get_eligible_courses,
    get_prerequisites,
    get_programme_requirements,
)

ONTOLOGY_PATH = Path(__file__).resolve().parent.parent / "ontology" / "university.ttl"


def test_prerequisites_transitive_chain_for_machine_learning() -> None:
    graph = load_graph(ONTOLOGY_PATH)
    prereqs = get_prerequisites(graph, "Machine Learning")
    codes = [c.code for c in prereqs]

    assert codes == ["CS101", "CS201", "CS310", "MATH101", "MATH201", "STAT201"]


def test_prerequisites_by_course_code_for_cs415() -> None:
    graph = load_graph(ONTOLOGY_PATH)
    prereqs = get_prerequisites(graph, "cs415")
    codes = [c.code for c in prereqs]

    assert codes == ["CS101", "CS201", "CS310", "CS410", "MATH101", "MATH201", "STAT201"]


def test_courses_by_instructor_exact_set() -> None:
    graph = load_graph(ONTOLOGY_PATH)
    ada_courses = [c.code for c in get_courses_by_instructor(graph, "Ada Lovelace")]
    david_courses = [c.code for c in get_courses_by_instructor(graph, "David Blackwell")]

    assert ada_courses == ["CS101", "CS405", "CS415"]
    assert david_courses == ["STAT201", "STAT301"]


def test_eligible_courses_with_no_completed_courses() -> None:
    graph = load_graph(ONTOLOGY_PATH)
    eligible = [c.code for c in get_eligible_courses(graph, [])]

    assert eligible == ["CS101", "MATH101", "PHIL210"]


def test_eligible_courses_after_cs101_and_math101() -> None:
    graph = load_graph(ONTOLOGY_PATH)
    eligible = [c.code for c in get_eligible_courses(graph, ["CS101", "MATH101"])]

    assert eligible == ["CS201", "CS202", "MATH201", "PHIL210", "STAT201"]


def test_programme_requirements_msc_ai() -> None:
    graph = load_graph(ONTOLOGY_PATH)
    msc_courses = [c.code for c in get_programme_requirements(graph, "MSc Artificial Intelligence")]

    assert msc_courses == [
        "CS310",
        "CS405",
        "CS410",
        "CS415",
        "CS420",
        "MATH201",
        "PHIL210",
        "STAT201",
        "STAT301",
    ]


def test_course_details_returns_expected_metadata() -> None:
    graph = load_graph(ONTOLOGY_PATH)
    details = get_course_details(graph, "CS410")

    assert details is not None
    assert details.code == "CS410"
    assert details.label == "Machine Learning"
    assert details.credits == 4
    assert details.department == "Computer Science"
    assert details.instructors == ["Dr. Alan Turing"]
    assert details.programmes == ["MSc Artificial Intelligence"]
    assert details.semesters == ["Spring"]
    assert details.direct_prerequisites == ["CS310", "MATH201", "STAT201"]


def test_invalid_parameter_is_rejected() -> None:
    graph = load_graph(ONTOLOGY_PATH)
    with pytest.raises(ValueError, match="unsupported characters"):
        get_prerequisites(graph, "CS410' } ; DROP ALL")
