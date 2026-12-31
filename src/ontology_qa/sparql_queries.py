"""Parameterised SPARQL query templates over the university ontology."""

import re

from pydantic import BaseModel, Field
from rdflib import Graph, Literal
from rdflib.query import ResultRow

_SAFE_QUERY_RE = re.compile(r"^[A-Za-z0-9 ._-]{1,128}$")


class CourseSummary(BaseModel):
    """Compact course record returned by SPARQL list queries."""

    code: str
    label: str
    credits: int


class CourseDetails(BaseModel):
    """Full structured facts for a single course from the ontology."""

    code: str
    label: str
    credits: int
    department: str
    instructors: list[str] = Field(default_factory=list)
    programmes: list[str] = Field(default_factory=list)
    semesters: list[str] = Field(default_factory=list)
    direct_prerequisites: list[str] = Field(default_factory=list)


def _validate_param(value: str, field_name: str) -> str:
    """Validate query parameters before binding them to SPARQL literals."""
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty.")
    if not _SAFE_QUERY_RE.match(cleaned):
        raise ValueError(f"{field_name} contains unsupported characters: {cleaned!r}")
    return cleaned


_PREREQUISITES_SPARQL = """
PREFIX uni: <http://example.org/university#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

SELECT DISTINCT ?code ?label ?credits
WHERE {
    ?target a uni:Course ;
            uni:courseCode ?targetCode ;
            rdfs:label ?targetLabel .
    FILTER (LCASE(STR(?targetCode)) = LCASE(?query) || LCASE(STR(?targetLabel)) = LCASE(?query))
    ?prereq uni:prerequisiteOf+ ?target ;
            uni:courseCode ?code ;
            rdfs:label ?label ;
            uni:credits ?credits .
}
ORDER BY ?code
"""


def get_prerequisites(graph: Graph, course_query: str) -> list[CourseSummary]:
    """Return all direct and transitive prerequisites for a course code or title."""
    cleaned = _validate_param(course_query, "course_query")
    rows = graph.query(_PREREQUISITES_SPARQL, initBindings={"query": Literal(cleaned)})
    results: list[CourseSummary] = []
    for row in rows:
        assert isinstance(row, ResultRow)
        results.append(
            CourseSummary(
                code=str(row["code"]),
                label=str(row["label"]),
                credits=int(str(row["credits"])),
            )
        )
    return results


_COURSES_BY_INSTRUCTOR_SPARQL = """
PREFIX uni: <http://example.org/university#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

SELECT DISTINCT ?code ?label ?credits
WHERE {
    ?course a uni:Course ;
            uni:courseCode ?code ;
            rdfs:label ?label ;
            uni:credits ?credits ;
            uni:taughtBy ?inst .
    ?inst rdfs:label ?instLabel .
    FILTER (CONTAINS(LCASE(STR(?instLabel)), LCASE(?instructor)))
}
ORDER BY ?code
"""


def get_courses_by_instructor(graph: Graph, instructor_query: str) -> list[CourseSummary]:
    """Return all courses taught by an instructor matching the given name."""
    cleaned = _validate_param(instructor_query, "instructor_query")
    rows = graph.query(
        _COURSES_BY_INSTRUCTOR_SPARQL,
        initBindings={"instructor": Literal(cleaned)},
    )
    results: list[CourseSummary] = []
    for row in rows:
        assert isinstance(row, ResultRow)
        results.append(
            CourseSummary(
                code=str(row["code"]),
                label=str(row["label"]),
                credits=int(str(row["credits"])),
            )
        )
    return results


_ALL_COURSE_PREREQS_SPARQL = """
PREFIX uni: <http://example.org/university#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

SELECT ?code ?label ?credits ?prereqCode
WHERE {
    ?course a uni:Course ;
            uni:courseCode ?code ;
            rdfs:label ?label ;
            uni:credits ?credits .
    OPTIONAL {
        ?prereq uni:prerequisiteOf ?course ;
                uni:courseCode ?prereqCode .
    }
}
ORDER BY ?code
"""


def get_eligible_courses(graph: Graph, completed_codes: list[str]) -> list[CourseSummary]:
    """Return courses a student can take given their completed course codes."""
    normalized_completed = {
        _validate_param(code, "completed_code").upper() for code in completed_codes
    }

    summaries: dict[str, CourseSummary] = {}
    prereqs_by_course: dict[str, set[str]] = {}

    for row in graph.query(_ALL_COURSE_PREREQS_SPARQL):
        assert isinstance(row, ResultRow)
        code = str(row["code"]).upper()
        if code not in summaries:
            summaries[code] = CourseSummary(
                code=str(row["code"]),
                label=str(row["label"]),
                credits=int(str(row["credits"])),
            )
            prereqs_by_course[code] = set()
        if row["prereqCode"] is not None:
            prereqs_by_course[code].add(str(row["prereqCode"]).upper())

    eligible: list[CourseSummary] = []
    for code in sorted(summaries.keys()):
        if code in normalized_completed:
            continue
        if prereqs_by_course[code].issubset(normalized_completed):
            eligible.append(summaries[code])
    return eligible


_PROGRAMME_REQUIREMENTS_SPARQL = """
PREFIX uni: <http://example.org/university#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

SELECT DISTINCT ?code ?label ?credits
WHERE {
    ?prog a uni:Programme ;
          rdfs:label ?progLabel .
    FILTER (CONTAINS(LCASE(STR(?progLabel)), LCASE(?programme)))
    ?course a uni:Course ;
            uni:courseCode ?code ;
            rdfs:label ?label ;
            uni:credits ?credits ;
            uni:partOfProgramme ?prog .
}
ORDER BY ?code
"""


def get_programme_requirements(graph: Graph, programme_query: str) -> list[CourseSummary]:
    """Return all courses belonging to a programme matching the given name."""
    cleaned = _validate_param(programme_query, "programme_query")
    rows = graph.query(
        _PROGRAMME_REQUIREMENTS_SPARQL,
        initBindings={"programme": Literal(cleaned)},
    )
    results: list[CourseSummary] = []
    for row in rows:
        assert isinstance(row, ResultRow)
        results.append(
            CourseSummary(
                code=str(row["code"]),
                label=str(row["label"]),
                credits=int(str(row["credits"])),
            )
        )
    return results


_COURSE_DETAILS_SPARQL = """
PREFIX uni: <http://example.org/university#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

SELECT ?code ?label ?credits ?deptLabel ?instLabel ?progLabel ?semLabel ?prereqCode
WHERE {
    ?course a uni:Course ;
            uni:courseCode ?code ;
            rdfs:label ?label ;
            uni:credits ?credits ;
            uni:offeredBy/rdfs:label ?deptLabel ;
            uni:taughtBy/rdfs:label ?instLabel ;
            uni:partOfProgramme/rdfs:label ?progLabel ;
            uni:offeredIn/rdfs:label ?semLabel .
    FILTER (LCASE(STR(?code)) = LCASE(?query) || LCASE(STR(?label)) = LCASE(?query))
    OPTIONAL {
        ?prereq uni:prerequisiteOf ?course ;
                uni:courseCode ?prereqCode .
    }
}
"""


def get_course_details(graph: Graph, course_query: str) -> CourseDetails | None:
    """Return full structured metadata for a single course, or None if not found."""
    cleaned = _validate_param(course_query, "course_query")
    rows = list(graph.query(_COURSE_DETAILS_SPARQL, initBindings={"query": Literal(cleaned)}))
    if not rows:
        return None

    first = rows[0]
    assert isinstance(first, ResultRow)
    instructors: set[str] = set()
    programmes: set[str] = set()
    semesters: set[str] = set()
    prereqs: set[str] = set()

    for row in rows:
        assert isinstance(row, ResultRow)
        instructors.add(str(row["instLabel"]))
        programmes.add(str(row["progLabel"]))
        semesters.add(str(row["semLabel"]))
        if row["prereqCode"] is not None:
            prereqs.add(str(row["prereqCode"]))

    return CourseDetails(
        code=str(first["code"]),
        label=str(first["label"]),
        credits=int(str(first["credits"])),
        department=str(first["deptLabel"]),
        instructors=sorted(instructors),
        programmes=sorted(programmes),
        semesters=sorted(semesters),
        direct_prerequisites=sorted(prereqs),
    )
