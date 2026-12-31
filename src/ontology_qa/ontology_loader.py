"""Turtle ontology loader and summary statistics computation."""

from pathlib import Path

from pydantic import BaseModel
from rdflib import OWL, RDF, Graph, Namespace

UNI = Namespace("http://example.org/university#")


class OntologyStats(BaseModel):
    """Counts of schema and instance elements in the loaded RDF graph."""

    triples: int
    classes: int
    object_properties: int
    datatype_properties: int
    individuals: int
    courses: int
    departments: int
    instructors: int
    programmes: int
    semesters: int


def load_graph(path: Path) -> Graph:
    """Load and parse a Turtle (.ttl) ontology file into an rdflib Graph."""
    if not path.exists():
        raise FileNotFoundError(f"Ontology file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Ontology path is not a file: {path}")

    graph = Graph()
    graph.parse(path, format="turtle")
    return graph


def compute_stats(graph: Graph) -> OntologyStats:
    """Compute schema and individual counts so users can verify graph coverage."""
    return OntologyStats(
        triples=len(graph),
        classes=len(set(graph.subjects(RDF.type, OWL.Class))),
        object_properties=len(set(graph.subjects(RDF.type, OWL.ObjectProperty))),
        datatype_properties=len(set(graph.subjects(RDF.type, OWL.DatatypeProperty))),
        individuals=len(set(graph.subjects(RDF.type, OWL.NamedIndividual))),
        courses=len(set(graph.subjects(RDF.type, UNI.Course))),
        departments=len(set(graph.subjects(RDF.type, UNI.Department))),
        instructors=len(set(graph.subjects(RDF.type, UNI.Instructor))),
        programmes=len(set(graph.subjects(RDF.type, UNI.Programme))),
        semesters=len(set(graph.subjects(RDF.type, UNI.Semester))),
    )
