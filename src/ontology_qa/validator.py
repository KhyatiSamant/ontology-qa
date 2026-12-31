"""SHACL and custom Python integrity checks for the university ontology."""

from typing import Literal

import pyshacl
from pydantic import BaseModel
from rdflib import RDF, Graph, Namespace, Node

from ontology_qa.ontology_loader import UNI

SH = Namespace("http://www.w3.org/ns/shacl#")


class Violation(BaseModel):
    """Single human-readable validation failure."""

    source: Literal["shacl", "cycle_check", "instructor_check"]
    focus_node: str
    message: str


class ValidationReport(BaseModel):
    """Combined SHACL and custom Python validation result."""

    valid: bool
    violations: list[Violation]


def _short_name(graph: Graph, node: Node) -> str:
    """Render a compact URI local name for readable violation messages."""
    text = str(node)
    if "#" in text:
        return text.split("#", maxsplit=1)[1]
    return graph.namespace_manager.normalizeUri(text) if text.startswith("http") else text


def _run_shacl_checks(data_graph: Graph, shapes_graph: Graph) -> list[Violation]:
    """Run SHACL validation to enforce closed-world cardinality and type constraints."""
    conforms, results_graph, _ = pyshacl.validate(
        data_graph,
        shacl_graph=shapes_graph,
        inference="none",
        abort_on_first=False,
    )
    if conforms:
        return []

    violations: list[Violation] = []
    for result in results_graph.subjects(RDF.type, SH.ValidationResult):
        focus = results_graph.value(result, SH.focusNode)
        message = results_graph.value(result, SH.resultMessage)
        focus_str = _short_name(data_graph, focus) if focus is not None else "<unknown>"
        msg_str = str(message) if message is not None else "SHACL constraint violated."
        violations.append(Violation(source="shacl", focus_node=focus_str, message=msg_str))
    return violations


def _find_prerequisite_cycles(graph: Graph) -> list[Violation]:
    """Detect directed cycles in uni:prerequisiteOf using 3-color DFS."""
    adjacency: dict[Node, list[Node]] = {}
    for src, _, dst in graph.triples((None, UNI.prerequisiteOf, None)):
        adjacency.setdefault(src, []).append(dst)

    state: dict[Node, int] = {}  # 0/absent=unvisited, 1=visiting, 2=visited
    stack: list[Node] = []
    reported_cycles: set[tuple[str, ...]] = set()
    violations: list[Violation] = []

    def dfs(node: Node) -> None:
        state[node] = 1
        stack.append(node)
        for neighbor in adjacency.get(node, []):
            neighbor_state = state.get(neighbor, 0)
            if neighbor_state == 1:
                cycle_start = stack.index(neighbor)
                cycle_nodes = [*stack[cycle_start:], neighbor]
                names = tuple(_short_name(graph, n) for n in cycle_nodes)
                if names not in reported_cycles:
                    reported_cycles.add(names)
                    violations.append(
                        Violation(
                            source="cycle_check",
                            focus_node=names[0],
                            message=f"Prerequisite cycle detected: {' -> '.join(names)}",
                        )
                    )
            elif neighbor_state == 0:
                dfs(neighbor)
        stack.pop()
        state[node] = 2

    for node in sorted(adjacency.keys(), key=str):
        if state.get(node, 0) == 0:
            dfs(node)

    return violations


def _find_idle_instructors(graph: Graph) -> list[Violation]:
    """Ensure every Instructor teaches at least one Course."""
    instructors = set(graph.subjects(RDF.type, UNI.Instructor))
    teaching = {obj for _, _, obj in graph.triples((None, UNI.taughtBy, None))}

    violations: list[Violation] = []
    for instructor in sorted(instructors - teaching, key=str):
        name = _short_name(graph, instructor)
        violations.append(
            Violation(
                source="instructor_check",
                focus_node=name,
                message=f"Instructor {name} does not teach any course.",
            )
        )
    return violations


def validate_graph(data_graph: Graph, shapes_graph: Graph) -> ValidationReport:
    """Validate an ontology graph against SHACL shapes and domain invariants."""
    violations = [
        *_run_shacl_checks(data_graph, shapes_graph),
        *_find_prerequisite_cycles(data_graph),
        *_find_idle_instructors(data_graph),
    ]
    return ValidationReport(valid=len(violations) == 0, violations=violations)
