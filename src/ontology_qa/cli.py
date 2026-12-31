"""Command-line interface for ontology-qa."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from ontology_qa.answerer import OntologyQAAgent
from ontology_qa.llm import build_llm_client_from_env
from ontology_qa.ontology_loader import compute_stats, load_graph
from ontology_qa.rag import CourseRAGIndex, build_embedder_from_env
from ontology_qa.validator import validate_graph

DEFAULT_ONTOLOGY_PATH = Path("ontology/university.ttl")
DEFAULT_SHAPES_PATH = Path("ontology/shapes.ttl")
DEFAULT_COURSES_DIR = Path("courses")


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser with subcommands."""
    parser = argparse.ArgumentParser(
        prog="ontology-qa",
        description="Query and validate the university courses OWL/RDF ontology.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    stats_parser = subparsers.add_parser(
        "stats",
        help="Print counts of classes, properties, and individuals in the ontology.",
    )
    stats_parser.add_argument(
        "--ontology",
        type=Path,
        default=DEFAULT_ONTOLOGY_PATH,
        help=f"Path to Turtle ontology file (default: {DEFAULT_ONTOLOGY_PATH}).",
    )

    validate_parser = subparsers.add_parser(
        "validate",
        help="Run SHACL shapes and custom integrity checks on the ontology.",
    )
    validate_parser.add_argument(
        "--ontology",
        type=Path,
        default=DEFAULT_ONTOLOGY_PATH,
        help=f"Path to Turtle ontology file (default: {DEFAULT_ONTOLOGY_PATH}).",
    )
    validate_parser.add_argument(
        "--shapes",
        type=Path,
        default=DEFAULT_SHAPES_PATH,
        help=f"Path to SHACL shapes file (default: {DEFAULT_SHAPES_PATH}).",
    )

    ask_parser = subparsers.add_parser(
        "ask",
        help="Route a natural-language question across the ontology, RAG index, or prompt.",
    )
    ask_parser.add_argument("question", type=str, help="Natural-language question to answer.")
    ask_parser.add_argument(
        "--ontology",
        type=Path,
        default=DEFAULT_ONTOLOGY_PATH,
        help=f"Path to Turtle ontology file (default: {DEFAULT_ONTOLOGY_PATH}).",
    )
    ask_parser.add_argument(
        "--courses",
        type=Path,
        default=DEFAULT_COURSES_DIR,
        help=f"Path to course markdown directory (default: {DEFAULT_COURSES_DIR}).",
    )
    ask_parser.add_argument(
        "--provider",
        type=str,
        default=None,
        choices=["offline", "ollama", "openai", "anthropic"],
        help="LLM provider override (default: ONTOLOGY_QA_PROVIDER or 'offline').",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning a POSIX exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "stats":
        graph = load_graph(args.ontology)
        stats = compute_stats(graph)
        print(f"Ontology: {args.ontology}")
        print(f"Triples:             {stats.triples}")
        print(f"Classes:             {stats.classes}")
        print(f"Object properties:   {stats.object_properties}")
        print(f"Datatype properties: {stats.datatype_properties}")
        print(f"Individuals (total): {stats.individuals}")
        print(f"  Courses:           {stats.courses}")
        print(f"  Departments:       {stats.departments}")
        print(f"  Instructors:       {stats.instructors}")
        print(f"  Programmes:        {stats.programmes}")
        print(f"  Semesters:         {stats.semesters}")
        return 0

    if args.command == "validate":
        data_graph = load_graph(args.ontology)
        shapes_graph = load_graph(args.shapes)
        report = validate_graph(data_graph, shapes_graph)
        if report.valid:
            print(f"VALID: {args.ontology} passed all SHACL and custom checks.")
            return 0

        print(f"INVALID: {len(report.violations)} violation(s) found in {args.ontology}:")
        for idx, violation in enumerate(report.violations, start=1):
            print(f"  {idx}. [{violation.source}] {violation.focus_node}: {violation.message}")
        return 1

    if args.command == "ask":
        graph = load_graph(args.ontology)
        rag_index = CourseRAGIndex(args.courses, embedder=build_embedder_from_env())
        llm = build_llm_client_from_env(args.provider)
        agent = OntologyQAAgent(graph=graph, rag_index=rag_index, llm=llm)
        result = agent.answer(args.question)
        print(f"Route:   {result.decision.route} (intent={result.decision.intent})")
        print(f"Reason:  {result.decision.reason}")
        print(f"Answer:  {result.answer}")
        if result.citations:
            print(f"Citations: {', '.join(result.citations)}")
        return 0

    return 1
