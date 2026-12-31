"""Streamlit web interface for interactive Ontology + RAG question answering."""

from pathlib import Path

import streamlit as st

from ontology_qa.answerer import OntologyQAAgent, QAResponse
from ontology_qa.llm import build_llm_client_from_env
from ontology_qa.ontology_loader import OntologyStats, compute_stats, load_graph
from ontology_qa.rag import CourseRAGIndex, build_embedder_from_env
from ontology_qa.validator import ValidationReport, validate_graph

DEFAULT_ONTOLOGY = Path("ontology/university.ttl")
DEFAULT_SHAPES = Path("ontology/shapes.ttl")
DEFAULT_COURSES = Path("courses")

EXAMPLE_QUESTIONS: list[str] = [
    "What do I need before Machine Learning?",
    "What courses does Dr. Ada Lovelace teach?",
    "What projects and tools does Deep Learning cover?",
    "What do I need before Machine Learning, and what projects does it cover?",
    "What can this assistant help me with?",
]


@st.cache_resource
def _load_resources() -> tuple[OntologyStats, ValidationReport, CourseRAGIndex]:
    """Load the RDF graph, run SHACL validation, and build the RAG index once."""
    graph = load_graph(DEFAULT_ONTOLOGY)
    shapes = load_graph(DEFAULT_SHAPES)
    stats = compute_stats(graph)
    report = validate_graph(graph, shapes)
    rag_index = CourseRAGIndex(DEFAULT_COURSES, embedder=build_embedder_from_env())
    return stats, report, rag_index


def run_question(question: str, provider: str) -> QAResponse:
    """Execute one question through OntologyQAAgent with the chosen provider."""
    graph = load_graph(DEFAULT_ONTOLOGY)
    _, _, rag_index = _load_resources()
    llm = build_llm_client_from_env(provider)
    agent = OntologyQAAgent(graph=graph, rag_index=rag_index, llm=llm)
    return agent.answer(question)


def render_app() -> None:
    """Render the Streamlit UI."""
    st.set_page_config(page_title="Ontology QA — University Courses", layout="wide")
    st.title("University Ontology QA")
    st.caption("OWL/RDF + SPARQL + SHACL Validation + Chroma RAG")

    stats, report, rag_index = _load_resources()

    with st.sidebar:
        st.header("Knowledge Base Status")
        if report.valid:
            st.success("SHACL + Integrity Checks: VALID")
        else:
            st.error(f"Validation failed ({len(report.violations)} violations)")
            for v in report.violations:
                st.write(f"- [{v.source}] {v.focus_node}: {v.message}")

        col1, col2 = st.columns(2)
        col1.metric("Courses", stats.courses)
        col2.metric("Triples", stats.triples)
        col1.metric("Instructors", stats.instructors)
        col2.metric("RAG Chunks", rag_index.chunk_count)

        st.divider()
        provider = st.selectbox(
            "LLM Provider",
            options=["offline", "ollama", "openai", "anthropic"],
            index=0,
            help=(
                "Use 'offline' for zero-setup deterministic mode, or configure .env for live LLMs."
            ),
        )

        st.divider()
        st.subheader("Example Questions")
        for idx, example in enumerate(EXAMPLE_QUESTIONS):
            if st.button(example, key=f"example_{idx}", use_container_width=True):
                st.session_state["question_input"] = example

    question = st.text_input(
        "Ask a question about courses, prerequisites, instructors, or syllabi:",
        key="question_input",
        placeholder="e.g. What do I need before Machine Learning?",
    )

    if st.button("Ask", type="primary") and question.strip():
        try:
            result = run_question(question.strip(), provider)
        except Exception as exc:
            st.error(f"Error: {exc}")
            return

        st.subheader("Routing Decision")
        rcol1, rcol2, rcol3 = st.columns(3)
        rcol1.metric("Route", result.decision.route)
        rcol2.metric("Intent", result.decision.intent)
        rcol3.metric("Rule Fallback", "Yes" if result.decision.used_fallback else "No")
        st.info(f"**Reason:** {result.decision.reason}")

        st.subheader("Answer")
        st.write(result.answer)

        ecol1, ecol2 = st.columns(2)
        with ecol1:
            st.subheader("Ontology Facts (SPARQL)")
            if result.ontology_facts:
                for fact in result.ontology_facts:
                    st.code(fact, language="text")
            else:
                st.caption("No ontology query needed for this route.")

        with ecol2:
            st.subheader("Course Passages (Chroma RAG)")
            if result.rag_passages:
                for passage in result.rag_passages:
                    with st.expander(f"{passage.chunk_id} (distance={passage.distance:.3f})"):
                        st.write(passage.text)
            else:
                st.caption("No RAG retrieval needed for this route.")


if __name__ == "__main__":
    render_app()
