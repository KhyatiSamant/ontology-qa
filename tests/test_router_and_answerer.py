"""End-to-end tests for Stage 5 question routing and grounded answering."""

from pathlib import Path

import pytest

from ontology_qa.answerer import OntologyQAAgent
from ontology_qa.cli import main
from ontology_qa.llm import FakeLLMClient, LLMResponse
from ontology_qa.ontology_loader import load_graph
from ontology_qa.rag import CourseRAGIndex, DeterministicHashEmbedder
from ontology_qa.router import QuestionRouter, rule_based_route

ROOT = Path(__file__).resolve().parent.parent
ONTOLOGY_PATH = ROOT / "ontology" / "university.ttl"
COURSES_DIR = ROOT / "courses"


def test_rule_based_router_covers_all_four_routes() -> None:
    d_onto = rule_based_route("What do I need before Machine Learning?")
    assert d_onto.route == "ontology"
    assert d_onto.intent == "prerequisites"
    assert d_onto.target_course == "CS410"

    d_rag = rule_based_route("What projects and tools does Deep Learning cover?")
    assert d_rag.route == "rag"
    assert d_rag.target_course == "CS415"

    d_both = rule_based_route(
        "What do I need before Machine Learning, and what projects are in it?"
    )
    assert d_both.route == "both"
    assert d_both.intent == "prerequisites"
    assert d_both.target_course == "CS410"

    d_prompt = rule_based_route("What can this assistant help me with?")
    assert d_prompt.route == "prompt"


def test_router_uses_llm_when_valid_and_falls_back_on_invalid_json() -> None:
    good_llm = FakeLLMClient(
        [LLMResponse(final_answer='{"route": "rag", "reason": "Asks about syllabus topics."}')]
    )
    decision = QuestionRouter(llm=good_llm).route("Tell me about Machine Learning topics")
    assert decision.route == "rag"
    assert decision.used_fallback is False

    bad_llm = FakeLLMClient([LLMResponse(final_answer="not-json")])
    fallback_decision = QuestionRouter(llm=bad_llm).route("What do I need before CS410?")
    assert fallback_decision.route == "ontology"
    assert fallback_decision.used_fallback is True


def test_end_to_end_agent_ontology_and_rag_with_fake_llm() -> None:
    graph = load_graph(ONTOLOGY_PATH)
    rag_index = CourseRAGIndex(COURSES_DIR, embedder=DeterministicHashEmbedder())
    fake_llm = FakeLLMClient(
        [
            LLMResponse(
                final_answer=(
                    "Before Machine Learning (CS410), you need CS101, CS201, CS310, "
                    "MATH101, MATH201, and STAT201 [onto:CS410#prereqs]. "
                    "The course uses scikit-learn and includes a tabular classifier capstone "
                    "[rag:CS410.md#Assessment & Projects]."
                ),
                cited_fact_ids=["onto:CS410#prereqs", "rag:CS410.md#Assessment & Projects"],
            )
        ]
    )
    agent = OntologyQAAgent(graph=graph, rag_index=rag_index, llm=fake_llm)

    res = agent.answer("What do I need before Machine Learning, and what projects does it cover?")

    assert res.decision.route == "both"
    assert len(res.ontology_facts) == 1
    assert "CS310" in res.ontology_facts[0]
    assert len(res.rag_passages) >= 1
    assert res.rag_passages[0].course_code == "CS410"
    assert "CS101" in res.answer
    assert "onto:CS410#prereqs" in res.citations
    assert len(fake_llm.calls) == 1
    assert "EVIDENCE_START" in fake_llm.calls[0][1].content


def test_cli_ask_runs_offline(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        [
            "ask",
            "What do I need before Machine Learning?",
            "--ontology",
            str(ONTOLOGY_PATH),
            "--courses",
            str(COURSES_DIR),
            "--provider",
            "offline",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "Route:   ontology" in out
    assert "CS310" in out
