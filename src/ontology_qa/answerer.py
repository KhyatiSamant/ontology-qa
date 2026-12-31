"""Grounded QA answerer combining SPARQL ontology queries, Chroma RAG, and an LLM."""

from pydantic import BaseModel, Field
from rdflib import Graph

from ontology_qa.llm import LLMClient, LLMMessage
from ontology_qa.rag import CourseRAGIndex, RetrievedPassage
from ontology_qa.router import QuestionRouter, RouteDecision
from ontology_qa.sparql_queries import (
    get_course_details,
    get_courses_by_instructor,
    get_eligible_courses,
    get_prerequisites,
    get_programme_requirements,
)


class QAResponse(BaseModel):
    """End-to-end grounded answer with routing trace and citations."""

    question: str
    decision: RouteDecision
    ontology_facts: list[str] = Field(default_factory=list)
    rag_passages: list[RetrievedPassage] = Field(default_factory=list)
    answer: str
    citations: list[str] = Field(default_factory=list)


_SYSTEM_PROMPT = (
    "You are a university course advisor. Answer ONLY using the provided ontology "
    "facts and course description passages. Cite every fact using its bracketed ID "
    "(for example [onto:CS410] or [rag:CS410.md#Overview]). If evidence is missing, "
    "say so clearly rather than guessing."
)


class OntologyQAAgent:
    """Executes the route -> retrieve -> synthesize pipeline."""

    def __init__(
        self,
        graph: Graph,
        rag_index: CourseRAGIndex,
        llm: LLMClient,
        router: QuestionRouter | None = None,
    ) -> None:
        self._graph = graph
        self._rag_index = rag_index
        self._llm = llm
        self._router = router or QuestionRouter()

    def _gather_ontology_facts(self, decision: RouteDecision) -> list[str]:
        facts: list[str] = []
        if decision.intent == "prerequisites" and decision.target_course:
            prereqs = get_prerequisites(self._graph, decision.target_course)
            if prereqs:
                formatted = ", ".join(f"{c.code} ({c.label})" for c in prereqs)
                facts.append(
                    f"[onto:{decision.target_course}#prereqs] Prerequisites for "
                    f"{decision.target_course}: {formatted}."
                )
            else:
                facts.append(
                    f"[onto:{decision.target_course}#prereqs] "
                    f"{decision.target_course} has no prerequisites."
                )
        elif decision.intent == "by_instructor" and decision.target_instructor:
            courses = get_courses_by_instructor(self._graph, decision.target_instructor)
            formatted = ", ".join(f"{c.code} ({c.label})" for c in courses)
            facts.append(
                f"[onto:instructor] Courses taught by {decision.target_instructor}: {formatted}."
            )
        elif decision.intent == "eligible":
            eligible = get_eligible_courses(self._graph, decision.completed_courses)
            formatted = ", ".join(f"{c.code} ({c.label})" for c in eligible)
            facts.append(
                f"[onto:eligible] Eligible courses given {decision.completed_courses}: {formatted}."
            )
        elif decision.intent == "programme" and decision.target_programme:
            courses = get_programme_requirements(self._graph, decision.target_programme)
            formatted = ", ".join(f"{c.code} ({c.label}, {c.credits}cr)" for c in courses)
            facts.append(f"[onto:programme] Courses in {decision.target_programme}: {formatted}.")
        elif decision.intent == "course_details" and decision.target_course:
            details = get_course_details(self._graph, decision.target_course)
            if details is not None:
                facts.append(
                    f"[onto:{details.code}] {details.code} ({details.label}): "
                    f"{details.credits} credits, Department: {details.department}, "
                    f"Instructors: {', '.join(details.instructors)}, "
                    f"Programmes: {', '.join(details.programmes)}, "
                    f"Semesters: {', '.join(details.semesters)}."
                )
        return facts

    def answer(self, question: str) -> QAResponse:
        """Route a question, retrieve structured/unstructured evidence, and synthesize."""
        decision = self._router.route(question)
        ontology_facts: list[str] = []
        rag_passages: list[RetrievedPassage] = []

        if decision.route in ("ontology", "both"):
            ontology_facts = self._gather_ontology_facts(decision)

        if decision.route in ("rag", "both"):
            rag_passages = self._rag_index.search(
                question,
                top_k=3,
                course_code=decision.target_course,
            )

        evidence_lines = [
            *ontology_facts,
            *[f"[rag:{p.chunk_id}] {p.text}" for p in rag_passages],
        ]
        citations = [
            *[f.split("]", maxsplit=1)[0].lstrip("[") for f in ontology_facts],
            *[f"rag:{p.chunk_id}" for p in rag_passages],
        ]

        if decision.route == "prompt":
            user_content = f"Question: {question}"
        else:
            joined = "\n".join(evidence_lines)
            user_content = (
                f"Question: {question}\n\nEVIDENCE_START\n{joined}\nEVIDENCE_END\n\n"
                "Compose a concise answer citing the bracketed IDs above."
            )

        llm_reply = self._llm.generate(
            [
                LLMMessage(role="system", content=_SYSTEM_PROMPT),
                LLMMessage(role="user", content=user_content),
            ]
        )
        answer_text = (llm_reply.final_answer or "").strip() or "No answer generated."

        return QAResponse(
            question=question,
            decision=decision,
            ontology_facts=ontology_facts,
            rag_passages=rag_passages,
            answer=answer_text,
            citations=llm_reply.cited_fact_ids or citations,
        )
