"""Question router deciding between ontology, RAG, both, or prompt-only."""

import json
import re
from typing import Literal

from pydantic import BaseModel, Field

from ontology_qa.llm import LLMClient, LLMMessage

RouteKind = Literal["ontology", "rag", "both", "prompt"]
OntologyIntent = Literal[
    "prerequisites",
    "by_instructor",
    "eligible",
    "programme",
    "course_details",
    "general",
]

_COURSE_CODE_RE = re.compile(r"\b(?:CS|MATH|STAT|PHIL)\d{3}\b", re.IGNORECASE)

_COURSE_TITLES: dict[str, str] = {
    "introduction to programming": "CS101",
    "data structures and algorithms": "CS201",
    "data structures": "CS201",
    "computer systems": "CS202",
    "database systems": "CS301",
    "operating systems": "CS302",
    "artificial intelligence foundations": "CS310",
    "distributed data engineering": "CS405",
    "machine learning": "CS410",
    "deep learning": "CS415",
    "natural language processing": "CS420",
    "calculus and discrete mathematics": "MATH101",
    "linear algebra": "MATH201",
    "probability and statistical inference": "STAT201",
    "bayesian modeling": "STAT301",
    "ai ethics and society": "PHIL210",
}

_INSTRUCTORS: list[str] = [
    "Ada Lovelace",
    "Alan Turing",
    "Grace Hopper",
    "Emmy Noether",
    "David Blackwell",
    "Martha Nussbaum",
]

_PROGRAMMES: dict[str, str] = {
    "msc artificial intelligence": "MSc Artificial Intelligence",
    "msc ai": "MSc Artificial Intelligence",
    "bsc computer science": "BSc Computer Science",
    "bsc cs": "BSc Computer Science",
}

_RAG_KEYWORDS = (
    "cover",
    "covers",
    "syllabus",
    "topic",
    "topics",
    "project",
    "projects",
    "lab",
    "labs",
    "grading",
    "grade",
    "assessment",
    "exam",
    "learn",
    "outcome",
    "outcomes",
    "pytorch",
    "scikit-learn",
    "xv6",
    "detail",
    "details",
    "about",
)


class RouteDecision(BaseModel):
    """Structured routing decision with an explicit human-readable reason."""

    route: RouteKind
    intent: OntologyIntent = "general"
    reason: str
    used_fallback: bool = True
    target_course: str | None = None
    target_instructor: str | None = None
    target_programme: str | None = None
    completed_courses: list[str] = Field(default_factory=list)


def _extract_entities(question: str) -> tuple[list[str], str | None, str | None]:
    """Extract course codes, instructor name, and programme name from text."""
    lower = question.lower()
    codes = [m.upper() for m in _COURSE_CODE_RE.findall(question)]
    for title, code in _COURSE_TITLES.items():
        if title in lower and code not in codes:
            codes.append(code)

    instructor = next(
        (
            name
            for name in _INSTRUCTORS
            if name.lower() in lower or name.split()[1].lower() in lower
        ),
        None,
    )
    programme = next((full for alias, full in _PROGRAMMES.items() if alias in lower), None)
    return codes, instructor, programme


def rule_based_route(question: str) -> RouteDecision:
    """Deterministic keyword-and-entity router used directly or as LLM fallback."""
    lower = question.lower().strip()
    codes, instructor, programme = _extract_entities(question)

    has_rag_signal = any(re.search(rf"\b{re.escape(kw)}\b", lower) for kw in _RAG_KEYWORDS)

    intent: OntologyIntent = "general"
    if any(kw in lower for kw in ("before", "prerequisite", "prereq", "need to take")):
        intent = "prerequisites"
    elif any(kw in lower for kw in ("can i take", "eligible", "already completed", "finished")):
        intent = "eligible"
    elif instructor is not None or any(kw in lower for kw in ("who teaches", "taught by")):
        intent = "by_instructor"
    elif programme is not None or any(kw in lower for kw in ("programme", "program", "degree")):
        intent = "programme"
    elif codes and any(
        kw in lower for kw in ("credit", "credits", "department", "semester", "offered")
    ):
        intent = "course_details"

    target_course = codes[0] if codes else None
    completed = codes if intent == "eligible" else []

    if intent != "general" and has_rag_signal:
        return RouteDecision(
            route="both",
            intent=intent,
            reason=(
                f"Needs structured ontology query ({intent}) plus unstructured "
                "course description details (RAG)."
            ),
            used_fallback=True,
            target_course=target_course,
            target_instructor=instructor,
            target_programme=programme,
            completed_courses=completed,
        )

    if intent != "general":
        return RouteDecision(
            route="ontology",
            intent=intent,
            reason=f"Structured relational question ({intent}) answered by SPARQL.",
            used_fallback=True,
            target_course=target_course,
            target_instructor=instructor,
            target_programme=programme,
            completed_courses=completed,
        )

    if has_rag_signal or target_course is not None:
        return RouteDecision(
            route="rag",
            intent="general",
            reason="Question asks about unstructured course topics, labs, or syllabus details.",
            used_fallback=True,
            target_course=target_course,
        )

    return RouteDecision(
        route="prompt",
        intent="general",
        reason="General or assistant-capability question with no catalog entity or syllabus query.",
        used_fallback=True,
    )


class QuestionRouter:
    """Routes questions using an optional LLM classifier with deterministic fallback."""

    def __init__(self, llm: LLMClient | None = None) -> None:
        self._llm = llm

    def route(self, question: str) -> RouteDecision:
        """Return a RouteDecision, falling back to rules if LLM is absent or invalid."""
        fallback = rule_based_route(question)
        if self._llm is None:
            return fallback

        prompt = (
            "Classify this university question into JSON with keys "
            '{"route": "ontology|rag|both|prompt", "reason": "..."}. '
            f"Question: {question}"
        )
        try:
            response = self._llm.generate(
                [
                    LLMMessage(role="system", content="Return strict JSON only."),
                    LLMMessage(role="user", content=prompt),
                ]
            )
            if response.final_answer:
                parsed = json.loads(response.final_answer)
                route_val = parsed.get("route")
                reason_val = parsed.get("reason")
                if route_val in ("ontology", "rag", "both", "prompt") and isinstance(
                    reason_val, str
                ):
                    return RouteDecision(
                        route=route_val,
                        intent=fallback.intent,
                        reason=reason_val,
                        used_fallback=False,
                        target_course=fallback.target_course,
                        target_instructor=fallback.target_instructor,
                        target_programme=fallback.target_programme,
                        completed_courses=fallback.completed_courses,
                    )
        except Exception:
            pass
        return fallback
