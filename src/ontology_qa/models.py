"""Domain models for ontology entities, relations, and agentic QA traces."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class Entity(BaseModel):
    """A typed node in the ontology.

    Separating `id` from `name` lets the store enforce stable primary keys
    while allowing human-readable labels and aliases during QA retrieval.
    """

    id: str = Field(min_length=1, max_length=128)
    entity_type: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=256)
    description: str = Field(default="", max_length=2000)

    @field_validator("id", "entity_type", "name")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank or whitespace-only.")
        return cleaned


class Relation(BaseModel):
    """A directed, typed edge connecting two entities in the ontology.

    Explicit `fact_id` values allow the QA agent to cite exact edges
    and let the verifier confirm every claim against stored triples.
    """

    fact_id: str = Field(min_length=1, max_length=128)
    source_id: str = Field(min_length=1, max_length=128)
    predicate: str = Field(min_length=1, max_length=64)
    target_id: str = Field(min_length=1, max_length=128)

    @field_validator("fact_id", "source_id", "predicate", "target_id")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank or whitespace-only.")
        return cleaned


class ToolCall(BaseModel):
    """Structured tool invocation requested by the LLM."""

    name: str = Field(min_length=1, max_length=64)
    arguments: dict[str, str] = Field(default_factory=dict)


class AgentStep(BaseModel):
    """Single reasoning-and-observation step recorded for auditability."""

    step_index: int = Field(ge=0)
    thought: str = ""
    tool_call: ToolCall | None = None
    observation: str = ""


class QAResult(BaseModel):
    """Final grounded answer returned by the QA agent."""

    question: str
    answer: str
    cited_fact_ids: list[str] = Field(default_factory=list)
    grounded: bool
    status: Literal["answered", "insufficient_evidence", "max_steps_reached"]
    steps: list[AgentStep] = Field(default_factory=list)
