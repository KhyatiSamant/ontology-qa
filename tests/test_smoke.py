"""Smoke tests for Stage 1 domain models and deterministic LLM boundary."""

import pytest
from pydantic import ValidationError

from ontology_qa import __version__
from ontology_qa.llm import FakeLLMClient, LLMMessage, LLMResponse
from ontology_qa.models import Entity, Relation, ToolCall


def test_version_is_set() -> None:
    assert __version__ == "0.1.0"


def test_entity_rejects_blank_fields() -> None:
    with pytest.raises(ValidationError):
        Entity(id="   ", entity_type="Service", name="Auth")


def test_relation_strips_whitespace() -> None:
    rel = Relation(
        fact_id=" f1 ",
        source_id=" svc-auth ",
        predicate=" depends_on ",
        target_id=" db-users ",
    )
    assert rel.fact_id == "f1"
    assert rel.source_id == "svc-auth"
    assert rel.predicate == "depends_on"
    assert rel.target_id == "db-users"


def test_fake_llm_client_is_deterministic() -> None:
    expected = LLMResponse(
        thought="Look up the service first.",
        tool_call=ToolCall(name="search_entities", arguments={"query": "auth"}),
    )
    client = FakeLLMClient([expected])
    history = [LLMMessage(role="user", content="What does Auth depend on?")]

    actual = client.generate(history)

    assert actual == expected
    assert len(client.calls) == 1
    assert client.calls[0][0].content == "What does Auth depend on?"

    with pytest.raises(RuntimeError, match="ran out of scripted responses"):
        client.generate(history)
