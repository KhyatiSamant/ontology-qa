"""Minimal LLM provider interface, deterministic fakes, and real HTTP providers."""

import json
import os
from collections.abc import Sequence
from typing import Literal, Protocol

import httpx
from pydantic import BaseModel, Field

from ontology_qa.models import ToolCall


class LLMMessage(BaseModel):
    """Single chat message passed to an LLM provider."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str


class LLMResponse(BaseModel):
    """Normalized provider output: either a tool request or a final answer."""

    thought: str = ""
    tool_call: ToolCall | None = None
    final_answer: str | None = None
    cited_fact_ids: list[str] = Field(default_factory=list)


class LLMClient(Protocol):
    """Small boundary protocol so tests never require network or API keys."""

    def generate(self, messages: Sequence[LLMMessage]) -> LLMResponse:
        """Return the next structured agent action given conversation history."""
        ...


class FakeLLMClient:
    """Deterministic scripted LLM client for offline unit and eval tests.

    Queues a fixed sequence of `LLMResponse` objects and records every message
    history it receives so tests can assert both outputs and prompt contents.
    """

    def __init__(self, responses: Sequence[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[list[LLMMessage]] = []

    def generate(self, messages: Sequence[LLMMessage]) -> LLMResponse:
        """Pop the next scripted response or raise if the script is exhausted."""
        self.calls.append(list(messages))
        if not self._responses:
            raise RuntimeError("FakeLLMClient ran out of scripted responses.")
        return self._responses.pop(0)


class DeterministicExtractiveLLM:
    """Zero-dependency offline synthesizer used when no external LLM is configured.

    Formats the retrieved ontology triples and RAG passages directly into a
    cited response so CLI demos remain reproducible without API keys.
    """

    def generate(self, messages: Sequence[LLMMessage]) -> LLMResponse:
        user_prompt = messages[-1].content if messages else ""
        if "EVIDENCE_START" not in user_prompt:
            return LLMResponse(
                thought="No catalog evidence required; answering from system guidance.",
                final_answer=(
                    "I am the University Ontology QA assistant. I can answer structured "
                    "questions about course prerequisites, credits, instructors, and programmes "
                    "(via SPARQL), as well as syllabus topics and projects (via RAG)."
                ),
            )

        _, _, rest = user_prompt.partition("EVIDENCE_START\n")
        evidence_block, _, _ = rest.partition("\nEVIDENCE_END")
        lines = [line.strip() for line in evidence_block.splitlines() if line.strip()]
        if not lines:
            return LLMResponse(
                thought="No matching evidence found.",
                final_answer="I could not find matching records in the ontology or course catalog.",
            )

        cited: list[str] = []
        for line in lines:
            if line.startswith("[") and "]" in line:
                cited.append(line[1 : line.index("]")])

        summary = " ".join(lines)
        return LLMResponse(
            thought="Composed extractive answer from retrieved evidence.",
            final_answer=summary,
            cited_fact_ids=cited,
        )


def _parse_json_response(raw_text: str) -> LLMResponse:
    """Parse JSON provider output into LLMResponse, falling back to plain text."""
    cleaned = raw_text.strip()
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            return LLMResponse.model_validate(data)
    except (json.JSONDecodeError, ValueError):
        pass
    return LLMResponse(final_answer=cleaned)


class OllamaLLMClient:
    """Local LLM provider using Ollama's `/api/chat` HTTP endpoint."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.2",
        timeout_seconds: float = 60.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout = timeout_seconds

    def generate(self, messages: Sequence[LLMMessage]) -> LLMResponse:
        response = httpx.post(
            f"{self._base_url}/api/chat",
            json={
                "model": self._model,
                "stream": False,
                "messages": [{"role": m.role, "content": m.content} for m in messages],
            },
            timeout=self._timeout,
        )
        response.raise_for_status()
        content = str(response.json()["message"]["content"])
        return _parse_json_response(content)


class OpenAILLMClient:
    """OpenAI Chat Completions provider reading credentials from environment."""

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        timeout_seconds: float = 60.0,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._timeout = timeout_seconds

    def generate(self, messages: Sequence[LLMMessage]) -> LLMResponse:
        response = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {self._api_key}"},
            json={
                "model": self._model,
                "messages": [{"role": m.role, "content": m.content} for m in messages],
            },
            timeout=self._timeout,
        )
        response.raise_for_status()
        content = str(response.json()["choices"][0]["message"]["content"])
        return _parse_json_response(content)


class AnthropicLLMClient:
    """Anthropic Messages provider reading credentials from environment."""

    def __init__(
        self,
        api_key: str,
        model: str = "claude-3-5-haiku-latest",
        timeout_seconds: float = 60.0,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._timeout = timeout_seconds

    def generate(self, messages: Sequence[LLMMessage]) -> LLMResponse:
        system_parts = [m.content for m in messages if m.role == "system"]
        chat_msgs = [
            {"role": "user" if m.role != "assistant" else "assistant", "content": m.content}
            for m in messages
            if m.role != "system"
        ]
        response = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": self._api_key,
                "anthropic-version": "2023-06-01",
            },
            json={
                "model": self._model,
                "max_tokens": 1024,
                "system": "\n\n".join(system_parts),
                "messages": chat_msgs,
            },
            timeout=self._timeout,
        )
        response.raise_for_status()
        content = str(response.json()["content"][0]["text"])
        return _parse_json_response(content)


def build_llm_client_from_env(provider_override: str | None = None) -> LLMClient:
    """Construct an LLM client from env vars, defaulting to offline extractive mode."""
    provider = (provider_override or os.environ.get("ONTOLOGY_QA_PROVIDER") or "offline").lower()
    if provider == "offline":
        return DeterministicExtractiveLLM()
    if provider == "ollama":
        return OllamaLLMClient(
            base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"),
            model=os.environ.get("OLLAMA_MODEL", "llama3.2"),
        )
    if provider == "openai":
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise ValueError("OPENAI_API_KEY must be set when using provider='openai'.")
        return OpenAILLMClient(
            api_key=api_key,
            model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        )
    if provider == "anthropic":
        api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY must be set when using provider='anthropic'.")
        return AnthropicLLMClient(
            api_key=api_key,
            model=os.environ.get("ANTHROPIC_MODEL", "claude-3-5-haiku-latest"),
        )
    raise ValueError(f"Unsupported ONTOLOGY_QA_PROVIDER: {provider!r}")
