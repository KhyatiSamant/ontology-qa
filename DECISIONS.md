# Knowledge Placement & Ontology Design Decisions

This document records where each category of domain knowledge lives—**Ontology (OWL/RDF)**, **RAG Index (Markdown + Chroma)**, or **System Prompt**—and why.

## Fact Placement Table

| Fact / Knowledge Type | Location | Reasoning | Open Questions / Review Notes |
| --- | --- | --- | --- |
| Course prerequisite graph (`uni:prerequisiteOf`) | **Ontology** (`university.ttl`) | Transitive prerequisite chains require exact multi-hop traversal (`uni:prerequisiteOf+` in SPARQL) and cycle detection (`_find_prerequisite_cycles`). Vector similarity cannot guarantee completeness. | Should corequisites (courses taken concurrently) be modeled as a separate `uni:corequisiteOf` property? |
| Course credits, department, instructor, programme, semester | **Ontology** (`university.ttl`) | Structured, low-cardinality relational facts used for exact filtering and eligibility checks (`get_eligible_courses`, `get_programme_requirements`). | Should semester offerings track specific academic years (e.g. `2026-Fall`) instead of recurring seasons? |
| Closed-world schema & integrity rules | **SHACL + Python** (`shapes.ttl`, `validator.py`) | OWL assumes open-world semantics, so missing `uni:credits` is not an OWL error. SHACL enforces cardinality/datatypes, while Python DFS catches prerequisite cycles and idle instructors. | Should we also check that `credits` per programme sum to a minimum degree total? |
| Course syllabus topics, weekly labs, projects, tooling, grading | **RAG Index** (`courses/*.md` -> `rag.py`) | Rich, unstructured prose per course; varies in structure and phrasing, making section-level passage retrieval in Chroma a natural fit. | Should we switch `DeterministicHashEmbedder` to `OllamaEmbedder` (`nomic-embed-text`) by default when Ollama is detected? |
| Grounding, citation format, and refusal rules | **System Prompt** (`_SYSTEM_PROMPT` in `answerer.py`) | Behavioral guardrails apply globally across all queries regardless of domain entity. | Test smaller 3B–8B local models to see if they need a concrete one-shot JSON/citation example. |
| Assistant capabilities & meta-help | **System Prompt** (`route="prompt"`) | Questions with no catalog entity or syllabus keywords (e.g. "What can this assistant help me with?") do not need SPARQL or Chroma lookups. | Should out-of-domain general questions (e.g. "What is a credit hour?") be answered briefly or strictly refused? |

## Key Architecture Choices

1. **SPARQL Parameterisation (`initBindings`)**: All user-supplied parameters are validated with `_SAFE_QUERY_RE` and bound as `rdflib.Literal` via `initBindings` rather than string-formatted into SPARQL, preventing SPARQL injection.
2. **Dual-Mode Router (`router.py`)**: `QuestionRouter` supports an LLM classifier with a deterministic `rule_based_route` fallback, always logging a `RouteDecision` with `route`, `intent`, `reason`, and `used_fallback`.
3. **Offline-First Testing (`llm.py`, `rag.py`)**: Both `LLMClient` (`FakeLLMClient`, `DeterministicExtractiveLLM`) and `Embedder` (`DeterministicHashEmbedder`) sit behind `typing.Protocol` boundaries so `pytest` runs 100% offline without API keys or model downloads.
