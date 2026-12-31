# Interview Design Notes (`ontology-qa`)

Ten questions an interviewer could ask about this project, with concise answers grounded in the actual codebase.

### 1. Why use an OWL/RDF ontology + SPARQL instead of putting everything in a vector database?
Vector similarity cannot reliably compute transitive multi-hop relationships or exact set differences. In [sparql_queries.py](file:///d:/Ontology_Qa/src/ontology_qa/sparql_queries.py), `get_prerequisites` uses a SPARQL property path (`uni:prerequisiteOf+`) to return the exact 6-course prerequisite chain for `CS410` (`Machine Learning`), and `get_eligible_courses` checks exact prerequisite-set inclusion—neither of which top-k cosine similarity can guarantee.

### 2. Why did you need both SHACL (`shapes.ttl`) and custom Python checks (`validator.py`)?
OWL uses open-world semantics, so a `Course` missing `uni:credits` is not an OWL error. [shapes.ttl](file:///d:/Ontology_Qa/ontology/shapes.ttl) enforces closed-world local constraints (exact counts, datatypes, class ranges), while [validator.py](file:///d:/Ontology_Qa/src/ontology_qa/validator.py) adds graph-global invariants that are much cleaner in Python: a 3-color DFS cycle detector (`_find_prerequisite_cycles`) and an idle-instructor check (`_find_idle_instructors`).

### 3. How do you prevent SPARQL injection when taking natural-language or user parameters?
In [sparql_queries.py](file:///d:/Ontology_Qa/src/ontology_qa/sparql_queries.py), user inputs are never interpolated into SPARQL strings. `_validate_param` enforces a strict character allowlist (`_SAFE_QUERY_RE`) and passes values via `rdflib`'s `initBindings={"query": Literal(cleaned)}`. For `get_eligible_courses`, the SPARQL query is static and set membership is computed in Python.

### 4. How does the question router decide between `ontology`, `rag`, `both`, and `prompt`?
[router.py](file:///d:/Ontology_Qa/src/ontology_qa/router.py) implements `QuestionRouter` with an optional `LLMClient` classifier and a deterministic `rule_based_route` fallback. It extracts course codes/titles, instructors, and programmes, checks for structured relational intents (`prerequisites`, `by_instructor`, `eligible`, `programme`, `course_details`) alongside unstructured syllabus keywords (`projects`, `labs`, `syllabus`, `grading`), and logs a `RouteDecision` with the reason.

### 5. What happens when a question needs both structured facts and unstructured details?
If a question has both a structured intent and RAG signals—such as *"What do I need before Machine Learning, and what projects does it cover?"*—the router returns `route="both"`. [answerer.py](file:///d:/Ontology_Qa/src/ontology_qa/answerer.py) runs the SPARQL template (`[onto:CS410#prereqs]`), queries Chroma scoped to `course_code="CS410"` (`[rag:CS410.md#Assessment & Projects]`), and passes both evidence blocks to the LLM to synthesize one cited answer.

### 6. How do you keep the test suite fast, deterministic, and offline without API keys?
Both external dependencies sit behind `typing.Protocol` interfaces: `LLMClient` in [llm.py](file:///d:/Ontology_Qa/src/ontology_qa/llm.py) (with `FakeLLMClient` for scripted tests and `DeterministicExtractiveLLM` for offline CLI runs) and `Embedder` in [rag.py](file:///d:/Ontology_Qa/src/ontology_qa/rag.py) (with `DeterministicHashEmbedder` using BLAKE2b feature hashing). Real providers (`OllamaLLMClient`, `OpenAILLMClient`, `AnthropicLLMClient`, `OllamaEmbedder`) are selected only via environment variables or CLI flags.

### 7. Why chunk the markdown files by `## ` headings instead of fixed token windows?
Each file in [courses/](file:///d:/Ontology_Qa/courses) is structured into semantic sections (`Overview`, `Assessment & Projects`, `Learning Outcomes`). Splitting on `## ` in [rag.py](file:///d:/Ontology_Qa/src/ontology_qa/rag.py) keeps each chunk coherent and produces human-readable citations like `CS410.md#Assessment & Projects` instead of arbitrary character offsets.

### 8. How does your architecture reduce LLM hallucinations?
First, structured facts (prerequisites, credits, instructors) come directly from deterministic SPARQL queries rather than LLM memory. Second, `_SYSTEM_PROMPT` in [answerer.py](file:///d:/Ontology_Qa/src/ontology_qa/answerer.py) instructs the model to answer *only* from the `EVIDENCE_START ... EVIDENCE_END` block and cite bracketed IDs (`[onto:...]`, `[rag:...]`).

### 9. Why did you model `uni:prerequisiteOf` in the direction `CS101 -> CS201`?
`uni:CS101 uni:prerequisiteOf uni:CS201` reads naturally as *"CS101 is a prerequisite of CS201"*. In SPARQL, walking backward with `?prereq uni:prerequisiteOf+ ?target` finds all transitive prerequisites of a target course, while walking forward finds all courses unlocked by a completed course.

### 10. What are the main limitations of this v1 design, and what would you improve next?
First, `rule_based_route` relies on known entity lists and keyword heuristics when no LLM is configured; adding a lightweight local classifier or structured tool-calling loop with Ollama would handle phrasing variations better. Second, `CourseRAGIndex` builds an ephemeral in-memory Chroma collection on each CLI invocation; persisting the collection on disk would matter once the catalog grows beyond 15 courses.
