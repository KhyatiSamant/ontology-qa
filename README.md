# ontology-qa

A portfolio project demonstrating **grounded agentic question-answering** over a university courses domain by combining an **OWL/RDF ontology (SPARQL + SHACL)** with **Chroma RAG** over unstructured course syllabi, plus an explicit decision log of what knowledge belongs where.

## Architecture & Ontology

### System Architecture

```mermaid
flowchart LR
    Q["User Question"] --> R["QuestionRouter (LLM + Rule Fallback)"]
    R -- "ontology" --> S["SPARQL Templates (rdflib)"]
    R -- "rag" --> C["Chroma RAG Index (courses/*.md)"]
    R -- "both" --> S
    R -- "both" --> C
    R -- "prompt" --> P["System Prompt Only"]
    S --> A["Answerer + LLMClient"]
    C --> A
    P --> A
    A --> Out["Cited Answer ([onto:...] / [rag:...])"]
```

### University Ontology Schema

```mermaid
classDiagram
    class Course {
        +string courseCode
        +string label
        +int credits
    }
    class Department
    class Instructor
    class Programme
    class Semester

    Course --> Course : prerequisiteOf
    Course --> Department : offeredBy
    Course --> Instructor : taughtBy
    Course --> Programme : partOfProgramme
    Course --> Semester : offeredIn
```

## Setup

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -e ".[dev]"
```

Optional: copy `.env.example` to `.env` and set `ONTOLOGY_QA_PROVIDER=ollama` (or `openai` / `anthropic`) to use a live LLM instead of the offline deterministic synthesizer.

## How to Run

```bash
# 1. Inspect ontology counts (classes, properties, individuals)
python -m ontology_qa stats

# 2. Validate against SHACL shapes and custom Python checks (cycles, idle instructors)
python -m ontology_qa validate

# 3. Ask a question (offline extractive mode by default, or --provider ollama)
python -m ontology_qa ask "What do I need before Machine Learning?"

# 4. Launch the interactive Streamlit UI
streamlit run src/ontology_qa/app.py
# or: make ui
```

## How to Test & Lint

The entire test suite runs **offline without API keys** using `FakeLLMClient` and `DeterministicHashEmbedder`:

```bash
make test
make lint
```

Or directly:

```bash
pytest -v
ruff check src tests
ruff format --check src tests
mypy src tests
```

Verified on the current codebase: **29 passed** (`pytest -v`), `ruff check` / `ruff format --check` clean, `mypy` strict clean (`17 source files`), and `python -m ontology_qa validate` exits `0` (`VALID`).

## 5 Example Questions (Actual Run Output)

Re-run any of these with:

```bash
python -m ontology_qa ask "<question>" --provider offline
```

1. **Question:** `"What do I need before Machine Learning?"`
   - **Route:** `ontology` (`intent=prerequisites`)
   - **Answer:** `[onto:CS410#prereqs] Prerequisites for CS410: CS101 (Introduction to Programming), CS201 (Data Structures and Algorithms), CS310 (Artificial Intelligence Foundations), MATH101 (Calculus and Discrete Mathematics), MATH201 (Linear Algebra), STAT201 (Probability and Statistical Inference).`

2. **Question:** `"What courses does Dr. Ada Lovelace teach?"`
   - **Route:** `ontology` (`intent=by_instructor`)
   - **Answer:** `[onto:instructor] Courses taught by Ada Lovelace: CS101 (Introduction to Programming), CS405 (Distributed Data Engineering), CS415 (Deep Learning).`

3. **Question:** `"What projects and tools does Deep Learning cover?"`
   - **Route:** `rag` (`intent=general`)
   - **Answer:** `[rag:CS415.md#Learning Outcomes] CS415: Deep Learning (Learning Outcomes): Students can debug vanishing gradients, profile GPU memory usage, and adapt pretrained deep learning models responsibly. [rag:CS415.md#Assessment & Projects] CS415: Deep Learning (Assessment & Projects): Students implement a mini autograd engine in Python before moving to PyTorch for image classification and fine-tuning a small vision or language transformer on GPU. [rag:CS415.md#Overview] CS415: Deep Learning (Overview): Examines neural architectures from first principles: automatic differentiation, backpropagation, batch normalization, convolutional neural networks (CNNs), recurrent networks, attention mechanisms, and transformers.`

4. **Question:** `"What do I need before Machine Learning, and what projects does it cover?"`
   - **Route:** `both` (`intent=prerequisites`)
   - **Answer:** `[onto:CS410#prereqs] Prerequisites for CS410: CS101 (Introduction to Programming), CS201 (Data Structures and Algorithms), CS310 (Artificial Intelligence Foundations), MATH101 (Calculus and Discrete Mathematics), MATH201 (Linear Algebra), STAT201 (Probability and Statistical Inference).` plus the `CS410.md#Overview`, `CS410.md#Assessment & Projects`, and `CS410.md#Learning Outcomes` passages (`scikit-learn`, `numpy`, bias-variance tradeoff, tabular classifier capstone).

5. **Question:** `"What can this assistant help me with?"`
   - **Route:** `prompt` (`intent=general`)
   - **Answer:** `I am the University Ontology QA assistant. I can answer structured questions about course prerequisites, credits, instructors, and programmes (via SPARQL), as well as syllabus topics and projects (via RAG).`

## Design Decisions & Limitations

- See [DECISIONS.md](DECISIONS.md) for the full table of what lives in the **Ontology**, **RAG Index**, or **Prompt**.
- See [DESIGN_NOTES.md](DESIGN_NOTES.md) for 10 architecture Q&As.
- **Known limitations:**
  - Without an external LLM (`--provider offline`), the router uses deterministic keyword/entity matching (`rule_based_route`) and the answerer uses extractive formatting (`DeterministicExtractiveLLM`).
  - The default `DeterministicHashEmbedder` relies on lexical + character-trigram hashing rather than semantic neural embeddings (set `OLLAMA_EMBED_MODEL=nomic-embed-text` for local neural embeddings).
  - `CourseRAGIndex` uses an in-memory `chromadb.EphemeralClient` rebuilt at startup, which is fast for 15 courses (45 chunks) but would need persistence for larger catalogs.
