# Clinic Appointment Assistant

A task-oriented assistant for clinic information and appointment requests. Its
RAG pipeline indexes text-based PDFs and a curated FAQ JSON file into Chroma,
then uses a local Ollama LLM to answer with citations. The included directory
and schedule are for demonstration; the application does not contact a clinic
or provide medical advice.

## Features and scope

- Start from welcome buttons for appointment booking or clinic information.
- Search listed providers by specialization.
- Collect a patient's name, specialization, date, and time over multiple turns.
- Choose the appointment date from a calendar picker.
- Choose specialties and date-specific available times using conversation
  buttons.
- Validate dates and appointment times, offer available alternatives, and
  accept corrections before confirmation.
- Confirm, cancel, and simulate booking an appointment.
- Ask a specific clinic-information question and retrieve answers using
  citations from indexed PDF pages and FAQ entries.
- Keep each chat's dialogue state in Streamlit session memory; persist example
  doctors and appointments in SQLite and the local vector index in Chroma.

## Architecture

```text
Streamlit UI (src/main.py)
       |
       +--> guardrails --> medical_appointment_skill
       |                         | dialogue manager + intent extraction
       |                         +--> SQLite (demo appointment schedule)
       |
       +--> medical_faq_skill --> services/ragservice.py
                                  1. PDF pages + FAQ JSON
                                  2. text extraction and overlapping chunks
                                  3. Chroma embeddings (all-MiniLM-L6-v2 ONNX)
                                  4. persistent Chroma vectors + citations
                                  5. top-k retrieval
                                  6. local Ollama response generation
```

| Component | Responsibility | Design choice |
|---|---|---|
| `src/main.py` | Welcome choices, Streamlit UI, guardrail checks, and skill routing | Local demonstration interface |
| `src/agent/skills/medical_appointment_skill.py` | Doctor lookup and appointment conversation | Deterministic state machine; no LLM decides slot outcomes |
| `src/agent/skills/medical_faq_skill.py` | FAQ skill adapter | Keeps FAQ routing separate from appointment logic |
| `src/dialogue_manager.py`, `src/nlp.py` | Booking state and rule-based intent/entity extraction | Inspectable for the narrow scheduling workflow |
| `src/database.py` | Example provider directory and unique appointment slots | SQLite for a repeatable demonstration |
| `src/services/ragservice.py` | PDF/JSON ingestion, chunking, embedding, retrieval, and LLM answer generation | Cohesive implementation of the requested RAG pipeline |
| `src/guardrails/guardrails.py` | Input size checks and medical-advice boundary | Keeps the assistant within informational/simulation scope |
| `src/knowledgebase/medical_faq.json` | Curated demonstration clinic information | Small editable FAQ corpus |

### RAG and model configuration

The service extracts text page-by-page from PDFs under `data/knowledge/` and
loads question/answer records from `src/knowledgebase/medical_faq.json`.
Documents are split into 180-word chunks with 30 words of overlap by default.
Chroma's `DefaultEmbeddingFunction` uses the local `all-MiniLM-L6-v2` ONNX
embedding model; vectors and metadata are persisted under `data/chroma/`.
Each PDF chunk retains its relative filename and page number; FAQ chunks cite
their JSON filename and FAQ number.
Retrieval initially rejects Chroma cosine distances above `0.75`, so unrelated
questions do not reach the LLM. Treat this as a baseline for the included demo
corpus and tune it against a labeled evaluation set before using another
knowledge base.

Answer generation uses the local Ollama HTTP API (default model
`llama3.2:3b`). The prompt restricts answers to retrieved context and requires
citations. No cloud LLM API key is required. This is a local, cost-controlled
design, with the trade-off that Ollama must be installed and the model pulled
for generated clinic-information answers. The welcome-menu clinic-information
button prompts the user to enter a specific question, which is then answered
from the retrieved references. If Ollama is unavailable, the assistant reports
that error and shows relevant retrieved excerpts instead. A hosted deployment
must configure `OLLAMA_BASE_URL` to an Ollama service reachable from that
deployment. The embedding model is downloaded
by Chroma on first use, so first-time setup needs internet access. This
prototype does not guarantee that generated answers are medically or
operationally correct; clinic facts should be checked against the cited source.

The appointment workflow remains deterministic and does not use RAG/LLM output to
choose doctors, validate slots, or create bookings. SQLite's unique constraint
prevents duplicate bookings for the same doctor, date, and time.

## Setup and run

Use Python 3.10 or later.

Terminal 1:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
ollama pull llama3.2:3b
ollama serve
```

Terminal 2, from the project directory:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run src/main.py
```

Configuration can be changed in `.env`: `PDF_DIR`, `CHROMA_PATH`,
`FAQ_JSON`, `OLLAMA_BASE_URL`, and `OLLAMA_MODEL`. Add authorized, current
clinic reference PDFs to `data/knowledge/`. The included guide and FAQ provide
example content for this assignment; replace them with approved clinic
materials before representing the system as an official service.
Scanned/image-only PDFs require OCR before ingestion; this phase supports
text-based PDFs.

The local embedding model is downloaded on first use (internet access is
required once). The LLM runs locally through Ollama; no hosted API key is used.
The Chroma and SQLite data directories are local runtime state and are ignored
by Git.

## Test

Tests use temporary SQLite/vector-independent fixtures and do not require a
running Ollama server:

```powershell
python -m unittest discover -s tests -v
```

## Phase I scenario checklist

| Scenario | Example input | Expected behavior / success criterion |
|---|---|---|
| Doctor lookup | “Show me Cardiology doctors” | Returns only matching listed providers |
| Clinic FAQ | “What time does the clinic open?” | Retrieved answer includes PDF filename/page citation |
| Multi-turn booking | Select “Book an appointment” then answer prompts | Retains collected values, shows date-specific availability, and confirms the selected slot |
| User correction | “Actually, 11:00 AM” at confirmation | Rechecks availability and shows corrected summary |
| Slot conflict | Request a booked slot | Does not book it; shows alternatives and retains other details |
| Invalid date/time | Past/impossible date or unsupported time | Explains issue and asks for a replacement |
| Cancellation | “Cancel this” during booking | Clears pending booking state without creating an appointment |

## Evaluation approach

Use at least these measures when running the scenario set:

- **Task completion rate:** successful booking/search scenarios divided by
  attempted valid scenarios.
- **Slot correctness:** every confirmed appointment must be in the requested
  specialization and an available slot; duplicate slots must never be booked.
- **Context retention:** count correctly retained booking fields across turns.
- **RAG citation coverage:** answerable questions whose responses cite the
  correct PDF page or FAQ record divided by answerable questions.
- **Unsupported-answer rate:** questions with no matching source for which the
  assistant nevertheless provides clinic facts. Target zero in the test set.
- **Latency:** measure retrieval and full local-LLM response separately over a
  documented workload; repeat runs and report the model/hardware.

Record actual outputs, screenshots, environment/library versions, hardware,
and measurements during the required Prayogshala demonstration. Unit tests
are functional evidence, not a substitute for the assignment's screenshots,
video, or measured evaluation table.

## Limitations and Phase II opportunities

- Rule-based NLP supports a deliberately small set of booking phrasings.
- Booking state is held in Streamlit session memory and is not restored after a
  browser session ends.
- PDF ingestion handles embedded text, not scanned-page OCR or complex tables.
- Retrieval has no reranker; the initial relevance-distance threshold needs
  evaluation before using a different corpus.
- Ollama quality and speed depend on the locally selected model and hardware.
- Appointment requests are stored in the local demo schedule; no real clinic
  integration is configured.

## Repository structure

```text
src/
  main.py
  agent/skills/
    medical_faq_skill.py
    medical_appointment_skill.py
  services/ragservice.py
  knowledgebase/medical_faq.json
  guardrails/guardrails.py
  database.py
  dialogue_manager.py
  nlp.py
data/knowledge/                 # included guide and approved clinic PDFs
tests/
docs/DEVELOPER_GUIDE.md
.github/workflows/ci.yml
Dockerfile
pyproject.toml
requirements.txt
agentcard.json
```

See [docs/DEVELOPER_GUIDE.md](docs/DEVELOPER_GUIDE.md) for extending the corpus,
configuration, Docker notes, and implementation details.

Potential Phase II work: expand/evaluate intent extraction, add persistent
conversation sessions, OCR/table-aware ingestion, retrieval evaluation and
reranking, and a real clinic integration only with explicit authorization.

## Contribution and submission evidence

Fill this table with the actual team members, commits, and video timestamps.
Do not claim work or invent names/registration numbers. The assignment requires
four members to explain and execute their own modules.

| Member | Registration no. | Owned module/files | Commit/PR | Video time |
|---|---|---|---|---|
| Member 1 | To be completed | To be agreed by team | To be completed | To be completed |
| Member 2 | To be completed | To be agreed by team | To be completed | To be completed |
| Member 3 | To be completed | To be agreed by team | To be completed | To be completed |
| Member 4 | To be completed | To be agreed by team | To be completed | To be completed |

Disclose meaningful AI assistance in the final report and verify every result
and code path as a group. Keep private data and credentials out of the repo.

## AI assistance disclosure

An AI coding assistant supported the project restructuring, implementation,
documentation, and test authoring. The student team must review, run, understand,
and be prepared to explain all submitted code and results.
