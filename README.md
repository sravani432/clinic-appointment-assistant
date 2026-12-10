# Clinic Appointment Assistant

A task-oriented assistant for clinic information and appointment requests. Its
RAG pipeline indexes text-based PDFs and a curated FAQ JSON file into Chroma.
The FAQ skill uses a local Ollama model to classify clinic-information
requests, then retrieves a matching FAQ for clinic questions. The included directory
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
- Ask a clinic-information question and return the closest matching answer
  from the curated FAQ JSON.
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
       +--> medical_faq_skill --> local Ollama intent classification
                                  |
                                  +--> services/ragservice.py
                                  1. PDF pages + FAQ JSON
                                  2. text extraction and overlapping chunks
                                  3. Chroma embeddings (all-MiniLM-L6-v2 ONNX)
                                  4. persistent Chroma vectors + citations
                                  5. top-k retrieval
                                  6. matched FAQ returned to the FAQ skill
                                     for a direct or optional Ollama answer
```

| Component | Responsibility | Design choice |
|---|---|---|
| `src/main.py` | Welcome choices, Streamlit UI, guardrail checks, and skill routing | Local demonstration interface |
| `src/agent/skills/medical_appointment_skill.py` | Doctor lookup and appointment conversation | Deterministic state machine; no LLM decides slot outcomes |
| `src/agent/skills/medical_faq_skill.py` | Request classification, FAQ matching, and optional answer generation | Classifies with Ollama, routes safety/specialty labels to fixed responses, and searches RAG for FAQ requests |
| `src/dialogue_manager.py`, `src/nlp.py` | Booking state and rule-based intent/entity extraction | Inspectable for the narrow scheduling workflow |
| `src/database.py` | Example provider directory and unique appointment slots | SQLite for a repeatable demonstration |
| `src/services/ragservice.py` | PDF/JSON ingestion, chunking, embedding, and retrieval | Retrieval-only service; the FAQ skill owns prompt and LLM logic |
| `src/guardrails/guardrails.py` | Input size checks and medical-advice boundary | Keeps the assistant within informational/simulation scope |
| `src/knowledgebase/medical_faq.json` | Curated demonstration clinic information | Small editable FAQ corpus |

### RAG and model configuration

The service extracts text page-by-page from PDFs under `data/knowledge/` and
loads question/answer records from `src/knowledgebase/medical_faq.json`.
Documents are split into 180-word chunks with 30 words of overlap by default.
Chroma's `DefaultEmbeddingFunction` uses the local `all-MiniLM-L6-v2` ONNX
embedding model; vectors and metadata are persisted under `data/chroma/`.
Each PDF chunk retains its relative filename and page number; FAQ chunks cite
their JSON filename and FAQ number. Clinic-information chat searches only FAQ
records using Chroma cosine distance and returns the best-matching stored
answer, with a `0.75` maximum distance threshold. Unmatched questions receive
a prompt to ask about supported clinic topics rather than the whole FAQ corpus.

Every clinic-information request is first classified by the local Ollama model
as a clinic FAQ, specialty-navigation request, safety-related request, or other
request. Safety and specialty labels are mapped to fixed responses; FAQ labels
continue to Chroma retrieval. Ollama must be running and the configured model
must be available; no hosted API key or usage quota is needed. A classification
failure returns a safe fallback without running retrieval. The curated FAQ
answer is returned directly by default; set `ENABLE_FAQ_LLM=true` to optionally
rewrite a retrieved answer. Chroma's embedding model is downloaded on first
use, so initial indexing needs internet access. Ollama serves its local
OpenAI-compatible endpoint at `http://localhost:11434/v1`.
This demo tells users not to enter personal health information. Use an
organization-approved provider and privacy configuration before any real
clinical deployment.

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
```

Install Ollama, then download the configured model:

```powershell
ollama pull qwen2.5:3b
```

Keep the Ollama service running in the background. The example configuration
uses the local endpoint and requires no API key. If deploying to Streamlit
Community Cloud, `localhost` refers to the cloud container, not your computer;
configure a reachable, authorized hosted OpenAI-compatible endpoint instead.

Terminal 2, from the project directory:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run src/main.py
```

Configuration can be changed in `.env`: `PDF_DIR`, `CHROMA_PATH`,
`FAQ_JSON`, `OPENAI_BASE_URL`, and `OPENAI_MODEL`. Add authorized, current
clinic reference PDFs to `data/knowledge/`. The included guide and FAQ provide
example content for this assignment; replace them with approved clinic
materials before representing the system as an official service.
Scanned/image-only PDFs require OCR before ingestion; this phase supports
text-based PDFs.

The local embedding model and Ollama language model are downloaded separately
(internet access is required for the initial downloads). Clinic-information
classification and optional rewriting run locally without hosted API charges.
The Chroma and SQLite data directories are local runtime state and are ignored
by Git.

## Test

Tests use temporary SQLite/vector-independent fixtures and mocked model
responses; they do not require Ollama or network access:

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
- **Latency:** measure retrieval and full local-model response separately over a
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
