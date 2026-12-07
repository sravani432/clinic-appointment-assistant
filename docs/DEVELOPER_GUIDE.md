# Developer guide

## Local development

1. Use Python 3.10+ and install `requirements.txt` in a virtual environment.
2. Copy `.env.example` to `.env` and adjust paths/model settings as needed.
3. Install Ollama, start its local server, and pull the configured model:
   `ollama pull llama3.2:3b`.
4. Run `streamlit run src/main.py`.
5. Run checks with `python -m unittest discover -s tests -v`.

The local embedding model is Chroma's all-MiniLM-L6-v2 ONNX default and is
downloaded on first index creation. The first RAG request may therefore take
longer and needs network access. The Ollama model is run locally. No credentials
are required or stored by the application.

## Source layout

- `src/main.py`: Streamlit welcome choices, clickable booking options, date
  picker, UI, and skill routing. Selecting clinic information hides the menu,
  prompts for a question, and routes follow-up questions to the FAQ search.
- `src/agent/skills/medical_appointment_skill.py`: stateless skill adapter over
  the turn-based booking dialogue manager; includes its appointment system
  prompt.
- `src/agent/skills/medical_faq_skill.py`: cosine-matches clinic questions
  against FAQ JSON, then generates a grounded answer with its own system prompt.
- `src/dialogue_manager.py`: multi-turn booking state, date-specific available
  slot display, and validation.
- `src/nlp.py`: deterministic intent and entity extraction.
- `src/database.py`: SQLite doctor/appointment repository.
- `src/services/ragservice.py`: PDF/FAQ ingestion, chunking, Chroma embeddings,
  and FAQ retrieval.
- `src/services/llmservice.py`: LangChain `ChatOllama` prompt construction and
  shared model invocation.
- `src/guardrails/guardrails.py`: input length checks and medical-advice
  boundaries.
- `src/knowledgebase/medical_faq.json`: curated FAQ reference content.
- `data/knowledge/`: authorized text-based PDF sources; includes an example
  guide for the assignment demo.

## Add or update knowledge

Place verified, authorized text-based PDF references in `data/knowledge/`. Update
`src/knowledgebase/medical_faq.json` with a JSON array of objects containing
non-empty `question` and `answer` strings. Restart the app (or clear its
Streamlit resource cache) to re-ingest documents. Chunk and source identifiers
are deterministic, and the service removes stale chunks from the local
collection when the corpus changes. PDF citations use filename/page; JSON
FAQ records retain source metadata for retrieval but are not cited in the
displayed answer.

The included source material is for demonstrating the project workflow only.
Use approved, up-to-date clinic information and an authorized booking
integration before deploying or presenting it as an official clinic service.

Scanned PDFs are rejected when they contain no extractable text; OCR is not
implemented in Phase I. Do not put protected health information or real
credentials in the knowledge base.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `PDF_DIR` | `data/knowledge` | Directory recursively scanned for PDFs |
| `FAQ_JSON` | `src/knowledgebase/medical_faq.json` | Curated question/answer source |
| `CHROMA_PATH` | `data/chroma` | Persistent local Chroma database |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama endpoint |
| `OLLAMA_MODEL` | `llama3.2:3b` | Model used for answer generation |

For Docker, mount a persistent volume at `/app/data/chroma` and set
`OLLAMA_BASE_URL` to the Ollama host reachable from the container (for example
`http://host.docker.internal:11434` on supported Docker Desktop installations).

## State and failure behavior

The appointment skill owns one small state object per Streamlit session. It
passes the user message and validated workflow response to the LLM; the
deterministic workflow still controls provider selection, slot availability,
and booking. Booking inserts are protected by a SQLite uniqueness constraint;
if another request takes the slot before confirmation, the operation reports
the collision rather than claiming success. The FAQ skill sends the matched
FAQ answer and user question to the LLM and returns an unavailable response
when no FAQ is close enough. RAG startup errors, missing documents, parse
errors, and Ollama connection errors are surfaced to the user. Appointment
responses fall back to the validated workflow text if Ollama is unavailable.
FAQ responses fall back to the matched stored FAQ answer with a notice if
Ollama is unavailable.

## Validation and contribution evidence

Tests use temporary SQLite databases and stubbed Chroma query results. They cover
booking, multi-turn context, corrections, invalid inputs, cancellations,
chunking, PDF extraction, and citations without requiring Ollama. For an
end-to-end RAG demonstration, start Ollama and ask a question grounded in the
sample PDF; record answer latency, source citation correctness, model version,
and hardware in the assignment report.

The team should assign substantive modules to all four members, keep commits
attributable, and fill the contribution table and video timestamps in the
README/report with actual evidence.
