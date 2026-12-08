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
  the turn-based booking dialogue manager.
- `src/agent/skills/medical_faq_skill.py`: cosine-matches clinic questions
  against FAQ JSON. Every clinic-information request is first classified by
  Ollama using the unified system prompt; predefined messages handle safety
  and specialty labels, while FAQ labels continue to retrieval. FAQ answer
  rewriting is optional and disabled by default.
- `src/dialogue_manager.py`: multi-turn booking state, date-specific available
  slot display, and validation.
- `src/nlp.py`: deterministic intent and entity extraction.
- `src/database.py`: SQLite doctor/appointment repository.
- `src/services/ragservice.py`: PDF/FAQ ingestion, chunking, Chroma embeddings,
  and retrieval. It does not build prompts or call Ollama.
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
citations use filename/FAQ number.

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
| `OLLAMA_MODEL` | `llama3.2:1b` | Model used for request classification and optional FAQ rewriting |
| `ENABLE_FAQ_LLM` | `false` | Rewrite matched FAQ answers through Ollama; classification still requires Ollama |

For Docker, mount a persistent volume at `/app/data/chroma` and set
`OLLAMA_BASE_URL` to the Ollama host reachable from the container (for example
`http://host.docker.internal:11434` on supported Docker Desktop installations).

## State and failure behavior

The appointment skill owns one small state object per Streamlit session. It
does not pass user details to the LLM. Booking inserts are protected by a
SQLite uniqueness constraint; if another request takes the slot before
confirmation, the operation reports the collision rather than claiming success.
RAG startup errors, missing documents, and parse errors are surfaced to the
user. Every clinic-information request requires Ollama intent classification.
If classification fails, the assistant returns a safe fallback and does not
run FAQ retrieval; if retrieval has no match, it returns the FAQ fallback.
When optional FAQ rewriting fails, the retrieved curated answer is returned.

The RAG service is warmed during Streamlit application initialization and
stored in the Streamlit resource cache. The Ollama model warm-up also runs once
per Streamlit process, while subsequent reruns reuse the cached Chroma
collection.

## Validation and contribution evidence

Tests use temporary SQLite databases and stubbed Chroma query results. They cover
booking, multi-turn context, corrections, invalid inputs, cancellations,
chunking, PDF extraction, and citations without requiring a live Ollama server.
For an end-to-end RAG demonstration, start Ollama and ask a question grounded in
the sample corpus; record answer latency, source citation correctness, model
version, and hardware in the assignment report.

The team should assign substantive modules to all four members, keep commits
attributable, and fill the contribution table and video timestamps in the
README/report with actual evidence.
