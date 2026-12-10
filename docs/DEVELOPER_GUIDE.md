# Developer guide

## Local development

1. Use Python 3.10+ and install `requirements.txt` in a virtual environment.
2. Copy `.env.example` to `.env` and adjust paths/model settings as needed.
3. Install Ollama and run `ollama pull qwen2.5:3b`.
4. Keep `.env` local; hosted deployments need an authorized, reachable
   OpenAI-compatible endpoint instead of the local Ollama URL.
5. Run `streamlit run src/main.py`.
6. Run checks with `python -m unittest discover -s tests -v`.

The local embedding model is Chroma's all-MiniLM-L6-v2 ONNX default and is
downloaded on first index creation. The first RAG request may therefore take
longer and needs network access. Clinic-information classification uses the
local Ollama service and does not require an API key. Do not send real patient
or health information to the demo app.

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
| `OPENAI_API_KEY` | (empty for local Ollama) | Required for a hosted OpenAI-compatible endpoint |
| `OPENAI_BASE_URL` | `http://localhost:11434/v1` | OpenAI-compatible model endpoint |
| `OPENAI_MODEL` | `qwen2.5:3b` | Model used for classification and optional FAQ rewriting |
| `OPENAI_MAX_TOKENS` | `80` | Maximum output tokens |
| `ENABLE_FAQ_LLM` | `false` | Rewrite matched FAQ answers through the model; classification still uses it |

For Docker, mount a persistent volume at `/app/data/chroma` and configure an
Ollama host reachable from the container. For Streamlit Community Cloud, use an
authorized hosted OpenAI-compatible endpoint; the local Ollama URL is not
reachable from the cloud container.
For Groq, set `OPENAI_BASE_URL=https://api.groq.com/openai/v1`, put the Groq
key in `OPENAI_API_KEY`, and choose a supported model ID from the Groq console.
The client disables Groq reasoning output for classification to preserve room
for the label.

## State and failure behavior

The appointment skill owns one small state object per Streamlit session. It
does not pass user details to the LLM. Booking inserts are protected by a
SQLite uniqueness constraint; if another request takes the slot before
confirmation, the operation reports the collision rather than claiming success.
RAG startup errors, missing documents, and parse errors are surfaced to the
user. Every clinic-information request requires model intent classification.
If classification fails, the assistant returns a safe fallback and does not
run FAQ retrieval; if retrieval has no match, it returns the FAQ fallback.
When optional FAQ rewriting fails, the retrieved curated answer is returned.

The RAG service is warmed during Streamlit application initialization and
stored in the Streamlit resource cache. Subsequent reruns reuse the cached
Chroma collection.

## Validation and contribution evidence

Tests use temporary SQLite databases, stubbed Chroma query results, and mocked
model responses. They cover
booking, multi-turn context, corrections, invalid inputs, cancellations,
chunking, PDF extraction, and citations without requiring a running Ollama
server or network connection. For an end-to-end RAG demonstration, run the
configured model and ask a question grounded in the sample corpus; record
answer latency, source citation correctness, and model version in the report.

The team should assign substantive modules to all four members, keep commits
attributable, and fill the contribution table and video timestamps in the
README/report with actual evidence.
