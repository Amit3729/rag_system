# Krishi Sahayogi: Bilingual RAG Assistant for Nepali Farmers

An AI farming assistant that answers farming questions in **Nepali (Devanagari), Roman Nepali and English**, from agricultural documents with a live-web fallback. It also walks farmers through **bank KYC forms by chat**, and it accepts **voice** questions and answers aloud.

![Krishi Sahayogi chat: a Nepali question about drought-tolerant rice varieties for the Terai, answered from the Ministry of Agriculture's Krishi Diary 2082 with the source shown](docs/images/chat-nepali.png)

*Asked in Nepali: "Which drought-tolerant rice varieties can be grown in the Terai?" The answer comes from the OCR'd crop-variety pages of the Krishi Diary 2082, and the source document is listed under it.*

---

## The problem

- Most farming guidance in Nepal sits in government PDFs. Many of them use **legacy Nepali fonts (e.g. Preeti)**, so ordinary PDF extraction returns unreadable characters, and keyword search over them fails.
- Farmers ask questions in a mix of Devanagari, Roman Nepali ("dhan kheti kasari garne?") and English, often as short follow-ups ("tyo rog ko dabai?").
- Wrong advice is costly. A made-up fertilizer or pesticide dose can damage a crop, so the assistant must know when its documents *don't* answer the question.
- Opening a bank account or loan requires a long KYC form, which is hard to complete on a phone.

## What it does

| Capability | How |
|---|---|
| **Bilingual retrieval** | Each question is expanded into an English *and* a Nepali keyword query. Both are searched in Qdrant, merged, de-duplicated, then re-ranked by a multilingual cross-encoder (`BAAI/bge-reranker-v2-m3`) |
| **Follow-up understanding** | A router detects pronouns and follow-up starters in both languages (`it / that / यो / त्यो / कसरी`), and an LLM rewrites the message into a standalone English query using chat history plus a tracked *topic state* (crop, region) |
| **Answerability gate** | Before answering, the retrieved context is scored on best and mean similarity, score gap, query-token coverage, garbled-text detection and source trust. If the context is weak, the system falls back to web search instead of guessing |
| **Web fallback that learns** | DuckDuckGo search, filtered by a domain blocklist and an agriculture relevance check. Useful web pages are **ingested back into Qdrant**, so the next similar question is answered locally |
| **Safety rules** | Requests about prohibited crops are refused before any retrieval or LLM call. Risky questions (fertilizer, pesticide, disease control) trigger a **clarifying question** about crop and symptoms instead of a generic answer |
| **Conversational KYC agent** | User picks a bank → the agent fetches that bank's form schema → asks one field at a time (11 field types: text, radio, dropdown, date, multi-select, conditional yes/no with follow-up questions, image, file, land area, GPS, province → district → municipality address). An LLM parses each reply into validated JSON and fuzzy-matches names; it can also run through an **MCP server** (`fastmcp`). The bank side is a **fake demo API** with two made-up banks, so the whole flow runs without real bank credentials |
| **Voice in, voice out** | `faster-whisper` speech-to-text with language detection → RAG → `edge-tts` speech. Has a one-shot endpoint and a streaming (SSE) endpoint |
| **Multi-user chat** | JWT auth (bcrypt), chat rooms with generated titles, history in MongoDB, short-term memory in Redis |

<img src="docs/images/kyc-demo.png" alt="KYC demo chat: the bank menu, bilingual questions, English place names matched to the Nepali address list, and the document upload section" width="720">

*KYC against the fake demo bank: pick a bank, answer one bilingual question at a time, and upload documents below the chat. "Bagmati" and "Kathmandu" are typed in English and matched to the Nepali address list.*

---

## Architecture

```mermaid
flowchart LR
    UI[Streamlit UI] -->|JWT| API[FastAPI]
    MIC[Voice] -->|faster-whisper| API
    API --> KYCR{KYC intent?}
    KYCR -->|yes| KYC[KYC Agent] -->|schema / submit<br/>optional MCP| BANK[(Demo bank API)]
    KYCR -->|no| ROUTER[Intent router<br/>agri · general · unclear · forbidden]
    ROUTER --> REWRITE[Follow-up rewrite<br/>+ topic memory]
    REWRITE --> EXPAND[Dual query<br/>English + Nepali]
    EXPAND --> QD[(Qdrant)]
    QD --> RERANK[Cross-encoder rerank]
    RERANK --> GATE{Answerability gate}
    GATE -->|strong| LLM[Groq LLM]
    GATE -->|weak| WEB[Web search + scrape] --> LLM
    WEB -.ingest.-> QD
    LLM --> API
    API --> MONGO[(MongoDB<br/>users · rooms · messages)]
    API --> REDIS[(Redis<br/>chat memory)]
    API -->|edge-tts| SPK[Speech reply]
```

### How a question is answered

1. **Route**: detect KYC intent first. Otherwise classify the message as agriculture, general, unclear or forbidden.
2. **Rewrite**: if it's a follow-up, resolve pronouns from history and topic state into a standalone English query.
3. **Expand**: generate a dense English keyword query and a Devanagari Nepali keyword query.
4. **Retrieve**: search Qdrant with both queries (10 candidates each), filtered by crop/region when known. Retry without filters if nothing comes back.
5. **Rerank**: score the merged candidates with the cross-encoder and keep the top 8.
6. **Gate**: if too few docs, garbled text, weak scores or untrusted sources → web fallback, and ingest the good web pages.
7. **Generate**: answer with Groq in the user's language, with sources, and return `quality_score`, `used_web_search` and `ingested_to_qdrant` flags.

---

## Challenges and how I solved them

**1. Garbled Nepali text from PDFs.**
Many government PDFs use legacy fonts, so the extracted text was nonsense, and both embeddings and the reranker failed on it.
→ The loader samples pages to **detect legacy Nepali fonts**. For those PDFs the text layer is unusable, so every page is rendered and read with **Docling + Tesseract OCR (Nepali + English)**, which yields proper Unicode Devanagari. Converting the text layer directly was tried and rejected: these PDFs mix fonts, and the mapping turned numbers into nonsense. A `looks_garbled()` check also runs at query time, so any bad chunk that slips through triggers the web fallback instead of becoming the answer.

**2. Questions in three scripts.**
A Nepali query and an English document about the same disease don't match well in embedding space.
→ **Dual-query retrieval** searches with both an English and a Devanagari query, then lets one multilingual cross-encoder rank all candidates together.

**3. Confident answers from irrelevant context.**
Vector search always returns *something*, even when nothing is relevant.
→ An **answerability gate** combines several signals (best score, mean score, gap, token coverage, garbled-text check, source trust). It decides whether to answer from the documents or go to the web, and it logs every decision for tuning.

**4. Short follow-ups lose their subject.**
"What medicine for it?" means nothing to a retriever.
→ **Topic memory** tracks the current crop and region, but only takes a crop from messages with agriculture context, with a stopword list to block false crops. The query rewriter uses that topic state together with the chat history.

**5. Free-text answers into a strict bank form.**
Users answer "Kathmandu", "2", or "yes" in either language.
→ The KYC agent uses **typed field handlers**. An LLM parses each reply into `{"status": "ok", "value": ...}` or a friendly correction, and the address hierarchy is resolved with fuzzy matching against a province/district/municipality dataset.

**6. Speech recognition guessing the wrong language.**
→ The audio is transcribed as both Nepali and English. Each transcript is scored by segment confidence plus a **script bonus** (does the text actually contain Devanagari?), with extra weight for Whisper's own language guess, and the best transcript wins.

---

## Tech stack

| Layer | Technology |
|---|---|
| API | FastAPI (async), Pydantic Settings |
| LLM | Groq: a fast model for answers and rewriting, a reasoning model for harder tasks (LangChain `ChatGroq`) |
| Orchestration | LangChain |
| Embeddings | Hugging Face sentence embeddings (configurable, normalised, CPU) |
| Vector DB | Qdrant |
| Reranker | `BAAI/bge-reranker-v2-m3` cross-encoder (CPU / CUDA / Apple MPS) |
| Document loading | pypdf, Docling with Tesseract OCR (legacy Nepali fonts), pandas for CSV |
| Web fallback | DuckDuckGo (`ddgs`), BeautifulSoup |
| Memory and storage | Redis (chat memory), MongoDB (users, rooms, messages) |
| Voice | faster-whisper (STT), edge-tts (TTS), Server-Sent Events |
| KYC tools | Model Context Protocol via `fastmcp`; a FastAPI demo bank as the fake backend |
| Auth | JWT (python-jose), bcrypt (passlib) |
| Frontend | Streamlit |
| Evaluation | RAGAS (faithfulness, answer relevancy, context precision) with a local Ollama judge |
| Packaging | Docker, Docker Compose |
| Tests | pytest |

---

## API

Interactive docs at `http://localhost:8000/docs` once running.

| Method | Path | Purpose |
|---|---|---|
| POST | `/auth/register`, `/auth/login`, `/auth/logout` | Account and JWT tokens |
| GET | `/rooms/` | List chat rooms |
| POST | `/rooms/create_room` | Create a chat room |
| PATCH / DELETE | `/rooms/{room_id}` | Rename or delete a room |
| POST | `/rooms/{room_id}/generate_title` | Generate a room title |
| POST | `/chat/` | Ask a question (also drives the KYC flow) |
| GET / DELETE | `/chat/history/{room_id}` | Read or clear history |
| GET | `/chat/rooms/latest` | Rooms with their latest message |
| POST | `/ingest/documents` | Upload PDF / CSV / TXT; configurable chunk size and overlap |
| POST | `/voice/live` | Speech → answer → speech |
| POST | `/voice/stream` | Streaming transcript and answer (SSE) |
| GET | `/health/`, `/health/detailed` | Health checks |

---

## Project structure

```text
app/
├── api/            # FastAPI routers: auth, rooms, chat, ingest, voice, health
├── chains/         # intent router, KYC router, RAG chain, prompts
├── retrievers/     # Qdrant retriever, dual-query + rerank, query rewriter, multi-query
├── ingestion/      # loaders (legacy-font + OCR), splitters, metadata & quality checks
├── kyc/            # KYC agent, field schema, bank API client, MCP server, demo bank API, address data
├── memory/         # Redis chat memory, topic (crop/region) memory
├── services/       # chat, ingest, KYC, web search
├── evaluation/     # RAGAS harness and test datasets
├── db/ models/ repositories/ schemas/   # MongoDB layer
└── main.py
app_frontend.py     # Streamlit UI
tests/              # pytest: KYC router, KYC service, KYC API, demo bank, Qdrant
```

---

## Running it

**Requirements:** Docker and Docker Compose, plus a [Groq API key](https://console.groq.com).

```bash
git clone https://github.com/Amit3729/rag_system.git
cd rag_system
cp .env.example .env        # then fill in GROQ_API_KEY and the model names
docker compose up --build
```

- API: http://localhost:8000/docs
- UI: http://localhost:8501
- Demo bank API (fake KYC backend): http://localhost:8001/docs

To try KYC, type `kyc` in the chat and pick a demo bank. Demo Savings Bank shows the chat-only form; Demo Farmers Co-op adds a document upload.

Add documents to the knowledge base:

```bash
curl -X POST http://localhost:8000/ingest/documents \
  -F "files=@path/to/guide.pdf" -F "chunk_size=800" -F "chunk_overlap=100"
```

**Without Docker:** start Qdrant, Redis and MongoDB, then:

```bash
pip install -r requirements.txt
uvicorn app.kyc.demo_bank:app --port 8001   # fake bank for KYC
uvicorn app.main:app --reload
streamlit run app_frontend.py
```

Run the tests:

```bash
pytest
```

---

## Evaluation

`app/evaluation/evaluation.py` runs the full RAG chain over a test set and scores it with **RAGAS** (faithfulness, answer relevancy, context precision), using a local Ollama model as the judge, so it costs nothing.

**[ADD: results table once the test set is larger, e.g. 30+ questions across Nepali, Roman Nepali and English.]**

## Limitations and next steps

- The evaluation set is still small, so the numbers aren't meaningful yet.
- Intent routing is regex-based: fast and transparent, but it misses paraphrases. A small fine-tuned classifier is the next step.
- KYC session state is held in memory per process, so it should move to Redis to survive restarts and scale across workers.
- The demo bank keeps submissions in memory and shares one demo token across users; a real integration needs per-user auth.
- **[ADD: anything else you'd improve]**

## What I learned

**[ADD in your own words, for example: why retrieval quality mattered more than the LLM, what the PDF font problem taught you about data quality, and why an "I don't know → search the web" path beat prompt tweaks.]**
