# Mini RAG (free-tier edition)

Paste text in the browser, it is chunked, embedded **locally** and stored in a vector store. Questions go through **MMR retrieval → local hybrid rerank → Groq LLM**, and the answer comes back with inline citations `[1]`, `[2]` that map to the source snippets shown below it.

**Live URL:** `<add your deployed URL>`
**Resume:** `<add your resume link>`

## Which API do you need?

**Only one: Groq** (free, no credit card) → <https://console.groq.com/keys>

| Service | Needed? | Used for | Cost |
|---|---|---|---|
| **Groq** | **Yes** (`GROQ_API_KEY`) | Writes the final answer (Llama 3.3 70B, auto-fallback to Llama 3.1 8B) | Free tier |
| Qdrant Cloud | Optional (`QDRANT_URL` + `QDRANT_API_KEY`) | Keeps the index permanently. Without it a local file store is used | Free 1 GB cluster |
| ~~Cohere~~ | **Removed** | was: embeddings + rerank | – |

Before: 3 providers / 4 keys (Qdrant + Cohere + Groq). Now: **1 key**.

| Step | Before | Now |
|---|---|---|
| Embeddings | Cohere API (trial key, rate-limited) | `BAAI/bge-small-en-v1.5` via `fastembed`, runs inside the app, 0 API calls |
| Vector DB | Qdrant Cloud (required) | Local numpy store by default, Qdrant optional |
| Rerank | Cohere rerank API | Local hybrid: 60 % semantic similarity + 40 % keyword coverage |
| LLM | Groq | Groq (unchanged) + fallback model + `max_tokens` cap |

Free-tier protections added: identical questions are cached (0 API calls), per-IP limit of 10 questions/min (`QUERY_RATE_PER_MIN`), irrelevant chunks are dropped before the LLM call (smaller prompts), the LLM is skipped entirely when nothing relevant is found, and a Groq 429 on the main model automatically retries on the fallback model (Groq limits are per model).

Groq free limits at the time of writing (check <https://console.groq.com/docs/rate-limits>, they change): `llama-3.3-70b-versatile` about 30 req/min, 1,000 req/day, 12K tokens/min; `llama-3.1-8b-instant` about 14,400 req/day. A typical question here uses roughly 0.5–2K tokens.

## Architecture

```
Browser (static/index.html)
   │  POST /api/ingest        POST /api/query
   ▼
FastAPI (app.py)  ── only secret: GROQ_API_KEY (server-side)
   │
   ├─ ingest: chunk (≈350 tokens, 12% overlap) → fastembed (384-d, local) → vector store (cosine)
   │
   └─ query:  embed (local) → top-20 → MMR (keep 10) → local hybrid rerank (keep ≤4)
                 → Groq Llama 3.3 70B (grounded answer + citations)
                 → UI shows answer, sources, timings, tokens
```

## Vector store

| Item | Local (default) | Qdrant (optional, set both env vars) |
|---|---|---|
| Where | `DATA_DIR` (`data/`): `vectors.npy`, `payloads.json`, `meta.json` | Collection `mini_rag` (`QDRANT_COLLECTION`) |
| Dimensions / distance | 384 / cosine (brute force, fine for thousands of chunks) | 384 / cosine |
| Upsert | Deterministic ID = `uuid5(doc_id : position)`, `doc_id` = hash of title + text, so re-uploading the same document overwrites instead of duplicating | same |
| Payload | `source`, `doc_id`, `position`, `section`, `text` | same |

If you change the embedding model, the old index is incompatible: the local store detects this and starts empty (logged); for Qdrant use a new collection name.

## Chunking

Word-window chunking, ~350 tokens per chunk (tokens ≈ words / 0.75), 12 % overlap (`CHUNK_TOKENS`, `OVERLAP_PCT`). Chunks are kept small on purpose: bge-small reads at most 512 tokens, and short chunks keep Groq prompts cheap. Max 100,000 characters per ingest (free CPUs are slow).

## Retriever + reranker

1. Fetch top 20 vectors.
2. **MMR** (λ = 0.7) trims to 10 diverse candidates.
3. **Local rerank** scores each candidate `0.6 × cosine + 0.4 × IDF-weighted query-term coverage`, keeps the best 4, and drops any below 50 % of the best score.
4. If the best score is below `MIN_RELEVANCE` (default 0.30 for fastembed), the LLM is skipped and the app says it does not have enough information.

## Quick start

```bash
cd mini-rag
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # paste your GROQ_API_KEY, nothing else is required
uvicorn app:app --reload    # http://localhost:8000
```

The first start downloads the embedding model (~70 MB, once). Check `http://localhost:8000/api/health`: it lists missing env vars, whether the embedder is loaded, and which vector store is active.

## Deploy (Render, free)

1. Push this repo to GitHub.
2. Render → New → Web Service (or Blueprint, `render.yaml` is included).
3. Add `GROQ_API_KEY` in the dashboard. Leave `QDRANT_*` empty unless you want a permanent index.
4. First boot is slow (installs packages, downloads the model); later boots are faster.

**Free-tier caveats**
- Render free disks are wiped on restart/redeploy/idle spin-down, so the **local index is lost**. Re-ingest after a cold start, or set `QDRANT_URL` + `QDRANT_API_KEY` for a permanent index.
- Free instances have 512 MB RAM and a small CPU: keep ingests small. Cold starts take ~30–60 s.

## Minimal eval

`eval/gold_set.json` holds 5 Q/A pairs (4 answerable, 1 unanswerable) against `eval/eval_doc.txt`.

```bash
python eval/run_eval.py http://localhost:8000
```

It prints per-question PASS/FAIL, the best relevance score, **answer success rate**, and **retrieval hit rate**. The relevance column is how you tune `MIN_RELEVANCE`.

> Last run: `X/5` answers correct, `Y/4` retrieval hits. *(fill in after running with your real Groq key and `EMBED_BACKEND=fastembed`)*

## Remarks

- **Limits:** Groq free-tier caps (see above); local reranking is weaker than a trained cross-encoder; `MIN_RELEVANCE=0.30` is a starting point for bge-small, tune it with the eval output; token counts are word-based estimates.
- **Trade-offs:** word-window chunking ignores sentence boundaries; MMR runs in-app; the whole collection is shared (no per-user isolation); `EMBED_BACKEND=hash` exists only for tests and has no real semantic understanding.
- **Next:** sentence-aware chunking, per-user namespaces/auth, streaming answers, a small cross-encoder reranker (e.g. via fastembed) and a larger gold set with LLM-judge grading.
