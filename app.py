"""Mini RAG (free-tier edition).

ingest text -> chunk -> LOCAL embeddings -> vector store (local file OR optional Qdrant)
query: embed -> top-20 -> MMR (keep 10) -> LOCAL hybrid rerank (keep 4) -> Groq LLM answer with citations

The ONLY external API this app needs is Groq (free). Everything else runs inside the app.
"""
import asyncio
import hashlib
import json
import logging
import math
import os
import re
import threading
import time
import uuid
from collections import Counter, OrderedDict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

import httpx
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("minirag")

# ---------- config (all secrets come from env vars, never from the frontend) ----------
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_FALLBACK_MODEL = os.getenv("GROQ_FALLBACK_MODEL", "llama-3.1-8b-instant")
GROQ_BASE_URL = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
GROQ_MAX_TOKENS = int(os.getenv("GROQ_MAX_TOKENS", "600"))

QDRANT_URL = os.getenv("QDRANT_URL", "").rstrip("/")          # optional
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")              # optional
COLLECTION = os.getenv("QDRANT_COLLECTION", "mini_rag")
DATA_DIR = Path(os.getenv("DATA_DIR", "data"))

EMBED_BACKEND = os.getenv("EMBED_BACKEND", "fastembed").lower()   # fastembed | hash
FASTEMBED_MODEL = os.getenv("FASTEMBED_MODEL", "BAAI/bge-small-en-v1.5")

# bge-small reads at most 512 tokens, so chunks must stay well below that (also keeps LLM prompts small)
CHUNK_TOKENS = int(os.getenv("CHUNK_TOKENS", "350"))
OVERLAP_PCT = float(os.getenv("OVERLAP_PCT", "0.12"))
WORDS_PER_TOKEN = 0.75
FETCH_K = 20            # candidates pulled from the vector store
MMR_K = 10              # kept after MMR diversification
MMR_LAMBDA = 0.7
RERANK_TOP_N = 4        # max chunks passed to the LLM
KEEP_RATIO = 0.5        # drop chunks scoring below 50% of the best one (saves free-tier tokens)
QUERY_RATE_PER_MIN = int(os.getenv("QUERY_RATE_PER_MIN", "10"))   # protects your free Groq quota
MAX_INGEST_CHARS = 100_000   # free Render CPU is slow; keep ingests small


def min_relevance(backend_name: str) -> float:
    raw = os.getenv("MIN_RELEVANCE", "").strip()
    if raw:
        return float(raw)
    return 0.05 if backend_name == "hash" else 0.30


NAMESPACE = uuid.UUID("6f1d1c52-3b0a-4c1e-9f55-0a1b2c3d4e5f")
http = httpx.AsyncClient(timeout=60)


# ---------- text helpers ----------
STOP = set("""a an the and or of to in on at for from by with is are was were be been being it its this that these those
as but if then so than too very can could should would will shall may might do does did done have has had not no
what which who whom whose when where why how i you he she we they them his her our your their me my about into over
under between there here also any all each other such""".split())


def stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[: -len(suf)]
            if suf in ("ing", "ed") and len(w) > 3 and w[-1] == w[-2]:   # embedd -> embed
                w = w[:-1]
            return w
    return w


def tokenize(text: str) -> List[str]:
    return [stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


def est_tokens(text: str) -> int:
    return int(len(text.split()) / WORDS_PER_TOKEN)


def chunk_text(text: str):
    """Word-window chunking with overlap. Returns list of (chunk, position)."""
    words = text.split()
    size = max(50, int(CHUNK_TOKENS * WORDS_PER_TOKEN))
    step = max(1, int(size * (1 - OVERLAP_PCT)))
    chunks = []
    for pos, start in enumerate(range(0, len(words), step)):
        piece = words[start:start + size]
        if not piece:
            break
        chunks.append((" ".join(piece), pos))
        if start + size >= len(words):
            break
    return chunks


# ---------- embeddings (no API: runs inside this process) ----------
def _normalize(m: np.ndarray) -> np.ndarray:
    m = np.atleast_2d(m).astype(np.float32)
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.maximum(n, 1e-9)


class HashEmbedder:
    """Zero-dependency lexical embeddings (hashed unigrams + bigrams). For tests / emergencies, not semantic."""
    name = "hash"
    dim = 512

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        toks = tokenize(text)
        feats = toks + [a + "_" + b for a, b in zip(toks, toks[1:])]
        for f, c in Counter(feats).items():
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "big")
            v[h % self.dim] += (1.0 if (h >> 63) & 1 else -1.0) * (1 + math.log(c))
        return v

    def embed_docs(self, texts: List[str]) -> np.ndarray:
        return _normalize(np.vstack([self._vec(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalize(self._vec(text))[0]


class FastEmbedder:
    """Real semantic embeddings via ONNX (fastembed). Model is downloaded once on first start."""

    def __init__(self, model_name: str):
        from fastembed import TextEmbedding
        self.name = model_name
        self.model = TextEmbedding(model_name=model_name)
        self.dim = len(next(iter(self.model.embed(["probe"]))))

    def embed_docs(self, texts: List[str]) -> np.ndarray:
        return _normalize(np.array(list(self.model.passage_embed(texts))))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalize(np.array(list(self.model.query_embed(text))))[0]


_embedder = None
_embedder_lock = threading.Lock()


def get_embedder():
    """Lazy singleton. If the model cannot load we fail loudly (503) instead of silently degrading."""
    global _embedder
    with _embedder_lock:
        if _embedder is None:
            try:
                _embedder = HashEmbedder() if EMBED_BACKEND == "hash" else FastEmbedder(FASTEMBED_MODEL)
            except Exception:
                log.exception("embedding model failed to load")
                raise HTTPException(503, "Embedding model could not be loaded yet. Retry in a minute "
                                         "(first start downloads the model).")
            log.info("embedder ready: %s (dim=%d)", _embedder.name, _embedder.dim)
        return _embedder


# ---------- vector stores ----------
class LocalStore:
    """Brute-force cosine search over a numpy matrix, persisted to DATA_DIR. Fine for thousands of chunks."""
    kind = "local"

    def __init__(self, path: Path):
        self.dir = path
        self.ids: List[str] = []
        self.payloads: List[dict] = []
        self.vecs = None
        self.row = {}

    def _ensure(self, emb):
        if self.vecs is not None:
            return
        try:
            meta = json.loads((self.dir / "meta.json").read_text())
            if meta.get("dim") == emb.dim and meta.get("backend") == emb.name:
                self.vecs = np.load(self.dir / "vectors.npy")
                data = json.loads((self.dir / "payloads.json").read_text())
                self.ids, self.payloads = data["ids"], data["payloads"]
            else:
                log.warning("stored index was built with %s/%s, now %s/%s: starting empty",
                            meta.get("backend"), meta.get("dim"), emb.name, emb.dim)
        except FileNotFoundError:
            pass
        except Exception:
            log.exception("could not load stored index, starting empty")
        if self.vecs is None:
            self.vecs = np.zeros((0, emb.dim), dtype=np.float32)
            self.ids, self.payloads = [], []
        self.row = {i: n for n, i in enumerate(self.ids)}

    def _save(self, emb):
        self.dir.mkdir(parents=True, exist_ok=True)
        np.save(self.dir / "vectors.tmp.npy", self.vecs)
        (self.dir / "payloads.tmp.json").write_text(json.dumps({"ids": self.ids, "payloads": self.payloads}))
        (self.dir / "meta.tmp.json").write_text(json.dumps({"dim": emb.dim, "backend": emb.name}))
        os.replace(self.dir / "vectors.tmp.npy", self.dir / "vectors.npy")
        os.replace(self.dir / "payloads.tmp.json", self.dir / "payloads.json")
        os.replace(self.dir / "meta.tmp.json", self.dir / "meta.json")

    async def upsert(self, ids, vecs, payloads, emb):
        self._ensure(emb)
        new_rows = []
        for i, v, p in zip(ids, vecs, payloads):
            if i in self.row:                      # same ID => overwrite (no duplicates)
                self.vecs[self.row[i]] = v
                self.payloads[self.row[i]] = p
            else:
                self.row[i] = len(self.ids) + len(new_rows)
                new_rows.append((i, v, p))
        if new_rows:
            self.ids += [r[0] for r in new_rows]
            self.payloads += [r[2] for r in new_rows]
            self.vecs = np.vstack([self.vecs, np.vstack([r[1] for r in new_rows])])
        await asyncio.to_thread(self._save, emb)

    async def search(self, qvec, k, emb):
        self._ensure(emb)
        if not len(self.ids):
            return []
        scores = self.vecs @ qvec
        top = np.argsort(-scores)[:k]
        return [{"vector": self.vecs[i], **self.payloads[i], "score": float(scores[i])} for i in top]

    def count(self):
        return len(self.ids)


class QdrantStore:
    """Optional hosted vector DB (free Qdrant Cloud cluster) so the index survives restarts."""
    kind = "qdrant"

    def __init__(self):
        self.ready = False

    def _h(self):
        return {"api-key": QDRANT_API_KEY, "Content-Type": "application/json"}

    async def _ensure(self, emb):
        if self.ready:
            return
        r = await http.get(f"{QDRANT_URL}/collections/{COLLECTION}", headers=self._h())
        if r.status_code != 200:
            await call("PUT", f"{QDRANT_URL}/collections/{COLLECTION}", headers=self._h(),
                       json={"vectors": {"size": emb.dim, "distance": "Cosine"}})
            log.info("created collection %s (dim=%s, cosine)", COLLECTION, emb.dim)
        self.ready = True

    async def upsert(self, ids, vecs, payloads, emb):
        await self._ensure(emb)
        points = [{"id": i, "vector": v.tolist(), "payload": p} for i, v, p in zip(ids, vecs, payloads)]
        await call("PUT", f"{QDRANT_URL}/collections/{COLLECTION}/points?wait=true",
                   headers=self._h(), json={"points": points})

    async def search(self, qvec, k, emb):
        await self._ensure(emb)
        res = await call("POST", f"{QDRANT_URL}/collections/{COLLECTION}/points/search", headers=self._h(),
                         json={"vector": qvec.tolist(), "limit": k, "with_payload": True, "with_vector": True})
        return [{"vector": np.array(h["vector"], dtype=np.float32), **h["payload"], "score": h["score"]}
                for h in res["result"]]

    def count(self):
        return None


store = QdrantStore() if (QDRANT_URL and QDRANT_API_KEY) else LocalStore(DATA_DIR)


# ---------- retrieval helpers ----------
def mmr(qvec, vecs: np.ndarray, k: int, lam: float) -> List[int]:
    """Maximal Marginal Relevance: balance relevance with diversity. Returns selected row indices."""
    rel = vecs @ qvec
    sim = vecs @ vecs.T
    selected, candidates = [], list(range(len(vecs)))
    while candidates and len(selected) < k:
        best, best_score = None, -1e9
        for c in candidates:
            div = max((sim[c, s] for s in selected), default=0.0)
            score = lam * rel[c] - (1 - lam) * div
            if score > best_score:
                best, best_score = c, score
        selected.append(best)
        candidates.remove(best)
    return selected


def rerank(query: str, hits: List[dict], top_n: int) -> List[dict]:
    """Local reranker (replaces the Cohere API): 60% semantic similarity + 40% IDF-weighted query-term coverage."""
    qterms = set(tokenize(query))
    term_sets = [set(tokenize(h["text"])) for h in hits]
    n = len(hits)
    idf = {}
    for t in qterms:
        df = sum(t in s for s in term_sets)
        idf[t] = math.log(1 + (n - df + 0.5) / (df + 0.5))
    total = sum(idf.values()) or 1.0
    for h, s in zip(hits, term_sets):
        cov = sum(idf[t] for t in qterms if t in s) / total
        h["lexical"] = cov
        h["relevance"] = 0.6 * max(h["cos"], 0.0) + 0.4 * cov
    return sorted(hits, key=lambda h: h["relevance"], reverse=True)[:top_n]


async def call(method, url, **kw):
    """HTTP helper for Qdrant: turns upstream failures into clean 502s."""
    try:
        r = await http.request(method, url, **kw)
    except httpx.HTTPError as e:
        log.exception("network error calling %s", url)
        raise HTTPException(502, f"Upstream network error: {e.__class__.__name__}")
    if r.status_code >= 400:
        log.error("upstream %s -> %s %s", url, r.status_code, r.text[:300])
        raise HTTPException(502, f"Upstream error {r.status_code} from {url.split('/')[2]}")
    return r.json()


async def groq_chat(messages):
    """Groq call with automatic fallback to a second model when the free-tier limit (per model) is hit."""
    models = [GROQ_MODEL] + ([GROQ_FALLBACK_MODEL] if GROQ_FALLBACK_MODEL and GROQ_FALLBACK_MODEL != GROQ_MODEL else [])
    for n, model in enumerate(models):
        try:
            r = await http.post(f"{GROQ_BASE_URL}/chat/completions",
                                headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
                                json={"model": model, "temperature": 0.1, "max_tokens": GROQ_MAX_TOKENS,
                                      "messages": messages})
        except httpx.HTTPError as e:
            log.exception("network error calling Groq")
            raise HTTPException(502, f"Upstream network error: {e.__class__.__name__}")
        if r.status_code == 429:
            log.warning("Groq rate limit on %s (retry-after=%s)", model, r.headers.get("retry-after"))
            if n < len(models) - 1:
                continue
            wait = r.headers.get("retry-after", "a few")
            raise HTTPException(429, f"Groq free-tier rate limit reached. Try again in {wait} seconds.")
        if r.status_code >= 400:
            log.error("Groq %s -> %s %s", model, r.status_code, r.text[:300])
            raise HTTPException(502, f"Upstream error {r.status_code} from Groq")
        return r.json(), model
    raise HTTPException(502, "No Groq model available")


# ---------- small guards for the free tier ----------
_rate = {}
_cache: "OrderedDict[str, dict]" = OrderedDict()   # identical question => no new Groq call
CACHE_MAX = 64


def rate_limit(request: Request):
    ip = request.headers.get("x-forwarded-for", "").split(",")[0].strip() or \
        (request.client.host if request.client else "?")
    now = time.time()
    q = _rate.setdefault(ip, deque())
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= QUERY_RATE_PER_MIN:
        raise HTTPException(429, f"Too many questions (limit {QUERY_RATE_PER_MIN}/min). Wait a moment.")
    q.append(now)


# ---------- app ----------
@asynccontextmanager
async def lifespan(_app):
    def warm():
        try:
            emb = get_embedder()
            if isinstance(store, LocalStore):
                store._ensure(emb)        # load the saved index so /api/health shows the real chunk count
        except Exception:
            pass
    asyncio.create_task(asyncio.to_thread(warm))   # download/load the model in the background
    yield


app = FastAPI(title="Mini RAG", lifespan=lifespan)


class IngestRequest(BaseModel):
    title: str = Field(default="Untitled", max_length=200)
    text: str = Field(min_length=1, max_length=MAX_INGEST_CHARS)


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)


@app.get("/api/health")
async def health():
    missing = [k for k, v in {"GROQ_API_KEY": GROQ_API_KEY}.items() if not v]
    if bool(QDRANT_URL) != bool(QDRANT_API_KEY):
        missing.append("QDRANT_API_KEY" if QDRANT_URL else "QDRANT_URL")
    return {"ok": not missing, "missing_env": missing, "embed_backend": EMBED_BACKEND,
            "embed_ready": _embedder is not None, "vector_store": store.kind, "chunks": store.count()}


@app.post("/api/ingest")
async def ingest(req: IngestRequest):
    t0 = time.perf_counter()
    emb = await asyncio.to_thread(get_embedder)
    doc_id = hashlib.sha1((req.title + req.text).encode()).hexdigest()[:16]
    chunks = chunk_text(req.text)
    vecs = await asyncio.to_thread(emb.embed_docs, [c for c, _ in chunks])
    ids = [str(uuid.uuid5(NAMESPACE, f"{doc_id}:{pos}")) for _, pos in chunks]   # deterministic => no duplicates
    payloads = [{"source": req.title, "doc_id": doc_id, "position": pos,
                 "section": f"chunk {pos + 1}/{len(chunks)}", "text": chunk} for chunk, pos in chunks]
    await store.upsert(ids, vecs, payloads, emb)
    _cache.clear()
    log.info("ingested doc=%s chunks=%d", doc_id, len(chunks))
    return {"doc_id": doc_id, "chunks": len(chunks), "est_tokens": sum(est_tokens(c) for c, _ in chunks),
            "embed_backend": emb.name, "ms": int((time.perf_counter() - t0) * 1000)}


NO_ANSWER = "I don't have enough information in the provided documents to answer that."


@app.post("/api/query")
async def query(req: QueryRequest, request: Request):
    rate_limit(request)
    key = req.query.strip().lower()
    if key in _cache:
        _cache.move_to_end(key)
        return {**_cache[key], "cached": True}

    timings = {}
    t = time.perf_counter()
    emb = await asyncio.to_thread(get_embedder)
    qvec = await asyncio.to_thread(emb.embed_query, req.query)
    timings["embed_ms"] = int((time.perf_counter() - t) * 1000)

    t = time.perf_counter()
    hits = await store.search(qvec, FETCH_K, emb)
    if not hits:
        return {"answer": "I couldn't find anything in the indexed documents. Add some text first.",
                "sources": [], "no_answer": True, "timings": timings}
    vecs = np.vstack([h["vector"] for h in hits])
    hits = [hits[i] | {"cos": float(vecs[i] @ qvec)} for i in mmr(qvec, vecs, MMR_K, MMR_LAMBDA)]
    timings["retrieve_ms"] = int((time.perf_counter() - t) * 1000)

    t = time.perf_counter()
    ranked = rerank(req.query, hits, RERANK_TOP_N)
    timings["rerank_ms"] = int((time.perf_counter() - t) * 1000)

    # graceful no-answer: nothing relevant enough -> skip the LLM entirely (saves a free-tier request)
    if ranked[0]["relevance"] < min_relevance(emb.name):
        return {"answer": NO_ANSWER, "sources": [], "no_answer": True, "timings": timings,
                "best_relevance": round(ranked[0]["relevance"], 3)}

    ranked = [r for r in ranked if r["relevance"] >= KEEP_RATIO * ranked[0]["relevance"]]
    sources = [{"id": i + 1, "source": r["source"], "section": r["section"], "position": r["position"],
                "relevance": round(r["relevance"], 3), "text": r["text"]} for i, r in enumerate(ranked)]
    context = "\n\n".join(f"[{s['id']}] ({s['source']}, {s['section']})\n{s['text']}" for s in sources)
    system = ("You answer strictly from the numbered sources. Cite claims inline like [1] or [2]. "
              f"If the sources do not contain the answer, reply exactly: \"{NO_ANSWER}\" "
              "Never invent facts or citations.")
    t = time.perf_counter()
    llm, model = await groq_chat([{"role": "system", "content": system},
                                  {"role": "user", "content": f"Sources:\n{context}\n\nQuestion: {req.query}"}])
    timings["llm_ms"] = int((time.perf_counter() - t) * 1000)
    answer = llm["choices"][0]["message"]["content"].strip()
    usage = llm.get("usage", {})
    timings["total_ms"] = sum(timings.values())
    result = {"answer": answer, "sources": sources, "no_answer": False, "timings": timings, "model": model,
              "tokens": {"prompt": usage.get("prompt_tokens"), "completion": usage.get("completion_tokens")}}
    _cache[key] = result
    if len(_cache) > CACHE_MAX:
        _cache.popitem(last=False)
    return {**result, "cached": False}


@app.get("/")
async def index():
    return FileResponse(os.path.join(os.path.dirname(__file__), "static", "index.html"))


app.mount("/static", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "static")), name="static")
