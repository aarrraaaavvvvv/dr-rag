"""Hybrid retrieval: BM25 + dense embeddings fused by reciprocal rank, then an optional cross-encoder reranker."""
from __future__ import annotations

import hashlib
import os
import re
import threading

import numpy as np
from scipy import sparse

_STOP = set("a an the of in on at to for and or is was were be been are by with as from that this which who whom what when where how did does do it its into than then".split())
_TOK = re.compile(r"[a-z0-9]+")


def tokenize(s: str) -> list[str]:
    return [t for t in _TOK.findall(s.lower()) if t not in _STOP]


_MODELS: dict = {}
_MODELS_LOCK = threading.Lock()
_ENC_LOCK = threading.Lock()   # one GPU encode at a time keeps memory flat


def _shared(kind: str, name: str, device):
    """One copy of each model per process, so steps that create new Embedder/Reranker objects reuse it."""
    key = (kind, name, device)
    with _MODELS_LOCK:
        if key not in _MODELS:
            if kind == "embed":
                from sentence_transformers import SentenceTransformer

                _MODELS[key] = SentenceTransformer(name, device=device)
            else:
                from sentence_transformers import CrossEncoder

                _MODELS[key] = CrossEncoder(name, device=device)
        return _MODELS[key]


def _free_gpu():
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _h(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()


class Embedder:
    """Embeds texts with a cache on disk. backend: local (sentence-transformers) | hash (offline)."""

    def __init__(self, cfg):
        rc = cfg["retrieval"]
        self.backend = rc.get("embed_backend", "local")
        self.model_name = rc.get("embed_model", "BAAI/bge-small-en-v1.5")
        self.query_prefix = rc.get("query_prefix", "Represent this sentence for searching relevant passages: ")
        self.path = os.path.join(cfg["cache_dir"], f"emb_{_h(self.backend + self.model_name)[:10]}.npz")
        self.store: dict[str, np.ndarray] = {}
        self.lock = threading.Lock()
        if os.path.exists(self.path):
            z = np.load(self.path)
            self.store = dict(zip(z["keys"].tolist(), z["vecs"]))
        self._model = None
        self.device = rc.get("device", None)

    def _enc(self, texts: list[str]) -> np.ndarray:
        if self.backend == "hash":
            from sklearn.feature_extraction.text import HashingVectorizer

            hv = HashingVectorizer(n_features=512, alternate_sign=False, norm="l2")
            return hv.transform(texts).toarray().astype(np.float32)
        m = _shared("embed", self.model_name, self.device)
        with _ENC_LOCK:
            out = np.asarray(m.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False),
                             dtype=np.float32)
        if len(texts) > 64:
            _free_gpu()
        return out

    def embed(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        pre = self.query_prefix if (is_query and self.backend == "local") else ""
        keys = [_h(pre + t) for t in texts]
        with self.lock:
            missing = list(dict.fromkeys(k for k in keys if k not in self.store))
        if missing:
            m2t = {k: pre + t for k, t in zip(keys, texts)}
            vecs = self._enc([m2t[k] for k in missing])
            with self.lock:
                for k, v in zip(missing, vecs):
                    self.store[k] = v
        with self.lock:
            return np.stack([self.store[k] for k in keys])

    def save(self):
        with self.lock:
            if self.store:
                os.makedirs(os.path.dirname(self.path), exist_ok=True)
                np.savez(self.path, keys=np.array(list(self.store)), vecs=np.stack(list(self.store.values())))


class Reranker:
    def __init__(self, cfg):
        rc = cfg["retrieval"]
        self.backend = rc.get("rerank_backend", "local")
        self.model_name = rc.get("rerank_model", "cross-encoder/ms-marco-MiniLM-L-6-v2")
        self.device = rc.get("rerank_device", rc.get("device", None))
        self._m = None
        self.cache: dict[str, float] = {}
        self.lock = threading.Lock()
        self.mlock = threading.Lock()

    def scores(self, query: str, texts: list[str]) -> list[float]:
        keys = [_h(query + "\x00" + t) for t in texts]
        with self.lock:
            miss = [(k, t) for k, t in zip(keys, texts) if k not in self.cache]
        if miss:
            if self.backend == "overlap":   # offline stand-in: token overlap
                q = set(tokenize(query))
                vals = [len(q & set(tokenize(t))) / (1 + len(q)) for _, t in miss]
            else:
                m = _shared("rerank", self.model_name, self.device)
                with _ENC_LOCK:
                    vals = m.predict([(query, t) for _, t in miss], batch_size=32).tolist()
            with self.lock:
                for (k, _), v in zip(miss, vals):
                    self.cache[k] = float(v)
        with self.lock:
            return [self.cache[k] for k in keys]


class Retriever:
    """An index over (doc_id, index_text) pairs."""

    def __init__(self, ids: list[str], texts: list[str], embedder: Embedder, reranker: Reranker | None,
                 k1: float = 1.2, b: float = 0.75):
        self.ids = list(ids)
        self.texts = list(texts)
        self.pos = {d: i for i, d in enumerate(self.ids)}
        self.emb = embedder
        self.rr = reranker
        # BM25 as a sparse doc-term weight matrix
        vocab: dict[str, int] = {}
        rows, cols, vals = [], [], []
        lens = np.zeros(len(texts))
        for i, t in enumerate(texts):
            toks = tokenize(t)
            lens[i] = len(toks)
            counts: dict[int, int] = {}
            for w in toks:
                j = vocab.setdefault(w, len(vocab))
                counts[j] = counts.get(j, 0) + 1
            for j, c in counts.items():
                rows.append(i); cols.append(j); vals.append(c)
        n = max(len(texts), 1)
        tf = sparse.csr_matrix((vals, (rows, cols)), shape=(n, max(len(vocab), 1)), dtype=np.float32)
        df = np.bincount(np.asarray(cols, dtype=np.int64), minlength=max(len(vocab), 1)) if cols else np.zeros(1)
        idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        avg = lens.mean() if len(lens) else 1.0
        tf = tf.tocoo()
        denom = tf.data + k1 * (1 - b + b * lens[tf.row] / max(avg, 1e-9))
        w = tf.data * (k1 + 1) / denom * idf[tf.col]
        self.W = sparse.csr_matrix((w, (tf.row, tf.col)), shape=tf.shape).tocsc()
        self.vocab = vocab
        self.E = embedder.embed(texts) if texts else np.zeros((0, 1), dtype=np.float32)

    def bm25(self, query: str, k: int) -> list[str]:
        cols = [self.vocab[t] for t in tokenize(query) if t in self.vocab]
        if not cols:
            return []
        s = np.asarray(self.W[:, cols].sum(axis=1)).ravel()
        top = np.argsort(-s)[:k]
        return [self.ids[i] for i in top if s[i] > 0]

    def dense(self, query: str, k: int) -> list[str]:
        q = self.emb.embed([query], is_query=True)[0]
        s = self.E @ q
        top = np.argsort(-s)[:k]
        return [self.ids[i] for i in top]

    def search(self, query: str, k_channel: int = 20, k_final: int = 5, outage: str | None = None,
               rerank: bool = True, rrf_k: int = 60) -> dict:
        bm = [] if outage == "bm25" else self.bm25(query, k_channel)
        de = [] if outage == "dense" else self.dense(query, k_channel)
        score: dict[str, float] = {}
        for lst in (bm, de):
            for r, d in enumerate(lst):
                score[d] = score.get(d, 0.0) + 1.0 / (rrf_k + r + 1)
        fused = sorted(score, key=lambda d: -score[d])
        if rerank and self.rr is not None and fused:
            cand = fused[:k_channel]
            sc = self.rr.scores(query, [self.texts[self.pos[d]] for d in cand])
            fused = [d for _, d in sorted(zip(sc, cand), key=lambda x: -x[0])] + fused[k_channel:]
        return {"ranked": fused[:k_final], "bm25": bm, "dense": de}
