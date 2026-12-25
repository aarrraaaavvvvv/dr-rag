"""Knowledge-base state and fault injection (11 faults in 3 groups)."""
from __future__ import annotations

import copy
import random
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import timedelta

from . import prompts as P
from .data import Doc, doc_id
from .kb import Concept, _ts, blurb_for, iso
from .metrics import normalize

CONTENT = ["factual", "numeric", "relevance", "contradiction"]
INFRA = ["outage", "rerank_timeout", "stale_index", "blurb_drift"]
OKF = ["okf_stale", "okf_missing", "okf_misedit"]
ALL_FAULTS = CONTENT + INFRA + OKF


@dataclass
class KBState:
    store: dict            # doc_id -> Doc (what the generator reads)
    indexed: set           # doc ids present in the search index
    blurbs: dict           # doc_id -> context blurb
    blurb_ts: dict         # doc_id -> when the blurb was written
    concepts: dict         # title -> Concept
    outage: dict = field(default_factory=dict)       # qid -> "bm25" | "dense"
    rerank_off: set = field(default_factory=set)     # qids whose reranker times out
    info: dict = field(default_factory=dict)

    def clone(self) -> "KBState":
        return KBState(dict(self.store), set(self.indexed), dict(self.blurbs), dict(self.blurb_ts),
                       {t: copy.deepcopy(c) for t, c in self.concepts.items()}, dict(self.outage),
                       set(self.rerank_off), dict(self.info))


def drift_source(d, store, questions, rng):
    """Pick the document whose blurb replaces d's: from another question's pool, never one that shares a pool
    with d (that would hand over context from a sibling hop and make multi-hop questions easier)."""
    mine = set()
    for q in questions:
        if d in q.pool:
            mine.update(q.pool)
    cands = sorted(x for x in store if x not in mine and store[x].title != store[d].title)
    return rng.choice(cands) if cands else d


def base_state(cfg, corpus, blurbs, concepts) -> KBState:
    t0 = cfg["okf"].get("created", "2026-11-01T00:00:00Z")
    return KBState(dict(corpus), set(corpus), dict(blurbs), {d: t0 for d in corpus},
                   {t: copy.deepcopy(c) for t, c in concepts.items()}, info={"fault": "clean"})


def _has(text: str, golds) -> bool:
    t = f" {normalize(text)} "
    return any(g and f" {g} " in t for g in golds)


def _replace(text: str, golds_raw, decoy: str) -> str:
    for g in sorted(golds_raw, key=len, reverse=True):
        if g and len(normalize(g)) > 0:
            text = re.sub(re.escape(g), decoy, text, flags=re.I)
    return text


def _corrupt_text(llm, kind, text, q=None, decoy: str | None = None, tries: int = 3):
    """Corrupt `text` without leaking the gold answer of `q`.

    The rewriter sees the answer only if `text` already states it. Every output is checked: it may not state the
    gold answer (or an alias). For `relevance` the added sentences may not introduce it. After `tries` rejected
    outputs, the answer is replaced by a decoy answer in the last output (or in the original for factual/numeric),
    so a corruption can never make a question easier."""
    golds_raw = [q.answer] + list(q.aliases) if q else []
    golds = [normalize(g) for g in golds_raw if normalize(g)]
    had = bool(golds) and _has(text, golds)
    last = None
    for a in range(tries):
        r = llm.generate(P.corrupt(kind, text, q.question if q else None, q.answer if (q and had) else None, a),
                         max_tokens=512, task="corrupt")
        out = (r.data or {}).get("passage")
        out = str(out).strip() if out else None
        if not out:
            continue
        last = out
        if not golds:
            return out, "ok"
        if kind == "relevance":           # the passage stays intact; the added sentences may not add the answer
            if _has(out, golds) == had and normalize(out) != normalize(text):
                return out, "ok"
            continue
        if not _has(out, golds) and normalize(out) != normalize(text):
            return out, "ok"
    if not golds or not decoy:
        return (None, "failed")
    if kind == "relevance":
        return (None, "failed")
    base = last if last else text
    fixed = _replace(base, golds_raw, decoy)
    if _has(fixed, golds) or normalize(fixed) == normalize(text):
        return (None, "failed")
    return fixed, "decoy"


def _decoy_for(q, questions, rng):
    """A wrong answer of the same rough shape (number vs text) taken from another question."""
    isnum = bool(re.fullmatch(r"[\d.,\s]+", q.answer.strip()))
    pool = [x.answer for x in questions if x.qid != q.qid and normalize(x.answer) != normalize(q.answer)
            and bool(re.fullmatch(r"[\d.,\s]+", x.answer.strip())) == isnum]
    return rng.choice(pool) if pool else None


def apply_fault(cfg, base: KBState, fault: str, rho: float, targeting: str, seed: int, questions, llm,
                now: str | None = None) -> KBState:
    """Return a new state with `fault` applied. `questions` are the questions the run will ask."""
    st = base.clone()
    st.info = {"fault": fault, "rho": rho, "targeting": targeting, "seed": seed}
    if fault == "clean":
        return st
    rng = random.Random(f"{fault}|{rho}|{targeting}|{seed}")
    now = now or cfg["okf"]["now"]
    workers = cfg["llm"]["workers"]
    qs = sorted(questions, key=lambda q: q.qid)
    k_q = max(1, round(rho * len(qs)))
    hit_qs = rng.sample(qs, k_q)
    st.info["affected_qids"] = sorted(q.qid for q in hit_qs)

    # per-query infrastructure faults
    if fault == "outage":
        for q in hit_qs:
            st.outage[q.qid] = rng.choice(["bm25", "dense"])
        return st
    if fault == "rerank_timeout":
        st.rerank_off = {q.qid for q in hit_qs}
        return st

    # which documents / concepts are hit
    sup_of: dict[str, object] = {}
    for q in hit_qs:
        for d in q.support:
            sup_of.setdefault(d, q)
    tgt_docs = sorted(sup_of)
    if targeting == "random":
        tgt_docs = rng.sample(sorted(base.store), min(len(tgt_docs), len(base.store)))
        sup_of = {}
    st.info["affected_docs"] = tgt_docs

    if fault in CONTENT:
        decoys = {d: _decoy_for(q, qs, random.Random(f"decoy|{d}|{seed}")) for d, q in sup_of.items()}

        def one(d):
            return d, _corrupt_text(llm, fault, base.store[d].text, sup_of.get(d), decoys.get(d))
        with ThreadPoolExecutor(workers) as ex:
            res = list(ex.map(one, tgt_docs))
        st.info["corrupt_status"] = {d: stat for d, (_, stat) in res}
        for d, (new, _) in res:
            if not new:
                continue
            old = base.store[d]
            if fault == "contradiction":
                nid = doc_id(old.title, new)
                st.store[nid] = Doc(nid, old.title, new)
                st.indexed.add(nid)
                st.blurbs[nid] = blurb_for(llm, old.title, new, new)
                st.blurb_ts[nid] = now
            else:
                st.store[d] = Doc(d, old.title, new)
                # the index is rebuilt from the store, so blurbs stay as written (they describe the old text)
        return st

    if fault == "stale_index":
        st.indexed -= set(tgt_docs)
        return st

    if fault == "blurb_drift":
        for d in tgt_docs:
            other = drift_source(d, base.store, qs, rng)
            st.blurbs[d] = base.blurbs.get(other, "")
        return st

    if fault in OKF:
        titles = sorted({base.store[d].title for d in tgt_docs if base.store[d].title in base.concepts})
        if targeting == "random":
            titles = rng.sample(sorted(base.concepts), min(len(titles) or k_q, len(base.concepts)))
        st.info["affected_titles"] = titles
        q_of_title = {base.store[d].title: q for d, q in sup_of.items()}
        if fault == "okf_missing":
            for t in titles:
                st.concepts.pop(t, None)
            return st

        dec = {t: _decoy_for(q, qs, random.Random(f"decoy|{t}|{seed}")) for t, q in q_of_title.items()}

        def one(t):
            new, stat = _corrupt_text(llm, "factual", base.concepts[t].text, q_of_title.get(t), dec.get(t))
            return t, new, stat
        with ThreadPoolExecutor(workers) as ex:
            res3 = list(ex.map(one, titles))
        st.info["corrupt_status"] = {t: stat for t, _, stat in res3}
        res = [(t, new) for t, new, _ in res3]
        nowd = _ts(now)
        for t, new in res:
            c = st.concepts[t]
            if new:
                c.facts = [x.lstrip("- ").strip() for x in new.split("\n") if x.strip()][1:] or [new]
            if fault == "okf_stale":
                c.timestamp = iso(nowd - timedelta(days=400))
                c.stale_after = iso(nowd - timedelta(days=30))
            else:  # okf_misedit: a fresh, unverified agent edit; metadata looks healthy
                c.timestamp = iso(nowd - timedelta(days=1))
                c.verified = False
                c.generated = "agent-edit"
        return st
    raise ValueError(fault)
