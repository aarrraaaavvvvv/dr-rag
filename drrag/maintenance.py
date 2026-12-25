"""RQ4: condition-based maintenance after a knowledge-base update.

A stream of E epochs of queries. At the start of epoch U the knowledge base changes: for a share rho of the
documents that support later questions, half are re-segmented upstream so their Contextual Retrieval blurbs no
longer fit (blurb drift) and half are dropped by a failed ingestion job (stale index). The curated OKF bundle
records the change by bumping the `timestamp` of concepts it covers. The corpus itself keeps no change log.

Policies, applied at the end of each epoch:
- none:  no repair
- full:  periodic full re-index every `full_every` epochs (all blurbs rewritten, store and index reconciled)
- far:   FAR - reconcile store and index, rewrite blurbs whose OKF concept is newer than the blurb, and rewrite
         blurbs whose embedding no longer matches their chunk (monitor on chunks retrieved in that epoch)
- far_ts / far_mon: FAR with only the timestamp rule / only the monitor (ablation)
"""
from __future__ import annotations

import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import numpy as np
from tqdm import tqdm

from .faults import drift_source
from .kb import _ts, blurb_for, iso
from .metrics import grade
from .systems import build_env, run_system


def _doc_text(store, title):
    return "\n\n".join(d.text for d in store.values() if d.title == title)


def _cos_fn(ctx):
    def cos(a, b):
        e = ctx.emb.embed([a, b])
        return float(e[0] @ e[1])
    return cos


def run(ctx, policy: str, seed: int, systems=("B2", "DRRAG")) -> str:
    cfg = ctx.cfg
    mc = cfg["maintenance"]
    path = os.path.join(cfg["run_dir"], "results_maint", f"{policy}__s{seed}.jsonl")
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rng = random.Random(f"maint|{seed}")
    qs = sorted(ctx.eval_qs, key=lambda q: q.qid)
    rng.shuffle(qs)
    E = mc["epochs"]
    per = max(1, len(qs) // E)
    epochs = [qs[i * per:(i + 1) * per] for i in range(E)]
    U = mc["update_epoch"]
    st = ctx.base.clone()
    t0 = _ts(cfg["okf"].get("created", "2026-11-01T00:00:00Z"))
    t_update = t0 + timedelta(days=60)

    # --- choose what the update breaks
    later = [q for e in epochs[U:] for q in e]
    hit = rng.sample(later, max(1, round(mc["rho"] * len(later))))
    docs = sorted({d for q in hit for d in q.support})
    rng.shuffle(docs)
    drift, dropped = docs[: len(docs) // 2], docs[len(docs) // 2:]
    pools = {}
    for q in qs:
        for d in q.pool:
            pools.setdefault(d, q.pool)
    cos = _cos_fn(ctx)
    # monitor threshold: low percentile of blurb-chunk similarity on the clean corpus (sampled)
    sample = rng.sample(sorted(st.store), min(400, len(st.store)))
    sims = [cos(st.blurbs.get(d, ""), st.store[d].text) for d in sample]
    thr = float(np.quantile(sims, mc.get("monitor_quantile", 0.05)))

    rows, cost_rows = [], []
    f = open(path, "w")
    for e in range(E):
        if e == U:
            for d in drift:
                st.blurbs[d] = ctx.base.blurbs.get(drift_source(d, st.store, qs, rng), "")
            st.indexed -= set(dropped)
            for d in docs:
                t = st.store[d].title
                if t in st.concepts:
                    st.concepts[t].timestamp = iso(t_update)
        env = build_env(cfg, st, ctx.llm, ctx.aux, ctx.emb, ctx.rr, ctx.calib)
        retrieved = set()

        def one(q):
            out = []
            golds = [q.answer] + list(q.aliases)
            for s in systems:
                r = run_system(env, q, s)
                r["label"] = grade(q.question, r["answer"], golds, ctx.aux)
                r.update(qid=q.qid, epoch=e, policy=policy, seed=seed)
                out.append(r)
            return out

        with ThreadPoolExecutor(cfg["llm"]["workers"]) as ex:
            for res in tqdm(ex.map(one, epochs[e]), total=len(epochs[e]), desc=f"{policy} e{e}", leave=False):
                for r in res:
                    f.write(json.dumps(r) + "\n")
                    retrieved.update(r["signals"].get("retrieved") or [])
        # --- maintenance at the end of the epoch
        now = t0 + timedelta(days=60 + 7 * (e - U + 1))
        fix = set()
        reconcile = set()
        if policy == "full" and (e + 1) % mc["full_every"] == 0:
            fix = set(st.store)
            reconcile = set(st.store) - st.indexed
        elif policy.startswith("far"):
            reconcile = set(st.store) - st.indexed
            if policy in ("far", "far_ts"):
                for d in st.store:
                    c = st.concepts.get(st.store[d].title)
                    if c and _ts(c.timestamp) > _ts(st.blurb_ts.get(d, iso(t0))):
                        fix.add(d)
            if policy in ("far", "far_mon"):
                for d in retrieved:
                    if d in st.store and cos(st.blurbs.get(d, ""), st.store[d].text) < thr:
                        fix.add(d)
            fix |= reconcile
        if fix:
            by_title = {}
            for x in st.store.values():
                by_title.setdefault(x.title, []).append(x.text)

            def regen(d):
                t = st.store[d].title
                return d, blurb_for(ctx.aux, t, "\n\n".join(by_title[t]), st.store[d].text)
            with ThreadPoolExecutor(cfg["llm"]["workers"]) as ex:
                for d, b in ex.map(regen, sorted(fix)):
                    st.blurbs[d] = b
                    st.blurb_ts[d] = iso(now)
        st.indexed |= reconcile
        cost_rows.append({"epoch": e, "policy": policy, "seed": seed, "blurbs_rewritten": len(fix),
                          "reingested": len(reconcile), "broken_left": sum(1 for d in drift if st.blurbs[d] != ctx.base.blurbs.get(d)) + len(set(dropped) - st.indexed)})
    for c in cost_rows:
        f.write(json.dumps({"cost": True, **c}) + "\n")
    f.close()
    ctx.emb.save()
    return path
