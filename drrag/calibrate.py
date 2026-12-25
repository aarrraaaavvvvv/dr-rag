"""Fit B3's selector and DR-RAG's CTAM weights and RGDP thresholds on the validation split.

Validation questions are run under the clean condition and every main fault (own seed), so the risk model
sees faulted behaviour. Thresholds maximise the service level with kappa = 1 on validation.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from tqdm import tqdm

from .faults import apply_fault
from .metrics import grade, sl_scores
from .systems import FEATS, VARIANTS, Cost, build_env, drrag_base, drrag_reretrieve, rgdp


def collect(cfg, ctx, val_qs) -> list[dict]:
    path = os.path.join(cfg["run_dir"], "calib_records.jsonl")
    rows = []
    conds = ["clean"] + list(cfg["calibration"].get("faults", cfg["faults"]["types"]))
    rho = cfg["faults"]["rho_main"]
    for fault in conds:
        st = apply_fault(cfg, ctx.base, fault, rho, "targeted", cfg["calibration"]["seed"], val_qs, ctx.aux)
        env = build_env(cfg, st, ctx.llm, ctx.aux, ctx.emb, ctx.rr)

        def one(q):
            c = Cost()
            b = drrag_base(env, q, c)
            rr = drrag_reretrieve(env, q, b, c)
            g = [q.answer] + list(q.aliases)
            return {"qid": q.qid, "fault": fault, "s": b["s"], "conf": b["conf"], "a_t": b["a_t"], "a_c": b["a_c"],
                    "okf_ok": b["okf_ok"], "okf_verified": b.get("okf_verified", False),
                    "ans": b["ans"], "okf_ans": b["okf_ans"],
                    "lab": grade(q.question, b["ans"], g, ctx.aux),
                    "okf_lab": grade(q.question, b["okf_ans"], g, ctx.aux),
                    "rr": {"ans": rr["ans"], "s": rr["s"], "a_c": rr["a_c"], "a_t": rr["a_t"], "conf": rr["conf"],
                           "lab": grade(q.question, rr["ans"], g, ctx.aux)}}

        with ThreadPoolExecutor(cfg["llm"]["workers"]) as ex:
            rows += list(tqdm(ex.map(one, val_qs), total=len(val_qs), desc=f"calib {fault}", leave=False))
        ctx.emb.save()
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return rows


def _logit(X, y):
    from sklearn.linear_model import LogisticRegression

    if len(set(y)) < 2:
        return None
    m = LogisticRegression(C=1.0, max_iter=1000).fit(np.asarray(X), np.asarray(y))
    return {"w": m.coef_[0].tolist(), "b": float(m.intercept_[0])}


def _sl(labels):
    return float(sl_scores(labels, 1.0).mean())


def fit(cfg, rows) -> dict:
    out = {"n": len(rows)}
    # ---- B3: P(correct | s, conf)
    b3 = _logit([[r["s"], r["conf"]] for r in rows], [int(r["lab"] == "correct") for r in rows]) or {"w": [2, 2], "b": -2}
    ps = 1 / (1 + np.exp(-(np.array([[r["s"], r["conf"]] for r in rows]) @ np.array(b3["w"]) + b3["b"])))
    best = (-9, 0.5)
    for th in np.unique(np.concatenate([[0.0], np.quantile(ps, np.linspace(0, 1, 41))])):
        labs = [r["lab"] if p >= th else "abstain" for r, p in zip(rows, ps)]
        best = max(best, (_sl(labs), -th))
    b3["theta"] = float(-best[1])
    out["b3"] = b3
    # ---- DR-RAG variants
    out["drrag"] = {}
    lab_of = {"answer": "lab", "answer_okf": "okf_lab", "healthier_okf": "okf_lab"}
    grid = np.linspace(0.05, 0.95, 19)
    for v in VARIANTS:
        rs = []
        for r in rows:
            b = dict(r)
            rr = dict(r["rr"])
            if v == "no_track":
                b["a_t"] = rr["a_t"] = 0.5
            rs.append((b, rr))
        f = {"t": lambda x: 1 - x["a_t"], "c": lambda x: 1 - x["a_c"], "s": lambda x: 1 - x["s"]}
        X = [[f[k](b) for k in FEATS[v]] for b, _ in rs]
        y = [int(b["lab"] != "correct") for b, _ in rs]
        prm = _logit(X, y) or {"w": [2.0] * len(FEATS[v]), "b": -2.5}
        best = None
        pairs = [(t1, t2) for t1 in grid for t2 in grid if t2 > t1] if v != "threshold_only" else [(0.0, t2) for t2 in grid]
        for t1, t2 in pairs:
            p = dict(prm, tau1=float(t1), tau2=float(t2))
            labs = []
            for b, rr in rs:
                _, action, _, _ = rgdp(p, b, lambda rr=rr: rr, v)
                labs.append("abstain" if action == "decline" else
                            (rr["lab"] if action in ("reretrieve", "healthier_corpus") else b[lab_of[action]]))
            key = (_sl(labs), -sum(l == "abstain" for l in labs))
            if best is None or key > best[0]:
                best = (key, p)
        out["drrag"][v] = best[1]
        out["drrag"][v]["val_sl"] = best[0][0]
    path = os.path.join(cfg["run_dir"], "calib.json")
    json.dump(out, open(path, "w"), indent=1)
    return out
