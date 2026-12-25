"""Experiment context, condition lists and the resumable condition runner."""
from __future__ import annotations

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from tqdm import tqdm

from . import data as D
from .faults import apply_fault, base_state
from .index import Embedder, Reranker
from .kb import load_kb
from .llm import LLMClient
from .metrics import grade
from .systems import build_env, run_system


@dataclass
class Ctx:
    cfg: dict
    qs: list
    corpus: dict
    eval_qs: list
    val_qs: list
    llm: LLMClient
    aux: LLMClient
    emb: Embedder
    rr: Reranker
    base: object
    calib: dict


def make_ctx(cfg, need_kb=True) -> Ctx:
    qs, corpus = D.load(cfg)
    llm = LLMClient(cfg, "main")
    aux = LLMClient(cfg, "aux")
    emb = Embedder(cfg)
    rr = Reranker(cfg)
    base = None
    if need_kb:
        blurbs, concepts = load_kb(cfg)
        base = base_state(cfg, corpus, blurbs, concepts)
    cp = os.path.join(cfg["run_dir"], "calib.json")
    calib = json.load(open(cp)) if os.path.exists(cp) else {}
    return Ctx(cfg, qs, corpus, [q for q in qs if q.split == "eval"], [q for q in qs if q.split == "val"],
               llm, aux, emb, rr, base, calib)


def cond_id(fault, rho, targeting, seed) -> str:
    return f"{fault}__rho{rho}__{targeting}__s{seed}"


def main_conditions(cfg):
    fc = cfg["faults"]
    out = [("clean", 0.0, "targeted", 0)]
    out += [(f, fc["rho_main"], "targeted", s) for f in fc["types"] for s in fc["seeds"]]
    return out


def secondary_conditions(cfg):
    fc = cfg["faults"]
    sec = fc.get("secondary", {})
    out = []
    for f in sec.get("types", []):
        out.append((f, sec.get("rho_low", 0.1), "targeted", 0))
        out.append((f, fc["rho_main"], "random", 0))
    return out


def ablation_conditions(cfg):
    ab = cfg.get("ablation", {})
    return [(f, cfg["faults"]["rho_main"], "targeted", s) for f in ab.get("faults", []) for s in cfg["faults"]["seeds"]]


def run_condition(ctx: Ctx, fault, rho, targeting, seed, systems) -> str:
    cfg = ctx.cfg
    cid = cond_id(fault, rho, targeting, seed)
    path = os.path.join(cfg["run_dir"], "results", cid + ".jsonl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    done = set()
    if os.path.exists(path):
        for l in open(path):
            r = json.loads(l)
            done.add((r["system"], r["qid"]))
    order = ["B2", "B1", "B3", "B6", "DRRAG", "B4", "B5"]   # B2 first: B3 and DR-RAG reuse its cached calls
    systems = sorted(systems, key=lambda s: order.index(s) if s in order else len(order))
    todo = [(q, [s for s in systems if (s, q.qid) not in done]) for q in ctx.eval_qs]
    todo = [(q, ss) for q, ss in todo if ss]
    if not todo:
        return path
    st = apply_fault(cfg, ctx.base, fault, rho, targeting, seed, ctx.eval_qs, ctx.aux)
    if st.info.get("corrupt_status"):
        with open(os.path.join(cfg["run_dir"], "corrupt_status.jsonl"), "a") as g:
            g.write(json.dumps({"cond": cid, "status": st.info["corrupt_status"]}) + "\n")
    env = build_env(cfg, st, ctx.llm, ctx.aux, ctx.emb, ctx.rr, ctx.calib)
    affected = set(st.info.get("affected_qids", []))
    lock = threading.Lock()
    f = open(path, "a")

    def one(item):
        q, ss = item
        golds = [q.answer] + list(q.aliases)
        for s in ss:
            r = run_system(env, q, s)
            r["label"] = grade(q.question, r["answer"], golds, ctx.aux)
            r["cand_label"] = (r["label"] if r["candidate"] == r["answer"]
                               else grade(q.question, r["candidate"], golds, ctx.aux))
            r.update(qid=q.qid, dataset=q.dataset, cond=cid, fault=fault, rho=rho, targeting=targeting, seed=seed,
                     affected=q.qid in affected)
            with lock:
                f.write(json.dumps(r) + "\n")
                f.flush()

    # order by question so the cache shares work across systems of the same question
    with ThreadPoolExecutor(cfg["llm"]["workers"]) as ex:
        list(tqdm(ex.map(one, todo), total=len(todo), desc=cid, leave=False))
    f.close()
    ctx.emb.save()
    return path
