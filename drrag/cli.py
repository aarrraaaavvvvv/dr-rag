"""Command line: python -m drrag.cli <step> --config configs/<name>.yaml [--set a.b=value ...]

Steps: prepare | build | calibrate | run | maintenance | report | all
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time

import shutil

import yaml

# keep GPU memory from fragmenting next to vLLM, and keep notebook logs short
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TQDM_MININTERVAL", "60")

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _merge(a, b):
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str, sets: list[str] | None = None) -> dict:
    base = yaml.safe_load(open(os.path.join(HERE, "configs", "default.yaml")))
    cfg = _merge(base, yaml.safe_load(open(path)) if path else {})
    for s in sets or []:
        k, v = s.split("=", 1)
        node = cfg
        parts = k.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(v)
    cfg.setdefault("cache_dir", os.path.join(cfg["run_dir"], "cache"))
    cfg["llm"].setdefault("cache_path", os.path.join(cfg["cache_dir"], "llm.sqlite"))
    os.makedirs(cfg["run_dir"], exist_ok=True)
    _archive_stale(cfg["run_dir"])
    yaml.safe_dump(cfg, open(os.path.join(cfg["run_dir"], "config_used.yaml"), "w"), sort_keys=False)
    return cfg


RESULTS_VERSION = "2"   # v2: leak-free corruptions, out-of-pool blurb drift. Older results are archived, not reused.
STALE = ["results", "results_maint", "report", "calib.json", "calib_records.jsonl", "corrupt_status.jsonl"]


def _archive_stale(run_dir):
    vf = os.path.join(run_dir, "results_version.txt")
    cur = open(vf).read().strip() if os.path.exists(vf) else "1"
    if cur == RESULTS_VERSION:
        return
    moved = []
    arch = os.path.join(run_dir, f"_archive_v{cur}")
    for name in STALE:
        p = os.path.join(run_dir, name)
        if os.path.exists(p):
            os.makedirs(arch, exist_ok=True)
            shutil.move(p, os.path.join(arch, name))
            moved.append(name)
    if moved:
        print(f"results version {cur} -> {RESULTS_VERSION}: archived {moved} to {arch} (data, kb and LLM cache kept)")
    open(vf, "w").write(RESULTS_VERSION)


def step_prepare(cfg):
    from .data import prepare

    prepare(cfg)


def step_build(cfg):
    from .data import load
    from .index import Embedder
    from .kb import build_blurbs, build_okf, save_kb
    from .llm import LLMClient

    qs, corpus = load(cfg)
    aux = LLMClient(cfg, "aux")
    t = time.time()
    blurbs = build_blurbs(cfg, corpus, aux)
    concepts = build_okf(cfg, qs, corpus, aux)
    save_kb(cfg, blurbs, concepts)
    emb = Embedder(cfg)
    emb.embed([d.text for d in corpus.values()])
    emb.embed([(blurbs.get(i, "") + "\n" + d.text).strip() for i, d in corpus.items()])
    emb.embed([t_ + "\n" + c.text for t_, c in concepts.items()])
    emb.save()
    print(f"built {len(blurbs)} blurbs and {len(concepts)} OKF concepts in {time.time() - t:.0f}s "
          f"(API calls: {aux.api_calls}, in {aux.api_in} / out {aux.api_out} tokens)")


def step_calibrate(cfg):
    from .calibrate import collect, fit
    from .runner import make_ctx

    ctx = make_ctx(cfg)
    rows = collect(cfg, ctx, ctx.val_qs)
    c = fit(cfg, rows)
    print("calibration:", json.dumps({"b3": c["b3"], "drrag_full": c["drrag"]["full"]}, indent=1))


def step_run(cfg, part="all"):
    from .runner import ablation_conditions, main_conditions, make_ctx, run_condition, secondary_conditions

    ctx = make_ctx(cfg)
    systems = cfg["systems"]
    if part in ("main", "all"):
        for c in main_conditions(cfg):
            run_condition(ctx, *c, systems)
    if part in ("secondary", "all"):
        for c in secondary_conditions(cfg):
            run_condition(ctx, *c, systems)
    if part in ("ablation", "all"):
        variants = [f"DRRAG-{v}" for v in cfg.get("ablation", {}).get("variants", [])]
        for c in ablation_conditions(cfg):
            run_condition(ctx, *c, variants)
    print(f"main-model API calls this session: {ctx.llm.api_calls}, aux: {ctx.aux.api_calls}")


def step_maintenance(cfg):
    from .maintenance import run
    from .runner import make_ctx

    ctx = make_ctx(cfg)
    for pol in cfg["maintenance"]["policies"]:
        for s in cfg["maintenance"]["seeds"]:
            run(ctx, pol, s)


def step_report(cfg):
    from .report import make_report

    make_report(cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "build", "calibrate", "run", "maintenance", "report", "all"])
    ap.add_argument("--config", default="")
    ap.add_argument("--part", default="all", choices=["main", "secondary", "ablation", "all"])
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    steps = ["prepare", "build", "calibrate", "run", "maintenance", "report"] if a.step == "all" else [a.step]
    for s in steps:
        t = time.time()
        print(f"=== {s} ===", flush=True)
        if s == "run":
            step_run(cfg, a.part)
        else:
            globals()[f"step_{s}"](cfg)
        print(f"=== {s} done in {time.time() - t:.0f}s ===", flush=True)


if __name__ == "__main__":
    main()
