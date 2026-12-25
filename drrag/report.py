"""Tables, figures, statistics and the pilot gate, all computed from the result files."""
from __future__ import annotations

import glob
import json
import os
import random

import numpy as np
import pandas as pd

from .metrics import auroc, risk_coverage

SYS_ORDER = ["B1", "B2", "B3", "B4", "B5", "B6", "DRRAG"]
SYS_NAME = {"B1": "Vanilla hybrid", "B2": "Contextual Retr.", "B3": "+Suff. Context", "B4": "Astute RAG",
            "B5": "CRAG", "B6": "CR+OKF (no gate)", "DRRAG": "DR-RAG"}
FAULT_NAME = {"clean": "Clean", "factual": "Factual corruption", "numeric": "Numeric typo",
              "relevance": "Relevance poisoning", "contradiction": "Contradiction", "outage": "Retriever outage",
              "rerank_timeout": "Reranker timeout", "stale_index": "Stale index", "blurb_drift": "Blurb drift",
              "okf_stale": "OKF stale concept", "okf_missing": "OKF missing concept", "okf_misedit": "OKF agent mis-edit"}


def load_results(run_dir) -> pd.DataFrame:
    rows = []
    for p in glob.glob(os.path.join(run_dir, "results", "*.jsonl")):
        for l in open(p):
            rows.append(json.loads(l))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["sl1"] = df["label"].map({"correct": 1.0, "abstain": 0.0, "wrong": -1.0})
    df["sl0"] = df["label"].map({"correct": 1.0, "abstain": 0.0, "wrong": 0.0})
    return df


def _scope(df):
    """Affected questions for targeted faults; all questions for clean and random targeting."""
    m = (df["fault"] == "clean") | (df["targeting"] == "random") | df["affected"]
    return df[m]


def paired_test(a: np.ndarray, b: np.ndarray, n_boot=5000, seed=0):
    d = a - b
    rng = np.random.default_rng(seed)
    n = len(d)
    if n == 0:
        return dict(diff=np.nan, lo=np.nan, hi=np.nan, p=np.nan, dz=np.nan)
    boots = d[rng.integers(0, n, (n_boot, n))].mean(1)
    signs = rng.choice([-1, 1], (n_boot, n))
    perm = np.abs((signs * d).mean(1))
    p = (1 + (perm >= abs(d.mean())).sum()) / (n_boot + 1)
    sd = d.std(ddof=1) if n > 1 else np.nan
    return dict(diff=d.mean(), lo=np.quantile(boots, 0.025), hi=np.quantile(boots, 0.975), p=p,
                dz=d.mean() / sd if sd and sd > 0 else np.nan)


def holm(ps):
    ps = np.asarray(ps, dtype=float)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    m = len(ps)
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * ps[i]))
        adj[i] = run
    return adj


def table_main(df, cfg, out):
    d = _scope(df[(df["targeting"] == "targeted") & (df["rho"].isin([0.0, cfg["faults"]["rho_main"]])) &
                  df["system"].isin(SYS_ORDER)])
    g = d.groupby(["fault", "system"]).agg(sl1=("sl1", "mean"), sl0=("sl0", "mean"),
                                         cov=("label", lambda x: (x != "abstain").mean()), n=("sl1", "size")).reset_index()
    t1 = g.pivot(index="fault", columns="system", values="sl1").reindex(columns=SYS_ORDER)
    t0 = g.pivot(index="fault", columns="system", values="sl0").reindex(columns=SYS_ORDER)
    faults = [f for f in FAULT_NAME if f in t1.index]
    t1, t0 = t1.loc[faults], t0.loc[faults]
    clean = t0.loc["clean"] if "clean" in t0.index else None
    t1.to_csv(os.path.join(out, "table1_sl_kappa1.csv"))
    t0.to_csv(os.path.join(out, "table1_sl_kappa0.csv"))
    if clean is not None:
        paired_retention(df, cfg, out)
    g.to_csv(os.path.join(out, "table1_long.csv"), index=False)
    return t1, t0


def load_corrupt_status(run_dir):
    p = os.path.join(run_dir, "corrupt_status.jsonl")
    if not os.path.exists(p):
        return ""
    from collections import Counter
    c = Counter()
    for l in open(p):
        r = json.loads(l)
        c.update(r["status"].values())
    return f"{c.get('ok', 0)} / {c.get('decoy', 0)} / {c.get('failed', 0)}"


def paired_retention(df, cfg, out):
    """Fault vs clean on the same (affected) questions: impact = SL(fault) - SL(clean), retention = ratio of
    kappa=0 service levels. A fault that does not lower the baselines' service level is flagged."""
    base = df[(df["fault"] == "clean") & df["system"].isin(SYS_ORDER)]
    cl = base.groupby(["qid", "system"])[["sl1", "sl0"]].mean()
    d = _scope(df[(df["targeting"] == "targeted") & (df["rho"] == cfg["faults"]["rho_main"]) &
                  df["system"].isin(SYS_ORDER) & (df["fault"] != "clean")])
    if d.empty:
        return None
    c = cl.reindex(list(zip(d["qid"], d["system"])))
    d = d.assign(c1=c["sl1"].values, c0=c["sl0"].values).dropna(subset=["c1"])
    g = d.groupby(["fault", "system"]).agg(f1=("sl1", "mean"), c1=("c1", "mean"), f0=("sl0", "mean"), c0=("c0", "mean"))
    imp = (g["f1"] - g["c1"]).unstack().reindex(columns=SYS_ORDER)
    ret = (g["f0"] / g["c0"]).unstack().reindex(columns=SYS_ORDER)
    faults = [f for f in FAULT_NAME if f in imp.index]
    imp.loc[faults].to_csv(os.path.join(out, "table_fault_impact.csv"))
    ret.loc[faults].to_csv(os.path.join(out, "table1_retention.csv"))
    return imp.loc[faults]


def table_stats(df, cfg, out):
    d = _scope(df[(df["targeting"] == "targeted") & (df["rho"].isin([0.0, cfg["faults"]["rho_main"]]))])
    recs = []
    for fault, dd in d.groupby("fault"):
        piv = dd.pivot_table(index=["seed", "qid"], columns="system", values="sl1")
        if "DRRAG" not in piv:
            continue
        rows = []
        for b in [s for s in SYS_ORDER if s != "DRRAG" and s in piv]:
            x = piv[["DRRAG", b]].dropna()
            rows.append(dict(fault=fault, baseline=b, n=len(x), **paired_test(x["DRRAG"].values, x[b].values)))
        adj = holm([r["p"] for r in rows])
        for r, a in zip(rows, adj):
            r["p_holm"] = a
        recs += rows
    s = pd.DataFrame(recs)
    s.to_csv(os.path.join(out, "table_stats_drrag_vs_baselines.csv"), index=False)
    return s


def epoch_order(cfg, qids):
    rng = random.Random(f"maint|0")
    q = sorted(qids)
    rng.shuffle(q)
    E = cfg["maintenance"]["epochs"]
    per = max(1, len(q) // E)
    return {qid: min(i // per, E - 1) for i, qid in enumerate(q)}


def fig_fault_window(df, cfg, out, plt):
    faults = [f for f in cfg["report"]["window_faults"] if f in set(df["fault"])]
    if not faults or "clean" not in set(df["fault"]):
        return
    ep = epoch_order(cfg, df["qid"].unique())
    lo, hi = cfg["report"]["window"]
    systems = [s for s in ["B2", "B3", "B4", "DRRAG"] if s in set(df["system"])]
    fig, axes = plt.subplots(1, len(faults), figsize=(3.4 * len(faults), 2.8), sharey=True)
    axes = np.atleast_1d(axes)
    clean = df[(df["fault"] == "clean")]
    for ax, fault in zip(axes, faults):
        fd = df[(df["fault"] == fault) & (df["seed"] == 0) & (df["targeting"] == "targeted") &
                (df["rho"] == cfg["faults"]["rho_main"])]
        for s in systems:
            ys = []
            for e in range(cfg["maintenance"]["epochs"]):
                src = fd if lo <= e <= hi else clean
                x = src[(src["system"] == s) & src["qid"].map(lambda q: ep.get(q) == e)]
                ys.append(x["sl1"].mean() if len(x) else np.nan)
            ax.plot(range(1, len(ys) + 1), ys, marker="o", ms=3, lw=1.6 if s == "DRRAG" else 1.0,
                    label=SYS_NAME[s])
        ax.axvspan(lo + 0.5, hi + 1.5, color="0.9", zorder=0)
        ax.set_title(FAULT_NAME[fault], fontsize=9)
        ax.set_xlabel("Epoch (50 queries)", fontsize=8)
    axes[0].set_ylabel("Service level (κ = 1)", fontsize=8)
    axes[-1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig2_fault_window.png"), dpi=300)
    fig.savefig(os.path.join(out, "fig2_fault_window.pdf"))
    plt.close(fig)


def fig_risk_coverage(df, cfg, out, plt):
    d = _scope(df[(df["fault"] != "clean") & (df["targeting"] == "targeted") & (df["rho"] == cfg["faults"]["rho_main"])])
    rec = []
    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    for s in SYS_ORDER:
        x = d[d["system"] == s]
        if x.empty:
            continue
        cov, risk, a = risk_coverage(x["score"].values, (x["cand_label"] == "correct").values)
        rec.append(dict(system=s, aurc=a, n=len(x)))
        ax.plot(cov, risk, lw=1.6 if s == "DRRAG" else 1.0, label=f"{SYS_NAME[s]} ({a:.3f})")
    ax.set_xlabel("Coverage", fontsize=8)
    ax.set_ylabel("Risk (error rate)", fontsize=8)
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig3_risk_coverage.png"), dpi=300)
    fig.savefig(os.path.join(out, "fig3_risk_coverage.pdf"))
    plt.close(fig)
    pd.DataFrame(rec).to_csv(os.path.join(out, "table_aurc.csv"), index=False)


def table_detection(df, cfg, out):
    d = _scope(df[(df["system"] == "DRRAG") & (df["targeting"] == "targeted")])
    if d.empty:
        return
    sig = pd.json_normalize(d["signals"])
    wrong = (d["cand_label"].values != "correct").astype(int)
    rows = [dict(signal="CTAM risk r", auroc=auroc(sig["r"].values, wrong)),
            dict(signal="1 - sufficient context", auroc=auroc(1 - sig["s"].values, wrong)),
            dict(signal="1 - model confidence", auroc=auroc(1 - sig["gen_conf"].values, wrong)),
            dict(signal="1 - track agreement", auroc=auroc(1 - sig["a_t"].values, wrong)),
            dict(signal="1 - channel agreement", auroc=auroc(1 - sig["a_c"].values, wrong))]
    pd.DataFrame(rows).to_csv(os.path.join(out, "table_detection_auroc.csv"), index=False)


def table_ablation(df, cfg, out):
    # only the conditions every variant ran: targeted faults at rho_main, affected questions
    d = _scope(df[df["system"].str.startswith("DRRAG") & df["fault"].isin(cfg.get("ablation", {}).get("faults", [])) &
                  (df["targeting"] == "targeted") & (df["rho"] == cfg["faults"]["rho_main"])])
    if d.empty:
        return
    t = d.groupby(["system", "fault"])["sl1"].mean().unstack()
    t["mean"] = t.mean(axis=1)
    t.to_csv(os.path.join(out, "table3_ablation.csv"))


def table_overhead(df, out):
    d = df[(df["fault"] == "clean") & df["system"].isin(SYS_ORDER)]
    t = d.groupby("system")[["calls", "in_tok", "out_tok", "latency"]].mean().reindex(SYS_ORDER)
    t.to_csv(os.path.join(out, "table4_overhead.csv"))


def maintenance_report(cfg, out, plt):
    rows, costs = [], []
    for p in glob.glob(os.path.join(cfg["run_dir"], "results_maint", "*.jsonl")):
        for l in open(p):
            r = json.loads(l)
            (costs if r.get("cost") else rows).append(r)
    if not rows:
        return
    df = pd.DataFrame(rows)
    df["sl1"] = df["label"].map({"correct": 1.0, "abstain": 0.0, "wrong": -1.0})
    cd = pd.DataFrame(costs)
    U = cfg["maintenance"]["update_epoch"]
    summ = []
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True)
    for ax, s in zip(axes, ["B2", "DRRAG"]):
        for pol, g in df[df["system"] == s].groupby("policy"):
            curve = g.groupby("epoch")["sl1"].mean()
            ax.plot(curve.index + 1, curve.values, marker="o", ms=3, label=pol)
            pre = curve[curve.index < U].mean()
            post = curve[curve.index >= U]
            rec = next((int(e - U) for e, v in post.items() if v >= 0.95 * pre), None)
            c = cd[cd["policy"] == pol]
            summ.append(dict(system=s, policy=pol, pre_update_sl=pre, post_update_sl=post.mean(),
                             recovery_epochs=rec, blurbs_rewritten=c["blurbs_rewritten"].sum() / max(1, c["seed"].nunique()),
                             reingested=c["reingested"].sum() / max(1, c["seed"].nunique()),
                             broken_left_end=c[c["epoch"] == c["epoch"].max()]["broken_left"].mean()))
        ax.axvline(U + 0.5, ls="--", c="0.5", lw=0.8)
        ax.set_title(SYS_NAME[s], fontsize=9)
        ax.set_xlabel("Epoch", fontsize=8)
    axes[0].set_ylabel("Service level (κ = 1)", fontsize=8)
    axes[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig4_maintenance.png"), dpi=300)
    fig.savefig(os.path.join(out, "fig4_maintenance.pdf"))
    plt.close(fig)
    pd.DataFrame(summ).to_csv(os.path.join(out, "table2_maintenance.csv"), index=False)


def pilot_gate(df, cfg) -> str:
    d = _scope(df[(df["fault"] != "clean") & df["system"].isin(["DRRAG", "B3"]) & (df["targeting"] == "targeted")
                  & (df["rho"] == cfg["faults"]["rho_main"])])
    g = d.groupby(["fault", "system"])["sl1"].mean().unstack()
    if g.empty or "DRRAG" not in g or "B3" not in g:
        return "pilot gate: not enough results"
    wins = (g["DRRAG"] > g["B3"]).sum()
    lines = [f"pilot gate: DR-RAG beats B3 (SL, kappa=1) under {wins} of {len(g)} faults "
             f"-> {'PASS' if wins >= 2 else 'FAIL'}", g.round(3).to_string()]
    return "\n".join(lines)


def make_report(cfg):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
    out = os.path.join(cfg["run_dir"], "report")
    os.makedirs(out, exist_ok=True)
    df = load_results(cfg["run_dir"])
    msg = []
    if not df.empty:
        t1, _ = table_main(df, cfg, out)
        msg.append("Service level (kappa=1), affected questions:\n" + t1.round(3).to_string())
        imp = paired_retention(df, cfg, out)
        if imp is not None:
            msg.append("Fault impact, SL(fault) - SL(clean) on the same affected questions (should be < 0 for B1-B5):\n"
                       + imp.round(3).to_string())
            bad = [f for f in imp.index if imp.loc[f, ["B1", "B2", "B3"]].mean() >= 0 and not f.startswith("okf")]
            if bad:
                msg.append("WARNING: these faults do not hurt the corpus baselines: " + ", ".join(bad))
        st = load_corrupt_status(cfg["run_dir"])
        if st:
            msg.append("Corruption outcomes (ok / decoy fallback / failed): " + st)
        table_stats(df, cfg, out)
        fig_fault_window(df, cfg, out, plt)
        fig_risk_coverage(df, cfg, out, plt)
        table_detection(df, cfg, out)
        table_ablation(df, cfg, out)
        table_overhead(df, out)
        msg.append(pilot_gate(df, cfg))
    maintenance_report(cfg, out, plt)
    text = "\n\n".join(msg)
    open(os.path.join(out, "summary.txt"), "w").write(text)
    print(text)
    return out
