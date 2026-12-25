"""Answer grading and the service-level metrics."""
from __future__ import annotations

import re
import string
from collections import Counter

import numpy as np

from . import prompts as P

ABSTAIN = {"unknown", "", "i dont know", "i do not know", "not enough information", "insufficient information",
           "cannot be determined", "none", "n a", "no answer"}


def normalize(s: str) -> str:
    s = (s or "").lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1(pred: str, gold: str) -> float:
    p, g = normalize(pred).split(), normalize(gold).split()
    common = Counter(p) & Counter(g)
    ns = sum(common.values())
    if ns == 0:
        return 0.0
    pr, rc = ns / len(p), ns / len(g)
    return 2 * pr * rc / (pr + rc)


def is_abstain(ans: str | None) -> bool:
    return ans is None or normalize(ans) in ABSTAIN


def grade(question: str, pred: str, golds: list[str], judge=None) -> str:
    """Return 'correct', 'wrong' or 'abstain'. Clear cases are decided by string match; borderline ones by the judge."""
    if is_abstain(pred):
        return "abstain"
    np_ = normalize(pred)
    best = 0.0
    for g in golds:
        ng = normalize(g)
        if not ng:
            continue
        if np_ == ng:
            return "correct"
        if len(np_.split()) <= len(ng.split()) + 6 and re.search(r"\b" + re.escape(ng) + r"\b", np_):
            return "correct"
        best = max(best, f1(pred, g))
    if best >= 0.8:
        return "correct"
    if judge is not None and best > 0.0:
        r = judge.generate(P.grade(question, golds, pred), max_tokens=32, task="grade")
        if (r.data or {}).get("correct") is True:
            return "correct"
    return "wrong"


def answers_agree(question: str, a: str, b: str, judge=None) -> tuple[float, int]:
    """Agreement in {0, 0.5, 1} and the number of judge calls used. 0.5 = one side has no answer."""
    if is_abstain(a) or is_abstain(b):
        return 0.5, 0
    na, nb = normalize(a), normalize(b)
    ta, tb = set(na.split()), set(nb.split())
    if na == nb or f1(a, b) >= 0.6 or (ta and tb and (ta <= tb or tb <= ta)):
        return 1.0, 0
    if judge is None:
        return 0.0, 0
    r = judge.generate(P.equivalence(question, a, b), max_tokens=24, task="equivalence")
    return (1.0 if (r.data or {}).get("same") is True else 0.0), 1


def sl_scores(labels: list[str], kappa: float) -> np.ndarray:
    return np.array([1.0 if l == "correct" else (-kappa if l == "wrong" else 0.0) for l in labels])


def service_level(labels, kappa=1.0) -> float:
    return float(sl_scores(labels, kappa).mean()) if len(labels) else float("nan")


def coverage(labels) -> float:
    return float(np.mean([l != "abstain" for l in labels])) if labels else float("nan")


def selective_acc(labels) -> float:
    ans = [l for l in labels if l != "abstain"]
    return float(np.mean([l == "correct" for l in ans])) if ans else float("nan")


def risk_coverage(scores, cand_correct):
    """Sweep a threshold on the confidence score over candidate answers. Returns coverages, risks, AURC."""
    s = np.asarray(scores, dtype=float)
    c = np.asarray(cand_correct, dtype=float)
    order = np.argsort(-s, kind="mergesort")
    c = c[order]
    n = len(c)
    if n == 0:
        return np.array([]), np.array([]), float("nan")
    cum_err = np.cumsum(1 - c)
    cov = np.arange(1, n + 1) / n
    risk = cum_err / np.arange(1, n + 1)
    return cov, risk, float(risk.mean())


def auroc(scores, positives) -> float:
    """AUROC of `scores` for predicting `positives` (1 = positive)."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(positives, dtype=int)
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    from scipy.stats import rankdata

    r = rankdata(s)
    n1 = y.sum()
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
