"""The seven systems (B1-B6 and DR-RAG) and the per-condition environment."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from . import prompts as P
from .index import Retriever
from .metrics import answers_agree, is_abstain

SYSTEMS = ["B1", "B2", "B3", "B4", "B5", "B6", "DRRAG"]
VARIANTS = ["full", "no_track", "no_channel", "no_suff", "threshold_only"]


class Cost:
    def __init__(self):
        self.calls = 0
        self.in_tok = 0
        self.out_tok = 0
        self.latency = 0.0

    def add(self, r):
        self.calls += 1
        self.in_tok += r.in_tok
        self.out_tok += r.out_tok
        self.latency += r.latency


@dataclass
class Env:
    cfg: dict
    state: object
    llm: object          # main model
    aux: object          # judge / auxiliary model
    retr_van: Retriever
    retr_cr: Retriever
    retr_okf: Retriever | None
    calib: dict = field(default_factory=dict)


def build_env(cfg, state, llm, aux, embedder, reranker, calib=None) -> Env:
    ids = sorted(state.indexed)
    st = state.store
    van = Retriever(ids, [st[d].text for d in ids], embedder, None)
    cr = Retriever(ids, [(state.blurbs.get(d, "") + "\n" + st[d].text).strip() for d in ids], embedder, reranker)
    titles = sorted(state.concepts)
    okf = Retriever(titles, [t + "\n" + state.concepts[t].text for t in titles], embedder, None) if titles else None
    return Env(cfg, state, llm, aux, van, cr, okf, calib or {})


# --------------------------------------------------------------------------- helpers
def _ask(env, prompt, cost, task, llm=None, max_tokens=None):
    r = (llm or env.llm).generate(prompt, max_tokens=max_tokens, task=task)
    cost.add(r)
    return r


def _parse_answer(r) -> tuple[str, float]:
    d = r.data or {}
    a = d.get("answer")
    if a is None:
        a = (r.text or "").strip().splitlines()[0][:120] if (r.text or "").strip() else "unknown"
    try:
        c = float(d.get("confidence", 0.5))
    except (TypeError, ValueError):
        c = 0.5
    return str(a).strip(), min(max(c, 0.0), 1.0)


def retrieve(env, q, query=None, k_final=None, which="cr") -> tuple[list[dict], dict]:
    rc = env.cfg["retrieval"]
    R = env.retr_cr if which == "cr" else env.retr_van
    res = R.search(query or q.question, rc["k_channel"], k_final or rc["k_final"],
                   outage=env.state.outage.get(q.qid),
                   rerank=(which == "cr" and q.qid not in env.state.rerank_off))
    st = env.state.store
    return [{"id": d, "title": st[d].title, "text": st[d].text} for d in res["ranked"]], res


def okf_lookup(env, q):
    if env.retr_okf is None:
        return []
    k = env.cfg["okf"]["concepts_k"]
    res = env.retr_okf.search(q.question, 20, 20, rerank=False)
    lexical = set(res["bm25"])
    titles = [t for t in res["ranked"] if t in lexical][:k]
    return [env.state.concepts[t] for t in titles]


def channel_agreement(res, k=10) -> float:
    a, b = set(res["bm25"][:k]), set(res["dense"][:k])
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-max(min(x, 50), -50)))


def out(system, answer, conf, cost, candidate=None, score=None, **sig):
    abst = is_abstain(answer)
    return {"system": system, "answer": "unknown" if abst else answer, "abstained": abst,
            "candidate": candidate if candidate is not None else answer,
            "score": conf if score is None else score, "conf": conf, "calls": cost.calls,
            "in_tok": cost.in_tok, "out_tok": cost.out_tok, "latency": cost.latency, "signals": sig}


# --------------------------------------------------------------------------- baselines
def run_B1(env, q):
    c = Cost()
    ps, _ = retrieve(env, q, which="van")
    a, conf = _parse_answer(_ask(env, P.answer(q.question, ps), c, "answer"))
    return out("B1", a, conf, c, retrieved=[p["id"] for p in ps])


def _b2_core(env, q, c):
    ps, res = retrieve(env, q)
    a, conf = _parse_answer(_ask(env, P.answer(q.question, ps), c, "answer"))
    return ps, res, a, conf


def run_B2(env, q):
    c = Cost()
    ps, _, a, conf = _b2_core(env, q, c)
    return out("B2", a, conf, c, retrieved=[p["id"] for p in ps])


def suff_score(env, q, ps, c) -> float:
    r = _ask(env, P.sufficiency(q.question, ps), c, "sufficiency", max_tokens=160)
    d = r.data or {}
    try:
        s = float(d.get("score", 1.0 if d.get("sufficient") else 0.0))
    except (TypeError, ValueError):
        s = 1.0 if d.get("sufficient") else 0.0
    if d.get("sufficient") is False:
        s = min(s, 0.5)
    return min(max(s, 0.0), 1.0)


def b3_prob(env, s, conf) -> float:
    p = env.calib.get("b3", {"w": [2.0, 2.0], "b": -2.0})
    return sigmoid(p["w"][0] * s + p["w"][1] * conf + p["b"])


def run_B3(env, q):
    c = Cost()
    ps, _, a, conf = _b2_core(env, q, c)
    s = suff_score(env, q, ps, c)
    p = b3_prob(env, s, conf)
    theta = env.calib.get("b3", {}).get("theta", 0.5)
    final = a if p >= theta else "unknown"
    return out("B3", final, conf, c, candidate=a, score=p, s=s, p=p)


def run_B4(env, q):
    c = Cost()
    ps, _ = retrieve(env, q)
    r = _ask(env, P.astute_internal(q.question), c, "astute_internal", max_tokens=320)
    internal = [str(x) for x in (r.data or {}).get("passages", []) if str(x).strip()][:1]
    a, conf = _parse_answer(_ask(env, P.astute_answer(q.question, ps, internal), c, "answer"))
    return out("B4", a, conf, c)


def run_B5(env, q):
    c = Cost()
    ps, _ = retrieve(env, q)
    r = _ask(env, P.crag_eval(q.question, ps), c, "crag_eval", max_tokens=96)
    sc = (r.data or {}).get("scores") or []
    try:
        sc = [float(x) for x in sc][: len(ps)]
    except (TypeError, ValueError):
        sc = []
    sc += [0.5] * (len(ps) - len(sc))
    up, lo = env.cfg["crag"]["upper"], env.cfg["crag"]["lower"]
    keep = [p for p, s in zip(ps, sc) if s >= lo]
    if sc and max(sc) >= up:
        action = "correct"
        prompt = P.answer(q.question, keep or ps[:1])
    elif not sc or max(sc) < lo:
        action = "incorrect"
        prompt = P.answer_closed_book(q.question)
    else:
        action = "ambiguous"
        prompt = P.crag_answer_ambiguous(q.question, keep or ps)
    a, conf = _parse_answer(_ask(env, prompt, c, "answer"))
    return out("B5", a, conf, c, action=action)


def run_B6(env, q):
    c = Cost()
    ps, _ = retrieve(env, q)
    cs = okf_lookup(env, q)
    a, conf = _parse_answer(_ask(env, P.answer_with_okf(q.question, ps, [x.as_passage() for x in cs]), c, "answer"))
    return out("B6", a, conf, c, concepts=[x.title for x in cs])


# --------------------------------------------------------------------------- DR-RAG
FEATS = {"full": ["t", "c", "s"], "no_track": ["c", "s"], "no_channel": ["t", "s"], "no_suff": ["t", "c"],
         "threshold_only": ["t", "c", "s"]}


def risk(params, sig, variant) -> float:
    f = {"t": 1 - sig["a_t"], "c": 1 - sig["a_c"], "s": 1 - sig["s"]}
    return sigmoid(sum(w * f[k] for w, k in zip(params["w"], FEATS[variant])) + params["b"])


def drrag_base(env, q, c, use_okf=True) -> dict:
    """Signals for the first pass. Prompts match B2 and B3, so cached answers are shared."""
    ps, res, a, conf = _b2_core(env, q, c)
    s = suff_score(env, q, ps, c)
    sig = {"ans": a, "conf": conf, "s": s, "a_c": channel_agreement(res), "retrieved": [p["id"] for p in ps]}
    if use_okf:
        cs = okf_lookup(env, q)
        sig["concepts"] = [x.title for x in cs]
        sig["okf_ok"] = bool(cs) and all(x.healthy(env.cfg["okf"]["now"]) for x in cs)
        sig["okf_verified"] = bool(cs) and bool(cs[0].verified)   # trust tier of the most relevant concept
        if cs:
            oa, oc = _parse_answer(_ask(env, P.answer_okf(q.question, [x.as_passage() for x in cs]), c, "answer_okf"))
        else:
            oa, oc = "unknown", 0.0
        sig["okf_ans"], sig["okf_conf"] = oa, oc
        at, n = answers_agree(q.question, a, oa, env.aux)
        c.calls += n
        sig["a_t"] = at
    else:
        sig.update(okf_ok=False, okf_ans="unknown", a_t=0.5, concepts=[])
    return sig


def drrag_reretrieve(env, q, base, c, use_okf=True) -> dict:
    r = _ask(env, P.rewrite(q.question), c, "rewrite", max_tokens=96)
    query = (r.data or {}).get("query") or q.question
    ps, res = retrieve(env, q, query=str(query), k_final=env.cfg["retrieval"]["k_rewrite"])
    a, conf = _parse_answer(_ask(env, P.answer(q.question, ps), c, "answer"))
    s = suff_score(env, q, ps, c)
    sig = {"ans": a, "conf": conf, "s": s, "a_c": channel_agreement(res)}
    if use_okf:
        at, n = answers_agree(q.question, a, base["okf_ans"], env.aux)
        c.calls += n
        sig["a_t"] = at
    else:
        sig["a_t"] = 0.5
    return sig


def rgdp(params, base, get_rr, variant="full") -> tuple[str, str, float, str]:
    """Risk-gated degradation policy. Returns (final answer, action, final risk, candidate)."""
    t1, t2 = params["tau1"], params["tau2"]
    use_okf = variant != "no_track"
    r = risk(params, base, variant)
    if variant == "threshold_only":
        return (base["ans"], "answer", r, base["ans"]) if r < t2 else ("unknown", "decline", r, base["ans"])
    if r < t1:
        if is_abstain(base["ans"]) and use_okf and base.get("okf_ok") and not is_abstain(base["okf_ans"]):
            return base["okf_ans"], "answer_okf", r, base["okf_ans"]
        return base["ans"], "answer", r, base["ans"]
    if r >= t2:
        return "unknown", "decline", r, base["ans"]
    rr = get_rr()
    r2 = risk(params, rr, variant)
    if r2 < t1:
        return rr["ans"], "reretrieve", r2, rr["ans"]
    if r2 < t2:
        # health of each track: OKF uses its v0.2 trust tier (verified > unverified), the corpus its sufficiency
        okf_h = 0.0
        if use_okf and base.get("okf_ok") and not is_abstain(base["okf_ans"]):
            okf_h = 1.0 if base.get("okf_verified") else params.get("unverified_trust", 0.6)
        cor_h = rr["s"] if not is_abstain(rr["ans"]) else 0.0
        if max(okf_h, cor_h) >= 0.5:
            if okf_h > cor_h:
                return base["okf_ans"], "healthier_okf", r2, base["okf_ans"]
            return rr["ans"], "healthier_corpus", r2, rr["ans"]
    return "unknown", "decline", r2, rr["ans"]


def run_DRRAG(env, q, variant="full"):
    c = Cost()
    use_okf = variant != "no_track"
    base = drrag_base(env, q, c, use_okf)
    params = env.calib.get("drrag", {}).get(variant) or {"w": [2.0] * len(FEATS[variant]), "b": -2.5,
                                                         "tau1": 0.35, "tau2": 0.75}
    holder = {}

    def get_rr():
        if "rr" not in holder:
            holder["rr"] = drrag_reretrieve(env, q, base, c, use_okf)
        return holder["rr"]

    final, action, r, cand = rgdp(params, base, get_rr, variant)
    name = "DRRAG" if variant == "full" else f"DRRAG-{variant}"
    sig = {k: base.get(k) for k in ["s", "a_c", "a_t", "okf_ok", "okf_verified", "okf_ans", "concepts", "retrieved"]}
    sig.update(gen_conf=base["conf"], action=action, r=r, rr=holder.get("rr", {}).get("ans"))
    return out(name, final, base["conf"], c, candidate=cand, score=1 - r, **sig)


RUNNERS = {"B1": run_B1, "B2": run_B2, "B3": run_B3, "B4": run_B4, "B5": run_B5, "B6": run_B6, "DRRAG": run_DRRAG}


def run_system(env, q, name):
    if name.startswith("DRRAG-"):
        return run_DRRAG(env, q, name.split("-", 1)[1])
    return RUNNERS[name](env, q)
