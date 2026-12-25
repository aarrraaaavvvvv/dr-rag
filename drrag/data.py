"""Questions and corpus: HotpotQA (distractor), MuSiQue (answerable), or a synthetic offline set."""
from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import asdict, dataclass, field


@dataclass
class Doc:
    doc_id: str
    title: str
    text: str


@dataclass
class Question:
    qid: str
    dataset: str
    question: str
    answer: str
    aliases: list[str]
    support: list[str]          # supporting doc ids
    pool: list[str]             # all doc ids that came with the question (support + distractors)
    split: str = "eval"         # eval | val


def doc_id(title: str, text: str) -> str:
    return "d" + hashlib.sha1((title + "\n" + text).encode()).hexdigest()[:12]


def _add(corpus: dict, title: str, text: str) -> str:
    i = doc_id(title, text)
    corpus.setdefault(i, Doc(i, title, text))
    return i


def load_hotpot(cfg, n: int, seed: int, corpus: dict) -> list[Question]:
    from datasets import load_dataset

    name = cfg["data"].get("hotpot_hf", "hotpotqa/hotpot_qa")
    ds = load_dataset(name, "distractor", split="validation")
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    out = []
    for i in idx[:n]:
        ex = ds[i]
        titles = ex["context"]["title"]
        sents = ex["context"]["sentences"]
        sup_titles = set(ex["supporting_facts"]["title"])
        pool, sup = [], []
        for t, ss in zip(titles, sents):
            d = _add(corpus, t, "".join(ss).strip())
            pool.append(d)
            if t in sup_titles:
                sup.append(d)
        out.append(Question(f"hp_{ex['id']}", "hotpotqa", ex["question"], ex["answer"], [ex["answer"]], sup, pool))
    return out


def load_musique(cfg, n: int, seed: int, corpus: dict) -> list[Question]:
    from datasets import load_dataset

    name = cfg["data"].get("musique_hf", "bdsaglam/musique")
    ds = load_dataset(name, split="validation")
    idx = [i for i in range(len(ds)) if ds[i].get("answerable", True)]
    random.Random(seed).shuffle(idx)
    out = []
    for i in idx[:n]:
        ex = ds[i]
        pool, sup = [], []
        for p in ex["paragraphs"]:
            d = _add(corpus, p["title"], p["paragraph_text"].strip())
            pool.append(d)
            if p.get("is_supporting"):
                sup.append(d)
        al = [ex["answer"]] + list(ex.get("answer_aliases") or [])
        out.append(Question(f"mu_{ex['id']}", "musique", ex["question"], ex["answer"], al, sup, pool))
    return out


# --- synthetic offline world ----------------------------------------------------
_RELS = ["capital", "founder", "currency", "population", "anthem", "river"]
_SYL = ["ka", "lo", "mi", "ra", "tu", "ve", "zo", "pe", "su", "ni", "da", "go"]


def _name(rng):
    return "".join(rng.choice(_SYL) for _ in range(3)).capitalize()


def load_synthetic(n: int, seed: int, corpus: dict) -> list[Question]:
    rng = random.Random(seed)
    ents = list(dict.fromkeys(_name(rng) for _ in range(n * 3)))[: n + 40]
    facts = {}
    for e in ents:
        for r in rng.sample(_RELS, 3):
            v = str(rng.randint(1000, 99999)) if r == "population" else _name(rng)
            facts[(e, r)] = v
    ent_docs = {}
    for e in ents:
        sents = [f"The {r} of {e} is {v}." for (ee, r), v in facts.items() if ee == e]
        ent_docs[e] = _add(corpus, e, f"{e} is a place in the synthetic world. " + " ".join(sents))
    out = []
    keys = list(facts)
    rng.shuffle(keys)
    for k, (e, r) in enumerate(keys[:n]):
        others = rng.sample([x for x in ents if x != e], 4)
        pool = [ent_docs[e]] + [ent_docs[o] for o in others]
        out.append(Question(f"sy_{k}", "synthetic", f"What is the {r} of {e}?", facts[(e, r)], [facts[(e, r)]],
                            [ent_docs[e]], pool))
    return out


# --- build / save / load ----------------------------------------------------------
def prepare(cfg) -> None:
    dc = cfg["data"]
    seed = cfg["seed"]
    corpus: dict[str, Doc] = {}
    qs: list[Question] = []
    n_eval, n_val = dc["n_eval_per_dataset"], dc["n_val_per_dataset"]
    for name in dc["datasets"]:
        n = n_eval + n_val
        if name == "hotpotqa":
            got = load_hotpot(cfg, n, seed, corpus)
        elif name == "musique":
            got = load_musique(cfg, n, seed, corpus)
        elif name == "synthetic":
            got = load_synthetic(n, seed, corpus)
        else:
            raise ValueError(name)
        for i, q in enumerate(got):
            q.split = "val" if i >= n_eval else "eval"
        qs += got
    out = os.path.join(cfg["run_dir"], "data")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "questions.jsonl"), "w") as f:
        for q in qs:
            f.write(json.dumps(asdict(q)) + "\n")
    with open(os.path.join(out, "corpus.jsonl"), "w") as f:
        for d in corpus.values():
            f.write(json.dumps(asdict(d)) + "\n")
    print(f"prepared {len(qs)} questions ({sum(q.split == 'eval' for q in qs)} eval) and {len(corpus)} docs")


def load(cfg) -> tuple[list[Question], dict[str, Doc]]:
    d = os.path.join(cfg["run_dir"], "data")
    qs = [Question(**json.loads(l)) for l in open(os.path.join(d, "questions.jsonl"))]
    corpus = {}
    for l in open(os.path.join(d, "corpus.jsonl")):
        x = Doc(**json.loads(l))
        corpus[x.doc_id] = x
    return qs, corpus
