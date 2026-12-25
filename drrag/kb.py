"""Knowledge-base build: Contextual Retrieval blurbs and the OKF bundle.

OKF concept files follow the Open Knowledge Format v0.2 shape: one markdown file per concept with YAML
frontmatter (type, title, description, sources, generated, verified, timestamp, status, stale_after).
"""
from __future__ import annotations

import json
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone

import yaml
from tqdm import tqdm

from . import prompts as P


@dataclass
class Concept:
    title: str
    description: str
    facts: list[str]
    sources: list[str]
    generated: str = ""
    verified: bool = False
    timestamp: str = "2026-11-01T00:00:00Z"
    status: str = "current"
    stale_after: str = "2027-05-01T00:00:00Z"
    type: str = "Wikipedia Entity"
    related: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return self.description + "\n" + "\n".join("- " + f for f in self.facts)

    def as_passage(self) -> dict:
        return {"title": self.title, "text": self.text}

    def to_markdown(self) -> str:
        fm = {k: getattr(self, k) for k in ["type", "title", "description", "sources", "generated", "verified",
                                              "timestamp", "status", "stale_after"]}
        body = "# Facts\n\n" + "\n".join("- " + f for f in self.facts)
        if self.related:
            body += "\n\n# Related\n\n" + "\n".join("- " + r for r in self.related)
        return "---\n" + yaml.safe_dump(fm, sort_keys=False, allow_unicode=True) + "---\n\n" + body + "\n"

    def healthy(self, now: str) -> bool:
        return self.status == "current" and _ts(self.stale_after) > _ts(now)


def _ts(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")[:80] or "concept"


def _pmap(fn, items, workers, desc):
    with ThreadPoolExecutor(workers) as ex:
        return list(tqdm(ex.map(fn, items), total=len(items), desc=desc, leave=False))


def build_blurbs(cfg, corpus, llm) -> dict[str, str]:
    by_title: dict[str, list] = {}
    for d in corpus.values():
        by_title.setdefault(d.title, []).append(d)

    def one(d):
        doc_text = "\n\n".join(x.text for x in by_title[d.title])[:3000]
        r = llm.generate(P.blurb(d.title, doc_text, d.text), json_mode=False, max_tokens=96, task="blurb")
        return d.doc_id, r.text.strip()

    out = dict(_pmap(one, list(corpus.values()), cfg["llm"]["workers"], "blurbs"))
    return out


def blurb_for(llm, title, doc_text, chunk) -> str:
    return llm.generate(P.blurb(title, doc_text[:3000], chunk), json_mode=False, max_tokens=96, task="blurb").text.strip()


def build_okf(cfg, questions, corpus, llm) -> dict[str, Concept]:
    oc = cfg["okf"]
    rng = random.Random(cfg["seed"] + 7)
    by_title: dict[str, list] = {}
    for d in corpus.values():
        by_title.setdefault(d.title, []).append(d)
    sup_titles = sorted({corpus[i].title for q in questions for i in q.support})
    other = sorted(set(by_title) - set(sup_titles))
    chosen = [t for t in sup_titles if rng.random() < oc["coverage_supporting"]]
    chosen += [t for t in other if rng.random() < oc["coverage_other"]]
    base = _ts(oc.get("created", "2026-11-01T00:00:00Z"))
    stale_days = oc.get("stale_after_days", 180)
    model = llm.model

    def one(t):
        docs = by_title[t]
        r = llm.generate(P.okf_enrich(t, [d.text for d in docs]), max_tokens=512, task="okf_enrich")
        d = r.data or {}
        facts = [str(x) for x in d.get("facts", []) if str(x).strip()] or [docs[0].text[:400]]
        return Concept(title=t, description=str(d.get("description", t)), facts=facts,
                       sources=[x.doc_id for x in docs], generated=model,
                       verified=rng.random() < oc.get("verified_share", 0.5),
                       timestamp=iso(base), stale_after=iso(base + timedelta(days=stale_days)),
                       related=[str(x) for x in d.get("related", [])][:8])

    # verified flags drawn before threading so they are reproducible
    flags = {t: random.Random(f"{cfg['seed']}-{t}").random() < oc.get("verified_share", 0.5) for t in chosen}
    concepts = {c.title: c for c in _pmap(one, chosen, cfg["llm"]["workers"], "okf")}
    for t, c in concepts.items():
        c.verified = flags[t]
    return concepts


def save_kb(cfg, blurbs, concepts):
    d = os.path.join(cfg["run_dir"], "kb")
    os.makedirs(os.path.join(d, "okf"), exist_ok=True)
    json.dump(blurbs, open(os.path.join(d, "blurbs.json"), "w"))
    json.dump({t: asdict(c) for t, c in concepts.items()}, open(os.path.join(d, "okf.json"), "w"))
    for c in concepts.values():
        open(os.path.join(d, "okf", slug(c.title) + ".md"), "w").write(c.to_markdown())


def load_kb(cfg):
    d = os.path.join(cfg["run_dir"], "kb")
    blurbs = json.load(open(os.path.join(d, "blurbs.json")))
    concepts = {t: Concept(**c) for t, c in json.load(open(os.path.join(d, "okf.json"))).items()}
    return blurbs, concepts
