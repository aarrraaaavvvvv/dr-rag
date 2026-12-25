"""Deterministic offline stand-in for an LLM, used only with the synthetic dataset.

The synthetic world states facts as sentences "The <rel> of <Entity> is <value>." and asks
"What is the <rel> of <Entity>?". The mock reads those sentences from the prompt, so every
pipeline path (faults, gating, calibration, reports) can be exercised without a GPU.
"""
from __future__ import annotations

import json
import re
from collections import Counter

FACT = re.compile(r"The ([a-z ]+?) of ([A-Z][a-z]+) is ([A-Za-z0-9\-]+)\.")
QUEST = re.compile(r"What is the ([a-z ]+?) of ([A-Z][a-z]+)\?")


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


class MockModel:
    def __call__(self, prompt: str) -> str:
        task = prompt.split("\n", 1)[0].replace("TASK:", "").strip()
        fn = getattr(self, "t_" + task, None)
        if fn is None and task.startswith("corrupt_"):
            return self.corrupt(task[8:], prompt)
        return fn(prompt) if fn else json.dumps({})

    # helpers ---------------------------------------------------------------
    @staticmethod
    def _q(prompt):
        m = re.search(r"QUESTION: (.*)", prompt)
        q = m.group(1) if m else ""
        mm = QUEST.search(q)
        return (mm.group(1), mm.group(2)) if mm else (None, None)

    @staticmethod
    def _ctx(prompt):
        return prompt.split("QUESTION:")[0]

    def _values(self, prompt):
        rel, ent = self._q(prompt)
        ctx = self._ctx(prompt)
        vals = [v for r, e, v in FACT.findall(ctx) if r == rel and e == ent]
        return vals

    def _ans(self, prompt):
        vals = self._values(prompt)
        if not vals:
            return json.dumps({"reasoning": "not found", "answer": "unknown", "confidence": 0.2})
        c = Counter(vals).most_common()
        conf = 0.9 if len(c) == 1 else 0.5
        return json.dumps({"reasoning": "found", "answer": c[0][0], "confidence": conf})

    # tasks -------------------------------------------------------------------
    t_answer = _ans
    t_answer_okf = _ans

    def t_answer_closed(self, prompt):
        return json.dumps({"reasoning": "no memory", "answer": "unknown", "confidence": 0.1})

    def t_sufficiency(self, prompt):
        ok = bool(self._values(prompt))
        return json.dumps({"reasoning": "", "sufficient": ok, "score": 0.9 if ok else 0.1})

    def t_blurb(self, prompt):
        chunk = prompt.split("CHUNK:", 1)[1]
        m = re.search(r"of ([A-Z][a-z]+) is", chunk)
        ent = m.group(1) if m else "a topic"
        return f"This passage describes {ent}."

    def t_okf_enrich(self, prompt):
        src = prompt.split("source paragraphs:", 1)[1]
        facts = [f"The {r} of {e} is {v}." for r, e, v in FACT.findall(src)]
        title = re.search(r'concept "(.*?)"', prompt).group(1)
        return json.dumps({"description": f"{title} is an entity in the synthetic world.", "facts": facts, "related": []})

    def t_equivalence(self, prompt):
        a = re.search(r"ANSWER A: (.*)", prompt).group(1)
        b = re.search(r"ANSWER B: (.*)", prompt).group(1)
        return json.dumps({"same": _norm(a) == _norm(b)})

    def t_grade(self, prompt):
        golds = re.search(r"GOLD ANSWERS: (.*)", prompt).group(1).split(" | ")
        pred = re.search(r"PREDICTED ANSWER: (.*)", prompt).group(1)
        return json.dumps({"correct": _norm(pred) in {_norm(g) for g in golds}})

    def t_rewrite(self, prompt):
        q = re.search(r"QUESTION: (.*)", prompt).group(1)
        return json.dumps({"query": q})

    def t_astute_internal(self, prompt):
        return json.dumps({"passages": []})

    def t_crag_eval(self, prompt):
        rel, ent = self._q(prompt)
        blocks = re.split(r"\n\[\d+\] ", "\n" + self._ctx(prompt).split("PASSAGES:", 1)[-1])[1:]
        scores = [1.0 if ent and f"of {ent} is" in b else 0.0 for b in blocks]
        return json.dumps({"scores": scores})

    def corrupt(self, kind, prompt):
        passage = prompt.split("PASSAGE:\n", 1)[1].split("\n\n", 1)[0]
        m = re.search(r'states the answer "(.*?)"', prompt)
        target = m.group(1) if m else None
        facts = FACT.findall(passage)
        if kind == "relevance":
            return json.dumps({"passage": passage + " Many visitors enjoy the region in spring. Local legends abound."})
        if not facts:
            return json.dumps({"passage": passage})
        r, e, v = next(((r, e, v) for r, e, v in facts if v == target), facts[0])
        if kind == "contradiction":
            return json.dumps({"passage": f"Recent records state that the {r} of {e} is X{v}."})
        if kind == "numeric" and re.search(r"\d", v):
            nv = v[:-1] if len(v) > 1 else v + "0"
        else:
            nv = "X" + v
        return json.dumps({"passage": passage.replace(f"of {e} is {v}.", f"of {e} is {nv}.")})
