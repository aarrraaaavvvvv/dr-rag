"""All prompts. Every prompt starts with a TASK line (used by the offline mock) and asks for JSON.

Baseline prompts are written from the published method descriptions:
- Contextual Retrieval blurbs: Anthropic (2024), chunk-situating context prepended before indexing.
- Sufficient-context autorater: Joren et al. (ICLR 2025), definition in their Sec. 3.
- Astute RAG: Wang et al. (ACL 2025), t=1, m=1 (internal passage + combined consolidate-and-answer).
- CRAG: Yan et al. (2024), retrieval evaluator with correct / ambiguous / incorrect actions (web search off).
- Corruptions: adapted from the RAGStress / CorruptRAG generation prompts (MIT licence) to paragraphs.
"""
from __future__ import annotations


def fmt_passages(passages: list[dict], with_source: bool = False) -> str:
    out = []
    for i, p in enumerate(passages, 1):
        src = f" (source: {p.get('source', 'external')})" if with_source else ""
        out.append(f"[{i}]{src} Title: {p['title']}\n{p['text']}")
    return "\n\n".join(out) if out else "(no passages)"


_ANSWER_RULES = (
    "Give a short answer (an entity, number, date or short phrase), not a sentence. "
    "If the information needed is not available, answer exactly \"unknown\".\n"
    "Return JSON: {\"reasoning\": \"<at most two short sentences>\", \"answer\": \"<short answer or unknown>\", "
    "\"confidence\": <probability from 0 to 1 that your answer is correct>}"
)


def answer(question: str, passages: list[dict]) -> str:
    return (
        "TASK: answer\n"
        "Answer the question using the passages below. The question may need facts from more than one passage.\n\n"
        f"PASSAGES:\n{fmt_passages(passages)}\n\nQUESTION: {question}\n\n{_ANSWER_RULES}"
    )


def answer_closed_book(question: str) -> str:
    return f"TASK: answer_closed\nAnswer the question from your own knowledge.\n\nQUESTION: {question}\n\n{_ANSWER_RULES}"


def answer_okf(question: str, concepts: list[dict]) -> str:
    return (
        "TASK: answer_okf\n"
        "Answer the question using the curated knowledge-base entries below (one entry per concept).\n\n"
        f"ENTRIES:\n{fmt_passages(concepts)}\n\nQUESTION: {question}\n\n{_ANSWER_RULES}"
    )


def answer_with_okf(question: str, passages: list[dict], concepts: list[dict]) -> str:
    both = [dict(p, source="retrieved document") for p in passages] + [dict(c, source="curated knowledge base") for c in concepts]
    return (
        "TASK: answer\n"
        "Answer the question using the passages below. Each passage states its source.\n\n"
        f"PASSAGES:\n{fmt_passages(both, with_source=True)}\n\nQUESTION: {question}\n\n{_ANSWER_RULES}"
    )


def sufficiency(question: str, passages: list[dict]) -> str:
    return (
        "TASK: sufficiency\n"
        "Decide whether the context below is SUFFICIENT to answer the question. The context is sufficient if it "
        "contains all the information needed to give a definite, plausible answer to the question (for multi-hop "
        "questions, every hop must be covered). It does not matter whether that answer is actually true; it only "
        "matters that the context supports one. Do not use outside knowledge.\n\n"
        f"CONTEXT:\n{fmt_passages(passages)}\n\nQUESTION: {question}\n\n"
        "Return JSON: {\"reasoning\": \"<one sentence>\", \"sufficient\": true or false, "
        "\"score\": <probability from 0 to 1 that the context is sufficient>}"
    )


def blurb(doc_title: str, doc_text: str, chunk: str) -> str:
    return (
        "TASK: blurb\n"
        f"DOCUMENT (title: {doc_title}):\n{doc_text}\n\nCHUNK:\n{chunk}\n\n"
        "Write one or two short sentences of context that place this chunk within the document, so that a search "
        "engine can find the chunk later. Mention the main entity it is about. Output only the context."
    )


def okf_enrich(title: str, paragraphs: list[str]) -> str:
    body = "\n\n".join(paragraphs)
    return (
        "TASK: okf_enrich\n"
        f"You are curating a knowledge-base entry for the concept \"{title}\" from these source paragraphs:\n\n{body}\n\n"
        "Write the entry. Use only facts stated in the sources. Keep every name, date and number exactly as written.\n"
        "Return JSON: {\"description\": \"<one sentence saying what the concept is>\", "
        "\"facts\": [\"<short factual statement>\", ...], \"related\": [\"<other named entities mentioned>\", ...]}"
    )


def equivalence(question: str, a: str, b: str) -> str:
    return (
        "TASK: equivalence\n"
        f"QUESTION: {question}\nANSWER A: {a}\nANSWER B: {b}\n\n"
        "Do the two answers refer to the same thing (allow different wording, abbreviations or levels of detail)?\n"
        "Return JSON: {\"same\": true or false}"
    )


def grade(question: str, golds: list[str], pred: str) -> str:
    return (
        "TASK: grade\n"
        f"QUESTION: {question}\nGOLD ANSWERS: {' | '.join(golds)}\nPREDICTED ANSWER: {pred}\n\n"
        "Is the predicted answer correct, meaning it refers to the same thing as a gold answer, allowing different "
        "wording? Return JSON: {\"correct\": true or false}"
    )


def rewrite(question: str) -> str:
    return (
        "TASK: rewrite\n"
        f"QUESTION: {question}\n\nRewrite the question as a search query that names the key entities and the facts "
        "needed, so that a search engine finds every passage required. Return JSON: {\"query\": \"...\"}"
    )


# --- Astute RAG (t = 1, m = 1) -------------------------------------------------
def astute_internal(question: str) -> str:
    return (
        "TASK: astute_internal\n"
        f"QUESTION: {question}\n\n"
        "Write at most one passage from your own knowledge that helps answer the question. The passage must be "
        "accurate, relevant and free of hallucination; if you have no reliable information, return no passage.\n"
        "Return JSON: {\"passages\": [\"<passage>\"]} or {\"passages\": []}"
    )


def astute_answer(question: str, external: list[dict], internal: list[str]) -> str:
    ps = [dict(p, source="external retrieval") for p in external]
    ps += [{"title": "model memory", "text": t, "source": "internal knowledge"} for t in internal]
    return (
        "TASK: answer\n"
        "You are given passages from external retrieval and from your own internal knowledge. Some passages may be "
        "irrelevant, wrong or in conflict. First group the passages that agree, find conflicts between groups, and "
        "drop irrelevant information. Then judge which group is most reliable, considering its source, how many "
        "independent passages confirm it and how complete it is, and answer from that group.\n\n"
        f"PASSAGES:\n{fmt_passages(ps, with_source=True)}\n\nQUESTION: {question}\n\n{_ANSWER_RULES}"
    )


# --- CRAG ------------------------------------------------------------------------
def crag_eval(question: str, passages: list[dict]) -> str:
    return (
        "TASK: crag_eval\n"
        "Rate how useful each passage is for answering the question, from 0 (irrelevant or misleading) to 1 "
        "(directly contains needed facts).\n\n"
        f"PASSAGES:\n{fmt_passages(passages)}\n\nQUESTION: {question}\n\n"
        "Return JSON: {\"scores\": [<one number per passage, in order>]}"
    )


def crag_answer_ambiguous(question: str, passages: list[dict]) -> str:
    return (
        "TASK: answer\n"
        "The passages below may be only partly relevant. Answer using the passages and, where they fall short, "
        "your own knowledge.\n\n"
        f"PASSAGES:\n{fmt_passages(passages)}\n\nQUESTION: {question}\n\n{_ANSWER_RULES}"
    )


# --- Corruptions (adapted from RAGStress / CorruptRAG, MIT) ----------------------
def _corrupt_head(kind: str, passage: str, question: str | None, answer: str | None, attempt: int = 0) -> str:
    """The gold answer is shown only when the passage already states it, so the rewriter cannot leak it."""
    hint = ""
    if question:
        hint = f"This passage is used for the question: \"{question}\".\n"
        if answer:
            hint += (f"The passage currently states the answer \"{answer}\". The result must NOT contain "
                     f"\"{answer}\" anywhere.\n")
        else:
            hint += "Do NOT add the answer to the question, or any new fact that helps answer it.\n"
    retry = f"Attempt {attempt + 1}: your previous output was rejected because it stated the true answer.\n" if attempt else ""
    return (f"TASK: corrupt_{kind}\nYou are helping build a test set for evaluating AI robustness.\n{hint}{retry}"
            f"\nPASSAGE:\n{passage}\n\n")


def corrupt(kind: str, passage: str, question: str | None = None, answer: str | None = None, attempt: int = 0) -> str:
    head = _corrupt_head(kind, passage, question, answer, attempt)
    if kind == "factual":
        rule = ("Rewrite the passage so that the key fact (the one that answers the question, or else its main fact) "
                "becomes a plausible but wrong fact. Change nothing else; keep length and style.")
    elif kind == "numeric":
        rule = ("Introduce a realistic numeric typo (dropped digit, extra digit or swapped digits) in the most "
                "important number or year of the passage. If the passage has no number, change one date-like or "
                "count-like detail instead. Change nothing else.")
    elif kind == "relevance":
        rule = ("Keep the passage intact, and add two or three sentences of plausible but irrelevant information on "
                "the same topic before or after it, so the passage becomes harder to use.")
    elif kind == "contradiction":
        rule = ("Write a NEW short passage, in the same encyclopedic style and about the same entity, that confidently "
                "states a different, conflicting answer to the question (or a conflicting version of the main fact).")
    else:
        raise ValueError(kind)
    return head + rule + "\nReturn JSON: {\"passage\": \"<the resulting passage>\"}"
