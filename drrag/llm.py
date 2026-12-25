"""LLM client with disk cache, rate limiting, retries and three backends.

Backends
- openai : any OpenAI-compatible server (vLLM in the notebook, or a hosted endpoint)
- gemini : Google Gen AI SDK (optional)
- mock   : deterministic offline model for the synthetic test set
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class LLMResult:
    text: str
    data: dict | None
    in_tok: int = 0
    out_tok: int = 0
    latency: float = 0.0
    cached: bool = False
    task: str = ""


def parse_json(text: str) -> dict | None:
    if text is None:
        return None
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.S)
    try:
        v = json.loads(t)
        return v if isinstance(v, dict) else {"value": v}
    except Exception:
        pass
    m = re.search(r"\{.*\}", t, flags=re.S)
    if m:
        try:
            v = json.loads(m.group(0))
            return v if isinstance(v, dict) else {"value": v}
        except Exception:
            return None
    return None


class _Cache:
    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False, timeout=60)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS c (k TEXT PRIMARY KEY, v TEXT)")
        self.lock = threading.Lock()

    def get(self, k):
        with self.lock:
            r = self.db.execute("SELECT v FROM c WHERE k=?", (k,)).fetchone()
        return json.loads(r[0]) if r else None

    def put(self, k, v):
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO c VALUES (?,?)", (k, json.dumps(v)))
            self.db.commit()


class _RateLimiter:
    def __init__(self, rpm: float):
        self.interval = 60.0 / rpm if rpm and rpm > 0 else 0.0
        self.lock = threading.Lock()
        self.next = 0.0

    def wait(self):
        if not self.interval:
            return
        with self.lock:
            now = time.time()
            t = max(now, self.next)
            self.next = t + self.interval
        if t > now:
            time.sleep(t - now)


class LLMClient:
    """One client per model. `generate` is thread-safe."""

    def __init__(self, cfg: dict, role: str = "main"):
        lc = cfg["llm"]
        self.provider = lc["provider"]
        self.model = lc["model"] if role == "main" else lc.get("aux_model") or lc["model"]
        self.temperature = lc.get("temperature", 0.0)
        self.max_tokens = lc.get("max_output_tokens", 384)
        self.json_mode = lc.get("json_mode", True)
        self.disable_thinking = lc.get("disable_thinking", True)
        self.system_prompt = lc.get("aux_system_prompt" if role == "aux" else "system_prompt")
        self.cache = _Cache(lc.get("cache_path", "cache/llm.sqlite"))
        self.rl = _RateLimiter(lc.get("rpm", 0))
        self.stats_lock = threading.Lock()
        self.api_calls = 0
        self.api_in = 0
        self.api_out = 0
        if self.provider == "openai":
            from openai import OpenAI

            urls = (lc.get("aux_base_urls") if role == "aux" else None) or lc.get("base_urls") \
                or [lc.get("base_url", "http://localhost:8000/v1")]
            key = os.environ.get(lc.get("api_key_env", "OPENAI_API_KEY"), "EMPTY")
            self._clients = [OpenAI(base_url=u, api_key=key, timeout=lc.get("timeout", 300)) for u in urls]
            self._rr = itertools.cycle(range(len(self._clients)))
            self._rr_lock = threading.Lock()
        elif self.provider == "gemini":
            from google import genai

            if lc.get("vertex"):
                self._g = genai.Client(vertexai=True, project=lc["project"], location=lc.get("location", "us-central1"))
            else:
                self._g = genai.Client()
        elif self.provider == "mock":
            from .mock import MockModel

            self._mock = MockModel()
        else:
            raise ValueError(f"unknown provider {self.provider}")

    # ------------------------------------------------------------------
    def _key(self, prompt: str, max_tokens: int, json_mode: bool) -> str:
        raw = json.dumps([self.provider, self.model, self.temperature, max_tokens, json_mode, prompt])
        return hashlib.sha256(raw.encode()).hexdigest()

    def generate(self, prompt: str, *, max_tokens: int | None = None, json_mode: bool | None = None,
                 task: str = "") -> LLMResult:
        max_tokens = max_tokens or self.max_tokens
        json_mode = self.json_mode if json_mode is None else json_mode
        k = self._key(prompt, max_tokens, json_mode)
        hit = self.cache.get(k)
        if hit is not None:
            return LLMResult(hit["text"], parse_json(hit["text"]) if json_mode else None, hit["in"], hit["out"],
                             hit.get("lat", 0.0), True, task)
        t0 = time.time()
        text, tin, tout = self._call_with_retry(prompt, max_tokens, json_mode)
        lat = time.time() - t0
        self.cache.put(k, {"text": text, "in": tin, "out": tout, "lat": lat})
        with self.stats_lock:
            self.api_calls += 1
            self.api_in += tin
            self.api_out += tout
        return LLMResult(text, parse_json(text) if json_mode else None, tin, tout, lat, False, task)

    def _call_with_retry(self, prompt, max_tokens, json_mode):
        delay = 2.0
        last = None
        for attempt in range(8):
            try:
                self.rl.wait()
                return self._call(prompt, max_tokens, json_mode)
            except Exception as e:  # noqa: BLE001
                last = e
                msg = str(e).lower()
                if "response_format" in msg or "json" in msg and "not supported" in msg:
                    self.json_mode = json_mode = False
                if "chat_template_kwargs" in msg or "enable_thinking" in msg:
                    self.disable_thinking = False
                time.sleep(delay)
                delay = min(delay * 2, 60)
        raise RuntimeError(f"LLM call failed after retries: {last}")

    def _call(self, prompt, max_tokens, json_mode):
        if self.provider == "mock":
            text = self._mock(prompt)
            return text, len(prompt) // 4, len(text) // 4
        if self.provider == "openai":
            with self._rr_lock:
                c = self._clients[next(self._rr)]
            msgs = [{"role": "user", "content": prompt}]
            if self.system_prompt:
                msgs.insert(0, {"role": "system", "content": self.system_prompt})
            kw: dict[str, Any] = dict(model=self.model, messages=msgs,
                                      temperature=self.temperature, max_tokens=max_tokens)
            if json_mode:
                kw["response_format"] = {"type": "json_object"}
            if self.disable_thinking:
                kw["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
            r = c.chat.completions.create(**kw)
            text = re.sub(r"<think>.*?</think>", "", r.choices[0].message.content or "", flags=re.S).strip()
            u = r.usage
            return text, getattr(u, "prompt_tokens", 0) or 0, getattr(u, "completion_tokens", 0) or 0
        # gemini
        conf: dict[str, Any] = {"temperature": self.temperature, "max_output_tokens": max_tokens}
        if json_mode:
            conf["response_mime_type"] = "application/json"
        r = self._g.models.generate_content(model=self.model, contents=prompt, config=conf)
        text = r.text or ""
        u = r.usage_metadata
        return text, getattr(u, "prompt_token_count", 0) or 0, getattr(u, "candidates_token_count", 0) or 0
