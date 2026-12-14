from __future__ import annotations

import json
import os
import random
import re
import time
from typing import Any, Callable

from google import genai
from google.genai import types

from . import config

Backend = Callable[[str, str, int], str]
_backend: Backend | None = None


def set_backend(fn: Backend | None) -> None:
    global _backend
    _backend = fn


def _classify_error(err: Exception) -> tuple[bool, bool]:
    """回傳 (是否可重試, 是否為每日額度耗盡型 429)。"""
    msg = f"{type(err).__name__}: {err}"
    lower = msg.lower()
    code = getattr(err, "code", None) or getattr(err, "status_code", None)

    is_429 = code == 429 or "429" in msg or "RESOURCE_EXHAUSTED" in msg
    if is_429:
        daily_exhausted = any(
            tok in lower for tok in ("per day", "per_day", "daily", "quota")
        )
        return (not daily_exhausted), daily_exhausted

    is_transient = code in (500, 503, 504) or any(
        tok in msg
        for tok in (
            "503",
            "UNAVAILABLE",
            "500",
            "INTERNAL",
            "504",
            "timeout",
            "Timeout",
            "DEADLINE_EXCEEDED",
            "ReadTimeout",
            "read operation timed out",
        )
    )
    return is_transient, False


def _is_retryable_error(err: Exception) -> bool:
    retryable, _ = _classify_error(err)
    return retryable


def _build_client(api_key: str, timeout_sec: float) -> genai.Client:
    timeout_ms = max(10_000, int(timeout_sec * 1000))
    try:
        http_opts = types.HttpOptions(timeout=timeout_ms)
        return genai.Client(api_key=api_key, http_options=http_opts)
    except Exception:
        return genai.Client(api_key=api_key)


def complete(
    system: str,
    user: str,
    max_tokens: int = 8192,
    retries: int = 3,
    timeout_sec: float = 120.0,
) -> str:
    if _backend is not None:
        return _backend(system, user, max_tokens)

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY 未設定或為空值")

    client = _build_client(api_key, timeout_sec)
    models = [config.MODEL]
    fallback = getattr(config, "FALLBACK_MODEL", "").strip()
    if fallback and fallback not in models:
        models.append(fallback)

    last_err: Exception | None = None
    for m_idx, model_name in enumerate(models):
        for attempt in range(retries + 1):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=user,
                    config=types.GenerateContentConfig(
                        system_instruction=system,
                        max_output_tokens=max_tokens,
                    ),
                )
                return resp.text or ""
            except Exception as e:
                last_err = e
                retryable, daily_exhausted = _classify_error(e)
                if daily_exhausted:
                    print(
                        f"  [額度耗盡] 模型 {model_name} 疑似達每日額度上限（429），停止同模型重試。",
                        flush=True,
                    )
                elif retryable and attempt < retries:
                    wait = 2 * (2 ** attempt) + random.uniform(0.1, 0.8)
                    print(
                        f"  [重試] 模型 {model_name} 暫時性錯誤（第 {attempt + 1}/{retries} 次），{wait:.1f}s 後重試...",
                        flush=True,
                    )
                    time.sleep(wait)
                    continue

                if m_idx < len(models) - 1:
                    print(
                        f"  [切換] 模型 {model_name} 失敗，改用備用模型 {models[m_idx + 1]}...",
                        flush=True,
                    )
                break
    raise last_err  # type: ignore[misc]


def _escape_newlines_in_strings(raw: str) -> str:
    """修復 JSON 字串值內部未跳脫的換行符號。"""
    out: list[str] = []
    in_str = False
    escaped = False
    for ch in raw:
        if escaped:
            out.append(ch)
            escaped = False
            continue
        if ch == "\\":
            out.append(ch)
            escaped = True
            continue
        if ch == '"':
            in_str = not in_str
            out.append(ch)
            continue
        if in_str and ch in ("\n", "\r"):
            if ch == "\n":
                out.append("\\n")
            continue
        out.append(ch)
    return "".join(out)


def _try_loads(candidate: str) -> Any:
    for variant in (candidate, _escape_newlines_in_strings(candidate)):
        try:
            return json.loads(variant)
        except json.JSONDecodeError:
            continue
    return None


def extract_json(text: str) -> Any:
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s*```$", "", t)

    parsed = _try_loads(t)
    if parsed is not None:
        return parsed

    spans: list[tuple[int, int]] = []
    for o, c in (("[", "]"), ("{", "}")):
        i, j = t.find(o), t.rfind(c)
        if i != -1 and j > i:
            spans.append((i, j))

    for i, j in sorted(spans, key=lambda x: x[1] - x[0], reverse=True):
        parsed = _try_loads(t[i : j + 1])
        if parsed is not None:
            return parsed

    raise ValueError("模型回覆不是有效 JSON")


def extract_json_list(text: str) -> list[Any]:
    """將模型回覆解析並正規化為 list；若外層為包著陣列的 dict，會自動取出。"""
    data = extract_json(text)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("questions", "items", "data", "problems", "quiz"):
            val = data.get(key)
            if isinstance(val, list):
                return val
        for val in data.values():
            if isinstance(val, list):
                return val
        if "question" in data:
            return [data]
    raise ValueError("模型應回傳 JSON 陣列")


def complete_json(
    system: str,
    user: str,
    max_tokens: int = 12000,
    retries: int = 2,
    expect_list: bool = False,
) -> Any:
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            raw = complete(system, user, max_tokens=max_tokens)
            return extract_json_list(raw) if expect_list else extract_json(raw)
        except (ValueError, json.JSONDecodeError) as e:
            last = e
            if attempt < retries:
                print(
                    f"  [重試] JSON 解析失敗（第 {attempt + 1}/{retries} 次）：{e}，重新生成...",
                    flush=True,
                )
                time.sleep(1.5)
                continue
    raise last  # type: ignore[misc]
