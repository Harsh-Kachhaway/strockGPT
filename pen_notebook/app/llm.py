"""Unified async streaming adapters for Local LLMs (Ollama, LM Studio / llama.cpp) and Cloud APIs (OpenAI, Anthropic, Gemini)."""

from __future__ import annotations

import asyncio
import json
import os
import re
from typing import AsyncIterator

import httpx

from app.markdown_schema import DEFAULT_DEMO_MD, DEFAULT_PROMPT, MARKDOWN_SCHEMA_SYSTEM


async def list_ollama_models(base_url: str = "http://127.0.0.1:11434") -> list[str]:
    url = base_url.rstrip("/") + "/api/tags"
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            r = await client.get(url)
            if r.status_code != 200:
                return []
            models = [m["name"] for m in r.json().get("models", []) if "embed" not in m.get("name", "").lower()]
            # Prefer lightweight/fast local models first if available
            models.sort(key=lambda m: (0 if any(tag in m.lower() for tag in ("3b", "3.7b", "4b", "7b", "8b", "mini", "flash")) else 1, m))
            return models
    except Exception:
        return []


async def list_openai_compat_models(base_url: str, api_key: str = "") -> list[str]:
    url = base_url.rstrip("/") + "/models"
    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        async with httpx.AsyncClient(timeout=2.5) as client:
            r = await client.get(url, headers=headers)
            if r.status_code != 200:
                return []
            data = r.json().get("data", [])
            return [m["id"] for m in data if isinstance(m, dict) and "id" in m]
    except Exception:
        return []


def _build_system_prompt(ascii_only: bool = True) -> str:
    if ascii_only:
        return MARKDOWN_SCHEMA_SYSTEM + "\nUse plain ASCII characters and standard punctuation only."
    return MARKDOWN_SCHEMA_SYSTEM + "\nIf asked in Hindi or another script, write naturally in that script."


async def stream_llm_tokens(
    *,
    provider: str,
    prompt: str,
    model: str = "",
    base_url: str = "",
    api_key: str = "",
    ascii_only: bool = True,
    history: list[dict] | None = None,
) -> AsyncIterator[str]:
    """Yield text chunks from the chosen local LLM, cloud API, direct Markdown, or demo stream."""
    p = (provider or "ollama").lower()
    user_prompt = (prompt or "").strip()

    if p in ("text", "markdown"):
        src = user_prompt or DEFAULT_DEMO_MD
        for m in re.finditer(r"\S+\s*|\n+", src):
            yield m.group(0)
            await asyncio.sleep(0.002)
        return

    if p == "demo":
        src = user_prompt or DEFAULT_DEMO_MD
        parts = re.findall(r"\n|#{1,3}\s|-\s\[[ xX]\]\s|\d+[.)]\s|[-*>]\s|\S{1,4}|\s+", src)
        for tok in parts:
            yield tok
            await asyncio.sleep(0.015)
        return

    sys_prompt = _build_system_prompt(ascii_only=ascii_only)
    ask = user_prompt or DEFAULT_PROMPT
    hist = [m for m in (history or []) if m.get("role") in ("user", "assistant") and m.get("content")]
    chat_messages = [{"role": "system", "content": sys_prompt}, *hist[-6:], {"role": "user", "content": ask}]

    if p == "ollama":
        root = (base_url or "http://127.0.0.1:11434").rstrip("/")
        model_name = model
        if not model_name:
            detected = await list_ollama_models(root)
            model_name = detected[0] if detected else "qwen2.5:latest"
        payload = {
            "model": model_name,
            "messages": chat_messages,
            "stream": True,
        }
        async with httpx.AsyncClient(timeout=120.0) as client:
            async with client.stream("POST", f"{root}/api/chat", json=payload) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", errors="replace")
                    raise RuntimeError(f"Ollama HTTP {resp.status_code} ({model_name}): {body[:300]}")
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    obj = json.loads(line)
                    chunk = (obj.get("message") or {}).get("content") or obj.get("response") or ""
                    if chunk:
                        yield chunk
                    if obj.get("done"):
                        break
        return

    if p in ("openai", "openai_compat", "local_openai", "lmstudio"):
        default_url = "http://127.0.0.1:1234/v1" if p in ("local_openai", "lmstudio") else "https://api.openai.com/v1"
        root = (base_url or default_url).rstrip("/")
        key = api_key or (os.environ.get("OPENAI_API_KEY", "") if "openai.com" in root else "")
        model_name = model or ("gpt-4o-mini" if "openai.com" in root else "local-model")
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        payload = {
            "model": model_name,
            "messages": chat_messages,
            "stream": True,
            "temperature": 0.6,
        }
        async with httpx.AsyncClient(timeout=120.0) as client:
            async with client.stream("POST", f"{root}/chat/completions", headers=headers, json=payload) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", errors="replace")
                    raise RuntimeError(f"OpenAI-compatible HTTP {resp.status_code}: {body[:300]}")
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if raw == "[DONE]":
                        break
                    obj = json.loads(raw)
                    choices = obj.get("choices") or []
                    if choices:
                        delta = (choices[0].get("delta") or {}).get("content")
                        if delta:
                            yield delta
        return

    if p == "anthropic":
        root = (base_url or "https://api.anthropic.com").rstrip("/")
        key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not key:
            raise RuntimeError("Anthropic API key is required (set in Settings or ANTHROPIC_API_KEY env var).")
        model_name = model or "claude-3-5-haiku-latest"
        headers = {
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        payload = {
            "model": model_name,
            "max_tokens": 512,
            "system": sys_prompt,
            "messages": [*hist[-6:], {"role": "user", "content": ask}],
            "stream": True,
        }
        async with httpx.AsyncClient(timeout=120.0) as client:
            async with client.stream("POST", f"{root}/v1/messages", headers=headers, json=payload) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", errors="replace")
                    raise RuntimeError(f"Anthropic HTTP {resp.status_code}: {body[:300]}")
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    obj = json.loads(line[5:].strip())
                    if obj.get("type") == "content_block_delta":
                        text = (obj.get("delta") or {}).get("text")
                        if text:
                            yield text
        return

    if p == "gemini":
        root = (base_url or "https://generativelanguage.googleapis.com").rstrip("/")
        key = api_key or os.environ.get("GEMINI_API_KEY", "")
        if not key:
            raise RuntimeError("Gemini API key is required (set in Settings or GEMINI_API_KEY env var).")
        model_name = model or "gemini-2.5-flash"
        url = f"{root}/v1beta/models/{model_name}:streamGenerateContent?alt=sse&key={key}"
        gemini_contents = [
            {
                "role": "model" if m["role"] == "assistant" else "user",
                "parts": [{"text": m["content"]}],
            }
            for m in hist[-6:]
        ] + [{"role": "user", "parts": [{"text": ask}]}]
        payload = {
            "systemInstruction": {"parts": [{"text": sys_prompt}]},
            "contents": gemini_contents,
            "generationConfig": {"temperature": 0.6, "maxOutputTokens": 512},
        }
        async with httpx.AsyncClient(timeout=120.0) as client:
            async with client.stream("POST", url, json=payload) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", errors="replace")
                    raise RuntimeError(f"Gemini HTTP {resp.status_code}: {body[:300]}")
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    obj = json.loads(line[5:].strip())
                    for cand in obj.get("candidates") or []:
                        for part in (cand.get("content") or {}).get("parts") or []:
                            txt = part.get("text")
                            if txt:
                                yield txt
        return

    raise ValueError(f"Unsupported LLM provider: {provider!r}")
