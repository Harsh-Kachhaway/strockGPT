/**
 * Browser-direct streaming adapters for Local Ollama, LM Studio / OpenAI-compatible,
 * OpenRouter, Groq, OpenAI, DeepSeek, Anthropic Claude, and Google Gemini.
 */
import { DEFAULT_PROMPT, MARKDOWN_SCHEMA_SYSTEM } from "./markdown_layout.js";

export function buildDefaultSystemPrompt(asciiOnly = true) {
  return asciiOnly
    ? MARKDOWN_SCHEMA_SYSTEM + "\nUse plain ASCII characters and standard punctuation only."
    : MARKDOWN_SCHEMA_SYSTEM + "\nIf asked in Hindi or another script, write naturally in that script.";
}

export async function listOllamaModels(baseUrl = "http://127.0.0.1:11434") {
  const root = (baseUrl || "http://127.0.0.1:11434").replace(/\/+$/, "");
  try {
    const resp = await fetch(`${root}/api/tags`, { signal: AbortSignal.timeout(2500) });
    if (!resp.ok) return { models: [], error: `HTTP ${resp.status}` };
    const data = await resp.json();
    const models = (data.models || [])
      .map((m) => m.name)
      .filter((n) => n && !n.toLowerCase().includes("embed"));
    models.sort((a, b) => {
      const rank = (x) => (/qwen2\.5:3b/i.test(x) ? 0 : /3b|3\.7b|4b|7b|8b|mini|flash/i.test(x) ? 1 : 2);
      return rank(a) - rank(b) || a.localeCompare(b);
    });
    return { models, error: null };
  } catch (err) {
    return { models: [], error: err?.message || "Failed to reach Ollama" };
  }
}

export async function listOpenAICompatModels(baseUrl, apiKey = "") {
  const root = (baseUrl || "").replace(/\/+(chat\/completions)?$/i, "").replace(/\/+$/, "");
  if (!root) return { models: [], error: "No endpoint URL" };
  const headers = {};
  if (apiKey) headers["Authorization"] = `Bearer ${apiKey}`;
  try {
    const resp = await fetch(`${root}/models`, { headers, signal: AbortSignal.timeout(4500) });
    if (!resp.ok) return { models: [], error: `HTTP ${resp.status}` };
    const data = await resp.json();
    const skipRe = /whisper|tts-|dall-e|embedding|moderation|realtime|audio-preview/i;
    return {
      models: (data.data || [])
        .map((m) => m.id)
        .filter((id) => id && !skipRe.test(id))
        .slice(0, 150),
      error: null,
    };
  } catch (err) {
    return { models: [], error: err?.message || "Failed to reach endpoint" };
  }
}

const OPENAI_COMPAT_DEFAULTS = {
  local_openai: { url: "http://127.0.0.1:1234/v1", model: "local-model" },
  lmstudio: { url: "http://127.0.0.1:1234/v1", model: "local-model" },
  openrouter: { url: "https://openrouter.ai/api/v1", model: "meta-llama/llama-3.3-70b-instruct:free" },
  groq: { url: "https://api.groq.com/openai/v1", model: "llama-3.3-70b-versatile" },
  openai: { url: "https://api.openai.com/v1", model: "gpt-4o-mini" },
  deepseek: { url: "https://api.deepseek.com/v1", model: "deepseek-chat" },
  custom_openai: { url: "https://api.openai.com/v1", model: "gpt-4o-mini" },
  openai_compat: { url: "https://api.openai.com/v1", model: "gpt-4o-mini" },
};

export async function* streamLlmTokens({
  provider = "ollama",
  prompt = DEFAULT_PROMPT,
  model = "",
  baseUrl = "",
  apiKey = "",
  systemPrompt = "",
  asciiOnly = true,
  history = [],
  signal = undefined,
}) {
  const p = provider.toLowerCase();
  const sysPrompt = (systemPrompt || "").trim() || buildDefaultSystemPrompt(asciiOnly);
  const ask = (prompt || "").trim() || DEFAULT_PROMPT;
  const hist = (history || []).filter((m) => m.role && m.content).slice(-6);
  const messages = [{ role: "system", content: sysPrompt }, ...hist, { role: "user", content: ask }];

  if (p === "ollama") {
    const root = (baseUrl || "http://127.0.0.1:11434").replace(/\/+$/, "");
    let modelName = model;
    if (!modelName) {
      const detected = await listOllamaModels(root);
      modelName = detected.models[0] || "qwen2.5:3b";
    }
    let resp;
    try {
      resp = await fetch(`${root}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal,
        body: JSON.stringify({ model: modelName, messages, stream: true }),
      });
    } catch (err) {
      if (err?.name === "AbortError") throw err;
      throw new Error(
        `Cannot reach Ollama at ${root}. Make sure Ollama is running with browser CORS enabled: OLLAMA_ORIGINS="*" ollama serve`
      );
    }
    if (!resp.ok) {
      const txt = await resp.text().catch(() => "");
      if (resp.status === 403) {
        throw new Error(
          `Ollama CORS blocked (HTTP 403). On Windows: quit the Ollama tray icon, run "$env:OLLAMA_ORIGINS='*'; ollama serve" (or setx OLLAMA_ORIGINS "*"), then retry.`
        );
      }
      throw new Error(`Ollama HTTP ${resp.status} (${modelName}): ${txt.slice(0, 220)}`);
    }
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const lines = buf.split("\n");
      buf = lines.pop();
      for (const line of lines) {
        if (!line.trim()) continue;
        let obj;
        try {
          obj = JSON.parse(line);
        } catch {
          continue;
        }
        if (obj.error) throw new Error(String(obj.error));
        const chunk = obj?.message?.content || obj?.response || "";
        if (chunk) yield chunk;
        if (obj.done) return;
      }
    }
    if (buf.trim()) {
      try {
        const obj = JSON.parse(buf);
        if (obj.error) throw new Error(String(obj.error));
        const chunk = obj?.message?.content || obj?.response || "";
        if (chunk) yield chunk;
      } catch (e) {
        if (e?.message && !/JSON/i.test(e.message)) throw e;
      }
    }
    return;
  }

  if (OPENAI_COMPAT_DEFAULTS[p]) {
    const def = OPENAI_COMPAT_DEFAULTS[p];
    const root = (baseUrl || def.url).replace(/\/+(chat\/completions)?$/i, "").replace(/\/+$/, "");
    const modelName = model || def.model;
    const isCloud = p === "openrouter" || p === "groq" || p === "openai" || p === "deepseek";
    if (isCloud && !apiKey) {
      throw new Error(`${p.toUpperCase()} API key is required. Add it in the left AI Provider card.`);
    }
    const headers = { "Content-Type": "application/json" };
    if (apiKey) headers["Authorization"] = `Bearer ${apiKey}`;
    if (p === "openrouter" || root.includes("openrouter.ai")) {
      if (typeof window !== "undefined" && window.location?.origin) {
        headers["HTTP-Referer"] = window.location.origin;
      }
      headers["X-Title"] = "PenGPT Studio";
    }

    let resp;
    try {
      resp = await fetch(`${root}/chat/completions`, {
        method: "POST",
        headers,
        signal,
        body: JSON.stringify({ model: modelName, messages, stream: true, temperature: 0.6 }),
      });
    } catch (err) {
      if (err?.name === "AbortError") throw err;
      throw new Error(`Cannot reach ${p} endpoint (${root}): ${err?.message || "Network/CORS error"}`);
    }
    if (!resp.ok) {
      const txt = await resp.text().catch(() => "");
      throw new Error(`${p.toUpperCase()} HTTP ${resp.status}: ${txt.slice(0, 220)}`);
    }
    const ct = (resp.headers.get("content-type") || "").toLowerCase();
    if (ct.includes("application/json")) {
      const json = await resp.json();
      const full = json?.choices?.[0]?.message?.content || "";
      if (full) yield full;
      return;
    }
    yield* parseSseStream(resp.body, (obj) => {
      if (obj?.error?.message) throw new Error(obj.error.message);
      return obj?.choices?.[0]?.delta?.content ?? obj?.choices?.[0]?.message?.content ?? "";
    });
    return;
  }

  if (p === "anthropic") {
    const root = (baseUrl || "https://api.anthropic.com").replace(/\/+$/, "");
    if (!apiKey) throw new Error("Anthropic API key is required.");
    const modelName = model || "claude-3-5-haiku-latest";
    const resp = await fetch(`${root}/v1/messages`, {
      method: "POST",
      headers: {
        "x-api-key": apiKey,
        "anthropic-version": "2023-06-01",
        "anthropic-dangerous-direct-browser-access": "true",
        "content-type": "application/json",
      },
      signal,
      body: JSON.stringify({
        model: modelName,
        max_tokens: 512,
        system: sysPrompt,
        messages: [...hist, { role: "user", content: ask }],
        stream: true,
      }),
    });
    if (!resp.ok) {
      const txt = await resp.text().catch(() => "");
      throw new Error(`Anthropic HTTP ${resp.status}: ${txt.slice(0, 220)}`);
    }
    yield* parseSseStream(resp.body, (obj) => (obj?.type === "content_block_delta" ? obj?.delta?.text || "" : ""));
    return;
  }

  if (p === "gemini") {
    const root = (baseUrl || "https://generativelanguage.googleapis.com").replace(/\/+$/, "");
    if (!apiKey) throw new Error("Gemini API key is required.");
    const modelName = model || "gemini-2.5-flash";
    const url = `${root}/v1beta/models/${modelName}:streamGenerateContent?alt=sse&key=${encodeURIComponent(apiKey)}`;
    const contents = [
      ...hist.map((m) => ({
        role: m.role === "assistant" ? "model" : "user",
        parts: [{ text: m.content }],
      })),
      { role: "user", parts: [{ text: ask }] },
    ];
    const resp = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal,
      body: JSON.stringify({
        systemInstruction: { parts: [{ text: sysPrompt }] },
        contents,
        generationConfig: { temperature: 0.6, maxOutputTokens: 512 },
      }),
    });
    if (!resp.ok) {
      const txt = await resp.text().catch(() => "");
      throw new Error(`Gemini HTTP ${resp.status}: ${txt.slice(0, 220)}`);
    }
    yield* parseSseStream(resp.body, (obj) => {
      let out = "";
      for (const c of obj?.candidates || []) {
        for (const part of c?.content?.parts || []) {
          if (part.text) out += part.text;
        }
      }
      return out;
    });
    return;
  }

  throw new Error(`Unsupported provider: ${provider}`);
}

export async function* parseSseStream(readableStream, extractText) {
  const reader = readableStream.getReader();
  const dec = new TextDecoder();
  let buf = "";

  const processLine = (rawLine) => {
    const line = rawLine.trim();
    if (!line || line.startsWith(":") || !line.startsWith("data:")) return "";
    const payload = line.slice(5).trim();
    if (!payload || payload === "[DONE]") return "";
    let obj;
    try {
      obj = JSON.parse(payload);
    } catch {
      return "";
    }
    return extractText(obj) || "";
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    const lines = buf.split(/\r?\n/);
    buf = lines.pop() ?? "";
    for (const line of lines) {
      const text = processLine(line);
      if (text) yield text;
    }
  }
  buf += dec.decode();
  if (buf.trim()) {
    for (const line of buf.split(/\r?\n/)) {
      const text = processLine(line);
      if (text) yield text;
    }
  }
}

export async function testLlmConnection({ provider = "ollama", baseUrl = "", apiKey = "", model = "" }) {
  const signal = AbortSignal.timeout(25000);
  try {
    let out = "";
    for await (const tok of streamLlmTokens({
      provider,
      baseUrl,
      apiKey,
      model,
      prompt: "Reply with just the single word: OK",
      systemPrompt: "Reply with only OK.",
      signal,
    })) {
      out += tok;
      if (out.length >= 2) break;
    }
    return {
      ok: true,
      detail: out.trim() ? `Connected (${provider}): received "${out.trim().slice(0, 24)}"` : `Connected (${provider}), empty stream`,
    };
  } catch (err) {
    return {
      ok: false,
      detail: err?.message || String(err),
    };
  }
}
