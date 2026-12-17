// Notebook geometry constants matching app/layout.py
const PAGE_W = 7.4;
const PAGE_H = 10.6;
const MARGIN_LEFT = 0.68;
const MARGIN_TOP = 0.72;
const LINE_HEIGHT = 0.365;

// Logical canvas size (HiDPI scaled on render)
const CSS_W = 820;
const SCALE = CSS_W / PAGE_W;
const CSS_H = Math.round(PAGE_H * SCALE);

const PROVIDER_DEFAULTS = {
  ollama: { url: "http://127.0.0.1:11434", model: "", needsKey: false, hint: "Local Ollama server (auto-detects installed models)." },
  local_openai: { url: "http://127.0.0.1:1234/v1", model: "local-model", needsKey: false, hint: "LM Studio, llama.cpp server, or vLLM OpenAI endpoint." },
  openai: { url: "https://api.openai.com/v1", model: "gpt-4o-mini", needsKey: true, hint: "OpenAI or compatible cloud API (Groq, DeepSeek, OpenRouter)." },
  anthropic: { url: "https://api.anthropic.com", model: "claude-3-5-haiku-latest", needsKey: true, hint: "Anthropic Claude Messages API." },
  gemini: { url: "https://generativelanguage.googleapis.com", model: "gemini-2.5-flash", needsKey: true, hint: "Google Gemini generateContent API." },
};

const STORAGE_KEY = "pengpt_notebook_settings_v1";

function newSessionId() {
  return "nb_" + Math.random().toString(36).slice(2, 10) + "_" + Date.now().toString(36);
}

const state = {
  sessionId: newSessionId(),
  mode: "ai", // ai | markdown | demo
  streaming: false,
  controller: null,
  pages: [], // { sheet, canvas, ctx, strokes: [] }
  animQueue: [],
  activeItem: null,
  activePtIdx: 1,
  wordCount: 0,
  lastScrolledPage: -1,
  defaults: { prompt: "", md: "" },
  saved: loadSettings(),
};

const els = {
  statusPill: document.getElementById("statusPill"),
  paperSelect: document.getElementById("paperSelect"),
  sourceBtn: document.getElementById("sourceBtn"),
  settingsBtn: document.getElementById("settingsBtn"),
  exportSvgBtn: document.getElementById("exportSvgBtn"),
  clearBtn: document.getElementById("clearBtn"),
  pagesColumn: document.getElementById("pagesColumn"),
  sourceDrawer: document.getElementById("sourceDrawer"),
  closeSourceBtn: document.getElementById("closeSourceBtn"),
  sourceBody: document.getElementById("sourceBody"),
  settingsBackdrop: document.getElementById("settingsBackdrop"),
  settingsDrawer: document.getElementById("settingsDrawer"),
  closeSettingsBtn: document.getElementById("closeSettingsBtn"),
  providerSelect: document.getElementById("providerSelect"),
  baseUrlField: document.getElementById("baseUrlField"),
  baseUrlInput: document.getElementById("baseUrlInput"),
  apiKeyField: document.getElementById("apiKeyField"),
  apiKeyInput: document.getElementById("apiKeyInput"),
  modelSelect: document.getElementById("modelSelect"),
  modelInput: document.getElementById("modelInput"),
  refreshModelsBtn: document.getElementById("refreshModelsBtn"),
  providerHint: document.getElementById("providerHint"),
  checkpointSelect: document.getElementById("checkpointSelect"),
  writerSelect: document.getElementById("writerSelect"),
  engineSelect: document.getElementById("engineSelect"),
  speedRange: document.getElementById("speedRange"),
  speedVal: document.getElementById("speedVal"),
  tempRange: document.getElementById("tempRange"),
  tempVal: document.getElementById("tempVal"),
  jitterRange: document.getElementById("jitterRange"),
  jitterVal: document.getElementById("jitterVal"),
  promptInput: document.getElementById("promptInput"),
  writeBtn: document.getElementById("writeBtn"),
  activeContext: document.getElementById("activeContext"),
};

function loadSettings() {
  try {
    return JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}");
  } catch {
    return {};
  }
}

function saveSettings() {
  const payload = {
    provider: els.providerSelect.value,
    baseUrls: { ...(state.saved.baseUrls || {}), [els.providerSelect.value]: els.baseUrlInput.value },
    apiKeys: { ...(state.saved.apiKeys || {}), [els.providerSelect.value]: els.apiKeyInput.value },
    models: { ...(state.saved.models || {}), [els.providerSelect.value]: getSelectedModel() },
    paper: els.paperSelect.value,
    checkpoint: els.checkpointSelect.value,
    writer: els.writerSelect.value,
    engine: els.engineSelect.value,
    speed: els.speedRange.value,
    temp: els.tempRange.value,
    jitter: els.jitterRange.value,
  };
  state.saved = payload;
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
  } catch {
    // ignore storage quota errors
  }
  updateContextLabel();
}

function getSelectedModel() {
  if (!els.modelSelect.classList.contains("hidden") && els.modelSelect.value) {
    return els.modelSelect.value;
  }
  return els.modelInput.value.trim();
}

function setStatus(text, kind = "") {
  els.statusPill.textContent = text;
  els.statusPill.className = "status-pill" + (kind ? ` ${kind}` : "");
}

function updateContextLabel() {
  const ckpt = els.checkpointSelect.value || "harsh.pt";
  const writer = els.writerSelect.value || "default";
  if (state.mode === "markdown") {
    els.activeContext.textContent = `Direct Markdown • ${ckpt} (${writer})`;
  } else if (state.mode === "demo") {
    els.activeContext.textContent = `Demo Stream • ${ckpt} (${writer})`;
  } else {
    const pName = els.providerSelect.options[els.providerSelect.selectedIndex]?.textContent || els.providerSelect.value;
    const mName = getSelectedModel();
    els.activeContext.textContent = `${pName}${mName ? ` (${mName})` : ""} • ${ckpt}`;
  }
}

function createPage(pageIdx) {
  const sheet = document.createElement("div");
  sheet.className = "page-sheet";

  const canvas = document.createElement("canvas");
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(CSS_W * dpr);
  canvas.height = Math.round(CSS_H * dpr);
  canvas.style.aspectRatio = `${CSS_W} / ${CSS_H}`;

  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);

  const footer = document.createElement("div");
  footer.className = "page-footer";
  footer.textContent = `Page ${pageIdx + 1}`;

  sheet.appendChild(canvas);
  sheet.appendChild(footer);
  els.pagesColumn.appendChild(sheet);

  const pageObj = { sheet, canvas, ctx, strokes: [] };
  state.pages.push(pageObj);
  drawPage(pageIdx);
  return pageObj;
}

function ensurePage(pageIdx) {
  while (state.pages.length <= pageIdx) {
    createPage(state.pages.length);
  }
  return state.pages[pageIdx];
}

function resetPages() {
  els.pagesColumn.innerHTML = "";
  state.pages = [];
  state.animQueue = [];
  state.activeItem = null;
  state.activePtIdx = 1;
  state.wordCount = 0;
  state.lastScrolledPage = -1;
  createPage(0);
}

function drawPaperBackground(ctx) {
  ctx.fillStyle = "#fffdf8";
  ctx.fillRect(0, 0, CSS_W, CSS_H);

  const paper = els.paperSelect.value;
  if (paper === "blank") return;

  ctx.save();
  if (paper === "ruled") {
    // Classic red margin line
    const marginX = (MARGIN_LEFT - 0.12) * SCALE;
    ctx.strokeStyle = "rgba(214, 69, 69, 0.22)";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(marginX, 0);
    ctx.lineTo(marginX, CSS_H);
    ctx.stroke();

    // Dense ruled horizontal lines aligned to NotebookLayout baselines (~25 lines/page)
    ctx.strokeStyle = "rgba(67, 114, 196, 0.17)";
    ctx.lineWidth = 1;
    const step = LINE_HEIGHT * SCALE;
    const firstY = MARGIN_TOP * SCALE;
    for (let y = firstY; y < CSS_H - 34; y += step) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(CSS_W, y);
      ctx.stroke();
    }
  } else if (paper === "dotted") {
    ctx.fillStyle = "rgba(110, 113, 122, 0.26)";
    const step = (LINE_HEIGHT * 0.5) * SCALE;
    for (let y = MARGIN_TOP * SCALE * 0.65; y < CSS_H - 28; y += step) {
      for (let x = 26; x < CSS_W - 22; x += step) {
        ctx.fillRect(x, y, 1.4, 1.4);
      }
    }
  }
  ctx.restore();
}

function strokeStyleFor(item) {
  const { kind, bold, code } = item;
  if (kind === "h1") return { color: "#121a59", width: 2.5 };
  if (kind === "h2") return { color: "#162066", width: 2.2 };
  if (kind === "h3") return { color: "#18236b", width: 2.0 };
  if (kind === "question_badge") return { color: "rgba(155, 44, 44, 0.72)", width: 2.0 };
  if (kind === "question") return { color: "#2b1c4e", width: bold ? 2.4 : 2.0 };
  if (kind === "underline") return { color: "rgba(22, 32, 102, 0.78)", width: 1.6 };
  if (kind === "quote_bar") return { color: "rgba(27, 37, 102, 0.44)", width: 2.3 };
  if (kind === "rule") return { color: "rgba(27, 37, 102, 0.30)", width: 1.3 };
  if (kind === "checkbox" || kind === "bullet" || kind === "subbullet") return { color: "#1b2566", width: 1.8 };
  if (bold) return { color: "#0f164c", width: 2.5 };
  if (code) return { color: "#1e3a5f", width: 1.85 };
  return { color: "#1b2566", width: 1.85 };
}

function drawStrokePts(ctx, pts, upTo, style, isCode) {
  if (!pts.length) return;
  ctx.save();
  if (isCode && upTo >= pts.length - 1) {
    let minX = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const p of pts) {
      if (p[0] < minX) minX = p[0];
      if (p[0] > maxX) maxX = p[0];
      if (p[1] > maxY) maxY = p[1];
    }
    ctx.fillStyle = "rgba(27, 37, 102, 0.065)";
    ctx.fillRect(minX * SCALE - 2, (maxY - 0.19) * SCALE, (maxX - minX) * SCALE + 4, 0.23 * SCALE);
  }
  ctx.strokeStyle = style.color;
  ctx.lineWidth = style.width;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.beginPath();
  ctx.moveTo(pts[0][0] * SCALE, pts[0][1] * SCALE);
  if (pts.length === 1) {
    ctx.lineTo(pts[0][0] * SCALE + 0.6, pts[0][1] * SCALE);
  } else {
    const end = Math.min(upTo, pts.length - 1);
    for (let i = 1; i <= end; i++) {
      ctx.lineTo(pts[i][0] * SCALE, pts[i][1] * SCALE);
    }
  }
  ctx.stroke();
  ctx.restore();
}

function drawPage(pageIdx) {
  const page = state.pages[pageIdx];
  if (!page) return;
  const { ctx, strokes } = page;
  drawPaperBackground(ctx);

  for (const item of strokes) {
    drawStrokePts(ctx, item.pts, item.pts.length - 1, strokeStyleFor(item), item.code);
  }

  if (state.activeItem && state.activeItem.page === pageIdx) {
    const item = state.activeItem;
    drawStrokePts(ctx, item.pts, state.activePtIdx, strokeStyleFor(item), item.code);
    const tip = item.pts[Math.min(state.activePtIdx, item.pts.length - 1)];
    ctx.save();
    ctx.fillStyle = "#c43b2b";
    ctx.beginPath();
    ctx.arc(tip[0] * SCALE, tip[1] * SCALE, 3.0, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }
}

function redrawAllPages() {
  for (let i = 0; i < state.pages.length; i++) {
    drawPage(i);
  }
}

let animScheduled = false;
function scheduleTick() {
  if (!animScheduled) {
    animScheduled = true;
    requestAnimationFrame(tick);
  }
}

function tick() {
  animScheduled = false;
  const baseSpeed = Number(els.speedRange.value);
  // Adaptive catch-up: keep pace with fast LLM + batched stroke output
  const steps = Math.max(baseSpeed, Math.min(80, Math.ceil(state.animQueue.length * 0.45)));
  const dirtyPages = new Set();

  for (let s = 0; s < steps; s++) {
    if (!state.activeItem) {
      if (!state.animQueue.length) break;
      state.activeItem = state.animQueue.shift();
      state.activePtIdx = 1;
      const pIdx = state.activeItem.page;
      const pageObj = ensurePage(pIdx);
      if (pIdx > state.lastScrolledPage) {
        state.lastScrolledPage = pIdx;
        if (pIdx > 0) {
          pageObj.sheet.scrollIntoView({ behavior: "smooth", block: "nearest" });
        }
      }
      dirtyPages.add(pIdx);
    }
    if (state.activeItem) {
      dirtyPages.add(state.activeItem.page);
      if (state.activePtIdx >= state.activeItem.pts.length - 1) {
        state.pages[state.activeItem.page].strokes.push(state.activeItem);
        state.activeItem = null;
      } else {
        state.activePtIdx++;
      }
    }
  }

  for (const p of dirtyPages) {
    drawPage(p);
  }

  if (state.streaming || state.animQueue.length || state.activeItem) {
    scheduleTick();
  } else {
    setWritingUI(false);
    if (els.statusPill.textContent.startsWith("Writing")) {
      setStatus(`P${state.pages.length} • ${state.wordCount} words`);
    }
  }
}

function setWritingUI(active) {
  state.streaming = active;
  els.writeBtn.textContent = active ? "Stop" : "Write";
  els.writeBtn.classList.toggle("stop", active);
}

async function startWriting() {
  if (state.streaming) {
    stopWriting();
    return;
  }
  const promptText = els.promptInput.value;
  if (state.mode !== "demo" && !promptText.trim()) return;

  if (state.controller) state.controller.abort();
  state.controller = new AbortController();

  // Do NOT clear existing notebook pages; append smoothly!
  if (!state.pages.length) createPage(0);
  if (state.sourceBodyTextStarted) {
    els.sourceBody.textContent += "\n\n---\n\n";
  } else {
    els.sourceBody.textContent = "";
    state.sourceBodyTextStarted = true;
  }
  if (state.mode === "ai" && promptText.trim()) {
    els.sourceBody.textContent += `Q: ${promptText.trim()}\n\n`;
  }

  setWritingUI(true);
  setStatus(`Writing (P${state.pages.length})...`, "writing");
  scheduleTick();

  const provider =
    state.mode === "markdown"
      ? "markdown"
      : state.mode === "demo"
      ? "demo"
      : els.providerSelect.value;

  if (state.mode === "ai") {
    els.promptInput.value = "";
    autoResizeTextarea();
  }

  try {
    const res = await fetch("/api/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: state.controller.signal,
      body: JSON.stringify({
        session_id: state.sessionId,
        reset: false,
        provider,
        prompt: promptText,
        model: getSelectedModel(),
        base_url: els.baseUrlInput.value.trim(),
        api_key: els.apiKeyInput.value.trim(),
        checkpoint: els.checkpointSelect.value,
        writer: els.writerSelect.value,
        temperature: Number(els.tempRange.value),
        jitter: Number(els.jitterRange.value),
        seed: Math.floor(Math.random() * 100000),
        use_reference: els.engineSelect.value === "reference",
      }),
    });

    if (!res.ok) {
      throw new Error(`Server returned HTTP ${res.status}`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const frames = buf.split("\n\n");
      buf = frames.pop();

      for (const frame of frames) {
        let ev = "message";
        let data = "";
        for (const line of frame.split("\n")) {
          if (line.startsWith("event:")) ev = line.slice(6).trim();
          else if (line.startsWith("data:")) data += line.slice(5).trim();
        }
        if (!data) continue;
        const obj = JSON.parse(data);

        if (ev === "llm_token") {
          els.sourceBody.textContent += obj.token;
          els.sourceBody.scrollTop = els.sourceBody.scrollHeight;
        } else if (ev === "stroke") {
          if (obj.text && obj.kind !== "bullet" && obj.kind !== "subbullet" && obj.kind !== "checkbox" && obj.kind !== "question_badge") {
            state.wordCount++;
            setStatus(`Writing (P${(obj.page || 0) + 1} • ${state.wordCount}w)...`, "writing");
          }
          for (const pts of obj.strokes) {
            state.animQueue.push({
              page: obj.page || 0,
              kind: obj.kind,
              bold: Boolean(obj.bold),
              italic: Boolean(obj.italic),
              code: Boolean(obj.code),
              pts,
            });
          }
          scheduleTick();
        } else if (ev === "done") {
          const avg = obj.avg_ms ? ` • ${obj.avg_ms}ms/w` : "";
          setStatus(`P${obj.pages || state.pages.length} • ${state.wordCount}w${avg}`);
        } else if (ev === "error") {
          setStatus(`Error: ${obj.message}`, "error");
        }
      }
    }
  } catch (err) {
    if (err.name !== "AbortError") {
      setStatus(`Error: ${err.message}`, "error");
    }
  } finally {
    state.streaming = false;
    scheduleTick();
  }
}

function stopWriting() {
  if (state.controller) state.controller.abort();
  state.streaming = false;
  state.animQueue = [];
  state.activeItem = null;
  redrawAllPages();
  setWritingUI(false);
  setStatus(`Stopped • P${state.pages.length}`);
}

function exportSvg() {
  const hasStrokes = state.pages.some((p) => p.strokes.length > 0);
  if (!hasStrokes) return;

  const S = 110;
  const pageGap = 0.4;
  const w = Math.round(PAGE_W * S);
  const totalH = Math.round((state.pages.length * PAGE_H + (state.pages.length - 1) * pageGap) * S);

  let body = `<rect width="100%" height="100%" fill="#efece6"/>`;
  state.pages.forEach((p, idx) => {
    const oy = idx * (PAGE_H + pageGap) * S;
    body += `<rect x="0" y="${oy.toFixed(1)}" width="${w}" height="${(PAGE_H * S).toFixed(1)}" fill="#fffdf8" stroke="#dfd9ce"/>`;
    if (els.paperSelect.value === "ruled") {
      const mx = ((MARGIN_LEFT - 0.12) * S).toFixed(1);
      body += `<line x1="${mx}" y1="${oy.toFixed(1)}" x2="${mx}" y2="${(oy + PAGE_H * S).toFixed(1)}" stroke="rgba(214,69,69,0.22)" stroke-width="1"/>`;
      for (let y = MARGIN_TOP; y < PAGE_H - 0.32; y += LINE_HEIGHT) {
        const ly = (oy + y * S).toFixed(1);
        body += `<line x1="0" y1="${ly}" x2="${w}" y2="${ly}" stroke="rgba(67,114,196,0.17)" stroke-width="1"/>`;
      }
    }
    for (const item of p.strokes) {
      const st = strokeStyleFor(item);
      const d = item.pts
        .map((pt, i) => `${i ? "L" : "M"}${(pt[0] * S).toFixed(1)} ${(oy + pt[1] * S).toFixed(1)}`)
        .join(" ");
      body += `<path d="${d}" fill="none" stroke="${st.color}" stroke-width="${(st.width * 0.85).toFixed(2)}" stroke-linecap="round" stroke-linejoin="round"/>`;
    }
  });

  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${totalH}" width="${w}" height="${totalH}">${body}</svg>`;
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([svg], { type: "image/svg+xml" }));
  a.download = "pengpt_notebook.svg";
  a.click();
}

function populateModelsDropdown(models, preferred) {
  els.modelSelect.innerHTML = "";
  if (models && models.length) {
    for (const m of models) {
      const opt = document.createElement("option");
      opt.value = m;
      opt.textContent = m;
      els.modelSelect.appendChild(opt);
    }
    if (preferred && models.includes(preferred)) {
      els.modelSelect.value = preferred;
    }
    els.modelSelect.classList.remove("hidden");
    els.modelInput.classList.add("hidden");
  } else {
    els.modelSelect.classList.add("hidden");
    els.modelInput.classList.remove("hidden");
  }
}

async function refreshModels() {
  const provider = els.providerSelect.value;
  els.refreshModelsBtn.disabled = true;
  els.refreshModelsBtn.textContent = "...";
  try {
    const res = await fetch("/api/models", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        provider,
        base_url: els.baseUrlInput.value.trim(),
        api_key: els.apiKeyInput.value.trim(),
      }),
    });
    const data = await res.json();
    const savedModel = (state.saved.models || {})[provider] || PROVIDER_DEFAULTS[provider]?.model || "";
    populateModelsDropdown(data.models || [], savedModel);
    if (!(data.models || []).length && savedModel) {
      els.modelInput.value = savedModel;
    }
  } catch {
    populateModelsDropdown([], "");
  } finally {
    els.refreshModelsBtn.disabled = false;
    els.refreshModelsBtn.textContent = "Refresh";
    updateContextLabel();
  }
}

function applyProviderFields() {
  const p = els.providerSelect.value;
  const def = PROVIDER_DEFAULTS[p] || { url: "", model: "", needsKey: false, hint: "" };
  const savedUrls = state.saved.baseUrls || {};
  const savedKeys = state.saved.apiKeys || {};
  const savedModels = state.saved.models || {};

  els.baseUrlInput.value = savedUrls[p] ?? def.url;
  els.apiKeyInput.value = savedKeys[p] ?? "";
  els.apiKeyField.classList.toggle("hidden", !def.needsKey && p === "ollama");
  els.providerHint.textContent = def.hint;
  els.modelInput.value = savedModels[p] ?? def.model;
  els.modelSelect.classList.add("hidden");
  els.modelInput.classList.remove("hidden");
  refreshModels();
}

function setWriters(writers, preferred) {
  els.writerSelect.innerHTML = "";
  for (const w of writers) {
    const opt = document.createElement("option");
    opt.value = w;
    opt.textContent = w;
    els.writerSelect.appendChild(opt);
  }
  if (preferred && writers.includes(preferred)) {
    els.writerSelect.value = preferred;
  }
}

function autoResizeTextarea() {
  const ta = els.promptInput;
  ta.style.height = "auto";
  ta.style.height = Math.min(ta.scrollHeight, 160) + "px";
}

function setMode(newMode) {
  state.mode = newMode;
  document.querySelectorAll(".mode-tab").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.mode === newMode);
  });
  const isMd = newMode === "markdown";
  els.promptInput.classList.toggle("mono", isMd);
  if (newMode === "ai") {
    els.promptInput.placeholder = "Ask AI a question (writes Q & A onto your notebook)...";
    if (!els.promptInput.value.trim() || els.promptInput.value === state.defaults.md) {
      els.promptInput.value = state.defaults.prompt;
    }
  } else if (newMode === "markdown") {
    els.promptInput.placeholder = "Write or paste structured Markdown (# Heading, - bullets, 1. steps, > quote)...";
    if (!els.promptInput.value.trim() || els.promptInput.value === state.defaults.prompt) {
      els.promptInput.value = state.defaults.md;
    }
  } else {
    els.promptInput.placeholder = "Click Write to append the built-in structured Markdown demo...";
    els.promptInput.value = state.defaults.md;
  }
  autoResizeTextarea();
  updateContextLabel();
}

function toggleSettings(open) {
  els.settingsDrawer.classList.toggle("hidden", !open);
  els.settingsBackdrop.classList.toggle("hidden", !open);
  els.settingsBtn.classList.toggle("active", open);
}

// Event bindings
els.paperSelect.onchange = () => {
  redrawAllPages();
  saveSettings();
};
els.sourceBtn.onclick = () => {
  const hidden = els.sourceDrawer.classList.toggle("hidden");
  els.sourceBtn.classList.toggle("active", !hidden);
};
els.closeSourceBtn.onclick = () => {
  els.sourceDrawer.classList.add("hidden");
  els.sourceBtn.classList.remove("active");
};
els.settingsBtn.onclick = () => toggleSettings(true);
els.closeSettingsBtn.onclick = () => toggleSettings(false);
els.settingsBackdrop.onclick = () => toggleSettings(false);
els.exportSvgBtn.onclick = exportSvg;

els.clearBtn.onclick = async () => {
  if (state.streaming) stopWriting();
  const oldSession = state.sessionId;
  state.sessionId = newSessionId();
  state.sourceBodyTextStarted = false;
  resetPages();
  els.sourceBody.textContent = "Waiting for notes...";
  setStatus("Ready");
  try {
    await fetch("/api/clear", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: oldSession }),
    });
  } catch {
    // ignore network errors on clear
  }
};

els.writeBtn.onclick = startWriting;

els.promptInput.addEventListener("input", autoResizeTextarea);
els.promptInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && state.mode !== "markdown") {
    e.preventDefault();
    startWriting();
  } else if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
    e.preventDefault();
    startWriting();
  }
});

document.querySelectorAll(".mode-tab").forEach((btn) => {
  btn.onclick = () => setMode(btn.dataset.mode);
});

els.providerSelect.onchange = () => {
  applyProviderFields();
  saveSettings();
};
els.baseUrlInput.onchange = saveSettings;
els.apiKeyInput.onchange = saveSettings;
els.modelInput.onchange = saveSettings;
els.modelSelect.onchange = saveSettings;
els.refreshModelsBtn.onclick = refreshModels;
els.writerSelect.onchange = saveSettings;
els.engineSelect.onchange = saveSettings;
els.speedRange.oninput = () => {
  els.speedVal.textContent = `${els.speedRange.value}x`;
  saveSettings();
};
els.tempRange.oninput = () => {
  els.tempVal.textContent = Number(els.tempRange.value).toFixed(2);
  saveSettings();
};
els.jitterRange.oninput = () => {
  els.jitterVal.textContent = Number(els.jitterRange.value).toFixed(1);
  saveSettings();
};

els.checkpointSelect.onchange = async () => {
  setStatus("Switching checkpoint...");
  const res = await fetch("/api/checkpoint", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ checkpoint: els.checkpointSelect.value }),
  });
  const data = await res.json();
  setWriters(data.writers || [], data.default_writer);
  saveSettings();
  setStatus("Ready");
};

async function init() {
  resetPages();
  const s = state.saved;
  if (s.paper) els.paperSelect.value = s.paper;
  if (s.provider) els.providerSelect.value = s.provider;
  if (s.engine) els.engineSelect.value = s.engine;
  if (s.speed) { els.speedRange.value = s.speed; els.speedVal.textContent = `${s.speed}x`; }
  if (s.temp) { els.tempRange.value = s.temp; els.tempVal.textContent = Number(s.temp).toFixed(2); }
  if (s.jitter) { els.jitterRange.value = s.jitter; els.jitterVal.textContent = Number(s.jitter).toFixed(1); }

  const res = await fetch("/api/info");
  const info = await res.json();
  state.defaults = { prompt: info.default_prompt, md: info.default_markdown };

  els.checkpointSelect.innerHTML = "";
  for (const ck of info.checkpoints || []) {
    const opt = document.createElement("option");
    opt.value = ck;
    opt.textContent = ck;
    els.checkpointSelect.appendChild(opt);
  }
  const wantedCkpt = s.checkpoint && (info.checkpoints || []).includes(s.checkpoint) ? s.checkpoint : info.checkpoint;
  els.checkpointSelect.value = wantedCkpt;
  if (wantedCkpt !== info.checkpoint) {
    const sw = await fetch("/api/checkpoint", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ checkpoint: wantedCkpt }),
    });
    const swData = await sw.json();
    setWriters(swData.writers || [], s.writer || swData.default_writer);
  } else {
    setWriters(info.writers || [], s.writer || info.default_writer);
  }

  applyProviderFields();
  if ((info.ollama_models || []).length && els.providerSelect.value === "ollama") {
    const savedModel = (s.models || {}).ollama || "";
    populateModelsDropdown(info.ollama_models, savedModel);
  }

  setMode("ai");
  redrawAllPages();
  setStatus("Ready");
}

init().catch((err) => setStatus(`Init error: ${err.message}`, "error"));
