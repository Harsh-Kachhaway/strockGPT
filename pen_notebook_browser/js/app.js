/**
 * PenGPT Studio — 100% Browser-Only Frontend Application
 * Runs PenGPT stroke generation in a Web Worker and streams Ollama / Cloud APIs directly.
 */
import {
  buildDefaultSystemPrompt,
  listOllamaModels,
  listOpenAICompatModels,
  streamLlmTokens,
  testLlmConnection,
} from "./llm_client.js";
import {
  DEFAULT_PROMPT,
  MarkdownStreamParser,
  NotebookLayout,
  parseInlineWord,
  sanitizeWord,
} from "./markdown_layout.js";
import { exportNotebookPdfBlob } from "./pdf_export.js";

const PAGE_W = NotebookLayout.PAGE_WIDTH;
const PAGE_H = NotebookLayout.PAGE_HEIGHT;
const MARGIN_LEFT = NotebookLayout.MARGIN_LEFT;
const MARGIN_TOP = NotebookLayout.MARGIN_TOP;
const LINE_HEIGHT = NotebookLayout.LINE_HEIGHT;

const CSS_W = 700;
const SCALE = CSS_W / PAGE_W;
const CSS_H = Math.round(PAGE_H * SCALE);

const PROVIDER_DEFAULTS = {
  ollama: {
    url: "http://127.0.0.1:11434",
    model: "",
    needsKey: false,
    hint: 'Local Ollama (enable CORS: OLLAMA_ORIGINS="*" ollama serve).',
  },
  local_openai: {
    url: "http://127.0.0.1:1234/v1",
    model: "local-model",
    needsKey: false,
    hint: "LM Studio, llama.cpp server, or vLLM OpenAI endpoint.",
  },
  openrouter: {
    url: "https://openrouter.ai/api/v1",
    model: "meta-llama/llama-3.3-70b-instruct:free",
    needsKey: true,
    hint: "OpenRouter API (openrouter.ai/keys — free & paid models).",
  },
  groq: {
    url: "https://api.groq.com/openai/v1",
    model: "llama-3.3-70b-versatile",
    needsKey: true,
    hint: "Groq Cloud ultra-fast LPU inference (console.groq.com).",
  },
  openai: {
    url: "https://api.openai.com/v1",
    model: "gpt-4o-mini",
    needsKey: true,
    hint: "Official OpenAI Chat Completions API.",
  },
  deepseek: {
    url: "https://api.deepseek.com/v1",
    model: "deepseek-chat",
    needsKey: true,
    hint: "DeepSeek V3 / Reasoner API (platform.deepseek.com).",
  },
  anthropic: {
    url: "https://api.anthropic.com",
    model: "claude-3-5-haiku-latest",
    needsKey: true,
    hint: "Anthropic Claude Messages API (browser-direct).",
  },
  gemini: {
    url: "https://generativelanguage.googleapis.com",
    model: "gemini-2.5-flash",
    needsKey: true,
    hint: "Google Gemini generateContent API (browser-direct).",
  },
  custom_openai: {
    url: "https://api.openai.com/v1",
    model: "gpt-4o-mini",
    needsKey: true,
    hint: "Any OpenAI-compatible Base URL (/v1/chat/completions).",
  },
};

const SYSTEM_PRESET_SUFFIX = {
  concise: "\nBe concise: keep answers under 120 words with tight, punchy notes.",
  detailed: "\nGive a thorough, structured explanation with clear sections and concrete examples.",
  bullets: "\nAnswer primarily using crisp hierarchical bullet points and bold key terms.",
};

const SETTINGS_KEY = "pengpt_browser_settings_v1";
const HISTORY_KEY = "pengpt_browser_notebooks_v1";
const darkMedia = window.matchMedia("(prefers-color-scheme: dark)");

function newSessionId() {
  return "nb_" + Math.random().toString(36).slice(2, 10) + "_" + Date.now().toString(36);
}

const state = {
  sessionId: newSessionId(),
  spread2: true,
  streaming: false,
  controller: null,
  pages: [],
  animQueue: [],
  activeItem: null,
  activePtIdx: 1,
  wordCount: 0,
  lastScrolledPage: -1,
  rawMarkdown: "",
  mdEditMode: false,
  manifest: null,
  activeModelMeta: null,
  allWriters: [],
  writerLabels: {},
  starredWriters: [],
  savedNotebooks: loadHistory(),
  history: [],
  layout: new NotebookLayout(1.0, 42),
  saved: loadSettings(),
};

const els = {
  leftSidebar: document.getElementById("leftSidebar"),
  openSidebarBtn: document.getElementById("openSidebarBtn"),
  closeSidebarBtn: document.getElementById("closeSidebarBtn"),
  railNewBtn: document.getElementById("railNewBtn"),
  railThemeBtn: document.getElementById("railThemeBtn"),
  toggleSearchBtn: document.getElementById("toggleSearchBtn"),
  notebookSearchWrap: document.getElementById("notebookSearchWrap"),
  notebookSearchInput: document.getElementById("notebookSearchInput"),
  newNotebookBtn: document.getElementById("newNotebookBtn"),
  notebookHistoryList: document.getElementById("notebookHistoryList"),
  historyCount: document.getElementById("historyCount"),
  statusPill: document.getElementById("statusPill"),
  mobileStatusText: document.getElementById("mobileStatusText"),
  mobileModelSub: document.getElementById("mobileModelSub"),
  mobileNewBtn: document.getElementById("mobileNewBtn"),
  pagesViewport: document.getElementById("pagesViewport"),
  paperSelect: document.getElementById("paperSelect"),
  paperToneSelect: document.getElementById("paperToneSelect"),
  spreadBtn: document.getElementById("spreadBtn"),
  exportPdfBtn: document.getElementById("exportPdfBtn"),
  quickPdfBtn: document.getElementById("quickPdfBtn"),
  exportSvgBtn: document.getElementById("exportSvgBtn"),
  exportTimelapseBtn: document.getElementById("exportTimelapseBtn"),
  themeBtn: document.getElementById("themeBtn"),
  pagesColumn: document.getElementById("pagesColumn"),
  liveMdPanel: document.getElementById("liveMdPanel"),
  mdPanelToggle: document.getElementById("mdPanelToggle"),
  mdCloseBtn: document.getElementById("mdCloseBtn"),
  mdPulseDot: document.getElementById("mdPulseDot"),
  mdPulseDotOpen: document.getElementById("mdPulseDotOpen"),
  mdFileInput: document.getElementById("mdFileInput"),
  mdImportBtn: document.getElementById("mdImportBtn"),
  mdEditToggleBtn: document.getElementById("mdEditToggleBtn"),
  mdWriteInkBtn: document.getElementById("mdWriteInkBtn"),
  mdCopyBtn: document.getElementById("mdCopyBtn"),
  mdPreviewBody: document.getElementById("mdPreviewBody"),
  mdEditorInput: document.getElementById("mdEditorInput"),
  tuneDock: document.getElementById("tuneDock"),
  tuneTriggerBtn: document.getElementById("tuneTriggerBtn"),
  tuneCloseBtn: document.getElementById("tuneCloseBtn"),
  providerSelect: document.getElementById("providerSelect"),
  baseUrlField: document.getElementById("baseUrlField"),
  baseUrlInput: document.getElementById("baseUrlInput"),
  apiKeyField: document.getElementById("apiKeyField"),
  apiKeyInput: document.getElementById("apiKeyInput"),
  modelSelect: document.getElementById("modelSelect"),
  modelInput: document.getElementById("modelInput"),
  refreshModelsBtn: document.getElementById("refreshModelsBtn"),
  testAiBtn: document.getElementById("testAiBtn"),
  providerHint: document.getElementById("providerHint"),
  systemPromptInput: document.getElementById("systemPromptInput"),
  resetSystemPromptBtn: document.getElementById("resetSystemPromptBtn"),
  checkpointSelect: document.getElementById("checkpointSelect"),
  modelPackSize: document.getElementById("modelPackSize"),
  writerCountLabel: document.getElementById("writerCountLabel"),
  writerFilter: document.getElementById("writerFilter"),
  writerSelect: document.getElementById("writerSelect"),
  prevWriterBtn: document.getElementById("prevWriterBtn"),
  nextWriterBtn: document.getElementById("nextWriterBtn"),
  randWriterBtn: document.getElementById("randWriterBtn"),
  starWriterBtn: document.getElementById("starWriterBtn"),
  writerPreviewCanvas: document.getElementById("writerPreviewCanvas"),
  speedRange: document.getElementById("speedRange"),
  speedVal: document.getElementById("speedVal"),
  tempRange: document.getElementById("tempRange"),
  tempVal: document.getElementById("tempVal"),
  jitterRange: document.getElementById("jitterRange"),
  jitterVal: document.getElementById("jitterVal"),
  promptInput: document.getElementById("promptInput"),
  writeBtn: document.getElementById("writeBtn"),
  composeHint: document.getElementById("composeHint"),
  activeContext: document.getElementById("activeContext"),
};

// ---------- Web Worker RPC Client ----------

// ---------- Web Worker Pool + Variant Cache ----------

const POOL_SIZE = Math.min(4, Math.max(1, navigator.hardwareConcurrency || 2));
const poolSlots = [];
let rpcCounter = 0;
const wordVariantCache = new Map();
const MAX_WORD_CACHE_ENTRIES = 450;

function createWorkerSlot(isPrimary = false) {
  const w = new Worker(new URL("./pen_worker.js", import.meta.url), { type: "module" });
  const slot = { worker: w, pending: new Map(), ready: false, inFlight: 0 };
  w.onmessage = (e) => {
    const msg = e.data;
    if (msg.type === "load_progress") {
      if (isPrimary) {
        const pct = Math.round((msg.received / msg.total) * 100);
        setStatus(`Downloading ${msg.modelId} (${pct}%)...`);
      }
      return;
    }
    const entry = slot.pending.get(msg.id);
    if (!entry) return;
    slot.pending.delete(msg.id);
    if (msg.type === "error") entry.reject(new Error(msg.message));
    else entry.resolve(msg);
  };
  w.onerror = (err) => {
    const msg = err?.message || "PenGPT Web Worker failed to load.";
    for (const [, entry] of slot.pending) entry.reject(new Error(msg));
    slot.pending.clear();
    slot.ready = false;
    if (isPrimary) setStatus(`Worker error: ${msg}`, "error");
  };
  return slot;
}

poolSlots.push(createWorkerSlot(true));

function callSlot(slot, payload) {
  const id = ++rpcCounter;
  slot.inFlight++;
  return new Promise((resolve, reject) => {
    slot.pending.set(id, { resolve, reject });
    slot.worker.postMessage({ ...payload, id });
  }).finally(() => {
    slot.inFlight = Math.max(0, slot.inFlight - 1);
  });
}

function callWorker(payload) {
  if (payload.type === "generate_words") return generateWordsPooled(payload);
  return callSlot(poolSlots[0], payload);
}

async function warmupHelperWorkers(modelId, url) {
  while (poolSlots.length < POOL_SIZE) poolSlots.push(createWorkerSlot(false));
  await Promise.all(
    poolSlots.slice(1).map(async (slot) => {
      slot.ready = false;
      try {
        await callSlot(slot, { type: "load", modelId, url });
        slot.ready = true;
      } catch {
        slot.ready = false;
      }
    })
  );
}

async function generateWordsPooled({ words, writer, temperature, seed }) {
  const list = words || [];
  if (!list.length) return { words: [], elapsedMs: 0 };

  const modelId = state.activeModelMeta?.id || "default";
  const tBucket = Number(temperature ?? 0.45).toFixed(2);
  const results = new Array(list.length);
  const misses = [];

  for (let i = 0; i < list.length; i++) {
    const w = list[i];
    if (w && w.length <= 7) {
      const key = `${modelId}|${writer}|${tBucket}|${w}`;
      const cached = wordVariantCache.get(key);
      if (cached && cached.variants.length >= 2) {
        results[i] = cached.variants[cached.next++ % cached.variants.length];
        continue;
      }
    }
    misses.push({ idx: i, text: w });
  }

  let totalElapsedMs = 0;
  if (misses.length) {
    const ready = poolSlots.filter((s) => s.ready);
    const activeSlots = ready.length ? ready : [poolSlots[0]];
    const useCount = misses.length >= 4 ? Math.min(activeSlots.length, misses.length) : 1;

    if (useCount <= 1) {
      activeSlots.sort((a, b) => a.inFlight - b.inFlight);
      const res = await callSlot(activeSlots[0], {
        type: "generate_words",
        words: misses.map((m) => m.text),
        writer,
        temperature,
        seed,
      });
      totalElapsedMs = res.elapsedMs || 0;
      misses.forEach((m, j) => { results[m.idx] = res.words[j]; });
    } else {
      const chunkSize = Math.ceil(misses.length / useCount);
      const jobs = [];
      for (let c = 0; c < useCount; c++) {
        const sub = misses.slice(c * chunkSize, (c + 1) * chunkSize);
        if (!sub.length) continue;
        jobs.push(
          callSlot(activeSlots[c], {
            type: "generate_words",
            words: sub.map((m) => m.text),
            writer,
            temperature,
            seed: (seed || 42) + c * 997,
          }).then((res) => {
            totalElapsedMs = Math.max(totalElapsedMs, res.elapsedMs || 0);
            sub.forEach((m, j) => { results[m.idx] = res.words[j]; });
          })
        );
      }
      await Promise.all(jobs);
    }

    for (const m of misses) {
      const strokes = results[m.idx];
      if (!m.text || m.text.length > 7 || !strokes || !strokes.length) continue;
      const key = `${modelId}|${writer}|${tBucket}|${m.text}`;
      let entry = wordVariantCache.get(key);
      if (!entry) {
        if (wordVariantCache.size >= MAX_WORD_CACHE_ENTRIES) {
          const oldestKey = wordVariantCache.keys().next().value;
          wordVariantCache.delete(oldestKey);
        }
        entry = { variants: [], next: 0 };
        wordVariantCache.set(key, entry);
      }
      if (entry.variants.length < 2) entry.variants.push(strokes);
    }
  }

  return { words: results, elapsedMs: totalElapsedMs };
}

// ---------- Storage & Theme ----------

function loadSettings() {
  try { return JSON.parse(localStorage.getItem(SETTINGS_KEY) || "{}"); } catch { return {}; }
}

function loadHistory() {
  try {
    const arr = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
    return Array.isArray(arr) ? arr : [];
  } catch { return []; }
}

function saveSettings() {
  const payload = {
    provider: els.providerSelect.value,
    baseUrls: { ...(state.saved.baseUrls || {}), [els.providerSelect.value]: els.baseUrlInput.value },
    apiKeys: { ...(state.saved.apiKeys || {}), [els.providerSelect.value]: els.apiKeyInput.value },
    models: { ...(state.saved.models || {}), [els.providerSelect.value]: getSelectedModel() },
    systemPrompt: els.systemPromptInput.value,
    paper: els.paperSelect.value,
    paperTone: els.paperToneSelect.value,
    spread2: state.spread2,
    sidebarOpen: els.leftSidebar.classList.contains("is-open"),
    mdOpen: els.liveMdPanel.classList.contains("is-open"),
    checkpoint: els.checkpointSelect.value,
    writer: els.writerSelect.value,
    starredWriters: state.starredWriters,
    speed: els.speedRange.value,
    temp: els.tempRange.value,
    jitter: els.jitterRange.value,
  };
  state.saved = payload;
  try { localStorage.setItem(SETTINGS_KEY, JSON.stringify(payload)); } catch {}
  updateContextLabel();
}

function getStoredScheme() {
  try {
    const v = localStorage.getItem("color-scheme");
    return v === "dark" || v === "light" ? v : null;
  } catch { return null; }
}

function isDarkActive() {
  const s = getStoredScheme();
  if (s === "dark") return true;
  if (s === "light") return false;
  return darkMedia.matches;
}

function isDarkPaper() {
  const tone = els.paperToneSelect.value;
  if (tone === "dark") return true;
  if (tone === "cream") return false;
  return isDarkActive();
}

function applyScheme(next) {
  const meta = document.querySelector('meta[name="color-scheme"]');
  try {
    if (next === "dark" || next === "light") {
      localStorage.setItem("color-scheme", next);
      meta.content = next;
    } else {
      localStorage.removeItem("color-scheme");
      meta.content = "light dark";
    }
  } catch {
    meta.content = next || "light dark";
  }
  updateThemeButton();
  redrawAllPages();
  previewCurrentWriter();
}

function updateThemeButton() {
  const s = getStoredScheme();
  els.themeBtn.textContent = s === "dark" ? "Theme: Dark" : s === "light" ? "Theme: Light" : "Theme: Auto";
}

function cycleTheme() {
  const s = getStoredScheme();
  if (s === null) applyScheme(darkMedia.matches ? "light" : "dark");
  else if (s === "dark") applyScheme("light");
  else applyScheme(null);
}

// ---------- Helpers ----------

function getSelectedModel() {
  if (!els.modelSelect.classList.contains("hidden") && els.modelSelect.value) {
    return els.modelSelect.value;
  }
  return els.modelInput.value.trim();
}

function setStatus(text, kind = "") {
  els.statusPill.textContent = text;
  els.statusPill.className = "sb-sub" + (kind ? ` ${kind}` : "");
  els.mobileStatusText.textContent = text;
  els.mobileStatusText.className = "mobile-status-dot" + (kind ? ` ${kind}` : "");
  if (els.composeHint) {
    if (kind === "error") {
      els.composeHint.textContent = text;
      els.composeHint.classList.add("error");
    } else if (kind === "writing") {
      els.composeHint.textContent = text;
      els.composeHint.classList.remove("error");
    } else {
      els.composeHint.textContent = "100% browser-side handwriting · zero backend server";
      els.composeHint.classList.remove("error");
    }
  }
}

function writerDisplayName(w, short = false) {
  const lbl = state.writerLabels[w];
  if (!lbl) return w || "default";
  return short ? lbl : `${lbl} (${w})`;
}

function updateContextLabel() {
  const writer = els.writerSelect.value || "default";
  const pName = els.providerSelect.options[els.providerSelect.selectedIndex]?.textContent?.split(" ")[0] || els.providerSelect.value;
  const mName = getSelectedModel();
  const summary = `${pName}${mName ? ` · ${mName}` : ""} · ${writerDisplayName(writer, true)}`;
  els.activeContext.textContent = summary;
  els.mobileModelSub.textContent = summary;
}

function updateSpreadLayout() {
  const useTwo = state.spread2 && state.pages.length >= 2;
  els.pagesColumn.classList.toggle("spread-2", useTwo);
  els.spreadBtn.classList.toggle("active", state.spread2);
  els.spreadBtn.textContent = state.spread2 ? "2-Page Spread" : "1-Page View";
}

// ---------- Canvas Pages & Dynamic Ink ----------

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

  const committedCanvas = document.createElement("canvas");
  committedCanvas.width = canvas.width;
  committedCanvas.height = canvas.height;
  const committedCtx = committedCanvas.getContext("2d");
  committedCtx.scale(dpr, dpr);
  drawPaperBackground(committedCtx);

  const footer = document.createElement("div");
  footer.className = "page-footer";
  footer.textContent = `Page ${pageIdx + 1}`;

  sheet.appendChild(canvas);
  sheet.appendChild(footer);
  els.pagesColumn.appendChild(sheet);

  const pageObj = { sheet, canvas, ctx, committedCanvas, committedCtx, strokes: [] };
  state.pages.push(pageObj);
  drawPage(pageIdx);
  updateSpreadLayout();
  return pageObj;
}

function ensurePage(pageIdx) {
  while (state.pages.length <= pageIdx) createPage(state.pages.length);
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
  const dark = isDarkPaper();
  ctx.fillStyle = dark ? "#111714" : "#fffdf8";
  ctx.fillRect(0, 0, CSS_W, CSS_H);

  const paper = els.paperSelect.value;
  if (paper === "blank") return;

  ctx.save();
  if (paper === "ruled") {
    const marginX = (MARGIN_LEFT - 0.12) * SCALE;
    ctx.strokeStyle = dark ? "rgba(248, 113, 113, 0.22)" : "rgba(214, 69, 69, 0.22)";
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    ctx.moveTo(marginX, 0);
    ctx.lineTo(marginX, CSS_H);
    ctx.stroke();

    ctx.strokeStyle = dark ? "rgba(110, 231, 183, 0.11)" : "rgba(22, 163, 74, 0.15)";
    ctx.lineWidth = 0.9;
    const step = LINE_HEIGHT * SCALE;
    for (let y = MARGIN_TOP * SCALE; y < CSS_H - 26; y += step) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(CSS_W, y);
      ctx.stroke();
    }
  } else if (paper === "dotted") {
    ctx.fillStyle = dark ? "rgba(134, 239, 172, 0.20)" : "rgba(21, 128, 61, 0.22)";
    const step = LINE_HEIGHT * 0.5 * SCALE;
    for (let y = MARGIN_TOP * SCALE * 0.65; y < CSS_H - 22; y += step) {
      for (let x = 22; x < CSS_W - 18; x += step) ctx.fillRect(x, y, 1.2, 1.2);
    }
  }
  ctx.restore();
}

function strokeStyleFor(item) {
  const dark = isDarkPaper();
  const { kind, bold, code } = item;
  if (dark) {
    if (kind === "h1") return { color: "#86efac", width: 2.05 };
    if (kind === "h2") return { color: "#a7f3d0", width: 1.8 };
    if (kind === "h3") return { color: "#bbf7d0", width: 1.65 };
    if (kind === "question_badge") return { color: "rgba(110, 231, 183, 0.78)", width: 1.75 };
    if (kind === "question") return { color: "#bef264", width: bold ? 1.95 : 1.65 };
    if (kind === "underline") return { color: "rgba(134, 239, 172, 0.72)", width: 1.35 };
    if (kind === "quote_bar") return { color: "rgba(110, 231, 183, 0.45)", width: 2.0 };
    if (kind === "rule") return { color: "rgba(134, 239, 172, 0.30)", width: 1.15 };
    if (kind === "checkbox" || kind === "bullet" || kind === "subbullet") return { color: "#6ee7b7", width: 1.5 };
    if (bold) return { color: "#f0fdf4", width: 2.05 };
    if (code) return { color: "#6ee7b7", width: 1.5 };
    return { color: "#dceee2", width: 1.5 };
  }
  if (kind === "h1") return { color: "#14532d", width: 2.05 };
  if (kind === "h2") return { color: "#166534", width: 1.8 };
  if (kind === "h3") return { color: "#15803d", width: 1.65 };
  if (kind === "question_badge") return { color: "rgba(21, 128, 61, 0.78)", width: 1.75 };
  if (kind === "question") return { color: "#0f3d23", width: bold ? 1.95 : 1.65 };
  if (kind === "underline") return { color: "rgba(21, 128, 61, 0.72)", width: 1.35 };
  if (kind === "quote_bar") return { color: "rgba(21, 128, 61, 0.44)", width: 2.0 };
  if (kind === "rule") return { color: "rgba(21, 128, 61, 0.28)", width: 1.15 };
  if (kind === "checkbox" || kind === "bullet" || kind === "subbullet") return { color: "#15803d", width: 1.5 };
  if (bold) return { color: "#0b2416", width: 2.05 };
  if (code) return { color: "#166534", width: 1.5 };
  return { color: "#162a1e", width: 1.5 };
}

function drawStrokePts(ctx, pts, upTo, style, isCode) {
  if (!pts.length) return;
  const dark = isDarkPaper();
  ctx.save();
  if (isCode && upTo >= pts.length - 1) {
    let minX = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const p of pts) {
      if (p[0] < minX) minX = p[0];
      if (p[0] > maxX) maxX = p[0];
      if (p[1] > maxY) maxY = p[1];
    }
    ctx.fillStyle = dark ? "rgba(110, 231, 183, 0.12)" : "rgba(22, 163, 74, 0.10)";
    ctx.fillRect(minX * SCALE - 2, (maxY - 0.14) * SCALE, (maxX - minX) * SCALE + 4, 0.17 * SCALE);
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
    for (let i = 1; i <= end; i++) ctx.lineTo(pts[i][0] * SCALE, pts[i][1] * SCALE);
  }
  ctx.stroke();
  ctx.restore();
}

function commitStrokeToPage(page, item) {
  if (!page || !page.committedCtx) return;
  drawStrokePts(page.committedCtx, item.pts, item.pts.length - 1, strokeStyleFor(item), item.code);
}

function rebuildCommittedPage(page) {
  if (!page || !page.committedCtx) return;
  drawPaperBackground(page.committedCtx);
  for (const item of page.strokes) {
    drawStrokePts(page.committedCtx, item.pts, item.pts.length - 1, strokeStyleFor(item), item.code);
  }
}

function drawPage(pageIdx) {
  const page = state.pages[pageIdx];
  if (!page) return;
  const { ctx } = page;
  if (page.committedCanvas) {
    ctx.drawImage(page.committedCanvas, 0, 0, CSS_W, CSS_H);
  } else {
    drawPaperBackground(ctx);
    for (const item of page.strokes) drawStrokePts(ctx, item.pts, item.pts.length - 1, strokeStyleFor(item), item.code);
  }

  if (state.activeItem && state.activeItem.page === pageIdx) {
    const item = state.activeItem;
    drawStrokePts(ctx, item.pts, state.activePtIdx, strokeStyleFor(item), item.code);
    const tip = item.pts[Math.min(state.activePtIdx, item.pts.length - 1)];
    ctx.save();
    ctx.fillStyle = isDarkPaper() ? "#4ade80" : "#16a34a";
    ctx.beginPath();
    ctx.arc(tip[0] * SCALE, tip[1] * SCALE, 2.7, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }
}

function redrawAllPages(rebuild = true) {
  for (let i = 0; i < state.pages.length; i++) {
    if (rebuild) rebuildCommittedPage(state.pages[i]);
    drawPage(i);
  }
}

// ---------- Safe Live Markdown Renderer ----------

function appendInlineFormatted(parent, text) {
  const tokenRe = /(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)/g;
  let last = 0;
  for (const m of text.matchAll(tokenRe)) {
    if (m.index > last) parent.appendChild(document.createTextNode(text.slice(last, m.index)));
    const tok = m[0];
    if (tok.startsWith("**") && tok.endsWith("**")) {
      const b = document.createElement("strong");
      b.textContent = tok.slice(2, -2);
      parent.appendChild(b);
    } else if (tok.startsWith("`") && tok.endsWith("`")) {
      const c = document.createElement("code");
      c.textContent = tok.slice(1, -1);
      parent.appendChild(c);
    } else if (tok.startsWith("*") && tok.endsWith("*")) {
      const em = document.createElement("em");
      em.textContent = tok.slice(1, -1);
      parent.appendChild(em);
    }
    last = m.index + tok.length;
  }
  if (last < text.length) parent.appendChild(document.createTextNode(text.slice(last)));
}

function renderLiveMarkdown() {
  if (!state.mdEditMode && els.mdEditorInput.value !== state.rawMarkdown) {
    els.mdEditorInput.value = state.rawMarkdown;
  }
  const body = els.mdPreviewBody;
  body.innerHTML = "";
  if (!state.rawMarkdown.trim()) {
    const empty = document.createElement("div");
    empty.className = "md-empty";
    empty.textContent = "Ask a question to watch structured AI notes stream here alongside your handwriting.";
    body.appendChild(empty);
    return;
  }

  const lines = state.rawMarkdown.split(/\r?\n/);
  let listEl = null;
  let listTag = null;
  const flushList = () => {
    if (listEl) { body.appendChild(listEl); listEl = null; listTag = null; }
  };

  for (const raw of lines) {
    const s = raw.trim();
    if (!s) { flushList(); continue; }
    if (s.startsWith("Q: ")) {
      flushList();
      const pill = document.createElement("div");
      pill.className = "md-q-pill";
      pill.textContent = s;
      body.appendChild(pill);
      continue;
    }
    if (/^[-*_]{3,}$/.test(s)) { flushList(); body.appendChild(document.createElement("hr")); continue; }
    if (s.startsWith("### ")) { flushList(); const h = document.createElement("h3"); appendInlineFormatted(h, s.slice(4)); body.appendChild(h); continue; }
    if (s.startsWith("## ")) { flushList(); const h = document.createElement("h2"); appendInlineFormatted(h, s.slice(3)); body.appendChild(h); continue; }
    if (s.startsWith("# ")) { flushList(); const h = document.createElement("h1"); appendInlineFormatted(h, s.slice(2)); body.appendChild(h); continue; }
    const cb = s.match(/^[-*]\s+\[([ xX])\]\s+(.*)$/);
    if (cb) {
      flushList();
      const row = document.createElement("div");
      row.className = "md-check-row";
      const box = document.createElement("span");
      const checked = cb[1].toLowerCase() === "x";
      box.className = "md-check-box" + (checked ? " checked" : "");
      box.textContent = checked ? "✓" : "";
      const txt = document.createElement("span");
      appendInlineFormatted(txt, cb[2]);
      row.append(box, txt);
      body.appendChild(row);
      continue;
    }
    if (s.startsWith("- ") || s.startsWith("* ")) {
      if (listTag !== "ul") { flushList(); listTag = "ul"; listEl = document.createElement("ul"); }
      const li = document.createElement("li");
      appendInlineFormatted(li, s.slice(2));
      listEl.appendChild(li);
      continue;
    }
    const num = s.match(/^(\d+)[.)]\s+(.*)$/);
    if (num) {
      if (listTag !== "ol") { flushList(); listTag = "ol"; listEl = document.createElement("ol"); }
      const li = document.createElement("li");
      appendInlineFormatted(li, num[2]);
      listEl.appendChild(li);
      continue;
    }
    if (s.startsWith("> ")) {
      flushList();
      const bq = document.createElement("blockquote");
      appendInlineFormatted(bq, s.slice(2));
      body.appendChild(bq);
      continue;
    }
    flushList();
    const p = document.createElement("p");
    appendInlineFormatted(p, s);
    body.appendChild(p);
  }
  flushList();
  body.scrollTop = body.scrollHeight;
  if (!state.mdEditMode && els.mdEditorInput) {
    els.mdEditorInput.scrollTop = els.mdEditorInput.scrollHeight;
  }
}

// ---------- History ----------

function deriveNotebookTitle(md) {
  for (const line of (md || "").split(/\r?\n/)) {
    const s = line.trim();
    if (!s || s === "---") continue;
    return s.replace(/^#+\s*/, "").replace(/^Q:\s*/, "").slice(0, 46);
  }
  return "Untitled Notebook";
}

function saveCurrentNotebookToHistory() {
  const totalStrokes = state.pages.reduce((acc, p) => acc + p.strokes.length, 0);
  if (!totalStrokes && !state.rawMarkdown.trim()) return;

  const entry = {
    id: state.sessionId,
    title: deriveNotebookTitle(state.rawMarkdown),
    updatedAt: Date.now(),
    wordCount: state.wordCount,
    checkpoint: els.checkpointSelect.value,
    writer: els.writerSelect.value,
    rawMarkdown: state.rawMarkdown,
    pages: state.pages.map((p) => p.strokes),
  };

  const idx = state.savedNotebooks.findIndex((x) => x.id === entry.id);
  if (idx >= 0) state.savedNotebooks[idx] = entry;
  else state.savedNotebooks.unshift(entry);
  state.savedNotebooks = state.savedNotebooks.slice(0, 16);

  try {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(state.savedNotebooks));
  } catch {
    state.savedNotebooks = state.savedNotebooks.slice(0, 5);
    try { localStorage.setItem(HISTORY_KEY, JSON.stringify(state.savedNotebooks)); } catch {}
  }
  renderHistoryList();
}

function loadNotebookFromHistory(id) {
  if (state.streaming) stopWriting();
  const entry = state.savedNotebooks.find((x) => x.id === id);
  if (!entry) return;

  state.sessionId = entry.id;
  state.rawMarkdown = entry.rawMarkdown || "";
  renderLiveMarkdown();

  els.pagesColumn.innerHTML = "";
  state.pages = [];
  state.animQueue = [];
  state.activeItem = null;
  state.wordCount = entry.wordCount || 0;
  state.layout = new NotebookLayout(Number(els.jitterRange.value), 42);

  const pagesData = entry.pages && entry.pages.length ? entry.pages : [[]];
  pagesData.forEach((strokes, i) => {
    const pObj = createPage(i);
    pObj.strokes = strokes;
    rebuildCommittedPage(pObj);
    drawPage(i);
  });
  updateSpreadLayout();
  renderHistoryList();
  setStatus(`Loaded · P${state.pages.length} · ${state.wordCount}w`);
  if (window.innerWidth <= 780) setSidebarOpen(false);
}

function deleteHistoryEntry(id, e) {
  e.stopPropagation();
  state.savedNotebooks = state.savedNotebooks.filter((x) => x.id !== id);
  try { localStorage.setItem(HISTORY_KEY, JSON.stringify(state.savedNotebooks)); } catch {}
  renderHistoryList();
}

function renderHistoryList() {
  const q = els.notebookSearchInput.value.trim().toLowerCase();
  const filtered = q
    ? state.savedNotebooks.filter((n) => (n.title + "\n" + (n.rawMarkdown || "")).toLowerCase().includes(q))
    : state.savedNotebooks;

  els.historyCount.textContent = String(state.savedNotebooks.length);
  els.notebookHistoryList.innerHTML = "";

  if (!filtered.length) {
    const empty = document.createElement("div");
    empty.className = "history-empty";
    empty.textContent = q ? "No matching notebooks." : "Your written notebooks appear here.";
    els.notebookHistoryList.appendChild(empty);
    return;
  }

  for (const item of filtered) {
    const row = document.createElement("div");
    row.className = "history-item" + (item.id === state.sessionId ? " active" : "");
    row.onclick = () => loadNotebookFromHistory(item.id);

    const meta = document.createElement("div");
    meta.className = "history-meta";
    const t = document.createElement("div");
    t.className = "history-title";
    t.textContent = item.title || "Untitled";
    const sub = document.createElement("div");
    sub.className = "history-sub";
    const pgCount = (item.pages || []).length || 1;
    sub.textContent = `${pgCount}p · ${item.wordCount || 0}w · ${writerDisplayName(item.writer || "sam", true)}`;
    meta.append(t, sub);

    const del = document.createElement("button");
    del.className = "history-del";
    del.type = "button";
    del.title = "Delete notebook";
    del.textContent = "×";
    del.onclick = (e) => deleteHistoryEntry(item.id, e);

    row.append(meta, del);
    els.notebookHistoryList.appendChild(row);
  }
}

// ---------- Animation & Streaming Pipeline (100% Browser-Side) ----------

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
  const steps = Math.max(baseSpeed, Math.min(520, Math.ceil(state.animQueue.length * 0.55)));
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
        if (pIdx > 0) pageObj.sheet.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
      dirtyPages.add(pIdx);
    }
    if (state.activeItem) {
      dirtyPages.add(state.activeItem.page);
      if (state.activePtIdx >= state.activeItem.pts.length - 1) {
        const pageObj = state.pages[state.activeItem.page];
        pageObj.strokes.push(state.activeItem);
        commitStrokeToPage(pageObj, state.activeItem);
        state.activeItem = null;
      } else {
        state.activePtIdx++;
      }
    }
  }

  for (const p of dirtyPages) drawPage(p);

  if (state.streaming || state.animQueue.length || state.activeItem) {
    scheduleTick();
  } else {
    setWritingUI(false);
    saveCurrentNotebookToHistory();
    if (els.statusPill.textContent.startsWith("Writing")) {
      setStatus(`P${state.pages.length} · ${state.wordCount}w`);
    }
  }
}

function setWritingUI(active) {
  state.streaming = active;
  els.writeBtn.textContent = active ? "Stop" : "Write";
  els.writeBtn.classList.toggle("stop", active);
  els.mdPulseDot.classList.toggle("live", active);
  els.mdPulseDotOpen.classList.toggle("live", active);
}

function pushStrokeItem({ page, kind, text = "", bold = false, italic = false, code = false, strokes }) {
  for (const pts of strokes || []) {
    state.animQueue.push({ page, kind, bold, italic, code, pts });
  }
  scheduleTick();
}

async function streamMarkdownOpsToNotebook({ tokenIterable, signal, questionText = "", appendMarkdown = true }) {
  const writer = els.writerSelect.value;
  const temperature = Number(els.tempRange.value);
  const jitter = Number(els.jitterRange.value);
  const asciiOnly = state.activeModelMeta ? Boolean(state.activeModelMeta.asciiOnly) : true;
  const seed = Math.floor(Math.random() * 100000);

  const layout = state.layout;
  layout.reseed(jitter, seed);
  let firstBlock = !layout.hasContent;

  if (layout.hasContent) {
    layout.ensureSpace(3.0, 0.0);
    if (layout.y > NotebookLayout.MARGIN_TOP + 0.05) layout.newline(0.0, 1.35);
    firstBlock = true;
  }

  let synthWordsTotal = 0;
  let synthTimeMs = 0;

  const parser = new MarkdownStreamParser(asciiOnly);
  const pendingOps = [];
  let streamDone = false;
  let streamErr = null;
  let assistantText = "";
  let wakeConsumer = null;

  const notify = () => {
    if (wakeConsumer) {
      const fn = wakeConsumer;
      wakeConsumer = null;
      fn();
    }
  };

  // Start LLM streaming concurrently so the model warms up / streams while question strokes synthesize
  const producer = (async () => {
    try {
      for await (const tok of tokenIterable) {
        if (signal.aborted) break;
        assistantText += tok;
        if (appendMarkdown) {
          state.rawMarkdown += tok;
          renderLiveMarkdown();
        }
        pendingOps.push(...parser.feed(tok));
        notify();
      }
      pendingOps.push(...parser.finalize());
    } catch (err) {
      if (err?.name !== "AbortError") streamErr = err;
    } finally {
      streamDone = true;
      notify();
    }
  })();

  if (questionText) {
    const qWords = questionText.split(/\s+/).map((w) => sanitizeWord(w, asciiOnly)).filter(Boolean);
    if (qWords.length) {
      layout.ensureSpace(2.2, 0.0);
      if (!firstBlock) layout.newline(0.0, 1.2);
      else {
        layout.x = layout._newLineX(0.0);
        layout.lineStartX = layout.x;
        firstBlock = false;
      }
      pushStrokeItem({ page: layout.page, kind: "question_badge", text: "Q", strokes: layout.makeQuestionBadge() });
      const allQ = ["Q:", ...qWords];
      const qRes = await callWorker({ type: "generate_words", words: allQ, writer, temperature, seed });
      synthTimeMs += qRes.elapsedMs || 0;
      synthWordsTotal += allQ.length;

      allQ.forEach((wTxt, i) => {
        if (signal.aborted) return;
        const { strokes } = layout.placeWord(qRes.words[i], wTxt, { scale: 1.04, indent: 0.0, bold: i === 0 });
        if (strokes.length) {
          state.wordCount++;
          pushStrokeItem({ page: layout.page, kind: "question", text: wTxt, bold: i === 0, strokes });
        }
      });
      layout.newline(0.0, 1.12);
      firstBlock = true;
    }
    if (!signal.aborted && !streamDone && !assistantText) {
      setStatus(`Waiting for ${els.providerSelect.value} (${getSelectedModel() || "model"})...`, "writing");
    }
  }

  let curKind = "para";
  let curScale = 1.0;
  let curIndent = 0.0;
  let headingX0 = null;
  let headingX1 = null;
  let headingY = null;
  let headingPage = layout.page;

  const runStartLine = async (spec) => {
    curKind = spec.kind;
    curScale = spec.scale;
    curIndent = spec.indent;
    headingX0 = headingX1 = headingY = null;

    if (curKind === "blank") {
      layout.newline(0.0, 0.55);
      return;
    }
    if (curKind === "h1" || curKind === "h2" || curKind === "h3") {
      layout.ensureSpace(2.0, curIndent);
    }
    if (!firstBlock) {
      const gap = curKind === "h1" ? 1.35 : curKind === "h2" ? 1.20 : curKind === "h3" || curKind === "hr" ? 1.08 : 1.0;
      layout.newline(curIndent, gap);
    } else {
      layout.x = layout._newLineX(curIndent);
      layout.lineStartX = layout.x;
      firstBlock = false;
    }
    if (curKind === "hr") {
      pushStrokeItem({ page: layout.page, kind: "rule", strokes: layout.makeRule() });
      return;
    }
    if (curKind === "h1" || curKind === "h2" || curKind === "h3") {
      headingX0 = layout.x;
      headingY = layout.y;
      headingPage = layout.page;
    } else if (curKind === "bullet") {
      pushStrokeItem({ page: layout.page, kind: "bullet", strokes: layout.makeBullet(curIndent, false) });
    } else if (curKind === "subbullet") {
      pushStrokeItem({ page: layout.page, kind: "subbullet", strokes: layout.makeBullet(curIndent, true) });
    } else if (curKind === "checkbox") {
      pushStrokeItem({ page: layout.page, kind: "checkbox", strokes: layout.makeCheckbox(curIndent, spec.checked) });
    } else if (curKind === "numbered") {
      const mRes = await callWorker({
        type: "generate_words",
        words: [spec.marker],
        writer,
        temperature,
        seed: seed + synthWordsTotal,
      });
      synthTimeMs += mRes.elapsedMs || 0;
      synthWordsTotal += 1;
      const { strokes } = layout.placeWord(mRes.words[0], spec.marker, {
        scale: 0.98,
        indent: curIndent,
        fixedX: NotebookLayout.MARGIN_LEFT + 0.04,
        advance: false,
      });
      if (strokes.length) pushStrokeItem({ page: layout.page, kind: "marker", text: spec.marker, strokes });
    } else if (curKind === "quote") {
      pushStrokeItem({ page: layout.page, kind: "quote_bar", strokes: layout.makeQuoteBar() });
    }
  };

  const flushWordSpans = async (spans) => {
    if (!spans.length || signal.aborted) return;
    const wRes = await callWorker({
      type: "generate_words",
      words: spans.map((sp) => sp.text),
      writer,
      temperature,
      seed: seed + synthWordsTotal,
    });
    synthTimeMs += wRes.elapsedMs || 0;
    synthWordsTotal += spans.length;

    spans.forEach((sp, idx) => {
      if (signal.aborted) return;
      const { strokes, wrappedBar } = layout.placeWord(wRes.words[idx], sp.text, {
        scale: curScale,
        indent: curIndent,
        bold: sp.bold,
        italic: sp.italic,
        code: sp.code,
        onWrapQuote: curKind === "quote",
      });
      if (wrappedBar) pushStrokeItem({ page: layout.page, kind: "quote_bar", strokes: wrappedBar });
      if (!strokes.length) return;
      state.wordCount++;
      setStatus(`Writing (P${layout.page + 1} · ${state.wordCount}w)...`, "writing");
      if ((curKind === "h1" || curKind === "h2") && layout.lineWords.length) {
        if (layout.page !== headingPage) {
          headingPage = layout.page;
          headingX0 = layout.lineWords[0][0];
          headingY = layout.y;
        }
        headingX1 = layout.lineWords[layout.lineWords.length - 1][1];
      }
      pushStrokeItem({
        page: layout.page,
        kind: curKind,
        text: sp.text,
        bold: sp.bold,
        italic: sp.italic,
        code: sp.code,
        strokes,
      });
    });
  };

  while (!signal.aborted) {
    if (!pendingOps.length) {
      if (streamDone) break;
      await new Promise((r) => { wakeConsumer = r; });
      continue;
    }

    const wordBatch = [];
    const maxBatch = Math.max(8, 6 * Math.max(1, poolSlots.filter((s) => s.ready).length));
    while (pendingOps.length) {
      const nextOp = pendingOps[0];
      if (nextOp.op === "word") {
        wordBatch.push(pendingOps.shift().span);
        if (wordBatch.length >= maxBatch) break;
      } else {
        if (wordBatch.length) break;
        pendingOps.shift();
        if (nextOp.op === "start_line") {
          await runStartLine(nextOp.spec);
        } else if (nextOp.op === "finish_line") {
          if ((curKind === "h1" || curKind === "h2") && headingX0 !== null && headingX1 !== null && headingY !== null) {
            const ul = layout.makeUnderline(headingX0, headingX1, headingY, curKind === "h1");
            if (ul.length) pushStrokeItem({ page: headingPage, kind: "underline", strokes: ul });
          }
        }
      }
    }
    if (wordBatch.length) await flushWordSpans(wordBatch);
  }

  await producer;
  if (streamErr) throw streamErr;
  if (!signal.aborted && !assistantText.trim()) {
    throw new Error(`AI (${els.providerSelect.value}) returned an empty response. Click Test next to Refresh to inspect.`);
  }

  const avgMs = synthWordsTotal ? (synthTimeMs / synthWordsTotal).toFixed(1) : "0";
  setStatus(`P${layout.page + 1} · ${state.wordCount}w · ${avgMs}ms/w`);
  return { assistantText, synthWordsTotal, synthTimeMs };
}

async function startWriting() {
  if (state.streaming) {
    stopWriting();
    return;
  }
  const promptText = els.promptInput.value.trim();
  if (!promptText) return;

  if (state.controller) state.controller.abort();
  state.controller = new AbortController();
  const signal = state.controller.signal;

  if (!state.pages.length) createPage(0);
  if (state.rawMarkdown.trim()) state.rawMarkdown += "\n\n---\n\n";
  state.rawMarkdown += `Q: ${promptText}\n\n`;
  renderLiveMarkdown();

  setWritingUI(true);
  setStatus(`Writing (P${state.pages.length})...`, "writing");
  scheduleTick();

  const provider = els.providerSelect.value;
  const asciiOnly = state.activeModelMeta ? Boolean(state.activeModelMeta.asciiOnly) : true;
  els.promptInput.value = "";
  autoResizeTextarea();

  try {
    const tokenIterable = streamLlmTokens({
      provider,
      prompt: promptText,
      model: getSelectedModel(),
      baseUrl: els.baseUrlInput.value.trim(),
      apiKey: els.apiKeyInput.value.trim(),
      systemPrompt: els.systemPromptInput.value.trim(),
      asciiOnly,
      history: state.history,
      signal,
    });
    const { assistantText } = await streamMarkdownOpsToNotebook({
      tokenIterable,
      signal,
      questionText: promptText,
      appendMarkdown: true,
    });
    if (!signal.aborted && assistantText.trim()) {
      state.history.push({ role: "user", content: promptText });
      state.history.push({ role: "assistant", content: assistantText });
      if (state.history.length > 12) state.history = state.history.slice(-12);
    }
  } catch (err) {
    if (err?.name !== "AbortError") {
      console.error("[PenGPT AI Error]", err);
      setStatus(`Error: ${err.message}`, "error");
      if (!els.promptInput.value) {
        els.promptInput.value = promptText;
        autoResizeTextarea();
      }
    }
  } finally {
    state.streaming = false;
    scheduleTick();
  }
}

async function writeMarkdownToNotebook() {
  if (state.streaming) stopWriting();
  if (state.mdEditMode) {
    state.rawMarkdown = els.mdEditorInput.value;
    setMdEditMode(false);
  }
  const mdText = state.rawMarkdown.trim();
  if (!mdText) {
    setStatus("Nothing in AI Notes to handwrite.", "error");
    return;
  }

  if (state.controller) state.controller.abort();
  state.controller = new AbortController();
  const signal = state.controller.signal;

  if (!state.pages.length) createPage(0);
  setWritingUI(true);
  setStatus(`Writing notes (P${state.pages.length})...`, "writing");
  scheduleTick();

  async function* chunkLines(text) {
    const lines = text.split(/\r?\n/);
    for (let i = 0; i < lines.length; i++) {
      if (signal.aborted) break;
      yield lines[i] + (i < lines.length - 1 ? "\n" : "");
    }
  }

  try {
    await streamMarkdownOpsToNotebook({
      tokenIterable: chunkLines(mdText),
      signal,
      questionText: "",
      appendMarkdown: false,
    });
  } catch (err) {
    if (err?.name !== "AbortError") {
      console.error("[PenGPT AI Error]", err);
      setStatus(`Error: ${err.message}`, "error");
      if (!els.promptInput.value) {
        els.promptInput.value = promptText;
        autoResizeTextarea();
      }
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
  saveCurrentNotebookToHistory();
  setStatus(`Stopped · P${state.pages.length}`);
}

function createNewNotebook() {
  if (state.streaming) stopWriting();
  saveCurrentNotebookToHistory();
  state.sessionId = newSessionId();
  state.history = [];
  state.rawMarkdown = "";
  state.layout = new NotebookLayout(Number(els.jitterRange.value), 42);
  renderLiveMarkdown();
  resetPages();
  renderHistoryList();
  setStatus("Ready");
}

// ---------- SVG & Timelapse Export ----------

function strokeLengthPx(pts, S) {
  let len = 0;
  for (let i = 1; i < pts.length; i++) {
    len += Math.hypot((pts[i][0] - pts[i - 1][0]) * S, (pts[i][1] - pts[i - 1][1]) * S);
  }
  return Math.max(1.5, len);
}

function exportSvg(animated = false) {
  const hasStrokes = state.pages.some((p) => p.strokes.length > 0);
  if (!hasStrokes) return;
  const dark = isDarkPaper();
  const S = 100;
  const pageGap = 0.4;
  const w = Math.round(PAGE_W * S);
  const totalH = Math.round((state.pages.length * PAGE_H + (state.pages.length - 1) * pageGap) * S);

  let totalLen = 0;
  if (animated) {
    for (const p of state.pages) for (const item of p.strokes) totalLen += strokeLengthPx(item.pts, S);
  }
  const totalDur = Math.min(18, Math.max(5.5, state.wordCount * 0.11));
  let cumLen = 0;

  let body = animated
    ? `<style>@keyframes penDraw{to{stroke-dashoffset:0;}}path.tl{animation-name:penDraw;animation-timing-function:linear;animation-fill-mode:forwards;}</style>`
    : "";
  body += `<rect width="100%" height="100%" fill="${dark ? "#080b09" : "#edf4ef"}"/>`;
  state.pages.forEach((p, idx) => {
    const oy = idx * (PAGE_H + pageGap) * S;
    body += `<rect x="0" y="${oy.toFixed(1)}" width="${w}" height="${(PAGE_H * S).toFixed(1)}" fill="${dark ? "#111714" : "#fffdf8"}" stroke="${dark ? "#22332a" : "#d4e2d8"}"/>`;
    if (els.paperSelect.value === "ruled") {
      const mx = ((MARGIN_LEFT - 0.12) * S).toFixed(1);
      body += `<line x1="${mx}" y1="${oy.toFixed(1)}" x2="${mx}" y2="${(oy + PAGE_H * S).toFixed(1)}" stroke="rgba(214,69,69,0.22)" stroke-width="1"/>`;
      for (let y = MARGIN_TOP; y < PAGE_H - 0.30; y += LINE_HEIGHT) {
        const ly = (oy + y * S).toFixed(1);
        body += `<line x1="0" y1="${ly}" x2="${w}" y2="${ly}" stroke="${dark ? "rgba(110,231,183,0.12)" : "rgba(22,163,74,0.16)"}" stroke-width="1"/>`;
      }
    }
    for (const item of p.strokes) {
      const st = strokeStyleFor(item);
      const d = item.pts.map((pt, i) => `${i ? "L" : "M"}${(pt[0] * S).toFixed(1)} ${(oy + pt[1] * S).toFixed(1)}`).join(" ");
      if (animated) {
        const segLen = strokeLengthPx(item.pts, S);
        const delay = (cumLen / Math.max(1, totalLen)) * totalDur;
        const dur = Math.max(0.03, (segLen / Math.max(1, totalLen)) * totalDur);
        cumLen += segLen;
        body += `<path class="tl" d="${d}" fill="none" stroke="${st.color}" stroke-width="${(st.width * 0.9).toFixed(2)}" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="${segLen.toFixed(1)}" stroke-dashoffset="${segLen.toFixed(1)}" style="animation-duration:${dur.toFixed(3)}s;animation-delay:${delay.toFixed(3)}s"/>`;
      } else {
        body += `<path d="${d}" fill="none" stroke="${st.color}" stroke-width="${(st.width * 0.9).toFixed(2)}" stroke-linecap="round" stroke-linejoin="round"/>`;
      }
    }
  });

  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${totalH}" width="${w}" height="${totalH}">${body}</svg>`;
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([svg], { type: "image/svg+xml" }));
  a.download = animated ? "pengpt_timelapse.svg" : "pengpt_notebook.svg";
  a.click();
}

function exportPdf() {
  const pendingByPage = new Map();
  if (state.activeItem) {
    pendingByPage.set(state.activeItem.page, [state.activeItem]);
  }
  for (const item of state.animQueue) {
    if (!pendingByPage.has(item.page)) pendingByPage.set(item.page, []);
    pendingByPage.get(item.page).push(item);
  }
  const totalPages = Math.max(state.pages.length, ...[...pendingByPage.keys()].map((k) => k + 1), 0);
  const pagesForPdf = [];
  let hasAnyStroke = false;
  for (let i = 0; i < totalPages; i++) {
    const committed = state.pages[i]?.strokes || [];
    const queued = pendingByPage.get(i) || [];
    const combined = committed.concat(queued);
    if (combined.length) hasAnyStroke = true;
    pagesForPdf.push({ strokes: combined });
  }
  if (!hasAnyStroke) {
    setStatus(
      state.rawMarkdown.trim()
        ? "Click Write Ink in AI Notes first to convert notes to pages before exporting PDF."
        : "Write notes first before exporting PDF.",
      "error"
    );
    return;
  }
  const blob = exportNotebookPdfBlob({
    pages: pagesForPdf,
    pageW: PAGE_W,
    pageH: PAGE_H,
    marginLeft: MARGIN_LEFT,
    marginTop: MARGIN_TOP,
    lineHeight: LINE_HEIGHT,
    paper: els.paperSelect.value,
    darkPaper: isDarkPaper(),
    cssW: CSS_W,
    strokeStyleFor,
  });
  const a = document.createElement("a");
  const url = URL.createObjectURL(blob);
  a.href = url;
  a.download = "pengpt_notes.pdf";
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
  setStatus(`Exported PDF (${pagesForPdf.length}p)`);
}

// ---------- Author Finder ----------

function renderWriterOptions(preferred) {
  const query = els.writerFilter.value.trim().toLowerCase();
  const stars = new Set(state.starredWriters);
  const ordered = [
    ...state.allWriters.filter((w) => stars.has(w)),
    ...state.allWriters.filter((w) => !stars.has(w)),
  ];
  const filtered = query
    ? ordered.filter((w) => w.toLowerCase().includes(query) || (state.writerLabels[w] || "").toLowerCase().includes(query))
    : ordered;

  els.writerSelect.innerHTML = "";
  for (const w of filtered) {
    const opt = document.createElement("option");
    opt.value = w;
    const base = writerDisplayName(w, false);
    opt.textContent = stars.has(w) ? `★ ${base}` : base;
    els.writerSelect.appendChild(opt);
  }
  els.writerCountLabel.textContent = `${filtered.length} / ${state.allWriters.length}`;

  if (preferred && filtered.includes(preferred)) els.writerSelect.value = preferred;
  else if (filtered.length && !filtered.includes(els.writerSelect.value)) els.writerSelect.value = filtered[0];
  updateStarBtn();
}

function updateStarBtn() {
  const cur = els.writerSelect.value;
  const starred = state.starredWriters.includes(cur);
  els.starWriterBtn.classList.toggle("starred", starred);
  els.starWriterBtn.innerHTML = starred ? "&#9733;" : "&#9734;";
}

function drawPreviewBackground(ctx, w, h) {
  const dark = isDarkActive();
  ctx.fillStyle = dark ? "#111714" : "#fffdf8";
  ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = dark ? "rgba(110, 231, 183, 0.18)" : "rgba(21, 128, 61, 0.22)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, 42);
  ctx.lineTo(w, 42);
  ctx.stroke();
}

async function previewCurrentWriter() {
  const writer = els.writerSelect.value;
  if (!writer) return;
  const canvas = els.writerPreviewCanvas;
  const ctx = canvas.getContext("2d");
  drawPreviewBackground(ctx, canvas.width, canvas.height);

  try {
    const words = ["The", "quick", "brown", "fox"];
    const res = await callWorker({
      type: "generate_words",
      words,
      writer,
      temperature: Number(els.tempRange.value),
      seed: 42,
    });
    if (els.writerSelect.value !== writer) return;

    drawPreviewBackground(ctx, canvas.width, canvas.height);
    const lay = new NotebookLayout(0.5, 42);
    lay.y = 0.52;
    lay.x = 0.16;
    lay.lineStartX = lay.x;
    const P_SCALE = 82;
    ctx.save();
    ctx.strokeStyle = isDarkActive() ? "#86efac" : "#15803d";
    ctx.lineWidth = 1.4;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    words.forEach((wTxt, i) => {
      const { strokes } = lay.placeWord(res.words[i], wTxt, { scale: 1.0 });
      for (const st of strokes) {
        if (!st.length) continue;
        ctx.beginPath();
        ctx.moveTo(st[0][0] * P_SCALE, st[0][1] * P_SCALE);
        for (let k = 1; k < st.length; k++) ctx.lineTo(st[k][0] * P_SCALE, st[k][1] * P_SCALE);
        ctx.stroke();
      }
    });
    ctx.restore();
  } catch {}
}

function stepWriter(delta) {
  const opts = Array.from(els.writerSelect.options);
  if (!opts.length) return;
  const idx = Math.max(0, els.writerSelect.selectedIndex);
  els.writerSelect.value = opts[(idx + delta + opts.length) % opts.length].value;
  updateStarBtn();
  saveSettings();
  previewCurrentWriter();
}

function shuffleWriter() {
  const opts = Array.from(els.writerSelect.options);
  if (!opts.length) return;
  els.writerSelect.value = opts[Math.floor(Math.random() * opts.length)].value;
  updateStarBtn();
  saveSettings();
  previewCurrentWriter();
}

// ---------- Models & Providers ----------

function populateModelsDropdown(models, preferred) {
  els.modelSelect.innerHTML = "";
  const list = [...(models || [])];
  if (preferred && !list.includes(preferred)) {
    list.unshift(preferred);
  }
  if (list.length) {
    for (const m of list) {
      const opt = document.createElement("option");
      opt.value = m;
      opt.textContent = m;
      els.modelSelect.appendChild(opt);
    }
    if (preferred && list.includes(preferred)) els.modelSelect.value = preferred;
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
    let models = [];
    if (provider === "ollama") {
      const res = await listOllamaModels(els.baseUrlInput.value.trim());
      models = res.models;
      if (res.error && !models.length) {
        els.providerHint.textContent = `Ollama not reached (${res.error}). Start with: OLLAMA_ORIGINS="*" ollama serve`;
      } else {
        els.providerHint.textContent = PROVIDER_DEFAULTS.ollama.hint;
      }
    } else if (["local_openai", "openrouter", "groq", "openai", "deepseek", "custom_openai"].includes(provider)) {
      const res = await listOpenAICompatModels(els.baseUrlInput.value.trim(), els.apiKeyInput.value.trim());
      models = res.models;
    } else if (provider === "anthropic") {
      models = ["claude-3-5-haiku-latest", "claude-sonnet-4-20250514", "claude-3-7-sonnet-latest"];
    } else if (provider === "gemini") {
      models = ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"];
    }
    const savedModel = (state.saved.models || {})[provider] || PROVIDER_DEFAULTS[provider]?.model || "";
    populateModelsDropdown(models, savedModel);
    if (!models.length && savedModel) els.modelInput.value = savedModel;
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

async function selectModelPack(packId, preferredWriter = null) {
  const entry = (state.manifest?.models || []).find((m) => m.id === packId) || state.manifest?.models?.[0];
  if (!entry) throw new Error("No PenGPT .penpack models found in manifest.json");
  state.activeModelMeta = entry;
  els.checkpointSelect.value = entry.id;
  els.modelPackSize.textContent = `${(entry.sizeBytes / 1024).toFixed(0)} KB`;
  setStatus(`Loading ${entry.id}...`);

  // Populate curated authors immediately so Author Style is visible even while weights load
  const labels = entry.writerLabels || {};
  const eagerCurated = Object.keys(labels);
  if (eagerCurated.length) {
    state.allWriters = eagerCurated;
    state.writerLabels = labels;
    renderWriterOptions(preferredWriter || entry.defaultWriter || eagerCurated[0]);
  }

  const modelUrl = new URL(`./models/${entry.id}`, window.location.href).href;
  poolSlots[0].ready = false;
  const res = await callSlot(poolSlots[0], {
    type: "load",
    modelId: entry.id,
    url: modelUrl,
  });
  poolSlots[0].ready = true;
  // Warm up extra CPU worker threads from IndexedDB in background
  warmupHelperWorkers(entry.id, modelUrl);

  const curated = Object.keys(labels).filter((k) => res.writers.includes(k));
  const rest = res.writers.filter((w) => !labels[w]);
  state.allWriters = [...curated, ...rest];
  state.writerLabels = labels;

  const targetWriter = preferredWriter && res.writers.includes(preferredWriter)
    ? preferredWriter
    : (entry.defaultWriter || res.defaultWriter);
  renderWriterOptions(targetWriter);
  updateContextLabel();
  previewCurrentWriter();
  setStatus(res.cached ? "Ready (cached)" : "Ready");
}

function syncMobileBottomOffset() {
  const dock = document.querySelector(".compose-dock");
  if (!dock) return;
  if (window.innerWidth <= 780) {
    const h = Math.ceil(dock.getBoundingClientRect().height + 20);
    document.documentElement.style.setProperty("--mobile-md-bottom", `${h}px`);
  } else {
    document.documentElement.style.removeProperty("--mobile-md-bottom");
  }
}

function autoResizeTextarea() {
  const ta = els.promptInput;
  ta.style.height = "auto";
  ta.style.height = Math.min(ta.scrollHeight, 140) + "px";
  syncMobileBottomOffset();
}

// ---------- Morphing Panels & Events ----------

function setSidebarOpen(open) {
  els.leftSidebar.classList.toggle("is-open", open);
  saveSettings();
}

function setMdPanelOpen(open) {
  els.liveMdPanel.classList.toggle("is-open", open);
  saveSettings();
}

function setTuneOpen(open) {
  els.tuneDock.classList.toggle("is-open", open);
}

els.openSidebarBtn.onclick = () => setSidebarOpen(true);
els.leftSidebar.querySelector(".rail-collapsed")?.addEventListener("click", (e) => {
  if (!e.target.closest("#railNewBtn, #railThemeBtn")) setSidebarOpen(true);
});
els.closeSidebarBtn.onclick = () => setSidebarOpen(false);
els.activeContext.onclick = () => setSidebarOpen(true);
els.railNewBtn.onclick = (e) => { e.stopPropagation(); createNewNotebook(); };
els.newNotebookBtn.onclick = () => {
  createNewNotebook();
  if (window.innerWidth <= 780) setSidebarOpen(false);
};
els.mobileNewBtn.onclick = createNewNotebook;
els.pagesViewport.onclick = () => {
  if (window.innerWidth <= 780) {
    if (els.leftSidebar.classList.contains("is-open")) setSidebarOpen(false);
    if (els.tuneDock.classList.contains("is-open")) setTuneOpen(false);
  }
};
els.railThemeBtn.onclick = (e) => { e.stopPropagation(); cycleTheme(); };
els.themeBtn.onclick = cycleTheme;

els.toggleSearchBtn.onclick = () => {
  const hidden = els.notebookSearchWrap.classList.toggle("hidden");
  if (!hidden) els.notebookSearchInput.focus();
};
els.notebookSearchInput.oninput = renderHistoryList;

function setMdEditMode(edit) {
  state.mdEditMode = edit;
  els.mdEditToggleBtn.classList.toggle("active", edit);
  els.mdEditToggleBtn.textContent = edit ? "Preview" : "Edit";
  els.mdPreviewBody.classList.toggle("hidden", edit);
  els.mdEditorInput.classList.toggle("hidden", !edit);
  if (edit) {
    els.mdEditorInput.value = state.rawMarkdown;
    els.mdEditorInput.focus();
  } else {
    state.rawMarkdown = els.mdEditorInput.value;
    renderLiveMarkdown();
    saveCurrentNotebookToHistory();
  }
}

els.mdPanelToggle.onclick = () => setMdPanelOpen(true);
els.mdCloseBtn.onclick = () => setMdPanelOpen(false);
els.mdEditToggleBtn.onclick = () => setMdEditMode(!state.mdEditMode);
els.mdEditorInput.oninput = () => {
  state.rawMarkdown = els.mdEditorInput.value;
};
els.mdImportBtn.onclick = () => els.mdFileInput.click();
els.mdFileInput.onchange = async () => {
  const file = els.mdFileInput.files?.[0];
  els.mdFileInput.value = "";
  if (!file) return;
  try {
    const text = await file.text();
    state.rawMarkdown = text;
    if (state.mdEditMode) els.mdEditorInput.value = text;
    renderLiveMarkdown();
    saveCurrentNotebookToHistory();
    setMdPanelOpen(true);
    setStatus(`Imported ${file.name} — click Write Ink to handwrite`);
  } catch (err) {
    setStatus(`Failed to read file: ${err.message}`, "error");
  }
};
els.mdWriteInkBtn.onclick = writeMarkdownToNotebook;
els.mdCopyBtn.onclick = async () => {
  if (!state.rawMarkdown) return;
  try {
    await navigator.clipboard.writeText(state.rawMarkdown);
    els.mdCopyBtn.textContent = "Copied";
    setTimeout(() => (els.mdCopyBtn.textContent = "Copy"), 1200);
  } catch {}
};

els.tuneTriggerBtn.onclick = () => setTuneOpen(true);
els.tuneCloseBtn.onclick = () => setTuneOpen(false);

els.paperSelect.onchange = () => { redrawAllPages(); saveSettings(); };
els.paperToneSelect.onchange = () => { redrawAllPages(); saveSettings(); };
els.spreadBtn.onclick = () => {
  state.spread2 = !state.spread2;
  updateSpreadLayout();
  saveSettings();
};
els.exportPdfBtn.onclick = exportPdf;
els.quickPdfBtn.onclick = exportPdf;
els.exportSvgBtn.onclick = () => exportSvg(false);
els.exportTimelapseBtn.onclick = () => exportSvg(true);

els.writeBtn.onclick = startWriting;
els.promptInput.addEventListener("input", autoResizeTextarea);
els.promptInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    startWriting();
  }
});

els.providerSelect.onchange = () => { applyProviderFields(); saveSettings(); };
els.baseUrlInput.onchange = saveSettings;
els.apiKeyInput.onchange = saveSettings;
els.modelInput.onchange = () => { saveSettings(); updateContextLabel(); };
els.modelSelect.onchange = () => { saveSettings(); updateContextLabel(); };
els.refreshModelsBtn.onclick = refreshModels;
els.testAiBtn.onclick = async () => {
  els.testAiBtn.disabled = true;
  els.testAiBtn.textContent = "...";
  try {
    const res = await testLlmConnection({
      provider: els.providerSelect.value,
      baseUrl: els.baseUrlInput.value.trim(),
      apiKey: els.apiKeyInput.value.trim(),
      model: getSelectedModel(),
    });
    els.providerHint.textContent = res.detail;
    setStatus(res.detail, res.ok ? "" : "error");
  } finally {
    els.testAiBtn.disabled = false;
    els.testAiBtn.textContent = "Test";
  }
};
els.systemPromptInput.onchange = saveSettings;
els.resetSystemPromptBtn.onclick = () => {
  const asciiOnly = state.activeModelMeta ? Boolean(state.activeModelMeta.asciiOnly) : true;
  els.systemPromptInput.value = buildDefaultSystemPrompt(asciiOnly);
  saveSettings();
};
document.querySelectorAll(".preset-chip[data-sys]").forEach((btn) => {
  btn.onclick = () => {
    const asciiOnly = state.activeModelMeta ? Boolean(state.activeModelMeta.asciiOnly) : true;
    const extra = SYSTEM_PRESET_SUFFIX[btn.dataset.sys] || "";
    els.systemPromptInput.value = buildDefaultSystemPrompt(asciiOnly) + extra;
    saveSettings();
  };
});

els.writerFilter.oninput = () => renderWriterOptions(els.writerSelect.value);
els.writerSelect.onchange = () => { updateStarBtn(); saveSettings(); previewCurrentWriter(); };
els.prevWriterBtn.onclick = () => stepWriter(-1);
els.nextWriterBtn.onclick = () => stepWriter(1);
els.randWriterBtn.onclick = shuffleWriter;
els.starWriterBtn.onclick = () => {
  const cur = els.writerSelect.value;
  if (!cur) return;
  if (state.starredWriters.includes(cur)) state.starredWriters = state.starredWriters.filter((w) => w !== cur);
  else state.starredWriters = [cur, ...state.starredWriters];
  renderWriterOptions(cur);
  saveSettings();
};

els.speedRange.oninput = () => { els.speedVal.textContent = `${els.speedRange.value}x`; saveSettings(); };
els.tempRange.oninput = () => { els.tempVal.textContent = Number(els.tempRange.value).toFixed(2); saveSettings(); };
els.jitterRange.oninput = () => { els.jitterVal.textContent = Number(els.jitterRange.value).toFixed(1); saveSettings(); };

els.checkpointSelect.onchange = async () => {
  els.writerFilter.value = "";
  await selectModelPack(els.checkpointSelect.value);
  saveSettings();
};

window.addEventListener("storage", (e) => {
  if (e.key === "color-scheme") {
    document.querySelector('meta[name="color-scheme"]').content = getStoredScheme() || "light dark";
    updateThemeButton();
    redrawAllPages();
    previewCurrentWriter();
  }
});

darkMedia.addEventListener("change", () => {
  if (getStoredScheme() === null) {
    redrawAllPages();
    previewCurrentWriter();
  }
});

async function init() {
  const s = state.saved;
  if (typeof s.spread2 === "boolean") state.spread2 = s.spread2;
  if (Array.isArray(s.starredWriters)) state.starredWriters = s.starredWriters;
  if (window.innerWidth <= 780) {
    els.leftSidebar.classList.remove("is-open");
    els.liveMdPanel.classList.remove("is-open");
  } else {
    if (typeof s.sidebarOpen === "boolean") els.leftSidebar.classList.toggle("is-open", s.sidebarOpen);
    if (typeof s.mdOpen === "boolean") els.liveMdPanel.classList.toggle("is-open", s.mdOpen);
  }

  resetPages();
  renderHistoryList();
  renderLiveMarkdown();
  updateThemeButton();

  if (s.paper) els.paperSelect.value = s.paper;
  if (s.paperTone) els.paperToneSelect.value = s.paperTone;
  if (s.provider) els.providerSelect.value = s.provider;
  els.systemPromptInput.value = s.systemPrompt ? s.systemPrompt : buildDefaultSystemPrompt(true);
  if (s.speed) { els.speedRange.value = s.speed; els.speedVal.textContent = `${s.speed}x`; }
  if (s.temp) { els.tempRange.value = s.temp; els.tempVal.textContent = Number(s.temp).toFixed(2); }
  if (s.jitter) { els.jitterRange.value = s.jitter; els.jitterVal.textContent = Number(s.jitter).toFixed(1); }

  els.promptInput.value = DEFAULT_PROMPT;
  autoResizeTextarea();

  const manResp = await fetch("./models/manifest.json");
  if (!manResp.ok) throw new Error("Missing models/manifest.json");
  state.manifest = await manResp.json();

  els.checkpointSelect.innerHTML = "";
  for (const m of state.manifest.models || []) {
    const opt = document.createElement("option");
    opt.value = m.id;
    opt.textContent = `${m.label} (${m.writers} writers)`;
    els.checkpointSelect.appendChild(opt);
  }

  const wantedPack = s.checkpoint && state.manifest.models.some((m) => m.id === s.checkpoint)
    ? s.checkpoint
    : state.manifest.defaultModel;

  applyProviderFields();
  await selectModelPack(wantedPack, s.writer);

  redrawAllPages();
  updateSpreadLayout();
  updateContextLabel();

  requestAnimationFrame(() => {
    document.body.classList.remove("preload");
    syncMobileBottomOffset();
  });

  const dock = document.querySelector(".compose-dock");
  if (dock && typeof ResizeObserver !== "undefined") {
    new ResizeObserver(syncMobileBottomOffset).observe(dock);
  }
  window.addEventListener("resize", syncMobileBottomOffset);
}

init().catch((err) => {
  document.body.classList.remove("preload");
  setStatus(`Init error: ${err.message}`, "error");
});
