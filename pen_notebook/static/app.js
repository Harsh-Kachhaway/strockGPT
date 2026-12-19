// Notebook geometry constants matching app/layout.py (dense ~33 lines/page, neat small lettering)
const PAGE_W = 8.4;
const PAGE_H = 11.8;
const MARGIN_LEFT = 0.66;
const MARGIN_TOP = 0.64;
const LINE_HEIGHT = 0.32;

const CSS_W = 700;
const SCALE = CSS_W / PAGE_W;
const CSS_H = Math.round(PAGE_H * SCALE);

const PROVIDER_DEFAULTS = {
  ollama: { url: "http://127.0.0.1:11434", model: "", needsKey: false, hint: "Local Ollama server (auto-detects models)." },
  local_openai: { url: "http://127.0.0.1:1234/v1", model: "local-model", needsKey: false, hint: "LM Studio, llama.cpp server, or vLLM." },
  openai: { url: "https://api.openai.com/v1", model: "gpt-4o-mini", needsKey: true, hint: "OpenAI or compatible cloud API." },
  anthropic: { url: "https://api.anthropic.com", model: "claude-3-5-haiku-latest", needsKey: true, hint: "Anthropic Claude Messages API." },
  gemini: { url: "https://generativelanguage.googleapis.com", model: "gemini-2.5-flash", needsKey: true, hint: "Google Gemini generateContent API." },
};

const SETTINGS_KEY = "pengpt_notebook_settings_v3";
const HISTORY_KEY = "pengpt_saved_notebooks_v1";
const darkMedia = window.matchMedia("(prefers-color-scheme: dark)");

function newSessionId() {
  return "nb_" + Math.random().toString(36).slice(2, 10) + "_" + Date.now().toString(36);
}

const state = {
  sessionId: newSessionId(),
  spread2: true,
  streaming: false,
  controller: null,
  pages: [], // { sheet, canvas, ctx, strokes: [] }
  animQueue: [],
  activeItem: null,
  activePtIdx: 1,
  wordCount: 0,
  lastScrolledPage: -1,
  rawMarkdown: "",
  mdShowRaw: false,
  allWriters: [],
  writerLabels: {},
  starredWriters: [],
  savedNotebooks: loadHistory(),
  previewAbort: null,
  defaults: { prompt: "", md: "" },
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
  exportSvgBtn: document.getElementById("exportSvgBtn"),
  exportTimelapseBtn: document.getElementById("exportTimelapseBtn"),
  themeBtn: document.getElementById("themeBtn"),
  pagesColumn: document.getElementById("pagesColumn"),
  liveMdPanel: document.getElementById("liveMdPanel"),
  mdPanelToggle: document.getElementById("mdPanelToggle"),
  mdCloseBtn: document.getElementById("mdCloseBtn"),
  mdPulseDot: document.getElementById("mdPulseDot"),
  mdPulseDotOpen: document.getElementById("mdPulseDotOpen"),
  mdRawToggleBtn: document.getElementById("mdRawToggleBtn"),
  mdCopyBtn: document.getElementById("mdCopyBtn"),
  mdPreviewBody: document.getElementById("mdPreviewBody"),
  mdRawBody: document.getElementById("mdRawBody"),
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
  providerHint: document.getElementById("providerHint"),
  checkpointSelect: document.getElementById("checkpointSelect"),
  writerCountLabel: document.getElementById("writerCountLabel"),
  writerFilter: document.getElementById("writerFilter"),
  writerSelect: document.getElementById("writerSelect"),
  prevWriterBtn: document.getElementById("prevWriterBtn"),
  nextWriterBtn: document.getElementById("nextWriterBtn"),
  randWriterBtn: document.getElementById("randWriterBtn"),
  starWriterBtn: document.getElementById("starWriterBtn"),
  writerPreviewCanvas: document.getElementById("writerPreviewCanvas"),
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
    return JSON.parse(localStorage.getItem(SETTINGS_KEY) || "{}");
  } catch {
    return {};
  }
}

function loadHistory() {
  try {
    const arr = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
    return Array.isArray(arr) ? arr : [];
  } catch {
    return [];
  }
}

function saveSettings() {
  const payload = {
    provider: els.providerSelect.value,
    baseUrls: { ...(state.saved.baseUrls || {}), [els.providerSelect.value]: els.baseUrlInput.value },
    apiKeys: { ...(state.saved.apiKeys || {}), [els.providerSelect.value]: els.apiKeyInput.value },
    models: { ...(state.saved.models || {}), [els.providerSelect.value]: getSelectedModel() },
    paper: els.paperSelect.value,
    paperTone: els.paperToneSelect.value,
    spread2: state.spread2,
    sidebarOpen: els.leftSidebar.classList.contains("is-open"),
    mdOpen: els.liveMdPanel.classList.contains("is-open"),
    checkpoint: els.checkpointSelect.value,
    writer: els.writerSelect.value,
    starredWriters: state.starredWriters,
    engine: els.engineSelect.value,
    speed: els.speedRange.value,
    temp: els.tempRange.value,
    jitter: els.jitterRange.value,
  };
  state.saved = payload;
  try {
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(payload));
  } catch {
    // ignore storage quota errors
  }
  updateContextLabel();
}

// ---------- Color Scheme (System / Dark / Light) ----------

function getStoredScheme() {
  try {
    const v = localStorage.getItem("color-scheme");
    return v === "dark" || v === "light" ? v : null;
  } catch {
    return null;
  }
}

function isDarkActive() {
  const stored = getStoredScheme();
  if (stored === "dark") return true;
  if (stored === "light") return false;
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
  if (els.leftSidebar.classList.contains("is-open")) previewCurrentWriter();
}

function updateThemeButton() {
  const s = getStoredScheme();
  const label = s === "dark" ? "Theme: Dark" : s === "light" ? "Theme: Light" : "Theme: Auto";
  els.themeBtn.textContent = label;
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

// ---------- Notebook Pages & Dynamic Ink Canvas ----------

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
  updateSpreadLayout();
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
    const firstY = MARGIN_TOP * SCALE;
    for (let y = firstY; y < CSS_H - 26; y += step) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(CSS_W, y);
      ctx.stroke();
    }
  } else if (paper === "dotted") {
    ctx.fillStyle = dark ? "rgba(134, 239, 172, 0.20)" : "rgba(21, 128, 61, 0.22)";
    const step = (LINE_HEIGHT * 0.5) * SCALE;
    for (let y = MARGIN_TOP * SCALE * 0.65; y < CSS_H - 22; y += step) {
      for (let x = 22; x < CSS_W - 18; x += step) {
        ctx.fillRect(x, y, 1.2, 1.2);
      }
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
    ctx.fillStyle = isDarkPaper() ? "#4ade80" : "#16a34a";
    ctx.beginPath();
    ctx.arc(tip[0] * SCALE, tip[1] * SCALE, 2.7, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }
}

function redrawAllPages() {
  for (let i = 0; i < state.pages.length; i++) {
    drawPage(i);
  }
}

// ---------- Safe Live Markdown Preview Renderer ----------

function appendInlineFormatted(parent, text) {
  const tokenRe = /(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)/g;
  let last = 0;
  for (const m of text.matchAll(tokenRe)) {
    if (m.index > last) {
      parent.appendChild(document.createTextNode(text.slice(last, m.index)));
    }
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
  if (last < text.length) {
    parent.appendChild(document.createTextNode(text.slice(last)));
  }
}

function renderLiveMarkdown() {
  els.mdRawBody.textContent = state.rawMarkdown || "Waiting for notes...";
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
    if (listEl) {
      body.appendChild(listEl);
      listEl = null;
      listTag = null;
    }
  };

  for (const raw of lines) {
    const s = raw.trim();
    if (!s) {
      flushList();
      continue;
    }
    if (s.startsWith("Q: ")) {
      flushList();
      const pill = document.createElement("div");
      pill.className = "md-q-pill";
      pill.textContent = s;
      body.appendChild(pill);
      continue;
    }
    if (/^[-*_]{3,}$/.test(s)) {
      flushList();
      body.appendChild(document.createElement("hr"));
      continue;
    }
    if (s.startsWith("### ")) {
      flushList();
      const h = document.createElement("h3");
      appendInlineFormatted(h, s.slice(4));
      body.appendChild(h);
      continue;
    }
    if (s.startsWith("## ")) {
      flushList();
      const h = document.createElement("h2");
      appendInlineFormatted(h, s.slice(3));
      body.appendChild(h);
      continue;
    }
    if (s.startsWith("# ")) {
      flushList();
      const h = document.createElement("h1");
      appendInlineFormatted(h, s.slice(2));
      body.appendChild(h);
      continue;
    }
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
      if (listTag !== "ul") {
        flushList();
        listTag = "ul";
        listEl = document.createElement("ul");
      }
      const li = document.createElement("li");
      appendInlineFormatted(li, s.slice(2));
      listEl.appendChild(li);
      continue;
    }
    const num = s.match(/^(\d+)[.)]\s+(.*)$/);
    if (num) {
      if (listTag !== "ol") {
        flushList();
        listTag = "ol";
        listEl = document.createElement("ol");
      }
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
  els.mdRawBody.scrollTop = els.mdRawBody.scrollHeight;
}

// ---------- Previously Run Notebooks History ----------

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
    // If localStorage quota fills up with strokes, trim older entries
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

  const pagesData = entry.pages && entry.pages.length ? entry.pages : [[]];
  pagesData.forEach((strokes, i) => {
    const pObj = createPage(i);
    pObj.strokes = strokes;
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
    sub.textContent = `${pgCount}p • ${item.wordCount || 0}w • ${item.writer || "sam"}`;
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

// ---------- Animation & Streaming ----------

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
        if (pIdx > 0) pageObj.sheet.scrollIntoView({ behavior: "smooth", block: "nearest" });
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

async function startWriting() {
  if (state.streaming) {
    stopWriting();
    return;
  }
  const promptText = els.promptInput.value;
  if (!promptText.trim()) return;

  if (state.controller) state.controller.abort();
  state.controller = new AbortController();

  if (!state.pages.length) createPage(0);
  if (state.rawMarkdown.trim()) state.rawMarkdown += "\n\n---\n\n";
  state.rawMarkdown += `Q: ${promptText.trim()}\n\n`;
  renderLiveMarkdown();

  setWritingUI(true);
  setStatus(`Writing (P${state.pages.length})...`, "writing");
  scheduleTick();

  const provider = els.providerSelect.value;
  els.promptInput.value = "";
  autoResizeTextarea();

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

    if (!res.ok) throw new Error(`HTTP ${res.status}`);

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
          state.rawMarkdown += obj.token;
          renderLiveMarkdown();
        } else if (ev === "stroke") {
          if (obj.text && obj.kind !== "bullet" && obj.kind !== "subbullet" && obj.kind !== "checkbox" && obj.kind !== "question_badge") {
            state.wordCount++;
            setStatus(`Writing (P${(obj.page || 0) + 1} · ${state.wordCount}w)...`, "writing");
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
          const avg = obj.avg_ms ? ` · ${obj.avg_ms}ms/w` : "";
          setStatus(`P${obj.pages || state.pages.length} · ${state.wordCount}w${avg}`);
        } else if (ev === "error") {
          setStatus(`Error: ${obj.message}`, "error");
        }
      }
    }
  } catch (err) {
    if (err.name !== "AbortError") setStatus(`Error: ${err.message}`, "error");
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

async function createNewNotebook() {
  if (state.streaming) stopWriting();
  saveCurrentNotebookToHistory();
  const oldSession = state.sessionId;
  state.sessionId = newSessionId();
  state.rawMarkdown = "";
  renderLiveMarkdown();
  resetPages();
  renderHistoryList();
  setStatus("Ready");
  try {
    await fetch("/api/clear", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: oldSession }),
    });
  } catch {}
}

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

  // Precompute total path length for smooth timelapse pacing
  let totalLen = 0;
  if (animated) {
    for (const p of state.pages) {
      for (const item of p.strokes) totalLen += strokeLengthPx(item.pts, S);
    }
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

// ---------- Author Finder ("Find Your Fit") ----------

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

  if (preferred && filtered.includes(preferred)) {
    els.writerSelect.value = preferred;
  } else if (filtered.length && !filtered.includes(els.writerSelect.value)) {
    els.writerSelect.value = filtered[0];
  }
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

  if (state.previewAbort) state.previewAbort.abort();
  state.previewAbort = new AbortController();

  try {
    const res = await fetch("/api/preview_writer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: state.previewAbort.signal,
      body: JSON.stringify({
        checkpoint: els.checkpointSelect.value,
        writer,
        text: "The quick brown fox",
        temperature: Number(els.tempRange.value),
        seed: 42,
      }),
    });
    const data = await res.json();
    drawPreviewBackground(ctx, canvas.width, canvas.height);
    const P_SCALE = 74;
    ctx.save();
    ctx.strokeStyle = isDarkActive() ? "#86efac" : "#15803d";
    ctx.lineWidth = 1.4;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    for (const st of data.strokes || []) {
      if (!st.length) continue;
      ctx.beginPath();
      ctx.moveTo(st[0][0] * P_SCALE, st[0][1] * P_SCALE);
      for (let i = 1; i < st.length; i++) ctx.lineTo(st[i][0] * P_SCALE, st[i][1] * P_SCALE);
      ctx.stroke();
    }
    ctx.restore();
  } catch {}
}

function stepWriter(delta) {
  const opts = Array.from(els.writerSelect.options);
  if (!opts.length) return;
  const idx = Math.max(0, els.writerSelect.selectedIndex);
  const nxt = (idx + delta + opts.length) % opts.length;
  els.writerSelect.value = opts[nxt].value;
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
  if (models && models.length) {
    for (const m of models) {
      const opt = document.createElement("option");
      opt.value = m;
      opt.textContent = m;
      els.modelSelect.appendChild(opt);
    }
    if (preferred && models.includes(preferred)) els.modelSelect.value = preferred;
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
    if (!(data.models || []).length && savedModel) els.modelInput.value = savedModel;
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

function setWriters(writers, preferred, labels = {}) {
  state.allWriters = writers || [];
  state.writerLabels = labels || {};
  renderWriterOptions(preferred);
  updateContextLabel();
}

function autoResizeTextarea() {
  const ta = els.promptInput;
  ta.style.height = "auto";
  ta.style.height = Math.min(ta.scrollHeight, 140) + "px";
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
els.closeSidebarBtn.onclick = () => setSidebarOpen(false);
els.activeContext.onclick = () => setSidebarOpen(true);
els.railNewBtn.onclick = createNewNotebook;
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
els.railThemeBtn.onclick = cycleTheme;
els.themeBtn.onclick = cycleTheme;

els.toggleSearchBtn.onclick = () => {
  const hidden = els.notebookSearchWrap.classList.toggle("hidden");
  if (!hidden) els.notebookSearchInput.focus();
};
els.notebookSearchInput.oninput = renderHistoryList;

els.mdPanelToggle.onclick = () => setMdPanelOpen(true);
els.mdCloseBtn.onclick = () => setMdPanelOpen(false);
els.mdRawToggleBtn.onclick = () => {
  state.mdShowRaw = !state.mdShowRaw;
  els.mdRawToggleBtn.classList.toggle("active", state.mdShowRaw);
  els.mdPreviewBody.classList.toggle("hidden", state.mdShowRaw);
  els.mdRawBody.classList.toggle("hidden", !state.mdShowRaw);
};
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

els.writerFilter.oninput = () => renderWriterOptions(els.writerSelect.value);
els.writerSelect.onchange = () => { updateStarBtn(); saveSettings(); previewCurrentWriter(); };
els.prevWriterBtn.onclick = () => stepWriter(-1);
els.nextWriterBtn.onclick = () => stepWriter(1);
els.randWriterBtn.onclick = shuffleWriter;
els.starWriterBtn.onclick = () => {
  const cur = els.writerSelect.value;
  if (!cur) return;
  if (state.starredWriters.includes(cur)) {
    state.starredWriters = state.starredWriters.filter((w) => w !== cur);
  } else {
    state.starredWriters = [cur, ...state.starredWriters];
  }
  renderWriterOptions(cur);
  saveSettings();
};

els.engineSelect.onchange = saveSettings;
els.speedRange.oninput = () => { els.speedVal.textContent = `${els.speedRange.value}x`; saveSettings(); };
els.tempRange.oninput = () => { els.tempVal.textContent = Number(els.tempRange.value).toFixed(2); saveSettings(); };
els.jitterRange.oninput = () => { els.jitterVal.textContent = Number(els.jitterRange.value).toFixed(1); saveSettings(); };

els.checkpointSelect.onchange = async () => {
  setStatus("Switching checkpoint...");
  const res = await fetch("/api/checkpoint", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ checkpoint: els.checkpointSelect.value }),
  });
  const data = await res.json();
  els.writerFilter.value = "";
  setWriters(data.writers || [], data.default_writer, data.writer_labels || {});
  saveSettings();
  previewCurrentWriter();
  setStatus("Ready");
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
  if (s.engine) els.engineSelect.value = s.engine;
  if (s.speed) { els.speedRange.value = s.speed; els.speedVal.textContent = `${s.speed}x`; }
  if (s.temp) { els.tempRange.value = s.temp; els.tempVal.textContent = Number(s.temp).toFixed(2); }
  if (s.jitter) { els.jitterRange.value = s.jitter; els.jitterVal.textContent = Number(s.jitter).toFixed(1); }

  const res = await fetch("/api/info");
  const info = await res.json();
  state.defaults = { prompt: info.default_prompt, md: info.default_markdown };
  els.promptInput.value = state.defaults.prompt;
  autoResizeTextarea();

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
    setWriters(swData.writers || [], s.writer || swData.default_writer, swData.writer_labels || {});
  } else {
    setWriters(info.writers || [], s.writer || info.default_writer, info.writer_labels || {});
  }

  applyProviderFields();
  if ((info.ollama_models || []).length && els.providerSelect.value === "ollama") {
    const savedModel = (s.models || {}).ollama || "";
    populateModelsDropdown(info.ollama_models, savedModel);
  }

  redrawAllPages();
  updateSpreadLayout();
  updateContextLabel();
  previewCurrentWriter();
  setStatus("Ready");

  requestAnimationFrame(() => {
    document.body.classList.remove("preload");
  });
}

init().catch((err) => {
  document.body.classList.remove("preload");
  setStatus(`Init error: ${err.message}`, "error");
});
