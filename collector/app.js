(() => {
  const STORAGE_KEY = "pengpt_mobile_collector_v1";
  const ASPECT = 4; // canvas 1000x250
  const HI_RE = /[\u0900-\u097F]/;

  const ENG = (window.WORDBANKS && window.WORDBANKS.english) || [];
  const HI = (window.WORDBANKS && window.WORDBANKS.hindi) || [];

  // Interleave calibration first, then blocks of 5 English / 5 Hindi for mixed mode
  function buildMixed() {
    const out = [];
    const eCal = ENG.slice(0, 20), hCal = HI.slice(0, 20);
    for (let i = 0; i < 20; i++) {
      if (eCal[i]) out.push(eCal[i]);
      if (hCal[i]) out.push(hCal[i]);
    }
    let ei = 20, hi = 20;
    while (ei < ENG.length || hi < HI.length) {
      for (let k = 0; k < 5 && ei < ENG.length; k++) out.push(ENG[ei++]);
      for (let k = 0; k < 5 && hi < HI.length; k++) out.push(HI[hi++]);
    }
    return out;
  }

  const TRACKS = {
    english: ENG,
    hindi: HI,
    mixed: buildMixed(),
    custom: [],
  };

  let state = loadState();
  let strokes = [];
  let drawing = false;
  let activePointer = null;

  const canvas = document.getElementById("pad");
  const ctx = canvas.getContext("2d");
  const writerInput = document.getElementById("writer");
  const promptEl = document.getElementById("promptWord");
  const badgeEl = document.getElementById("badge");
  const counterEl = document.getElementById("counter");
  const progressFill = document.getElementById("progressFill");
  const customRow = document.getElementById("customRow");
  const customInput = document.getElementById("customInput");
  const jumpBox = document.getElementById("jumpBox");
  const jumpInput = document.getElementById("jumpInput");
  const guideHint = document.getElementById("guideHint");
  const strokeInfo = document.getElementById("strokeInfo");
  const savedTotal = document.getElementById("savedTotal");
  const savedBreakdown = document.getElementById("savedBreakdown");
  const shareBtn = document.getElementById("shareBtn");

  function loadState() {
    try {
      const raw = JSON.parse(localStorage.getItem(STORAGE_KEY) || "null");
      if (raw && Array.isArray(raw.items)) return raw;
    } catch (_) {}
    return {
      writer: "harsh",
      mode: "english",
      cursors: { english: 0, hindi: 0, mixed: 0 },
      customWord: "",
      items: [],
    };
  }

  function saveState() {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
  }

  function cleanWriter() {
    return (writerInput.value || "anonymous").trim().toLowerCase().replace(/\s+/g, "_") || "anonymous";
  }

  function currentWord() {
    if (state.mode === "custom") return (state.customWord || "").trim();
    const list = TRACKS[state.mode] || [];
    const idx = Math.max(0, Math.min(state.cursors[state.mode] || 0, Math.max(0, list.length - 1)));
    return list[idx] || "";
  }

  function isHindiWord(word) {
    return HI_RE.test(word);
  }

  function renderCanvas() {
    const w = canvas.width, h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const word = currentWord();
    const hi = state.mode === "hindi" || (state.mode !== "english" && isHindiWord(word));

    // Faint visual guides (not recorded)
    ctx.save();
    ctx.lineWidth = 2;
    if (hi) {
      ctx.strokeStyle = "#dbeafe";
      ctx.setLineDash([8, 6]);
      ctx.beginPath(); ctx.moveTo(0, h * 0.34); ctx.lineTo(w, h * 0.34); ctx.stroke();
      ctx.setLineDash([]);
      ctx.strokeStyle = "#e5e7eb";
      ctx.beginPath(); ctx.moveTo(0, h * 0.72); ctx.lineTo(w, h * 0.72); ctx.stroke();
      guideHint.textContent = "Align top bar (shirorekha) to dashed blue line & base to gray line";
    } else {
      ctx.strokeStyle = "#f1f5f9";
      ctx.beginPath(); ctx.moveTo(0, h * 0.22); ctx.lineTo(w, h * 0.22); ctx.stroke();
      ctx.strokeStyle = "#dbeafe";
      ctx.setLineDash([8, 6]);
      ctx.beginPath(); ctx.moveTo(0, h * 0.44); ctx.lineTo(w, h * 0.44); ctx.stroke();
      ctx.setLineDash([]);
      ctx.strokeStyle = "#e5e7eb";
      ctx.beginPath(); ctx.moveTo(0, h * 0.74); ctx.lineTo(w, h * 0.74); ctx.stroke();
      guideHint.textContent = "Keep lowercase body between dashed blue x-height & gray baseline";
    }
    ctx.restore();

    ctx.strokeStyle = "#111827";
    ctx.lineWidth = 4;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    for (const st of strokes) {
      if (!st.length) continue;
      ctx.beginPath();
      ctx.moveTo(st[0][0] * w, st[0][1] * h);
      if (st.length === 1) ctx.lineTo(st[0][0] * w + 0.5, st[0][1] * h);
      for (let i = 1; i < st.length; i++) ctx.lineTo(st[i][0] * w, st[i][1] * h);
      ctx.stroke();
    }
    strokeInfo.textContent = `${strokes.length} stroke${strokes.length === 1 ? "" : "s"}`;
  }

  function renderUI() {
    writerInput.value = state.writer || "harsh";
    document.querySelectorAll(".tab").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.mode === state.mode);
    });

    const isCustom = state.mode === "custom";
    customRow.classList.toggle("hidden", !isCustom);
    jumpBox.classList.toggle("hidden", isCustom);

    const word = currentWord();
    promptEl.textContent = word || (isCustom ? "Enter a word below" : "All words done!");

    if (isCustom) {
      badgeEl.textContent = "Custom";
      counterEl.textContent = "Single word";
      progressFill.style.width = "100%";
    } else {
      const list = TRACKS[state.mode];
      const idx = state.cursors[state.mode] || 0;
      const lang = isHindiWord(word) ? "Hindi" : "English";
      badgeEl.textContent = idx < (state.mode === "mixed" ? 40 : 20) ? `${lang} • Calibration` : lang;
      counterEl.textContent = `Word ${Math.min(idx + 1, list.length)} / ${list.length}`;
      jumpInput.max = list.length;
      jumpInput.value = Math.min(idx + 1, list.length);
      progressFill.style.width = `${list.length ? ((idx + 1) / list.length) * 100 : 0}%`;
    }

    const enCount = state.items.filter((x) => x.metadata.language === "english").length;
    const hiCount = state.items.filter((x) => x.metadata.language === "hindi").length;
    savedTotal.textContent = `Saved: ${state.items.length} words`;
    savedBreakdown.textContent = `English: ${enCount} • Hindi: ${hiCount}`;

    if (navigator.canShare && state.items.length > 0) {
      shareBtn.classList.remove("hidden");
    } else {
      shareBtn.classList.add("hidden");
    }

    renderCanvas();
  }

  function toNormPos(ev) {
    const r = canvas.getBoundingClientRect();
    const x = Math.max(0, Math.min(1, (ev.clientX - r.left) / r.width));
    const y = Math.max(0, Math.min(1, (ev.clientY - r.top) / r.height));
    return [Number(x.toFixed(4)), Number(y.toFixed(4))];
  }

  canvas.addEventListener("pointerdown", (e) => {
    if (activePointer !== null) return;
    e.preventDefault();
    activePointer = e.pointerId;
    canvas.setPointerCapture(e.pointerId);
    drawing = true;
    strokes.push([toNormPos(e)]);
    renderCanvas();
  });

  canvas.addEventListener("pointermove", (e) => {
    if (!drawing || e.pointerId !== activePointer) return;
    const events = (e.getCoalescedEvents && e.getCoalescedEvents().length) ? e.getCoalescedEvents() : [e];
    const st = strokes[strokes.length - 1];
    let changed = false;
    for (const ev of events) {
      const p = toNormPos(ev);
      const last = st[st.length - 1];
      if (Math.hypot((p[0] - last[0]) * ASPECT, p[1] - last[1]) > 0.004) {
        st.push(p);
        changed = true;
      }
    }
    if (changed) renderCanvas();
  });

  function stopDrawing(e) {
    if (e.pointerId !== activePointer) return;
    drawing = false;
    activePointer = null;
  }
  canvas.addEventListener("pointerup", stopDrawing);
  canvas.addEventListener("pointercancel", stopDrawing);

  function saveAndNext() {
    const word = currentWord();
    if (!word || !strokes.length) return;
    const single = word.split(/\s+/)[0];
    const points = [];
    for (const st of strokes) {
      for (const [x, y] of st) points.push([x, y, 1]);
      const [lx, ly] = st[st.length - 1];
      points.push([lx, ly, 0]);
    }
    state.writer = cleanWriter();
    state.items.push({
      metadata: {
        author: state.writer,
        language: isHindiWord(single) ? "hindi" : "english",
        asciiSequence: single,
        pointCount: points.length,
        strokeCount: strokes.length,
        aspectRatio: ASPECT,
      },
      points,
    });
    strokes = [];
    if (state.mode === "custom") {
      state.customWord = "";
      customInput.value = "";
    } else {
      const list = TRACKS[state.mode];
      if ((state.cursors[state.mode] || 0) < list.length - 1) {
        state.cursors[state.mode] = (state.cursors[state.mode] || 0) + 1;
      }
    }
    saveState();
    renderUI();
  }

  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.mode = btn.dataset.mode;
      strokes = [];
      saveState();
      renderUI();
    });
  });

  writerInput.addEventListener("change", () => {
    state.writer = cleanWriter();
    saveState();
  });

  document.getElementById("setCustomBtn").addEventListener("click", () => {
    state.customWord = customInput.value.trim().split(/\s+/)[0] || "";
    strokes = [];
    saveState();
    renderUI();
  });

  document.getElementById("undoBtn").addEventListener("click", () => { strokes.pop(); renderCanvas(); });
  document.getElementById("clearBtn").addEventListener("click", () => { strokes = []; renderCanvas(); });
  document.getElementById("skipBtn").addEventListener("click", () => {
    if (state.mode === "custom") return;
    const list = TRACKS[state.mode];
    if ((state.cursors[state.mode] || 0) < list.length - 1) {
      state.cursors[state.mode]++;
      strokes = [];
      saveState();
      renderUI();
    }
  });
  document.getElementById("prevBtn").addEventListener("click", () => {
    if (state.mode === "custom") return;
    if ((state.cursors[state.mode] || 0) > 0) {
      state.cursors[state.mode]--;
      strokes = [];
      saveState();
      renderUI();
    }
  });
  document.getElementById("jumpBtn").addEventListener("click", () => {
    if (state.mode === "custom") return;
    const list = TRACKS[state.mode];
    const n = Math.max(1, Math.min(list.length, parseInt(jumpInput.value || "1", 10)));
    state.cursors[state.mode] = n - 1;
    strokes = [];
    saveState();
    renderUI();
  });
  document.getElementById("deleteLastBtn").addEventListener("click", () => {
    if (!state.items.length) return;
    const last = state.items.pop();
    if (state.mode !== "custom" && (state.cursors[state.mode] || 0) > 0) {
      state.cursors[state.mode]--;
    }
    saveState();
    renderUI();
    alert(`Removed last saved word: "${last.metadata.asciiSequence}"`);
  });

  document.getElementById("saveBtn").addEventListener("click", saveAndNext);

  function exportJSON(items, suffix) {
    if (!items.length) {
      alert(`No ${suffix} words saved yet.`);
      return;
    }
    const name = `${cleanWriter()}_${suffix}.json`;
    const blob = new Blob([JSON.stringify(items)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = name;
    a.click();
  }

  document.getElementById("dlEnglishBtn").addEventListener("click", () => {
    exportJSON(state.items.filter((x) => x.metadata.language === "english"), "en");
  });
  document.getElementById("dlHindiBtn").addEventListener("click", () => {
    exportJSON(state.items.filter((x) => x.metadata.language === "hindi"), "hi");
  });
  document.getElementById("dlAllBtn").addEventListener("click", () => {
    exportJSON(state.items, "all");
  });

  shareBtn.addEventListener("click", async () => {
    const name = `${cleanWriter()}_all.json`;
    const file = new File([JSON.stringify(state.items)], name, { type: "application/json" });
    if (navigator.canShare && navigator.canShare({ files: [file] })) {
      try { await navigator.share({ files: [file], title: "PenGPT Handwriting Dataset" }); } catch (_) {}
    } else {
      exportJSON(state.items, "all");
    }
  });

  document.getElementById("resetBtn").addEventListener("click", () => {
    if (confirm("Clear all saved English & Hindi words from this browser?")) {
      state.items = [];
      state.cursors = { english: 0, hindi: 0, mixed: 0 };
      strokes = [];
      saveState();
      renderUI();
    }
  });

  window.addEventListener("keydown", (e) => {
    if (document.activeElement && document.activeElement.tagName === "INPUT") return;
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); saveAndNext(); }
    else if (e.key.toLowerCase() === "z") { strokes.pop(); renderCanvas(); }
    else if (e.key.toLowerCase() === "c") { strokes = []; renderCanvas(); }
  });

  renderUI();
})();
