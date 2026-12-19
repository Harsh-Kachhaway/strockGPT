/**
 * Web Worker running PenEngine off the main UI thread with IndexedDB weight caching.
 */
import { makeRng, parsePenpack } from "./pen_engine.js";

const DB_NAME = "pengpt_browser_models_v1";
const STORE_NAME = "packs";

let engine = null;
let loadedModelId = "";

function openDB() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => {
      if (!req.result.objectStoreNames.contains(STORE_NAME)) {
        req.result.createObjectStore(STORE_NAME);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function getCachedPack(key) {
  try {
    const db = await openDB();
    return await new Promise((resolve) => {
      const tx = db.transaction(STORE_NAME, "readonly");
      const r = tx.objectStore(STORE_NAME).get(key);
      r.onsuccess = () => resolve(r.result || null);
      r.onerror = () => resolve(null);
    });
  } catch {
    return null;
  }
}

async function putCachedPack(key, buffer) {
  try {
    const db = await openDB();
    await new Promise((resolve) => {
      const tx = db.transaction(STORE_NAME, "readwrite");
      tx.objectStore(STORE_NAME).put(buffer, key);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    });
  } catch {
    // ignore storage quota errors
  }
}

async function loadModel(modelUrl, modelId) {
  if (engine && loadedModelId === modelId) {
    return { modelId, writers: engine.availableWriters(), cached: true };
  }
  let buf = await getCachedPack(modelId);
  let cached = Boolean(buf);
  if (!buf) {
    const resp = await fetch(modelUrl);
    if (!resp.ok) throw new Error(`Failed to fetch ${modelUrl} (${resp.status})`);
    const total = Number(resp.headers.get("content-length") || 0);
    if (resp.body && total > 0) {
      const reader = resp.body.getReader();
      const chunks = [];
      let received = 0;
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        chunks.push(value);
        received += value.byteLength;
        self.postMessage({ type: "load_progress", modelId, received, total });
      }
      const merged = new Uint8Array(received);
      let off = 0;
      for (const c of chunks) {
        merged.set(c, off);
        off += c.byteLength;
      }
      buf = merged.buffer;
    } else {
      buf = await resp.arrayBuffer();
    }
    await putCachedPack(modelId, buf);
  }
  engine = parsePenpack(buf);
  loadedModelId = modelId;
  return {
    modelId,
    writers: engine.availableWriters(),
    defaultWriter: engine.resolveWriter(""),
    maxTextLength: engine.maxTextLength,
    cached,
  };
}

self.onmessage = async (e) => {
  const msg = e.data;
  try {
    if (msg.type === "load") {
      const info = await loadModel(msg.url, msg.modelId);
      self.postMessage({ type: "loaded", id: msg.id, ...info });
      return;
    }
    if (msg.type === "generate_words") {
      if (!engine) throw new Error("PenGPT model not loaded yet.");
      const rng = makeRng(msg.seed || 42);
      const t0 = performance.now();
      const wordsOut = [];
      for (const w of msg.words || []) {
        const strokes = engine.writeWord(w, {
          writer: msg.writer || "",
          temperature: Number(msg.temperature ?? 0.45),
          rng,
        });
        wordsOut.push(strokes);
      }
      const elapsedMs = performance.now() - t0;
      self.postMessage({
        type: "words_result",
        id: msg.id,
        words: wordsOut,
        elapsedMs,
      });
    }
  } catch (err) {
    self.postMessage({
      type: "error",
      id: msg.id,
      message: err?.message || String(err),
    });
  }
};
