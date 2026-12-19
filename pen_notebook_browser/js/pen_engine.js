/**
 * Pure JavaScript Float32 PenGPT inference engine + ScribeTokenizer + Chaikin curve smoothing.
 * Runs identically in Web Workers and Node.js with zero external dependencies.
 */

const DIRECTIONS = [
  [1, 0], [1, 1], [0, 1], [-1, 1],
  [-1, 0], [-1, -1], [0, -1], [1, -1],
];
const DOWN = 8;
const UP = 9;
const N_BASE = 10;
const EPS = 1.1920929e-7;
const UTF8_ENC = new TextEncoder();
const UTF8_DEC = new TextDecoder();

// Deterministic PRNG (Mulberry32) for reproducible sampling in JS
export function makeRng(seed = 42) {
  let a = (seed >>> 0) || 1;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------- Stroke Geometry & Chaikin Curve Smoothing (matching strokes.py / pengpt.py) ----------

function corners(pts, tol) {
  const n = pts.length;
  const keep = new Set([0, n - 1]);
  const todo = [[0, n - 1]];
  while (todo.length) {
    const [i, j] = todo.pop();
    if (j - i < 2) continue;
    const dx = pts[j][0] - pts[i][0];
    const dy = pts[j][1] - pts[i][1];
    const L2 = dx * dx + dy * dy;
    let maxFar = -1;
    let bestK = 0;
    for (let k = i + 1; k < j; k++) {
      const px = pts[k][0] - pts[i][0];
      const py = pts[k][1] - pts[i][1];
      let t = L2 > 0 ? (px * dx + py * dy) / L2 : 0;
      if (t < 0) t = 0;
      else if (t > 1) t = 1;
      const ex = px - t * dx;
      const ey = py - t * dy;
      const far = Math.hypot(ex, ey);
      if (far > maxFar) {
        maxFar = far;
        bestK = k;
      }
    }
    if (maxFar > tol) {
      const mid = i + 1 + bestK - (i + 1); // bestK is already global index
      keep.add(mid);
      todo.push([i, mid], [mid, j]);
    }
  }
  return Array.from(keep).sort((a, b) => a - b);
}

function chaikin(c, closed = false, times = 3) {
  let cur = c;
  for (let it = 0; it < times; it++) {
    const len = cur.length;
    if (len < 3) break;
    const next = [];
    const limit = closed ? len : len - 1;
    for (let i = 0; i < limit; i++) {
      const a = cur[i];
      const b = cur[(i + 1) % len];
      next.push([0.75 * a[0] + 0.25 * b[0], 0.75 * a[1] + 0.25 * b[1]]);
      next.push([0.25 * a[0] + 0.75 * b[0], 0.25 * a[1] + 0.75 * b[1]]);
    }
    if (!closed && next.length) {
      next[0] = [cur[0][0], cur[0][1]];
      next[next.length - 1] = [cur[len - 1][0], cur[len - 1][1]];
    }
    cur = next;
  }
  if (closed && cur.length) cur.push([cur[0][0], cur[0][1]]);
  return cur;
}

function cumLengths(c) {
  const L = new Float64Array(c.length);
  for (let i = 1; i < c.length; i++) {
    L[i] = L[i - 1] + Math.hypot(c[i][0] - c[i - 1][0], c[i][1] - c[i - 1][1]);
  }
  return L;
}

function resample(c, n) {
  const L = cumLengths(c);
  const total = L[L.length - 1];
  const out = [];
  let seg = 0;
  for (let k = 0; k <= n; k++) {
    const t = (total * k) / n;
    while (seg < c.length - 2 && L[seg + 1] < t) seg++;
    const span = L[seg + 1] - L[seg];
    const f = span > 0 ? Math.min(1, Math.max(0, (t - L[seg]) / span)) : 0;
    out.push([
      c[seg][0] + f * (c[seg + 1][0] - c[seg][0]),
      c[seg][1] + f * (c[seg + 1][1] - c[seg][1]),
    ]);
  }
  return out;
}

function isSharp(a, b) {
  const dot = a[0] * b[0] + a[1] * b[1];
  const na = a[0] * a[0] + a[1] * a[1];
  const nb = b[0] * b[0] + b[1] * b[1];
  return dot <= -0.5 * Math.sqrt(na * nb);
}

function curveStroke(s, grid) {
  const u = [];
  for (let i = 0; i < s.length; i++) {
    if (i === 0 || s[i][0] !== s[i - 1][0] || s[i][1] !== s[i - 1][1]) {
      u.push(s[i]);
    }
  }
  if (!grid || u.length < 3) return s;

  const keepIdx = corners(u, grid / 2);
  const c = keepIdx.map((idx) => u[idx]);
  const m = c.length;
  const cuts = [0];
  for (let i = 1; i < m - 1; i++) {
    const a = [c[i][0] - c[i - 1][0], c[i][1] - c[i - 1][1]];
    const b = [c[i + 1][0] - c[i][0], c[i + 1][1] - c[i][1]];
    if (isSharp(a, b)) cuts.push(i);
  }
  cuts.push(m - 1);

  const gap = Math.hypot(c[m - 1][0] - c[0][0], c[m - 1][1] - c[0][1]);
  let pieces;
  if (
    m > 4 &&
    cuts.length === 2 &&
    gap < grid &&
    !isSharp(
      [c[0][0] - c[m - 2][0], c[0][1] - c[m - 2][1]],
      [c[1][0] - c[0][0], c[1][1] - c[0][1]]
    )
  ) {
    pieces = [chaikin(c.slice(0, m - 1), true)];
  } else {
    pieces = [];
    for (let k = 0; k < cuts.length - 1; k++) {
      pieces.push(chaikin(c.slice(cuts[k], cuts[k + 1] + 1), false));
    }
  }

  const ends = [];
  let acc = 0;
  for (const q of pieces) {
    const L = cumLengths(q);
    acc += L[L.length - 1];
    ends.push(acc);
  }
  if (!acc) return s;

  const targetTotal = Math.max(1, s.length - 1);
  const counts = [];
  let prev = 0;
  for (let i = 0; i < ends.length; i++) {
    const cur = Math.floor((ends[i] / acc) * targetTotal + 0.5);
    counts.push(Math.max(1, cur - prev));
    prev = cur;
  }
  let sumCounts = counts.reduce((p, v) => p + v, 0);
  while (sumCounts > targetTotal) {
    let maxIdx = 0;
    for (let i = 1; i < counts.length; i++) if (counts[i] > counts[maxIdx]) maxIdx = i;
    if (counts[maxIdx] <= 1) break;
    counts[maxIdx]--;
    sumCounts--;
  }

  const out = [];
  for (let i = 0; i < pieces.length; i++) {
    const res = resample(pieces[i], counts[i]);
    for (let j = i === 0 ? 0 : 1; j < res.length; j++) out.push(res[j]);
  }
  return out;
}

// ---------- Inline WebAssembly SIMD (f32x4) MatVec Accelerator ----------

function buildSimdWasmBytes() {
  const bytes = [];
  const push = (...a) => bytes.push(...a);
  const uleb = (b, v) => {
    do {
      let c = v & 0x7f;
      v >>>= 7;
      if (v) c |= 0x80;
      b.push(c);
    } while (v);
  };
  const strB = (b, s) => {
    uleb(b, s.length);
    for (let i = 0; i < s.length; i++) b.push(s.charCodeAt(i));
  };
  const makeSec = (id, fn) => {
    const b = [];
    fn(b);
    push(id);
    uleb(bytes, b.length);
    bytes.push(...b);
  };

  push(0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00);
  // Type 0: (i32 wPtr, i32 rows, i32 colsByte, i32 xPtr, i32 dPtr, i32 addFlag) -> ()
  makeSec(1, (b) => { b.push(1, 0x60, 6, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0); });
  makeSec(2, (b) => { b.push(1); strB(b, "env"); strB(b, "mem"); b.push(0x02, 0x00, 1); });
  makeSec(3, (b) => { b.push(1, 0); });
  makeSec(7, (b) => { b.push(1); strB(b, "mv"); b.push(0x00, 0); });
  makeSec(10, (b) => {
    const fn = [];
    fn.push(3, 3, 0x7f, 1, 0x7d, 1, 0x7b); // locals: 6..8=i32, 9=f32, 10=v128
    fn.push(0x02, 0x40); // block $brkRows
    fn.push(0x20, 1, 0x41, 0, 0x4c, 0x0d, 0); // if rows <= 0 return
    fn.push(0x41, 0, 0x21, 6); // r = 0
    fn.push(0x03, 0x40); // loop $rowLoop
      fn.push(0xfd, 12, ...new Array(16).fill(0), 0x21, 10); // acc = v128(0)
      fn.push(0x20, 0, 0x20, 6, 0x20, 2, 0x6c, 0x6a, 0x21, 8); // rowPtr = wPtr + r * colsByte
      fn.push(0x41, 0, 0x21, 7); // c = 0
      fn.push(0x02, 0x40, 0x03, 0x40); // block $brkCol; loop $colLoop
        fn.push(0x20, 7, 0x41, 16, 0x6a, 0x20, 2, 0x4b, 0x0d, 1); // if c+16 > colsByte break
        fn.push(0x20, 10);
        fn.push(0x20, 8, 0x20, 7, 0x6a, 0xfd, 0x00, 0x02, 0x00); // v128.load(rowPtr + c)
        fn.push(0x20, 3, 0x20, 7, 0x6a, 0xfd, 0x00, 0x02, 0x00); // v128.load(xPtr + c)
        fn.push(0xfd, 0xe6, 0x01, 0xfd, 0xe4, 0x01, 0x21, 10); // acc += a * b (f32x4)
        fn.push(0x20, 7, 0x41, 16, 0x6a, 0x21, 7); // c += 16
        fn.push(0x0c, 0);
      fn.push(0x0b, 0x0b);

      // horizontal lane sum
      fn.push(0x20, 10, 0xfd, 0x1f, 0);
      fn.push(0x20, 10, 0xfd, 0x1f, 1, 0x92);
      fn.push(0x20, 10, 0xfd, 0x1f, 2, 0x92);
      fn.push(0x20, 10, 0xfd, 0x1f, 3, 0x92);
      fn.push(0x21, 9);

      // tail loop (4-byte f32 steps)
      fn.push(0x02, 0x40, 0x03, 0x40);
        fn.push(0x20, 7, 0x20, 2, 0x4f, 0x0d, 1); // if c >= colsByte break (i32.ge_u)
        fn.push(0x20, 9);
        fn.push(0x20, 8, 0x20, 7, 0x6a, 0x2a, 0x02, 0x00);
        fn.push(0x20, 3, 0x20, 7, 0x6a, 0x2a, 0x02, 0x00);
        fn.push(0x94, 0x92, 0x21, 9);
        fn.push(0x20, 7, 0x41, 4, 0x6a, 0x21, 7);
        fn.push(0x0c, 0);
      fn.push(0x0b, 0x0b);

      fn.push(0x20, 4, 0x20, 6, 0x41, 2, 0x74, 0x6a); // dstAddr
      fn.push(0x20, 5, 0x04, 0x7d); // if (addFlag) -> f32
        fn.push(0x20, 4, 0x20, 6, 0x41, 2, 0x74, 0x6a, 0x2a, 0x02, 0x00, 0x20, 9, 0x92);
      fn.push(0x05);
        fn.push(0x20, 9);
      fn.push(0x0b);
      fn.push(0x38, 0x02, 0x00); // f32.store

      fn.push(0x20, 6, 0x41, 1, 0x6a, 0x22, 6, 0x20, 1, 0x48, 0x0d, 0); // r++ < rows
    fn.push(0x0b, 0x0b, 0x0b);

    b.push(1);
    uleb(b, fn.length);
    b.push(...fn);
  });
  return new Uint8Array(bytes);
}

let cachedSimdModule = undefined;
function getSimdModule() {
  if (cachedSimdModule !== undefined) return cachedSimdModule;
  try {
    cachedSimdModule = new WebAssembly.Module(buildSimdWasmBytes());
  } catch {
    cachedSimdModule = null;
  }
  return cachedSimdModule;
}

// ---------- Vector & Matrix Math Helpers ----------

function rmsNormInplace(dst, src, n) {
  let sq = 0;
  for (let i = 0; i < n; i++) sq += src[i] * src[i];
  const inv = 1.0 / Math.sqrt(sq / n + EPS);
  for (let i = 0; i < n; i++) dst[i] = src[i] * inv;
}

function rmsNormScaled(dst, src, scale, n) {
  let sq = 0;
  for (let i = 0; i < n; i++) sq += src[i] * src[i];
  const inv = 1.0 / Math.sqrt(sq / n + EPS);
  for (let i = 0; i < n; i++) dst[i] = src[i] * inv * scale[i];
}

// dst[r] = dot(W[r, :], x) for r in 0..rows-1 (4-way unrolled for V8 TurboFan)
function matVec(W, rows, cols, x, dst) {
  const c4 = cols & ~3;
  for (let r = 0; r < rows; r++) {
    let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    const off = r * cols;
    let c = 0;
    for (; c < c4; c += 4) {
      s0 += W[off + c] * x[c];
      s1 += W[off + c + 1] * x[c + 1];
      s2 += W[off + c + 2] * x[c + 2];
      s3 += W[off + c + 3] * x[c + 3];
    }
    let sum = s0 + s1 + s2 + s3;
    for (; c < cols; c++) sum += W[off + c] * x[c];
    dst[r] = sum;
  }
}

function matVecAdd(W, rows, cols, x, dst) {
  const c4 = cols & ~3;
  for (let r = 0; r < rows; r++) {
    let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    const off = r * cols;
    let c = 0;
    for (; c < c4; c += 4) {
      s0 += W[off + c] * x[c];
      s1 += W[off + c + 1] * x[c + 1];
      s2 += W[off + c + 2] * x[c + 2];
      s3 += W[off + c + 3] * x[c + 3];
    }
    let sum = s0 + s1 + s2 + s3;
    for (; c < cols; c++) sum += W[off + c] * x[c];
    dst[r] += sum;
  }
}

function applyRotaryInplace(vec, cosRow, sinRow, nHead, hd) {
  const half = hd >> 1;
  for (let h = 0; h < nHead; h++) {
    const base = h * hd;
    for (let d = 0; d < half; d++) {
      const x1 = vec[base + d];
      const x2 = vec[base + half + d];
      const c = cosRow[d];
      const s = sinRow[d];
      vec[base + d] = x1 * c + x2 * s;
      vec[base + half + d] = x2 * c - x1 * s;
    }
  }
}

function softmaxInplace(arr, len) {
  let mx = -Infinity;
  for (let i = 0; i < len; i++) if (arr[i] > mx) mx = arr[i];
  let sum = 0;
  for (let i = 0; i < len; i++) {
    const e = Math.exp(arr[i] - mx);
    arr[i] = e;
    sum += e;
  }
  const inv = 1.0 / (sum || 1);
  for (let i = 0; i < len; i++) arr[i] *= inv;
}

// ---------- .penpack Loader & PenEngine ----------

export function parsePenpack(arrayBuffer) {
  const view = new DataView(arrayBuffer);
  const magic = String.fromCharCode(
    view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3)
  );
  if (magic !== "PENP") throw new Error(`Invalid .penpack magic: ${magic}`);
  const headerLen = view.getUint32(4, true);
  const headerBytes = new Uint8Array(arrayBuffer, 8, headerLen);
  const header = JSON.parse(UTF8_DEC.decode(headerBytes));
  const dataOffset = 8 + headerLen;

  const rawTensors = {};
  for (const t of header.tensors) {
    const byteStart = dataOffset + t.offset;
    let typed;
    if (t.dtype === "f32") typed = new Float32Array(arrayBuffer, byteStart, t.byteLength / 4);
    else if (t.dtype === "i8") typed = new Int8Array(arrayBuffer, byteStart, t.byteLength);
    else if (t.dtype === "i16") typed = new Int16Array(arrayBuffer, byteStart, t.byteLength / 2);
    else if (t.dtype === "i32") typed = new Int32Array(arrayBuffer, byteStart, t.byteLength / 4);
    else throw new Error(`Unsupported dtype ${t.dtype}`);
    rawTensors[t.name] = { data: typed, shape: t.shape };
  }

  // Dequantize i8 matrices to contiguous Float32Array for fast inner-loop matVec
  const w = {};
  for (const t of header.tensors) {
    if (t.name.endsWith(".scale")) continue;
    const entry = rawTensors[t.name];
    const scaleEntry = rawTensors[t.name + ".scale"];
    if (scaleEntry && entry.data instanceof Int8Array) {
      const [rows, cols] = entry.shape;
      const out = new Float32Array(rows * cols);
      const q = entry.data;
      const sc = scaleEntry.data;
      for (let r = 0; r < rows; r++) {
        const s = sc[r];
        const off = r * cols;
        for (let c = 0; c < cols; c++) {
          out[off + c] = q[off + c] * s;
        }
      }
      w[t.name] = out;
    } else if (entry.data instanceof Int32Array) {
      w[t.name] = new Int32Array(entry.data);
    } else {
      w[t.name] = new Float32Array(entry.data);
    }
  }

  return new PenEngine(header.meta, header.writers, header.merges, w);
}

export class PenEngine {
  constructor(meta, writers, merges, weights) {
    this.meta = meta;
    this.writers = writers;
    this.writerIndex = new Map();
    writers.forEach((name, i) => {
      if (!this.writerIndex.has(name)) this.writerIndex.set(name, i);
    });
    this.merges = merges;
    this.w = weights;

    this.nLayer = meta.n_layer;
    this.nHead = meta.n_head;
    this.nEmbd = meta.n_embd;
    this.hd = (this.nEmbd / this.nHead) | 0;
    this.invSqrtHd = Math.pow(this.hd, -0.5);
    this.bands = meta.bands;
    this.blockSize = meta.block_size;
    this.vocabSize = meta.vocab_size;
    this.nSources = meta.n_sources;
    this.grid = meta.grid;
    this.maxTextLength = meta.max_text_length;
    this.textEnd = meta.text_end;
    this.cap = Math.min(meta.max_seq_length, meta.block_size, 180);

    const n = N_BASE + merges.length;
    this.PAD = n;
    this.END = n + 1;
    this.WORD = n + 2;
    this.BOS = n + 3;

    // Pre-expand BPE merge tokens -> flat list of base tokens [0..9]
    const inverse = new Map();
    for (const [a, b, c] of merges) inverse.set(c, [a, b]);
    this.expanded = new Array(this.vocabSize);
    for (let tid = 0; tid < this.vocabSize; tid++) {
      let cur = [tid];
      while (cur.some((t) => inverse.has(t))) {
        const nxt = [];
        for (const t of cur) {
          if (inverse.has(t)) {
            const pair = inverse.get(t);
            nxt.push(pair[0], pair[1]);
          } else {
            nxt.push(t);
          }
        }
        cur = nxt;
      }
      this.expanded[tid] = cur;
    }

    // Precompute rotary tables & pen frequency tables
    const half = this.hd >> 1;
    this.cos = new Float32Array(this.blockSize * half);
    this.sin = new Float32Array(this.blockSize * half);
    for (let t = 0; t < this.blockSize; t++) {
      for (let d = 0; d < half; d++) {
        const invFreq = Math.pow(10000.0, -(2 * d) / this.hd);
        const ang = t * invFreq;
        this.cos[t * half + d] = Math.cos(ang);
        this.sin[t * half + d] = Math.sin(ang);
      }
    }

    this.penFreq = new Float32Array(this.bands);
    for (let k = 0; k < this.bands; k++) {
      this.penFreq[k] = Math.PI / Math.pow(2.0, k + 1);
    }

    // Organize per-layer weights
    this.layers = [];
    for (let i = 0; i < this.nLayer; i++) {
      const akv = weights[`blocks.${i}.attn.kv.weight`];
      const ckv = weights[`blocks.${i}.cross_attn.kv.weight`];
      const mid = this.nEmbd * this.nEmbd;
      this.layers.push({
        attnQ: weights[`blocks.${i}.attn.q.weight`],
        attnK: akv.subarray(0, mid),
        attnV: akv.subarray(mid, 2 * mid),
        attnProj: weights[`blocks.${i}.attn.proj.weight`],
        attnQNorm: weights[`blocks.${i}.attn.q_norm.weight`],
        attnKNorm: weights[`blocks.${i}.attn.k_norm.weight`],
        crossQ: weights[`blocks.${i}.cross_attn.q.weight`],
        crossK: ckv.subarray(0, mid),
        crossV: ckv.subarray(mid, 2 * mid),
        crossProj: weights[`blocks.${i}.cross_attn.proj.weight`],
        crossQNorm: weights[`blocks.${i}.cross_attn.q_norm.weight`],
        crossKNorm: weights[`blocks.${i}.cross_attn.k_norm.weight`],
        fc: weights[`blocks.${i}.fc.weight`],
        fcOut: weights[`blocks.${i}.fc_out.weight`],
      });
    }

    // Pre-allocate scratch buffers for zero-GC token loop
    const C = this.nEmbd;
    this.bufX0 = new Float32Array(C);
    this.bufPenFeat = new Float32Array(4 * Math.max(1, this.bands));
    this.bufScores = new Float32Array(this.cap);
    this.bufCrossScores = new Float32Array(this.maxTextLength + 8);
    this.K = Array.from({ length: this.nLayer }, () => new Float32Array(this.nHead * this.cap * this.hd));
    this.V = Array.from({ length: this.nLayer }, () => new Float32Array(this.nHead * this.cap * this.hd));

    // Pack linear weight matrices & vector scratch buffers into aligned WASM SIMD memory when available
    this.wasmMv = null;
    const simdMod = getSimdModule();
    if (simdMod) {
      const mats = [];
      for (const L of this.layers) {
        mats.push(L.attnQ, L.attnK, L.attnV, L.attnProj, L.crossQ, L.crossK, L.crossV, L.crossProj, L.fc, L.fcOut);
      }
      if (weights["head.weight"]) mats.push(weights["head.weight"]);
      if (weights["pen_pos_proj.weight"]) mats.push(weights["pen_pos_proj.weight"]);

      const align16 = (n) => (n + 15) & ~15;
      let totalBytes = 0;
      for (const arr of mats) totalBytes = align16(totalBytes) + arr.byteLength;
      const scratchSpecs = [
        ["bufX", C],
        ["bufA", C],
        ["bufQ", C],
        ["bufK", C],
        ["bufV", C],
        ["bufY", C],
        ["bufFc", 4 * C],
        ["bufLogits", this.vocabSize],
        ["bufPenFeat", 4 * Math.max(1, this.bands)],
      ];
      for (const [, len] of scratchSpecs) totalBytes = align16(totalBytes) + len * 4;

      const pages = Math.max(1, Math.ceil(totalBytes / 65536));
      try {
        const mem = new WebAssembly.Memory({ initial: pages });
        const inst = new WebAssembly.Instance(simdMod, { env: { mem } });
        const heapU8 = new Uint8Array(mem.buffer);
        let cursor = 0;
        const copyView = (arr) => {
          cursor = align16(cursor);
          const off = cursor;
          heapU8.set(new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength), off);
          cursor += arr.byteLength;
          const view = new Float32Array(mem.buffer, off, arr.length);
          view._mvOff = off;
          return view;
        };
        for (const L of this.layers) {
          L.attnQ = copyView(L.attnQ);
          L.attnK = copyView(L.attnK);
          L.attnV = copyView(L.attnV);
          L.attnProj = copyView(L.attnProj);
          L.crossQ = copyView(L.crossQ);
          L.crossK = copyView(L.crossK);
          L.crossV = copyView(L.crossV);
          L.crossProj = copyView(L.crossProj);
          L.fc = copyView(L.fc);
          L.fcOut = copyView(L.fcOut);
        }
        if (weights["head.weight"]) weights["head.weight"] = copyView(weights["head.weight"]);
        if (weights["pen_pos_proj.weight"]) weights["pen_pos_proj.weight"] = copyView(weights["pen_pos_proj.weight"]);
        for (const [key, len] of scratchSpecs) {
          cursor = align16(cursor);
          const off = cursor;
          cursor += len * 4;
          const v = new Float32Array(mem.buffer, off, len);
          v._mvOff = off;
          this[key] = v;
        }
        this.wasmMv = inst.exports.mv;
      } catch {
        this.wasmMv = null;
      }
    }

    if (!this.wasmMv) {
      this.bufX = new Float32Array(C);
      this.bufA = new Float32Array(C);
      this.bufQ = new Float32Array(C);
      this.bufK = new Float32Array(C);
      this.bufV = new Float32Array(C);
      this.bufY = new Float32Array(C);
      this.bufFc = new Float32Array(4 * C);
      this.bufLogits = new Float32Array(this.vocabSize);
    }
  }

  _mv(W, rows, cols, x, dst, addFlag) {
    if (this.wasmMv && W._mvOff !== undefined && x._mvOff !== undefined && dst._mvOff !== undefined) {
      this.wasmMv(W._mvOff, rows, cols * 4, x._mvOff, dst._mvOff, addFlag);
    } else if (addFlag) {
      matVecAdd(W, rows, cols, x, dst);
    } else {
      matVec(W, rows, cols, x, dst);
    }
  }

  availableWriters() {
    return this.writers.filter((w) => w.length > 0);
  }

  resolveWriter(writer) {
    if (writer && this.writerIndex.has(writer)) return writer;
    if (this.writerIndex.has("rs8ap")) return "rs8ap";
    if (this.writerIndex.has("sam")) return "sam";
    const named = this.availableWriters();
    return named.length ? named[0] : "";
  }

  encodeTextIds(text) {
    const bytes = UTF8_ENC.encode(text);
    const limit = Math.min(bytes.length, this.maxTextLength);
    const ids = new Int32Array(limit + (this.textEnd ? 1 : 0));
    for (let i = 0; i < limit; i++) ids[i] = bytes[i] + 1;
    if (this.textEnd) ids[limit] = 257;
    return ids;
  }

  encodeContextKV(text, srcId) {
    const C = this.nEmbd;
    const ids = this.encodeTextIds(text);
    const ctxEmb = this.w["ctx_emb.weight"];
    const ctxPos = this.w["ctx_pos_emb.weight"];
    const writerEmb = this.w["writer_emb.weight"];

    const hasSource = this.nSources > 0 && writerEmb;
    const nCtx = (hasSource ? 1 : 0) + Math.max(ids.length, hasSource ? 0 : 1);
    const cMat = new Float32Array(nCtx * C);
    const tmp = new Float32Array(C);

    let row = 0;
    if (hasSource) {
      const srcSlice = writerEmb.subarray(srcId * C, (srcId + 1) * C);
      rmsNormInplace(cMat.subarray(0, C), srcSlice, C);
      row = 1;
    }
    if (ids.length) {
      for (let p = 0; p < ids.length; p++) {
        const id = ids[p];
        const eOff = id * C;
        const pOff = p * C;
        for (let d = 0; d < C; d++) tmp[d] = ctxEmb[eOff + d] + ctxPos[pOff + d];
        rmsNormInplace(cMat.subarray(row * C, (row + 1) * C), tmp, C);
        row++;
      }
    } else if (!hasSource) {
      rmsNormInplace(cMat.subarray(0, C), ctxPos.subarray(0, C), C);
    }

    const kvPerLayer = [];
    const kRow = new Float32Array(C);
    const vRow = new Float32Array(C);
    for (let l = 0; l < this.nLayer; l++) {
      const L = this.layers[l];
      const ck = new Float32Array(nCtx * C);
      const cv = new Float32Array(nCtx * C);
      for (let t = 0; t < nCtx; t++) {
        this.bufA.set(cMat.subarray(t * C, (t + 1) * C));
        this._mv(L.crossK, C, C, this.bufA, this.bufK, 0);
        this._mv(L.crossV, C, C, this.bufA, this.bufV, 0);
        for (let h = 0; h < this.nHead; h++) {
          const hOff = h * this.hd;
          rmsNormScaled(
            ck.subarray(t * C + hOff, t * C + hOff + this.hd),
            this.bufK.subarray(hOff, hOff + this.hd),
            L.crossKNorm,
            this.hd
          );
        }
        cv.set(this.bufV, t * C);
      }
      kvPerLayer.push({ nCtx, ck, cv });
    }
    return kvPerLayer;
  }

  embedOne(tokId, penX, penY, dst) {
    const C = this.nEmbd;
    const tokRow = this.w["tok_emb.weight"].subarray(tokId * C, (tokId + 1) * C);
    this.bufA.set(tokRow);
    if (this.bands > 0) {
      const B = this.bands;
      const feat = this.bufPenFeat;
      for (let k = 0; k < B; k++) {
        const ax = penX * this.penFreq[k];
        const ay = penY * this.penFreq[k];
        feat[k] = Math.sin(ax);
        feat[B + k] = Math.cos(ax);
        feat[2 * B + k] = Math.sin(ay);
        feat[3 * B + k] = Math.cos(ay);
      }
      this._mv(this.w["pen_pos_proj.weight"], C, 4 * B, feat, this.bufA, 1);
    }
    rmsNormInplace(dst, this.bufA, C);
  }

  generateTokens(text, writer = "", temperature = 0.45, topK = null, rng = null) {
    const wName = this.resolveWriter(writer);
    const srcId = wName && this.writerIndex.has(wName) ? this.writerIndex.get(wName) : 0;
    const crossKV = this.encodeContextKV(text, srcId);

    const C = this.nEmbd;
    const H = this.nHead;
    const hd = this.hd;
    const half = hd >> 1;
    const deltas = this.w["pen_deltas"];
    const residScale = this.w["resid_scale"];
    const x0Scale = this.w["x0_scale"];
    const headW = this.w["head.weight"];

    const x0 = this.bufX0;
    const x = this.bufX;
    const a = this.bufA;
    const q = this.bufQ;
    const k = this.bufK;
    const v = this.bufV;
    const y = this.bufY;
    const fcH = this.bufFc;
    const logits = this.bufLogits;
    const scores = this.bufScores;
    const cScores = this.bufCrossScores;

    let tok = this.BOS;
    let penX = 0;
    let penY = 0;
    const generated = [];
    const rand = rng || Math.random;

    for (let t = 0; t < this.cap - 1; t++) {
      penX += deltas[tok * 2];
      penY += deltas[tok * 2 + 1];
      this.embedOne(tok, penX, penY, x0);
      x.set(x0);

      const cosRow = this.cos.subarray(t * half, (t + 1) * half);
      const sinRow = this.sin.subarray(t * half, (t + 1) * half);
      const tEnd = t + 1;

      for (let i = 0; i < this.nLayer; i++) {
        const L = this.layers[i];
        const rs = residScale[i];
        const xs = x0Scale[i];
        for (let d = 0; d < C; d++) x[d] = rs * x[d] + xs * x0[d];

        rmsNormInplace(a, x, C);
        this._mv(L.attnQ, C, C, a, y, 0);
        for (let h = 0; h < H; h++) {
          rmsNormScaled(q.subarray(h * hd, (h + 1) * hd), y.subarray(h * hd, (h + 1) * hd), L.attnQNorm, hd);
        }
        this._mv(L.attnK, C, C, a, y, 0);
        for (let h = 0; h < H; h++) {
          rmsNormScaled(k.subarray(h * hd, (h + 1) * hd), y.subarray(h * hd, (h + 1) * hd), L.attnKNorm, hd);
        }
        this._mv(L.attnV, C, C, a, v, 0);

        applyRotaryInplace(q, cosRow, sinRow, H, hd);
        applyRotaryInplace(k, cosRow, sinRow, H, hd);

        const Klayer = this.K[i];
        const Vlayer = this.V[i];
        for (let h = 0; h < H; h++) {
          const dstOff = (h * this.cap + t) * hd;
          const srcOff = h * hd;
          Klayer.set(k.subarray(srcOff, srcOff + hd), dstOff);
          Vlayer.set(v.subarray(srcOff, srcOff + hd), dstOff);

          const qBase = h * hd;
          const kHeadBase = h * this.cap * hd;
          for (let s = 0; s < tEnd; s++) {
            let dot = 0;
            const kOff = kHeadBase + s * hd;
            for (let d = 0; d < hd; d++) dot += q[qBase + d] * Klayer[kOff + d];
            scores[s] = dot * this.invSqrtHd;
          }
          softmaxInplace(scores, tEnd);

          for (let d = 0; d < hd; d++) y[qBase + d] = 0;
          for (let s = 0; s < tEnd; s++) {
            const wgt = scores[s];
            const vOff = kHeadBase + s * hd;
            for (let d = 0; d < hd; d++) y[qBase + d] += wgt * Vlayer[vOff + d];
          }
        }
        this._mv(L.attnProj, C, C, y, x, 1);

        // Cross attention
        rmsNormInplace(a, x, C);
        this._mv(L.crossQ, C, C, a, y, 0);
        for (let h = 0; h < H; h++) {
          rmsNormScaled(q.subarray(h * hd, (h + 1) * hd), y.subarray(h * hd, (h + 1) * hd), L.crossQNorm, hd);
        }
        const { nCtx, ck, cv } = crossKV[i];
        for (let h = 0; h < H; h++) {
          const hOff = h * hd;
          for (let s = 0; s < nCtx; s++) {
            let dot = 0;
            const ckOff = s * C + hOff;
            for (let d = 0; d < hd; d++) dot += q[hOff + d] * ck[ckOff + d];
            cScores[s] = dot * this.invSqrtHd;
          }
          softmaxInplace(cScores, nCtx);
          for (let d = 0; d < hd; d++) y[hOff + d] = 0;
          for (let s = 0; s < nCtx; s++) {
            const wgt = cScores[s];
            const cvOff = s * C + hOff;
            for (let d = 0; d < hd; d++) y[hOff + d] += wgt * cv[cvOff + d];
          }
        }
        this._mv(L.crossProj, C, C, y, x, 1);

        // ReLU^2 MLP
        rmsNormInplace(a, x, C);
        this._mv(L.fc, 4 * C, C, a, fcH, 0);
        for (let m = 0; m < 4 * C; m++) {
          const r = fcH[m] > 0 ? fcH[m] : 0;
          fcH[m] = r * r;
        }
        this._mv(L.fcOut, C, 4 * C, fcH, x, 1);
      }

      rmsNormInplace(a, x, C);
      this._mv(headW, this.vocabSize, C, a, logits, 0);
      for (let vIdx = 0; vIdx < this.vocabSize; vIdx++) {
        logits[vIdx] = 15.0 * Math.tanh(logits[vIdx] / 15.0);
      }

      let nxt = 0;
      if (temperature > 0) {
        const invT = 1.0 / temperature;
        for (let vIdx = 0; vIdx < this.vocabSize; vIdx++) logits[vIdx] *= invT;
        if (topK && topK > 0 && topK < this.vocabSize) {
          const sorted = Array.from(logits).sort((p, q2) => q2 - p);
          const thresh = sorted[topK - 1];
          for (let vIdx = 0; vIdx < this.vocabSize; vIdx++) {
            if (logits[vIdx] < thresh) logits[vIdx] = -Infinity;
          }
        }
        softmaxInplace(logits, this.vocabSize);
        const u = rand();
        let acc = 0;
        nxt = this.vocabSize - 1;
        for (let vIdx = 0; vIdx < this.vocabSize; vIdx++) {
          acc += logits[vIdx];
          if (u <= acc) {
            nxt = vIdx;
            break;
          }
        }
      } else {
        let bestVal = -Infinity;
        for (let vIdx = 0; vIdx < this.vocabSize; vIdx++) {
          if (logits[vIdx] > bestVal) {
            bestVal = logits[vIdx];
            nxt = vIdx;
          }
        }
      }

      generated.push(nxt);
      tok = nxt;
      if (nxt === this.END) break;
    }

    // Split on WORD token, keeping single partial word if cap was hit without END
    const hasEnd = generated.length > 0 && generated[generated.length - 1] === this.END;
    const trimmed = hasEnd ? generated.slice(0, -1) : generated;
    const words = [];
    let cur = [];
    for (const id of trimmed) {
      if (id === this.PAD) continue;
      if (id === this.WORD) {
        if (cur.length) {
          words.push(cur);
          cur = [];
        }
      } else {
        cur.push(id);
      }
    }
    if (cur.length) words.push(cur);
    if (!hasEnd && words.length > 1) words.pop();
    return words;
  }

  decodeTokens(tokens) {
    const rawPts = [];
    let x = 0;
    let y = 0;
    let down = false;
    for (const tok of tokens) {
      if (tok >= this.PAD) continue;
      const baseList = this.expanded[tok];
      for (const t of baseList) {
        if (t === DOWN) {
          down = true;
          rawPts.push([x * this.grid, y * this.grid, 1]);
        } else if (t === UP) {
          if (down) rawPts.push([x * this.grid, y * this.grid, 0]);
          down = false;
        } else if (t >= 0 && t < 8) {
          x += DIRECTIONS[t][0];
          y += DIRECTIONS[t][1];
          if (down) rawPts.push([x * this.grid, y * this.grid, 1]);
        }
      }
    }
    if (!rawPts.length) return [];

    // Smooth strokes (3-point moving average on each pen-down span) and apply Chaikin curves
    const strokes = [];
    let i = 0;
    while (i < rawPts.length) {
      if (rawPts[i][2] !== 1) {
        i++;
        continue;
      }
      let j = i;
      while (j < rawPts.length && rawPts[j][2] === 1) j++;
      const span = rawPts.slice(i, j).map((p) => [p[0], p[1]]);
      if (span.length >= 3) {
        const smoothed = span.map((p) => [p[0], p[1]]);
        for (let k = 1; k < span.length - 1; k++) {
          smoothed[k][0] = (span[k - 1][0] + span[k][0] + span[k + 1][0]) / 3;
          smoothed[k][1] = (span[k - 1][1] + span[k][1] + span[k + 1][1]) / 3;
        }
        strokes.push(curveStroke(smoothed, this.grid));
      } else {
        strokes.push(curveStroke(span, this.grid));
      }
      i = j;
    }
    return strokes;
  }

  writeWord(text, { writer = "", temperature = 0.45, topK = null, rng = null } = {}) {
    const clean = (text || "").trim();
    if (!clean) return [];
    const wordToks = this.generateTokens(clean, writer, temperature, topK, rng);
    if (!wordToks.length) return [];
    return this.decodeTokens(wordToks[0]);
  }
}
