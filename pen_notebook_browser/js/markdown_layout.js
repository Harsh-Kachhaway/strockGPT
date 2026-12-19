/**
 * Structured Markdown schema, multi-page human-like NotebookLayout, and streaming op parser.
 */
import { makeRng } from "./pen_engine.js";

export const MARKDOWN_SCHEMA_SYSTEM = `You are writing study notes that will be rendered live in real cursive handwriting on a ruled notebook page.
Follow this clean Markdown writing schema strictly:
- Start with one \`# Title\` (3-6 words).
- Organize into 1-3 short \`## Section\` headings as needed.
- Use \`- \` bullet points (or \`1. \` numbered steps, or \`- [ ] \` / \`- [x] \` checkboxes) with short, crisp lines.
- Optionally include one \`> Key takeaway\` quote line or \`---\` divider.
- You may use \`**bold**\` sparingly for 1-2 key terms, or \`\`code\`\` for identifiers.
- Do NOT use Markdown tables, code fences (\`\`\`), images, or emojis.
- Keep the total response concise and well-structured (around 60-110 words unless the user asks for more detail).`;

export const DEFAULT_PROMPT =
  "Write clean study notes on how gradient descent works: include a title, key intuition, 3 steps, and a short takeaway.";

const UNICODE_MAP = {
  "\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"',
  "\u2014": "--", "\u2013": "-", "\u2026": "...", "\u2022": "-",
  "\u00b7": "-", "\u00d7": "x", "\u00f7": "/", "\u2192": "->",
  "\u2190": "<-", "\u21d2": "=>", "\u2264": "<=", "\u2265": ">=",
  "\u2260": "!=", "\u00a0": " ",
};

export function sanitizeWord(word, asciiOnly = true) {
  let w = "";
  for (const ch of word) w += UNICODE_MAP[ch] ?? ch;
  if (asciiOnly) {
    let out = "";
    for (let i = 0; i < w.length; i++) {
      const code = w.charCodeAt(i);
      if (code <= 127) out += w[i];
    }
    w = out;
  }
  return w.trim();
}

export function parseLineHeader(rawLine) {
  const stripped = rawLine.replace(/\r?\n$/, "");
  const sLeft = stripped.trimStart();
  const s = stripped.trim();
  if (!s) return { kind: "blank", body: "", scale: 1.0, indent: 0.0, marker: "", checked: false };
  if (/^[-*_]{3,}$/.test(s)) return { kind: "hr", body: "", scale: 1.0, indent: 0.0, marker: "", checked: false };
  if (sLeft.startsWith("### ")) return { kind: "h3", body: sLeft.slice(4).trim(), scale: 1.08, indent: 0.0, marker: "", checked: false };
  if (sLeft.startsWith("## ")) return { kind: "h2", body: sLeft.slice(3).trim(), scale: 1.18, indent: 0.0, marker: "", checked: false };
  if (sLeft.startsWith("# ")) return { kind: "h1", body: sLeft.slice(2).trim(), scale: 1.36, indent: 0.0, marker: "", checked: false };

  const cb = sLeft.match(/^[-*]\s+\[([ xX])\]\s+(.*)$/);
  if (cb) return { kind: "checkbox", body: cb[2].trim(), scale: 1.0, indent: 0.48, marker: "", checked: cb[1].toLowerCase() === "x" };

  const nb = stripped.match(/^(\s{2,})[-*]\s+(.*)$/);
  if (nb) return { kind: "subbullet", body: nb[2].trim(), scale: 0.96, indent: 0.80, marker: "o", checked: false };

  if (sLeft.startsWith("- ") || sLeft.startsWith("* ")) {
    return { kind: "bullet", body: sLeft.slice(2).trim(), scale: 1.0, indent: 0.44, marker: "•", checked: false };
  }
  const num = sLeft.match(/^(\d+[.)])\s+(.*)$/);
  if (num) return { kind: "numbered", body: num[2].trim(), scale: 1.0, indent: 0.56, marker: num[1], checked: false };

  if (sLeft.startsWith("> ")) return { kind: "quote", body: sLeft.slice(2).trim(), scale: 0.98, indent: 0.42, marker: "", checked: false };
  if (s === ">" || sLeft.startsWith("```")) return { kind: "blank", body: "", scale: 1.0, indent: 0.0, marker: "", checked: false };

  return { kind: "para", body: s, scale: 1.0, indent: 0.0, marker: "", checked: false };
}

export function canResolveHeaderPrefix(buf) {
  if (!buf) return false;
  const sLeft = buf.trimStart();
  if (!sLeft) return false;
  if (sLeft.startsWith("# ") || sLeft.startsWith("## ") || sLeft.startsWith("### ") || sLeft.startsWith("> ") || sLeft.startsWith("```")) {
    return true;
  }
  if (sLeft.startsWith("- ") || sLeft.startsWith("* ")) {
    if (sLeft.length >= 6) return true;
    if (!"- [ ] ".startsWith(sLeft) && !"- [x] ".startsWith(sLeft) && !"* [ ] ".startsWith(sLeft) && !"* [x] ".startsWith(sLeft)) {
      return true;
    }
    return false;
  }
  if (/^\s{2,}[-*]\s$/.test(buf)) return true;
  if (/^\d+[.)]\s$/.test(sLeft)) return true;
  if (/^[-*_]+$/.test(sLeft)) return false;
  if (sLeft[0] === "#") return !/^#{1,3}$/.test(sLeft);
  if (sLeft[0] === "-" || sLeft[0] === "*") return sLeft.length >= 2 && sLeft[1] !== " ";
  if (sLeft[0] === ">") return sLeft.length >= 2 && sLeft[1] !== " ";
  if (/^\d+[.)]?$/.test(sLeft)) return false;
  return sLeft.length >= 2;
}

export function parseInlineWord(rawWord, asciiOnly = true) {
  if (!rawWord) return null;
  let w = rawWord.replace(/\[([^\]]+)\]\([^)]+\)/g, "$1");
  let bold = false;
  let italic = false;
  let code = false;

  const m = w.match(/^([(\["']*)(\*\*|__|`)?(.*?)(\*\*|__|`)?([.,!?;:)\"'\]]*)$/);
  if (m) {
    const [, pre, openD, core, closeD, post] = m;
    if (openD && closeD && openD === closeD) {
      if (openD === "**" || openD === "__") bold = true;
      else if (openD === "`") code = true;
      w = `${pre || ""}${core}${post || ""}`;
    }
  }
  if (!bold && !code) {
    const mit = w.match(/^([(\["']*)(\*|_)(.+?)(\*|_)([.,!?;:)\"'\]]*)$/);
    if (mit && mit[2] === mit[4]) {
      italic = true;
      w = `${mit[1] || ""}${mit[3]}${mit[5] || ""}`;
    }
  }

  if (w.startsWith("**") || w.startsWith("__")) { bold = true; w = w.slice(2); }
  if (w.endsWith("**") || w.endsWith("__")) { bold = true; w = w.slice(0, -2); }
  if (w.startsWith("`") && !w.endsWith("`")) { code = true; w = w.slice(1); }
  else if (w.endsWith("`") && !w.startsWith("`")) { code = true; w = w.slice(0, -1); }
  if (w.length > 1 && w.startsWith("*") && !w.endsWith("*")) { italic = true; w = w.slice(1); }
  else if (w.length > 1 && w.endsWith("*") && !w.startsWith("*")) { italic = true; w = w.slice(0, -1); }

  const cleaned = sanitizeWord(w, asciiOnly);
  if (!cleaned) return null;
  return { text: cleaned, bold, italic, code };
}

// ---------- Multi-Page Human-Like NotebookLayout ----------

export class NotebookLayout {
  static PAGE_WIDTH = 8.4;
  static PAGE_HEIGHT = 11.8;
  static MARGIN_LEFT = 0.66;
  static MARGIN_RIGHT = 0.34;
  static MARGIN_TOP = 0.64;
  static MARGIN_BOTTOM = 0.50;
  static LINE_HEIGHT = 0.32;
  static WORD_SCALE = 0.80;
  static BASE_SPACE = 0.11;

  constructor(jitter = 1.0, seed = 42) {
    this.j = Math.max(0.0, Math.min(2.0, Number(jitter)));
    this.rng = makeRng(seed);
    this.writingWidth = NotebookLayout.PAGE_WIDTH - NotebookLayout.MARGIN_LEFT - NotebookLayout.MARGIN_RIGHT;
    this.page = 0;
    this.y = NotebookLayout.MARGIN_TOP;
    this.x = this._newLineX(0.0);
    this.lineStartX = this.x;
    this.lineSlope = this._newSlope();
    this.softLimit = this._newLimit();
    this.lineWords = [];
    this.hasContent = false;
  }

  reseed(jitter, seed) {
    this.j = Math.max(0.0, Math.min(2.0, Number(jitter)));
    this.rng = makeRng(seed);
  }

  _uniform(lo, hi) { return lo + (hi - lo) * this.rng(); }
  _normal(mean = 0, std = 1) {
    const u1 = Math.max(1e-7, this.rng());
    const u2 = this.rng();
    return mean + std * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  }

  _newLineX(indent) {
    return NotebookLayout.MARGIN_LEFT + indent + this._uniform(-0.032, 0.038) * this.j;
  }
  _newSlope() { return this._uniform(-0.0055, 0.0055) * this.j; }
  _newLimit() {
    return NotebookLayout.MARGIN_LEFT + this.writingWidth + this._uniform(-0.20, 0.12) * this.j;
  }

  _checkPageBreak(extra = 0) {
    if (this.y + extra > NotebookLayout.PAGE_HEIGHT - NotebookLayout.MARGIN_BOTTOM) {
      this.page += 1;
      this.y = NotebookLayout.MARGIN_TOP;
      return true;
    }
    return false;
  }

  ensureSpace(lines = 1.0, indent = 0.0) {
    if (this._checkPageBreak(lines * NotebookLayout.LINE_HEIGHT)) {
      this.x = this._newLineX(indent);
      this.lineStartX = this.x;
      this.lineSlope = this._newSlope();
      this.softLimit = this._newLimit();
      this.lineWords = [];
    }
  }

  newline(indent = 0.0, gapMult = 1.0) {
    const randGap = this.j ? this._uniform(0.90, 1.10) : 1.0;
    this.y += NotebookLayout.LINE_HEIGHT * gapMult * randGap;
    this._checkPageBreak();
    this.x = this._newLineX(indent);
    this.lineStartX = this.x;
    this.lineSlope = this._newSlope();
    this.softLimit = this._newLimit();
    this.lineWords = [];
  }

  _pack(strokes) {
    return strokes
      .filter((s) => s.length > 0)
      .map((s) => s.map(([u, v]) => [Number(u.toFixed(4)), Number(v.toFixed(4))]));
  }

  makeBullet(indent, hollow = false) {
    const bx = NotebookLayout.MARGIN_LEFT + indent * 0.44 + this._uniform(-0.015, 0.015) * this.j;
    const by = this.y - 0.068 + this._normal(0, 0.007) * this.j;
    const r = hollow ? 0.026 : 0.020;
    const pts = [];
    for (let i = 0; i <= 10; i++) {
      const t = (2 * Math.PI * i) / 10;
      pts.push([bx + r * Math.cos(t), by + r * Math.sin(t)]);
    }
    if (hollow) return this._pack([pts]);
    const inner = [];
    for (let i = 0; i <= 10; i++) {
      const t = (2 * Math.PI * i) / 10;
      inner.push([bx + 0.009 * Math.cos(t), by + 0.009 * Math.sin(t)]);
    }
    return this._pack([pts, inner]);
  }

  makeCheckbox(indent, checked = false) {
    const bx = NotebookLayout.MARGIN_LEFT + indent * 0.34 + this._uniform(-0.012, 0.012) * this.j;
    const by = this.y - 0.135 + this._normal(0, 0.006) * this.j;
    const s = 0.135;
    const wob = () => this._normal(0, 0.004) * this.j;
    const box = [
      [bx + wob(), by + wob()],
      [bx + s + wob(), by + wob()],
      [bx + s + wob(), by + s + wob()],
      [bx + wob(), by + s + wob()],
      [bx + wob(), by + wob()],
    ];
    const strokes = [box];
    if (checked) {
      strokes.push([
        [bx + 0.025, by + 0.072],
        [bx + 0.058, by + 0.110],
        [bx + 0.125, by + 0.020],
      ]);
    }
    return this._pack(strokes);
  }

  makeQuoteBar() {
    const qx = NotebookLayout.MARGIN_LEFT + 0.14 + this._normal(0, 0.006) * this.j;
    const y0 = this.y - 0.21;
    const y1 = this.y + 0.10;
    return this._pack([[
      [qx, y0],
      [qx + this._normal(0, 0.005) * this.j, 0.5 * (y0 + y1)],
      [qx, y1],
    ]]);
  }

  makeQuestionBadge() {
    const qx = NotebookLayout.MARGIN_LEFT - 0.18 + this._normal(0, 0.005) * this.j;
    const y0 = this.y - 0.22;
    const y1 = this.y + 0.09;
    return this._pack([[
      [qx + 0.06, y0],
      [qx, y0 + 0.02],
      [qx, y1 - 0.02],
      [qx + 0.06, y1],
    ]]);
  }

  makeUnderline(x0, x1, yBase, isDouble = false) {
    if (x1 <= x0 + 0.05) return [];
    const n = Math.max(10, Math.floor((x1 - x0) * 14));
    const phase = this._uniform(0, 2 * Math.PI);
    const s1 = [];
    const s2 = [];
    for (let i = 0; i < n; i++) {
      const f = i / (n - 1);
      const x = x0 - 0.02 + f * (x1 - x0 + 0.06);
      const y = yBase + 0.068 + this.lineSlope * (x - this.lineStartX) + 0.006 * this.j * Math.sin(x * 2.2 + phase);
      s1.push([x, y]);
      if (isDouble) {
        s2.push([x + 0.02, y + 0.030 + 0.003 * this.j * Math.cos(x * 2.7 + phase)]);
      }
    }
    return this._pack(isDouble ? [s1, s2] : [s1]);
  }

  makeRule() {
    const x0 = NotebookLayout.MARGIN_LEFT + this._uniform(0, 0.05) * this.j;
    const x1 = NotebookLayout.MARGIN_LEFT + this.writingWidth - this._uniform(0, 0.08) * this.j;
    const phase = this._uniform(0, 2 * Math.PI);
    const ym = this.y - 0.05;
    const s = [];
    for (let i = 0; i < 28; i++) {
      const x = x0 + (i / 27) * (x1 - x0);
      s.push([x, ym + 0.006 * this.j * Math.sin(x * 1.4 + phase)]);
    }
    return this._pack([s]);
  }

  placeWord(rawStrokes, text, {
    scale = 1.0,
    indent = 0.0,
    fixedX = null,
    advance = true,
    bold = false,
    italic = false,
    code = false,
    onWrapQuote = false,
  } = {}) {
    if (!rawStrokes || !rawStrokes.length) return { strokes: [], wrappedBar: null };

    let minX = Infinity;
    for (const st of rawStrokes) {
      for (const p of st) if (p[0] < minX) minX = p[0];
    }

    const effScale = NotebookLayout.WORD_SCALE * scale * (bold ? 1.05 : code ? 0.96 : 1.0);
    const wScale = effScale * (this.j ? this._uniform(0.94, 1.07) : 1.0);
    const angle = this._normal(0, 0.024) * this.j;
    const c = Math.cos(angle);
    const s = Math.sin(angle);

    let rotMinX = Infinity;
    let rotMaxX = -Infinity;
    const xformed = rawStrokes.map((st) =>
      st.map(([ox, oy]) => {
        let lx = (ox - minX) * wScale;
        const ly = oy * wScale;
        if (italic) lx = lx - 0.16 * ly;
        const rx = lx * c - ly * s;
        const ry = lx * s + ly * c;
        if (rx < rotMinX) rotMinX = rx;
        if (rx > rotMaxX) rotMaxX = rx;
        return [rx, ry];
      })
    );
    const width = Math.max(0, rotMaxX - rotMinX);

    let wrappedBar = null;
    let px;
    if (fixedX === null) {
      if (this.lineWords.length && this.x + width > this.softLimit) {
        this.newline(indent, 1.0);
        if (onWrapQuote) wrappedBar = this.makeQuoteBar();
      }
      px = this.x;
    } else {
      px = fixedX;
    }

    const dy = this._normal(0, 0.012) * this.j + this.lineSlope * (px - this.lineStartX);
    const placed = xformed.map((st) =>
      st.map(([rx, ry]) => [
        Number((rx - rotMinX + px).toFixed(4)),
        Number((ry + this.y + dy).toFixed(4)),
      ])
    );

    if (advance) {
      const extra = /[.,!?;:]$/.test(text) ? 0.038 : 0.0;
      const sp = this.j
        ? Math.min(0.24, Math.max(0.08, this._normal(NotebookLayout.BASE_SPACE + extra, 0.022 * this.j)))
        : NotebookLayout.BASE_SPACE + extra;
      this.x = px + width + sp * scale;
      this.lineWords.push([px, px + width]);
    }

    this.hasContent = true;
    return { strokes: placed, wrappedBar };
  }
}

// ---------- Streaming Markdown Op Parser ----------

export class MarkdownStreamParser {
  constructor(asciiOnly = true) {
    this.asciiOnly = asciiOnly;
    this.lineBuf = "";
    this.headerResolved = false;
    this.wordBuf = "";
  }

  feed(chunk) {
    const ops = [];
    const flushLineEnd = () => {
      if (!this.headerResolved && this.lineBuf.trim()) {
        const spec = parseLineHeader(this.lineBuf);
        ops.push({ op: "start_line", spec });
        for (const pw of spec.body.split(/\s+/).filter(Boolean)) {
          const sp = parseInlineWord(pw, this.asciiOnly);
          if (sp) ops.push({ op: "word", span: sp });
        }
      } else if (this.wordBuf.trim()) {
        const sp = parseInlineWord(this.wordBuf.trim(), this.asciiOnly);
        if (sp) ops.push({ op: "word", span: sp });
      }
      ops.push({ op: "finish_line" });
      this.lineBuf = "";
      this.wordBuf = "";
      this.headerResolved = false;
    };

    for (const ch of chunk) {
      if (ch === "\n") {
        flushLineEnd();
        continue;
      }
      if (!this.headerResolved) {
        this.lineBuf += ch;
        if (canResolveHeaderPrefix(this.lineBuf)) {
          const spec = parseLineHeader(this.lineBuf);
          ops.push({ op: "start_line", spec });
          this.lineBuf = "";
          this.headerResolved = true;
          if (spec.body) {
            if (/\s/.test(ch)) {
              for (const pw of spec.body.split(/\s+/).filter(Boolean)) {
                const sp = parseInlineWord(pw, this.asciiOnly);
                if (sp) ops.push({ op: "word", span: sp });
              }
              this.wordBuf = "";
            } else {
              const parts = spec.body.split(" ");
              for (let i = 0; i < parts.length - 1; i++) {
                if (parts[i]) {
                  const sp = parseInlineWord(parts[i], this.asciiOnly);
                  if (sp) ops.push({ op: "word", span: sp });
                }
              }
              this.wordBuf = parts[parts.length - 1];
            }
          }
        }
      } else {
        if (/\s/.test(ch)) {
          if (this.wordBuf) {
            const sp = parseInlineWord(this.wordBuf, this.asciiOnly);
            if (sp) ops.push({ op: "word", span: sp });
            this.wordBuf = "";
          }
        } else {
          this.wordBuf += ch;
        }
      }
    }
    return ops;
  }

  finalize() {
    const ops = [];
    if (!this.headerResolved && this.lineBuf.trim()) {
      const spec = parseLineHeader(this.lineBuf);
      ops.push({ op: "start_line", spec });
      for (const pw of spec.body.split(/\s+/).filter(Boolean)) {
        const sp = parseInlineWord(pw, this.asciiOnly);
        if (sp) ops.push({ op: "word", span: sp });
      }
    } else if (this.wordBuf.trim()) {
      const sp = parseInlineWord(this.wordBuf.trim(), this.asciiOnly);
      if (sp) ops.push({ op: "word", span: sp });
    }
    ops.push({ op: "finish_line" });
    this.lineBuf = "";
    this.wordBuf = "";
    this.headerResolved = false;
    return ops;
  }
}
