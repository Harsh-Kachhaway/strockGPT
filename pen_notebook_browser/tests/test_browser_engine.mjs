import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { parsePenpack, makeRng } from "../js/pen_engine.js";
import {
  MarkdownStreamParser,
  NotebookLayout,
  canResolveHeaderPrefix,
  parseInlineWord,
  parseLineHeader,
} from "../js/markdown_layout.js";
import { buildNotebookPdfBytes } from "../js/pdf_export.js";
import { parseSseStream } from "../js/llm_client.js";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

function loadPack(filename) {
  const raw = fs.readFileSync(path.join(ROOT, "models", filename));
  return parsePenpack(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength));
}

// 1. Verify manifest & DOM IDs
const manifest = JSON.parse(fs.readFileSync(path.join(ROOT, "models", "manifest.json"), "utf-8"));
assert.ok(manifest.models.length >= 4, "Expected 4 exported .penpack models");
assert.equal(manifest.defaultModel, "hand.penpack");

const html = fs.readFileSync(path.join(ROOT, "index.html"), "utf-8");
const appJs = fs.readFileSync(path.join(ROOT, "js", "app.js"), "utf-8");
const htmlIds = new Set([...html.matchAll(/id="([^"]+)"/g)].map((m) => m[1]));
const jsIds = new Set([...appJs.matchAll(/getElementById\("([^"]+)"\)/g)].map((m) => m[1]));
for (const id of jsIds) {
  assert.ok(htmlIds.has(id), `Missing DOM id in index.html: ${id}`);
}
const elsBlock = appJs.match(/const els = \{([\s\S]*?)\};/)[1];
const elsDefined = new Set([...elsBlock.matchAll(/(\w+)\s*:/g)].map((m) => m[1]));
for (const m of appJs.matchAll(/\bels\.(\w+)/g)) {
  assert.ok(elsDefined.has(m[1]), `Missing key in els map: ${m[1]}`);
}
console.log(`DOM ID check passed (${jsIds.size} IDs, ${elsDefined.size} els refs)`);

// 2. Verify all 4 .penpack models generate smooth strokes
for (const [file, writer, word] of [
  ["hand.penpack", "rs8ap", "Hello"],
  ["cursive.penpack", "sam", "Hello"],
  ["harsh.penpack", "harsh", "Notebook"],
  ["hindi.penpack", "harsh", "नमस्ते"],
]) {
  const eng = loadPack(file);
  const strokes = eng.writeWord(word, { writer, temperature: 0.0, rng: makeRng(42) });
  assert.ok(strokes.length >= 1, `Expected strokes from ${file}`);
  const pts = strokes.reduce((a, s) => a + s.length, 0);
  assert.ok(pts >= 10, `Expected >= 10 points from ${file}, got ${pts}`);
  console.log(`${file} (${writer}) '${word}' -> ${strokes.length} strokes, ${pts} pts`);
}

// 3. Verify Markdown schema + multi-page layout
assert.equal(parseLineHeader("# Title").kind, "h1");
assert.equal(parseLineHeader("- [x] Done").checked, true);
assert.equal(canResolveHeaderPrefix("**bold"), true);
const sp = parseInlineWord("**weights**.");
assert.equal(sp.text, "weights.");
assert.equal(sp.bold, true);

const eng = loadPack("cursive.penpack");
const layout = new NotebookLayout(0.5, 7);
const parser = new MarkdownStreamParser(true);
const md = "# Study Notes\n- First **point**\n> Key idea\n---\n" + Array.from({ length: 36 }, (_, i) => `- Line ${i + 1} item`).join("\n");
const ops = [...parser.feed(md), ...parser.finalize()];
assert.ok(ops.some((o) => o.op === "start_line" && o.spec.kind === "h1"));
assert.ok(ops.some((o) => o.op === "start_line" && o.spec.kind === "quote"));
assert.ok(ops.some((o) => o.op === "start_line" && o.spec.kind === "hr"));

const wordSample = eng.writeWord("test", { writer: "sam", temperature: 0.0 });
for (const o of ops) {
  if (o.op === "start_line") layout.newline(o.spec.indent, o.spec.kind === "h1" ? 1.35 : 1.0);
  else if (o.op === "word") layout.placeWord(wordSample, o.span.text, { indent: 0.44 });
}
assert.ok(layout.page >= 1, `Expected multi-page pagination, got page ${layout.page}`);
console.log(`Markdown & multi-page layout passed (${layout.page + 1} pages)`);

// 4. Verify multi-page Vector PDF export
const pdfBytes = buildNotebookPdfBytes({
  pages: [
    { strokes: [{ kind: "h1", code: false, pts: [[1.0, 1.0], [2.0, 1.2], [2.5, 1.0]] }] },
    { strokes: [{ kind: "para", code: true, pts: [[1.0, 1.5], [1.8, 1.6]] }] },
  ],
  paper: "ruled",
  darkPaper: false,
  strokeStyleFor: (item) => ({ color: item.kind === "h1" ? "#14532d" : "#162a1e", width: 1.6 }),
});
const pdfStr = Buffer.from(pdfBytes).toString("latin1");
assert.ok(pdfStr.startsWith("%PDF-1.4\n"), "Expected PDF 1.4 header");
assert.ok(pdfStr.includes("/Count 2"), "Expected 2 pages in PDF catalog");
assert.ok(pdfStr.includes("xref\n0 8\n"), "Expected 8-entry xref table (catalog+pages+font+2*(stream+page))");
assert.ok(pdfStr.trimEnd().endsWith("%%EOF"), "Expected %%EOF footer");
console.log(`Vector PDF export passed (${pdfBytes.byteLength} bytes, 2 pages)`);

// 5. Verify CRLF SSE streaming + comment keepalives + trailing flush
const ssePayload =
  ": OPENROUTER PROCESSING\r\n\r\n" +
  'data: {"choices":[{"delta":{"content":"# Title\\n"}}]}\r\n\r\n' +
  'data: {"choices":[{"delta":{"content":"- Bullet **one**"}}]}\r\n' +
  "data: [DONE]";
const sseStream = new ReadableStream({
  start(ctrl) {
    ctrl.enqueue(new TextEncoder().encode(ssePayload));
    ctrl.close();
  },
});
let streamed = "";
for await (const tok of parseSseStream(sseStream, (o) => o?.choices?.[0]?.delta?.content || "")) {
  streamed += tok;
}
assert.equal(streamed, "# Title\n- Bullet **one**");
console.log("CRLF SSE streaming test passed");
