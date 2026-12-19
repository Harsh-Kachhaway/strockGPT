/**
 * Pure JavaScript Vector PDF 1.4 Generator for PenGPT Notebook Pages.
 * Produces resolution-independent multi-page PDFs 100% in the browser with zero dependencies.
 */

const ENC = new TextEncoder();

function parseCssColor(colorStr, bgRgb) {
  const s = (colorStr || "#162a1e").trim();
  if (s.startsWith("#")) {
    let hex = s.slice(1);
    if (hex.length === 3) hex = hex[0] + hex[0] + hex[1] + hex[1] + hex[2] + hex[2];
    const r = parseInt(hex.slice(0, 2), 16) / 255;
    const g = parseInt(hex.slice(2, 4), 16) / 255;
    const b = parseInt(hex.slice(4, 6), 16) / 255;
    return [r, g, b];
  }
  const m = s.match(/rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)(?:\s*,\s*([\d.]+))?\s*\)/i);
  if (m) {
    const r = Number(m[1]) / 255;
    const g = Number(m[2]) / 255;
    const b = Number(m[3]) / 255;
    const a = m[4] !== undefined ? Math.min(1, Math.max(0, Number(m[4]))) : 1;
    // Pre-composite alpha over the page background RGB so strict PDF viewers render identically
    return [
      bgRgb[0] * (1 - a) + r * a,
      bgRgb[1] * (1 - a) + g * a,
      bgRgb[2] * (1 - a) + b * a,
    ];
  }
  return [0.09, 0.16, 0.12];
}

function rgbOp(rgb) {
  return `${rgb[0].toFixed(3)} ${rgb[1].toFixed(3)} ${rgb[2].toFixed(3)}`;
}

/**
 * Generates a Uint8Array containing a valid multi-page Vector PDF 1.4 document.
 */
export function buildNotebookPdfBytes({
  pages,
  pageW = 8.5,
  pageH = 11.0,
  marginLeft = 0.85,
  marginTop = 0.85,
  lineHeight = 0.44,
  paper = "blank",
  darkPaper = false,
  cssW = 700,
  strokeStyleFor,
}) {
  const PT = 72;
  const wPt = pageW * PT;
  const hPt = pageH * PT;
  const pxToPt = wPt / cssW;
  const bgRgb = darkPaper ? [17 / 255, 23 / 255, 20 / 255] : [1, 253 / 255, 248 / 255];
  const codeHlRgb = darkPaper
    ? parseCssColor("rgba(110, 231, 183, 0.12)", bgRgb)
    : parseCssColor("rgba(22, 163, 74, 0.10)", bgRgb);
  const footerRgb = darkPaper
    ? parseCssColor("rgba(148, 179, 159, 0.55)", bgRgb)
    : parseCssColor("rgba(71, 85, 105, 0.55)", bgRgb);

  const nonEmptyOrFirst = pages.length ? pages : [{ strokes: [] }];

  // Build PDF objects:
  // 1: Catalog, 2: Pages, 3: Helvetica Font, then pairs (PageObj, StreamObj) per page
  const objects = [];
  objects.push(null); // 1 placeholder
  objects.push(null); // 2 placeholder
  objects.push("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"); // 3

  const pageIds = [];
  for (let pIdx = 0; pIdx < nonEmptyOrFirst.length; pIdx++) {
    const page = nonEmptyOrFirst[pIdx];
    const ops = [];
    // Paper fill
    ops.push(`${rgbOp(bgRgb)} rg 0 0 ${wPt.toFixed(2)} ${hPt.toFixed(2)} re f`);

    // Optional paper pattern
    if (paper === "ruled") {
      const marginRgb = parseCssColor(
        darkPaper ? "rgba(248, 113, 113, 0.22)" : "rgba(214, 69, 69, 0.22)",
        bgRgb
      );
      const ruleRgb = parseCssColor(
        darkPaper ? "rgba(110, 231, 183, 0.12)" : "rgba(22, 163, 74, 0.16)",
        bgRgb
      );
      const mx = ((marginLeft - 0.12) * PT).toFixed(2);
      ops.push(`${rgbOp(marginRgb)} RG 0.9 w ${mx} 0 m ${mx} ${hPt.toFixed(2)} l S`);
      ops.push(`${rgbOp(ruleRgb)} RG 0.7 w`);
      for (let y = marginTop; y < pageH - 0.3; y += lineHeight) {
        const py = (hPt - y * PT).toFixed(2);
        ops.push(`0 ${py} m ${wPt.toFixed(2)} ${py} l S`);
      }
    } else if (paper === "dotted") {
      const dotRgb = parseCssColor(
        darkPaper ? "rgba(134, 239, 172, 0.22)" : "rgba(21, 128, 61, 0.24)",
        bgRgb
      );
      ops.push(`${rgbOp(dotRgb)} rg`);
      const step = lineHeight * 0.85;
      for (let y = marginTop; y < pageH - 0.3; y += step) {
        const py = (hPt - y * PT).toFixed(2);
        for (let x = 0.55; x < pageW - 0.45; x += step) {
          ops.push(`${(x * PT).toFixed(2)} ${py} 1.1 1.1 re f`);
        }
      }
    }

    // Strokes (round caps & joins)
    ops.push("1 J 1 j");
    let lastStrokeKey = "";
    for (const item of page.strokes || []) {
      const pts = item.pts;
      if (!pts || !pts.length) continue;
      if (item.code) {
        let minX = Infinity, maxX = -Infinity, maxY = -Infinity;
        for (const p of pts) {
          if (p[0] < minX) minX = p[0];
          if (p[0] > maxX) maxX = p[0];
          if (p[1] > maxY) maxY = p[1];
        }
        const rx = (minX * PT - 1.5).toFixed(2);
        const ry = (hPt - maxY * PT - 1.5).toFixed(2);
        const rw = Math.max(2, (maxX - minX) * PT + 3).toFixed(2);
        const rh = (0.17 * PT).toFixed(2);
        ops.push(`${rgbOp(codeHlRgb)} rg ${rx} ${ry} ${rw} ${rh} re f`);
      }
      const st = strokeStyleFor(item);
      const rgb = parseCssColor(st.color, bgRgb);
      const lw = (st.width * pxToPt * 0.92).toFixed(2);
      const key = `${rgbOp(rgb)}:${lw}`;
      if (key !== lastStrokeKey) {
        ops.push(`${rgbOp(rgb)} RG ${lw} w`);
        lastStrokeKey = key;
      }
      const x0 = (pts[0][0] * PT).toFixed(2);
      const y0 = (hPt - pts[0][1] * PT).toFixed(2);
      if (pts.length === 1) {
        ops.push(`${x0} ${y0} m ${(pts[0][0] * PT + 0.5).toFixed(2)} ${y0} l S`);
      } else {
        const segs = [`${x0} ${y0} m`];
        for (let i = 1; i < pts.length; i++) {
          segs.push(`${(pts[i][0] * PT).toFixed(2)} ${(hPt - pts[i][1] * PT).toFixed(2)} l`);
        }
        segs.push("S");
        ops.push(segs.join(" "));
      }
    }

    // Page footer
    ops.push(
      `BT /F1 8.5 Tf ${rgbOp(footerRgb)} rg ${(wPt - 62).toFixed(2)} 18 Td (Page ${pIdx + 1}) Tj ET`
    );

    const streamStr = ops.join("\n");
    const streamByteLen = ENC.encode(streamStr).byteLength;
    const contentObjId = objects.length + 1;
    objects.push(`<< /Length ${streamByteLen} >>\nstream\n${streamStr}\nendstream`);

    const pageObjId = objects.length + 1;
    objects.push(
      `<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${wPt.toFixed(2)} ${hPt.toFixed(2)}] /Resources << /Font << /F1 3 0 R >> >> /Contents ${contentObjId} 0 R >>`
    );
    pageIds.push(pageObjId);
  }

  objects[0] = "<< /Type /Catalog /Pages 2 0 R >>";
  objects[1] = `<< /Type /Pages /Kids [${pageIds.map((id) => `${id} 0 R`).join(" ")}] /Count ${pageIds.length} >>`;

  // Assemble PDF binary cleanly with exact byte offsets for xref
  const chunks = [];
  const binaryHeader = new Uint8Array([0x25, 0x50, 0x44, 0x46, 0x2d, 0x31, 0x2e, 0x34, 0x0a, 0x25, 0xe2, 0xe3, 0xcf, 0xd3, 0x0a]);
  chunks.push(binaryHeader);
  let bytePos = binaryHeader.byteLength;

  const offsets = [0];
  for (let i = 0; i < objects.length; i++) {
    offsets.push(bytePos);
    const body = ENC.encode(`${i + 1} 0 obj\n${objects[i]}\nendobj\n`);
    chunks.push(body);
    bytePos += body.byteLength;
  }

  const xrefStart = bytePos;
  const xrefLines = [`xref\n0 ${objects.length + 1}\n0000000000 65535 f \r\n`];
  for (let i = 1; i <= objects.length; i++) {
    xrefLines.push(String(offsets[i]).padStart(10, "0") + " 00000 n \r\n");
  }
  xrefLines.push(`trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xrefStart}\n%%EOF\n`);
  const xrefBytes = ENC.encode(xrefLines.join(""));
  chunks.push(xrefBytes);
  bytePos += xrefBytes.byteLength;

  const out = new Uint8Array(bytePos);
  let cursor = 0;
  for (const c of chunks) {
    out.set(c, cursor);
    cursor += c.byteLength;
  }
  return out;
}

export function exportNotebookPdfBlob(opts) {
  return new Blob([buildNotebookPdfBytes(opts)], { type: "application/pdf" });
}
