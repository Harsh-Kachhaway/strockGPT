import argparse
import asyncio
import json
import os
import re
import sys
import threading
import numpy as np
import requests
from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "inference"))

from pen import Pen, export, strokes as pen_strokes

DEFAULT_PROMPT = "Write concise study notes on how neural networks learn, using a # heading, 3 bullet points, and 2 short summary sentences."
DEFAULT_DEMO_MD = """# Morning Study Notes
Today we are testing PenGPT streaming words live onto a structured page.

## Key Ideas
- Buffer LLM tokens until each full word arrives.
- Keep one prior word in context so slant stays natural.
- Add gentle randomness to spacing, baseline, and margins.

1. Headings scale up and get a hand-drawn underline.
2. Bullet lists indent cleanly across wrapped lines.
3. Paragraphs breathe with natural spacing!
"""

OLLAMA_SYSTEM = (
    "You are writing notes that will be rendered live in cursive handwriting on a single notebook page. "
    "Respond concisely (under 80 words total) in clean plain Markdown: start with one '# Title', "
    "then a short sentence or 3 short '- ' bullet points. Use plain ASCII characters and simple punctuation only (no bold **, no emojis, no tables)."
)

app = FastAPI(title="PenGPT + Ollama Live Notebook")
STATE = {"pen": None, "ckpt": "", "device": "cpu (numpy)", "lock": threading.Lock()}


class StreamRequest(BaseModel):
    mode: str = "ollama"  # ollama | demo | text
    text: str = DEFAULT_PROMPT
    ollama_model: str = ""
    ollama_url: str = "http://127.0.0.1:11434/api/generate"
    writer: str = "sam"
    temperature: float = 0.45
    jitter: float = 1.0
    seed: int = 42


def list_ollama_models(base_url: str = "http://127.0.0.1:11434"):
    try:
        r = requests.get(f"{base_url}/api/tags", timeout=2)
        if not r.ok:
            return []
        return [m["name"] for m in r.json().get("models", []) if "embed" not in m["name"].lower()]
    except Exception:
        return []


def strip_inline_md(word: str) -> str:
    if len(word) >= 2 and (
        (word.startswith("**") and word.endswith("**"))
        or (word.startswith("__") and word.endswith("__"))
        or (word.startswith("`") and word.endswith("`"))
    ):
        word = word.strip("*_`")
    return word


def to_stroke_arrays(pts: np.ndarray):
    return [pts[a:b, :2] for a, b in pen_strokes(pts)]


class HumanLayout:
    def __init__(self, jitter: float = 1.0, seed: int = 42):
        self.j = max(0.0, min(2.0, float(jitter)))
        self.rng = np.random.default_rng(seed)
        self.base_left = 0.35
        self.line_width = 7.9
        self.base_lh = 0.56
        self.base_space = 0.155
        self.x = self._new_line_x(0.0)
        self.y = 0.55
        self.line_slope = self._new_slope()
        self.soft_limit = self._new_limit()
        self.line_start_x = self.x
        self.line_words = []

    def _new_line_x(self, indent: float) -> float:
        return self.base_left + indent + float(self.rng.uniform(-0.035, 0.035) * self.j)

    def _new_slope(self) -> float:
        return float(self.rng.uniform(-0.0045, 0.0045) * self.j)

    def _new_limit(self) -> float:
        return self.line_width + float(self.rng.uniform(-0.22, 0.14) * self.j)

    def newline(self, indent: float = 0.0, gap_mult: float = 1.0):
        self.y += self.base_lh * gap_mult * float(self.rng.uniform(0.94, 1.06) if self.j else 1.0)
        self.x = self._new_line_x(indent)
        self.line_start_x = self.x
        self.line_slope = self._new_slope()
        self.soft_limit = self._new_limit()
        self.line_words = []

    def make_bullet(self, indent: float):
        bx = self.base_left + indent * 0.42 + float(self.rng.uniform(-0.015, 0.015) * self.j)
        by = self.y - 0.065 + float(self.rng.normal(0, 0.008) * self.j)
        t = np.linspace(0, 2 * np.pi, 10)
        r = 0.022
        pts = np.column_stack([bx + r * np.cos(t), by + r * np.sin(t)])
        return [[[round(float(u), 4), round(float(v), 4)] for u, v in pts]]

    def make_underline(self, x0: float, x1: float, y_base: float):
        if x1 <= x0 + 0.05:
            return []
        n = max(8, int((x1 - x0) * 14))
        xs = np.linspace(x0 - 0.03, x1 + 0.04, n)
        phase = float(self.rng.uniform(0, 2 * np.pi))
        ys = y_base + 0.075 + self.line_slope * (xs - self.line_start_x) + 0.008 * self.j * np.sin(xs * 2.2 + phase)
        return [[[round(float(u), 4), round(float(v), 4)] for u, v in zip(xs, ys)]]

    def place_word(self, raw_pts: np.ndarray, text: str, scale: float = 1.0, indent: float = 0.0,
                   fixed_x: float = None, advance: bool = True):
        if raw_pts is None or len(raw_pts) == 0:
            return []
        pts = np.asarray(raw_pts, dtype=float).copy()
        pts[:, 0] -= pts[:, 0].min()

        w_scale = scale * (float(self.rng.uniform(0.95, 1.05)) if self.j else 1.0)
        angle = float(self.rng.normal(0, 0.022) * self.j)
        c, s = np.cos(angle), np.sin(angle)
        xy = pts[:, :2] * w_scale
        pts[:, :2] = xy @ np.array([[c, s], [-s, c]])
        pts[:, 0] -= pts[:, 0].min()
        width = float(pts[:, 0].max()) if len(pts) else 0.0

        if fixed_x is None:
            if self.line_words and self.x + width > self.soft_limit:
                self.newline(indent=indent, gap_mult=1.0)
            px = self.x
        else:
            px = fixed_x

        dy = float(self.rng.normal(0, 0.012) * self.j) + self.line_slope * (px - self.line_start_x)
        pts[:, 0] += px
        pts[:, 1] += self.y + dy

        if advance:
            extra = 0.045 if text.endswith((".", "!", "?", ",")) else 0.0
            sp = float(np.clip(self.rng.normal(self.base_space + extra, 0.026 * self.j), 0.09, 0.28)) if self.j else (self.base_space + extra)
            self.x = px + width + sp * scale
            self.line_words.append((px, px + width))

        return [[[round(float(u), 4), round(float(v), 4)] for u, v in st] for st in to_stroke_arrays(pts) if len(st)]


def generate_word_strokes(word: str, writer: str, temperature: float, rng: np.random.Generator,
                          prior_words, prior_tokens):
    pen = STATE["pen"]
    if not word:
        return None, prior_words, prior_tokens
    prompt = " ".join(prior_words + [word]) if prior_words else word
    if len(prompt.encode()) > pen.max_text_length:
        prior_words, prior_tokens = [], []
        prompt = word
    with STATE["lock"]:
        toks = pen.tokens(prompt, writer=writer, prefix=prior_tokens, temperature=temperature, rng=rng)
        if not toks and prior_words:
            toks = pen.tokens(word, writer=writer, prefix=(), temperature=temperature, rng=rng)
        if not toks:
            return None, [], []
        pts = pen.decode(toks[0])
    return pts, [word], [toks[0]]


async def token_source(req: StreamRequest):
    if req.mode == "text":
        for m in re.finditer(r"\S+\s*|\n+", req.text):
            yield m.group(0)
            await asyncio.sleep(0.01)
        return

    if req.mode == "ollama":
        models = list_ollama_models()
        model_name = req.ollama_model or (models[0] if models else "qwen2.5:latest")
        payload = {
            "model": model_name,
            "system": OLLAMA_SYSTEM,
            "prompt": req.text.strip() or DEFAULT_PROMPT,
            "stream": True,
        }
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()

        def _worker():
            try:
                with requests.post(req.ollama_url, json=payload, stream=True, timeout=120) as r:
                    r.raise_for_status()
                    for line in r.iter_lines():
                        if not line:
                            continue
                        obj = json.loads(line)
                        if obj.get("response"):
                            loop.call_soon_threadsafe(q.put_nowait, ("tok", obj["response"]))
                        if obj.get("done"):
                            break
                loop.call_soon_threadsafe(q.put_nowait, ("done", None))
            except Exception as ex:
                loop.call_soon_threadsafe(q.put_nowait, ("err", str(ex)))

        threading.Thread(target=_worker, daemon=True).start()
        while True:
            kind_msg, val = await q.get()
            if kind_msg == "tok":
                yield val
            elif kind_msg == "err":
                raise RuntimeError(f"Ollama error ({model_name}): {val}")
            else:
                break
        return

    src = req.text.strip() or DEFAULT_DEMO_MD
    parts = re.findall(r"\n|#+\s|\d+\.\s|-\s|\S{1,4}|\s+", src)
    for tok in parts:
        yield tok
        await asyncio.sleep(0.04)


def parse_line_header(line: str):
    if not line.strip():
        return "blank", "", 1.0, 0.0, ""
    if line.startswith("# "):
        return "h1", line[2:].strip(), 1.32, 0.0, ""
    if line.startswith("## "):
        return "h2", line[3:].strip(), 1.15, 0.0, ""
    if line.startswith("### "):
        return "h3", line[4:].strip(), 1.07, 0.0, ""
    if line.startswith("- ") or line.startswith("* "):
        return "bullet", line[2:].strip(), 1.0, 0.45, "•"
    m = re.match(r"^(\d+[.)])\s+(.*)$", line)
    if m:
        return "numbered", m.group(2).strip(), 1.0, 0.58, m.group(1)
    return "para", line.strip(), 1.0, 0.0, ""


def sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


@app.post("/api/stream")
async def stream_handwriting(req: StreamRequest):
    async def event_gen():
        pen = STATE["pen"]
        writer = req.writer if req.writer in pen.writers else ("sam" if "sam" in pen.writers else pen.writers[0])
        temperature = max(0.0, float(req.temperature))
        rng = np.random.default_rng(req.seed)
        layout = HumanLayout(jitter=req.jitter, seed=req.seed)
        prior_words, prior_tokens = [], []
        first_block = True

        line_buf = ""
        header_resolved = False
        kind, scale, indent = "para", 1.0, 0.0
        word_buf = ""
        heading_x0, heading_x1, heading_y = None, None, None

        async def start_new_line(raw_prefix: str):
            nonlocal header_resolved, kind, scale, indent, first_block, prior_words, prior_tokens
            nonlocal heading_x0, heading_x1, heading_y
            kind, body_start, scale, indent, marker = parse_line_header(raw_prefix)
            header_resolved = True
            heading_x0 = heading_x1 = heading_y = None
            out_events = []
            if kind == "blank":
                layout.newline(indent=0.0, gap_mult=0.55)
                prior_words, prior_tokens = [], []
                return "", out_events

            if not first_block:
                gap = 1.32 if kind == "h1" else (1.18 if kind == "h2" else 1.0)
                layout.newline(indent=indent, gap_mult=gap)
            else:
                layout.x = layout._new_line_x(indent)
                layout.line_start_x = layout.x
                first_block = False

            if kind in ("h1", "h2", "h3"):
                prior_words, prior_tokens = [], []
                heading_x0 = layout.x
                heading_y = layout.y
            elif kind == "bullet":
                prior_words, prior_tokens = [], []
                out_events.append(sse("word", {"text": "•", "kind": "bullet", "strokes": layout.make_bullet(indent)}))
            elif kind == "numbered":
                prior_words, prior_tokens = [], []
                pts, _, _ = await asyncio.to_thread(
                    generate_word_strokes, marker, writer, temperature, rng, [], []
                )
                sts = layout.place_word(pts, marker, scale=1.0, indent=indent, fixed_x=layout.base_left + 0.04, advance=False)
                if sts:
                    out_events.append(sse("word", {"text": marker, "kind": "marker", "strokes": sts}))
            return body_start, out_events

        async def emit_word(raw_w: str):
            nonlocal prior_words, prior_tokens, heading_x1
            clean = strip_inline_md(raw_w)
            if not clean:
                return []
            pts, prior_words, prior_tokens = await asyncio.to_thread(
                generate_word_strokes, clean, writer, temperature, rng, prior_words, prior_tokens
            )
            sts = layout.place_word(pts, clean, scale=scale, indent=indent)
            if not sts:
                return []
            if kind == "h1" and layout.line_words:
                heading_x1 = layout.line_words[-1][1]
            return [sse("word", {"text": clean, "kind": kind, "strokes": sts})]

        async def finish_line():
            nonlocal line_buf, header_resolved, word_buf, heading_x0, heading_x1, heading_y
            events = []
            if not header_resolved and line_buf.strip():
                rem, evs = await start_new_line(line_buf)
                events.extend(evs)
                word_buf += rem
            if word_buf.strip():
                events.extend(await emit_word(word_buf.strip()))
            if kind == "h1" and heading_x0 is not None and heading_x1 is not None:
                ul = layout.make_underline(heading_x0, heading_x1, heading_y)
                if ul:
                    events.append(sse("word", {"text": "", "kind": "underline", "strokes": ul}))
            line_buf = ""
            word_buf = ""
            header_resolved = False
            return events

        try:
            async for tok in token_source(req):
                yield sse("llm_token", {"token": tok})
                for ch in tok:
                    if ch == "\n":
                        for ev in await finish_line():
                            yield ev
                        continue
                    if not header_resolved:
                        line_buf += ch
                        if (
                            (line_buf.startswith(("# ", "## ", "### ", "- ", "* ")))
                            or re.match(r"^\d+[.)]\s$", line_buf)
                            or (len(line_buf) >= 5 and not line_buf.startswith(("#", "-", "*")) and not re.match(r"^\d+[.)]?$", line_buf))
                        ):
                            rem, evs = await start_new_line(line_buf)
                            for ev in evs:
                                yield ev
                            if rem:
                                parts = rem.split(" ")
                                for pw in parts[:-1]:
                                    if pw:
                                        for ev in await emit_word(pw):
                                            yield ev
                                word_buf = parts[-1]
                            else:
                                word_buf = ""
                    else:
                        if ch.isspace():
                            if word_buf:
                                for ev in await emit_word(word_buf):
                                    yield ev
                                word_buf = ""
                        else:
                            word_buf += ch
            for ev in await finish_line():
                yield ev
            yield sse("done", {"status": "ok"})
        except Exception as e:
            yield sse("error", {"message": str(e)})

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@app.get("/api/info")
def info():
    pen = STATE["pen"]
    return {
        "checkpoint": STATE["ckpt"],
        "device": STATE["device"],
        "writers": [w for w in pen.writers if w],
        "ollama_models": list_ollama_models(),
        "default_prompt": DEFAULT_PROMPT,
        "default_markdown": DEFAULT_DEMO_MD,
    }


@app.get("/")
def index():
    return FileResponse(os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html"))


def resolve_npz(checkpoint: str) -> str:
    if checkpoint.endswith(".npz"):
        return checkpoint
    npz_path = os.path.splitext(checkpoint)[0] + ".npz"
    if not os.path.exists(npz_path) or os.path.getmtime(checkpoint) > os.path.getmtime(npz_path):
        print(f"Exporting {checkpoint} -> {npz_path} (one-time 8-bit pack)...")
        export(checkpoint, npz_path, 8)
    return npz_path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="out/cursive/best.pt")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8095)
    args = p.parse_args()

    npz = resolve_npz(args.checkpoint)
    pen = Pen(npz)
    STATE.update(pen=pen, ckpt=npz)
    print(f"Loaded {npz} (NumPy CPU, 0 MB VRAM); writers: {[w for w in pen.writers if w]}")
    print(f"Ollama models detected: {list_ollama_models()}")

    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
