"""FastAPI server for the PenGPT Notebook application."""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.fast_pen import FastPenEngine
from app.layout import NotebookLayout
from app.llm import list_ollama_models, list_openai_compat_models, stream_llm_tokens
from app.markdown_schema import DEFAULT_DEMO_MD, DEFAULT_PROMPT
from app.pipeline import NotebookStreamProcessor

ROOT_DIR = Path(__file__).resolve().parent.parent
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"
STATIC_DIR = ROOT_DIR / "static"

app = FastAPI(title="PenGPT Studio")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class EngineManager:
    """Thread-safe registry that loads and caches original PenGPT ``.pt`` checkpoints."""

    def __init__(self):
        self._lock = threading.Lock()
        self._cache: dict[str, FastPenEngine] = {}
        self.active_name: str = ""

    def list_checkpoints(self) -> list[str]:
        if not CHECKPOINTS_DIR.exists():
            return []
        return sorted(p.name for p in CHECKPOINTS_DIR.glob("*.pt"))

    def resolve_path(self, name_or_path: str) -> Path:
        p = Path(name_or_path)
        if p.is_file():
            return p.resolve()
        candidate = CHECKPOINTS_DIR / name_or_path
        if candidate.is_file():
            return candidate.resolve()
        raise FileNotFoundError(f"Checkpoint not found: {name_or_path}")

    def get(self, name_or_path: str | None = None) -> tuple[str, FastPenEngine]:
        with self._lock:
            target = name_or_path or self.active_name
            if not target:
                available = self.list_checkpoints()
                if not available:
                    raise RuntimeError(f"No .pt checkpoints found in {CHECKPOINTS_DIR}")
                target = "hand.pt" if "hand.pt" in available else ("harsh.pt" if "harsh.pt" in available else available[0])
            resolved = self.resolve_path(target)
            key = str(resolved)
            if key not in self._cache:
                self._cache[key] = FastPenEngine(key)
            if not self.active_name:
                self.active_name = resolved.name
            return resolved.name, self._cache[key]

    def set_active(self, name_or_path: str) -> tuple[str, FastPenEngine]:
        name, eng = self.get(name_or_path)
        with self._lock:
            self.active_name = name
        return name, eng


class NotebookSessionStore:
    """Stores persistent multi-turn notebook layout & Q&A history per browser tab session."""

    def __init__(self):
        self._lock = threading.Lock()
        self._sessions: dict[str, dict] = {}

    def get_or_create(self, session_id: str, jitter: float, seed: int, reset: bool = False) -> dict:
        sid = session_id or "default"
        with self._lock:
            if reset or sid not in self._sessions:
                self._sessions[sid] = {
                    "layout": NotebookLayout(jitter=jitter, seed=seed),
                    "history": [],
                }
            return self._sessions[sid]

    def clear(self, session_id: str) -> None:
        sid = session_id or "default"
        with self._lock:
            self._sessions.pop(sid, None)


ENGINES = EngineManager()
SESSIONS = NotebookSessionStore()


class StreamRequest(BaseModel):
    session_id: str = "default"
    reset: bool = False
    provider: str = "demo"
    prompt: str = DEFAULT_PROMPT
    model: str = ""
    base_url: str = ""
    api_key: str = ""
    checkpoint: str = ""
    writer: str = ""
    temperature: float = 0.45
    jitter: float = 1.0
    seed: int = 42
    use_reference: bool = False


class CheckpointSwitchRequest(BaseModel):
    checkpoint: str


class ClearRequest(BaseModel):
    session_id: str = "default"


class ModelsQueryRequest(BaseModel):
    provider: str = "ollama"
    base_url: str = ""
    api_key: str = ""


class PreviewWriterRequest(BaseModel):
    checkpoint: str = ""
    writer: str = ""
    text: str = "The quick brown fox"
    temperature: float = 0.40
    seed: int = 42


CURATED_WRITER_LABELS = {
    "rs8ap": "Neat Lecture",
    "sam": "Sam (Signature)",
    "1sq5x": "Clean Notebook",
    "ggk4s": "Architect Hand",
    "5ssox": "Study Notes",
    "klpj2": "Minimalist Print",
    "ws5ss": "Flowing Cursive",
    "zonnm": "Editorial Script",
    "1bdma": "Fast Lecture",
    "atpf1": "Pocket Journal",
    "6vmbj": "Fountain Pen",
    "cmig9": "Sharp Pen",
}


def _ordered_writers(eng: FastPenEngine) -> tuple[list[str], dict[str, str]]:
    writers = eng.available_writers()
    wset = set(writers)
    labels = {k: v for k, v in CURATED_WRITER_LABELS.items() if k in wset}
    curated = [k for k in CURATED_WRITER_LABELS if k in wset]
    rest = [w for w in writers if w not in labels]
    return curated + rest, labels


def _sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/info")
async def get_info():
    ckpt_name, eng = ENGINES.get()
    ollama_models = await list_ollama_models()
    writers, labels = _ordered_writers(eng)
    return {
        "checkpoint": ckpt_name,
        "checkpoints": ENGINES.list_checkpoints(),
        "writers": writers,
        "writer_labels": labels,
        "default_writer": eng.resolve_writer(""),
        "max_text_length": eng.max_text_length,
        "ollama_models": ollama_models,
        "default_prompt": DEFAULT_PROMPT,
        "default_markdown": DEFAULT_DEMO_MD,
    }


@app.post("/api/clear")
def clear_session(req: ClearRequest):
    SESSIONS.clear(req.session_id)
    return {"status": "cleared"}


@app.post("/api/checkpoint")
def switch_checkpoint(req: CheckpointSwitchRequest):
    try:
        ckpt_name, eng = ENGINES.set_active(req.checkpoint)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    writers, labels = _ordered_writers(eng)
    return {
        "checkpoint": ckpt_name,
        "writers": writers,
        "writer_labels": labels,
        "default_writer": eng.resolve_writer(""),
        "max_text_length": eng.max_text_length,
    }


@app.post("/api/preview_writer")
def preview_writer(req: PreviewWriterRequest):
    import numpy as np

    _, eng = ENGINES.get(req.checkpoint or None)
    writer = eng.resolve_writer(req.writer)
    words = [w for w in (req.text or "The quick brown fox").strip().split() if w][:6]
    rng = np.random.default_rng(req.seed)
    res = eng.generate_batch(words, writer=writer, temperature=req.temperature, rng=rng)
    layout = NotebookLayout(jitter=0.6, seed=req.seed)
    layout.y = 0.56
    layout.x = 0.25
    layout.line_start_x = layout.x
    strokes = []
    for w, (pts, _) in zip(words, res):
        sts, _ = layout.place_word(pts, w, scale=1.0)
        strokes.extend(sts)
    return {"writer": writer, "strokes": strokes}


@app.post("/api/models")
async def discover_models(req: ModelsQueryRequest):
    p = req.provider.lower()
    if p == "ollama":
        return {"models": await list_ollama_models(req.base_url or "http://127.0.0.1:11434")}
    if p in ("local_openai", "lmstudio", "openai", "openai_compat"):
        default_url = "http://127.0.0.1:1234/v1" if p in ("local_openai", "lmstudio") else "https://api.openai.com/v1"
        return {"models": await list_openai_compat_models(req.base_url or default_url, req.api_key)}
    if p == "anthropic":
        return {"models": ["claude-3-5-haiku-latest", "claude-sonnet-4-20250514", "claude-3-7-sonnet-latest"]}
    if p == "gemini":
        return {"models": ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"]}
    return {"models": []}


@app.post("/api/stream")
async def stream_notebook(req: StreamRequest):
    ckpt_name, eng = ENGINES.get(req.checkpoint or None)
    ascii_only = not ("hi" in ckpt_name.lower() or eng.max_text_length >= 100)
    session = SESSIONS.get_or_create(req.session_id, jitter=req.jitter, seed=req.seed, reset=req.reset)
    layout: NotebookLayout = session["layout"]
    history: list[dict] = session["history"]

    processor = NotebookStreamProcessor(
        eng,
        layout=layout,
        writer=req.writer,
        temperature=req.temperature,
        jitter=req.jitter,
        seed=req.seed,
        ascii_only=ascii_only,
        use_reference=req.use_reference,
    )

    is_ai_mode = req.provider.lower() not in ("text", "markdown", "demo")

    async def event_gen():
        q: asyncio.Queue = asyncio.Queue()
        assistant_chunks: list[str] = []

        async def _llm_producer():
            try:
                async for tok in stream_llm_tokens(
                    provider=req.provider,
                    prompt=req.prompt,
                    model=req.model,
                    base_url=req.base_url,
                    api_key=req.api_key,
                    ascii_only=ascii_only,
                    history=history if is_ai_mode else None,
                ):
                    assistant_chunks.append(tok)
                    await q.put(("tok", tok))
                await q.put(("eof", None))
            except Exception as exc:
                await q.put(("err", str(exc)))

        producer_task = asyncio.create_task(_llm_producer())
        try:
            # 1. If continuing an existing notebook, advance cleanly before writing
            for ev_name, payload in processor.begin_turn_gap():
                yield _sse(ev_name, payload)

            # 2. In Ask AI mode, write the user's question onto the notebook in PenGPT strokes first!
            if is_ai_mode and req.prompt.strip():
                q_events = await asyncio.to_thread(processor.write_question, req.prompt)
                for ev_name, payload in q_events:
                    yield _sse(ev_name, payload)

            # 3. Drain tokens concurrently from the LLM producer queue and batch-synthesize strokes
            while True:
                kind_msg, val = await q.get()
                if kind_msg == "err":
                    yield _sse("error", {"message": val})
                    break
                if kind_msg == "eof":
                    break

                batch_toks = [val]
                eof_seen = False
                err_msg = None
                while not q.empty() and len(batch_toks) < 64:
                    k2, v2 = q.get_nowait()
                    if k2 == "tok":
                        batch_toks.append(v2)
                    elif k2 == "eof":
                        eof_seen = True
                        break
                    elif k2 == "err":
                        err_msg = v2
                        break

                events = await asyncio.to_thread(processor.feed_many, batch_toks)
                for ev_name, payload in events:
                    yield _sse(ev_name, payload)

                if err_msg is not None:
                    yield _sse("error", {"message": err_msg})
                    break
                if eof_seen:
                    break

            for ev_name, payload in await asyncio.to_thread(processor.finalize):
                yield _sse(ev_name, payload)

            if is_ai_mode and req.prompt.strip() and assistant_chunks:
                history.append({"role": "user", "content": req.prompt.strip()})
                history.append({"role": "assistant", "content": "".join(assistant_chunks)})
                if len(history) > 12:
                    del history[:-12]
        finally:
            if not producer_task.done():
                producer_task.cancel()

    return StreamingResponse(event_gen(), media_type="text/event-stream")
