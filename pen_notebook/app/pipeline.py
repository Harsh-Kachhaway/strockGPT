"""Streaming & batched Markdown-to-handwriting event processor."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from app.fast_pen import FastPenEngine
from app.layout import NotebookLayout
from app.markdown_schema import (
    WordSpan,
    can_resolve_header_prefix,
    parse_inline_word,
    parse_line_header,
    sanitize_word,
)


@dataclass
class _Op:
    op: str  # start_line | word | finish_line
    payload: object = None


class NotebookStreamProcessor:
    """Converts incoming LLM/Markdown chunks into batched, multi-page notebook stroke events."""

    BATCH_SIZE = 10

    def __init__(
        self,
        engine: FastPenEngine,
        *,
        layout: Optional[NotebookLayout] = None,
        writer: str = "",
        temperature: float = 0.45,
        jitter: float = 1.0,
        seed: int = 42,
        ascii_only: bool = True,
        use_reference: bool = False,
    ):
        self.engine = engine
        self.writer = engine.resolve_writer(writer)
        self.temperature = max(0.0, float(temperature))
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.ascii_only = ascii_only
        self.use_reference = use_reference

        if layout is not None:
            self.layout = layout
            self.layout.reseed(jitter=jitter, seed=self.seed)
        else:
            self.layout = NotebookLayout(jitter=jitter, seed=self.seed)

        self.first_block = not self.layout.has_content
        self.line_buf = ""
        self.header_resolved = False
        self.kind = "para"
        self.scale = 1.0
        self.indent = 0.0
        self.word_buf = ""
        self.heading_x0: Optional[float] = None
        self.heading_x1: Optional[float] = None
        self.heading_y: Optional[float] = None
        self.heading_page: int = self.layout.page

        self.word_count = 0
        self.gen_time_total = 0.0

    def _stroke_event(
        self,
        kind: str,
        strokes: list,
        text: str = "",
        bold: bool = False,
        italic: bool = False,
        code: bool = False,
        page: Optional[int] = None,
    ) -> tuple[str, dict]:
        return (
            "stroke",
            {
                "page": self.layout.page if page is None else page,
                "kind": kind,
                "text": text,
                "bold": bold,
                "italic": italic,
                "code": code,
                "strokes": strokes,
            },
        )

    def _synthesize_words(self, word_texts: list[str]) -> list[Optional[np.ndarray]]:
        if not word_texts:
            return []
        t0 = time.perf_counter()
        if self.use_reference:
            out: list[Optional[np.ndarray]] = []
            for w in word_texts:
                pts, _, _ = self.engine.write_word(
                    w,
                    writer=self.writer,
                    temperature=self.temperature,
                    rng=self.rng,
                    use_reference=True,
                    seed=self.seed + self.word_count + len(out),
                )
                out.append(pts)
        else:
            out = []
            for i in range(0, len(word_texts), self.BATCH_SIZE):
                chunk = word_texts[i : i + self.BATCH_SIZE]
                batch_res = self.engine.generate_batch(
                    chunk,
                    writer=self.writer,
                    temperature=self.temperature,
                    rng=self.rng,
                )
                out.extend(pts for pts, _ in batch_res)
        self.gen_time_total += time.perf_counter() - t0
        self.word_count += len(word_texts)
        return out

    def begin_turn_gap(self) -> list[tuple[str, dict]]:
        """Add natural spacing (and a page break if near the bottom) before appending a new turn."""
        if not self.layout.has_content:
            return []
        self.layout.ensure_space(lines=3.0, indent=0.0)
        if self.layout.y > self.layout.MARGIN_TOP + 0.05:
            self.layout.newline(indent=0.0, gap_mult=1.35)
        self.first_block = True
        return []

    def write_question(self, question_text: str) -> list[tuple[str, dict]]:
        """Render the user's question directly in PenGPT strokes onto the notebook."""
        cleaned_words = [
            sanitize_word(w, ascii_only=self.ascii_only)
            for w in (question_text or "").strip().split()
        ]
        cleaned_words = [w for w in cleaned_words if w]
        if not cleaned_words:
            return []

        events: list[tuple[str, dict]] = []
        self.layout.ensure_space(lines=2.2, indent=0.0)
        if not self.first_block:
            self.layout.newline(indent=0.0, gap_mult=1.2)
        else:
            self.layout.x = self.layout._new_line_x(0.0)
            self.layout.line_start_x = self.layout.x
            self.first_block = False

        events.append(self._stroke_event("question_badge", self.layout.make_question_badge(), text="Q"))
        all_words = ["Q:"] + cleaned_words
        pts_list = self._synthesize_words(all_words)

        for idx, (w_txt, pts) in enumerate(zip(all_words, pts_list)):
            sts, _ = self.layout.place_word(
                pts,
                w_txt,
                scale=1.04,
                indent=0.0,
                bold=(idx == 0),
            )
            if sts:
                events.append(
                    self._stroke_event(
                        "question",
                        sts,
                        text=w_txt,
                        bold=(idx == 0),
                    )
                )

        # Leave a clean small gap before the AI answer starts below the question
        self.layout.newline(indent=0.0, gap_mult=1.12)
        self.first_block = True
        return events

    def _exec_start_line(self, spec) -> list[tuple[str, dict]]:
        self.kind, self.scale, self.indent = spec.kind, spec.scale, spec.indent
        self.heading_x0 = self.heading_x1 = self.heading_y = None
        events: list[tuple[str, dict]] = []

        if self.kind == "blank":
            self.layout.newline(indent=0.0, gap_mult=0.55)
            return events

        if self.kind in ("h1", "h2", "h3"):
            self.layout.ensure_space(lines=2.0, indent=self.indent)

        if not self.first_block:
            gap = (
                1.35
                if self.kind == "h1"
                else (1.20 if self.kind == "h2" else (1.08 if self.kind in ("h3", "hr") else 1.0))
            )
            self.layout.newline(indent=self.indent, gap_mult=gap)
        else:
            self.layout.x = self.layout._new_line_x(self.indent)
            self.layout.line_start_x = self.layout.x
            self.first_block = False

        if self.kind == "hr":
            events.append(self._stroke_event("rule", self.layout.make_rule()))
            return events

        if self.kind in ("h1", "h2", "h3"):
            self.heading_x0 = self.layout.x
            self.heading_y = self.layout.y
            self.heading_page = self.layout.page
        elif self.kind == "bullet":
            events.append(self._stroke_event("bullet", self.layout.make_bullet(self.indent, hollow=False), text="•"))
        elif self.kind == "subbullet":
            events.append(self._stroke_event("subbullet", self.layout.make_bullet(self.indent, hollow=True), text="o"))
        elif self.kind == "checkbox":
            events.append(
                self._stroke_event(
                    "checkbox",
                    self.layout.make_checkbox(self.indent, checked=spec.checked),
                    text="[x]" if spec.checked else "[ ]",
                )
            )
        elif self.kind == "numbered":
            pts_l = self._synthesize_words([spec.marker])
            sts, _ = self.layout.place_word(
                pts_l[0] if pts_l else None,
                spec.marker,
                scale=0.98,
                indent=self.indent,
                fixed_x=self.layout.MARGIN_LEFT + 0.04,
                advance=False,
            )
            if sts:
                events.append(self._stroke_event("marker", sts, text=spec.marker))
        elif self.kind == "quote":
            events.append(self._stroke_event("quote_bar", self.layout.make_quote_bar()))

        return events

    def _place_word_span(self, span: WordSpan, pts: Optional[np.ndarray]) -> list[tuple[str, dict]]:
        sts, wrapped_bar = self.layout.place_word(
            pts,
            span.text,
            scale=self.scale,
            indent=self.indent,
            bold=span.bold,
            italic=span.italic,
            code=span.code,
            on_wrap_quote=(self.kind == "quote"),
        )
        events: list[tuple[str, dict]] = []
        if wrapped_bar:
            events.append(self._stroke_event("quote_bar", wrapped_bar))
        if not sts:
            return events
        if self.kind in ("h1", "h2") and self.layout.line_words:
            if self.layout.page != self.heading_page:
                self.heading_page = self.layout.page
                self.heading_x0 = self.layout.line_words[0][0]
                self.heading_y = self.layout.y
            self.heading_x1 = self.layout.line_words[-1][1]
        events.append(
            self._stroke_event(
                self.kind,
                sts,
                text=span.text,
                bold=span.bold,
                italic=span.italic,
                code=span.code,
            )
        )
        return events

    def _parse_ops(self, text_chunk: str, flush_end: bool = False) -> list[_Op]:
        ops: list[_Op] = []

        def _flush_line_end():
            if not self.header_resolved and self.line_buf.strip():
                spec = parse_line_header(self.line_buf)
                ops.append(_Op("start_line", spec))
                for pw in spec.body.split():
                    ops.append(_Op("word", pw))
            elif self.word_buf.strip():
                ops.append(_Op("word", self.word_buf.strip()))
            ops.append(_Op("finish_line"))
            self.line_buf = ""
            self.word_buf = ""
            self.header_resolved = False

        for ch in text_chunk:
            if ch == "\n":
                _flush_line_end()
                continue
            if not self.header_resolved:
                self.line_buf += ch
                if can_resolve_header_prefix(self.line_buf):
                    spec = parse_line_header(self.line_buf)
                    ops.append(_Op("start_line", spec))
                    self.line_buf = ""
                    self.header_resolved = True
                    if spec.body:
                        if ch.isspace():
                            for pw in spec.body.split():
                                ops.append(_Op("word", pw))
                            self.word_buf = ""
                        else:
                            parts = spec.body.split(" ")
                            for pw in parts[:-1]:
                                if pw:
                                    ops.append(_Op("word", pw))
                            self.word_buf = parts[-1]
            else:
                if ch.isspace():
                    if self.word_buf:
                        ops.append(_Op("word", self.word_buf))
                        self.word_buf = ""
                else:
                    self.word_buf += ch

        if flush_end:
            _flush_line_end()
        return ops

    def _execute_ops(self, ops: list[_Op]) -> list[tuple[str, dict]]:
        """Execute parsed ops, batching contiguous word ops for high-speed synthesis."""
        events: list[tuple[str, dict]] = []
        pending_spans: list[WordSpan] = []

        def _flush_words():
            nonlocal pending_spans
            if not pending_spans:
                return
            pts_list = self._synthesize_words([sp.text for sp in pending_spans])
            for sp, pts in zip(pending_spans, pts_list):
                events.extend(self._place_word_span(sp, pts))
            pending_spans = []

        for op in ops:
            if op.op == "word":
                sp = parse_inline_word(str(op.payload), ascii_only=self.ascii_only)
                if sp is not None:
                    pending_spans.append(sp)
            elif op.op == "start_line":
                _flush_words()
                events.extend(self._exec_start_line(op.payload))
            elif op.op == "finish_line":
                _flush_words()
                if (
                    self.kind in ("h1", "h2")
                    and self.heading_x0 is not None
                    and self.heading_x1 is not None
                    and self.heading_y is not None
                ):
                    ul = self.layout.make_underline(
                        self.heading_x0, self.heading_x1, self.heading_y, double=(self.kind == "h1")
                    )
                    if ul:
                        events.append(self._stroke_event("underline", ul, page=self.heading_page))

        _flush_words()
        return events

    def feed_many(self, tokens: list[str]) -> list[tuple[str, dict]]:
        """Process a batch of incoming LLM tokens together for maximum word-batching throughput."""
        if not tokens:
            return []
        events: list[tuple[str, dict]] = [("llm_token", {"token": tok}) for tok in tokens]
        ops: list[_Op] = []
        for tok in tokens:
            ops.extend(self._parse_ops(tok, flush_end=False))
        events.extend(self._execute_ops(ops))
        return events

    def feed(self, token: str) -> list[tuple[str, dict]]:
        return self.feed_many([token])

    def finalize(self) -> list[tuple[str, dict]]:
        """Flush trailing buffered text and return the final ``done`` event."""
        events = self._execute_ops(self._parse_ops("", flush_end=True))
        avg_ms = (self.gen_time_total / self.word_count * 1000.0) if self.word_count else 0.0
        events.append(
            (
                "done",
                {
                    "status": "ok",
                    "words": self.word_count,
                    "pages": self.layout.page + 1,
                    "avg_ms": round(avg_ms, 1),
                    "engine": "reference" if self.use_reference else "fast",
                },
            )
        )
        return events
