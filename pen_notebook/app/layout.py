"""Multi-page human-like notebook layout engine calibrated to real PenGPT word geometry."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class StrokeItem:
    page: int
    kind: str  # h1 | h2 | h3 | para | question | bullet | subbullet | checkbox | marker | quote | quote_bar | underline | rule
    strokes: list[list[list[float]]]
    text: str = ""
    bold: bool = False
    italic: bool = False
    code: bool = False


def _to_stroke_arrays(pts: np.ndarray) -> list[np.ndarray]:
    edges = np.diff(np.concatenate([[0], pts[:, 2], [0]]))
    return [pts[a:b, :2] for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]


class NotebookLayout:
    """Places PenGPT word strokes onto dense, multi-page ruled notebook sheets.

    Calibrated to PenGPT word boxes (ascender ~ -0.22, descender ~ +0.13) so letters
    sit directly on the ruled lines with natural spacing (~25 lines per page) and
    organic per-line and per-word randomness.
    """

    PAGE_WIDTH = 7.4
    PAGE_HEIGHT = 10.6
    MARGIN_LEFT = 0.68
    MARGIN_RIGHT = 0.36
    MARGIN_TOP = 0.72
    MARGIN_BOTTOM = 0.56
    LINE_HEIGHT = 0.365
    WORD_SCALE = 1.16
    BASE_SPACE = 0.125

    def __init__(self, jitter: float = 1.0, seed: int = 42):
        self.j = max(0.0, min(2.0, float(jitter)))
        self.rng = np.random.default_rng(seed)
        self.writing_width = self.PAGE_WIDTH - self.MARGIN_LEFT - self.MARGIN_RIGHT
        self.page = 0
        self.y = self.MARGIN_TOP
        self.x = self._new_line_x(0.0)
        self.line_start_x = self.x
        self.line_slope = self._new_slope()
        self.soft_limit = self._new_limit()
        self.line_words: list[tuple[float, float]] = []
        self.has_content = False

    def reseed(self, jitter: float, seed: int) -> None:
        self.j = max(0.0, min(2.0, float(jitter)))
        self.rng = np.random.default_rng(seed)

    def _new_line_x(self, indent: float) -> float:
        return self.MARGIN_LEFT + indent + float(self.rng.uniform(-0.032, 0.038) * self.j)

    def _new_slope(self) -> float:
        return float(self.rng.uniform(-0.0055, 0.0055) * self.j)

    def _new_limit(self) -> float:
        return self.MARGIN_LEFT + self.writing_width + float(self.rng.uniform(-0.20, 0.12) * self.j)

    def _check_page_break(self, extra_needed: float = 0.0) -> bool:
        if self.y + extra_needed > self.PAGE_HEIGHT - self.MARGIN_BOTTOM:
            self.page += 1
            self.y = self.MARGIN_TOP
            return True
        return False

    def ensure_space(self, lines: float = 1.0, indent: float = 0.0) -> None:
        """Advance to a fresh page if fewer than ``lines`` lines remain on the current page."""
        if self._check_page_break(extra_needed=lines * self.LINE_HEIGHT):
            self.x = self._new_line_x(indent)
            self.line_start_x = self.x
            self.line_slope = self._new_slope()
            self.soft_limit = self._new_limit()
            self.line_words = []

    def newline(self, indent: float = 0.0, gap_mult: float = 1.0) -> None:
        rand_gap = float(self.rng.uniform(0.90, 1.10)) if self.j else 1.0
        self.y += self.LINE_HEIGHT * gap_mult * rand_gap
        self._check_page_break()
        self.x = self._new_line_x(indent)
        self.line_start_x = self.x
        self.line_slope = self._new_slope()
        self.soft_limit = self._new_limit()
        self.line_words = []

    def _pack_pts(self, pts_list: list[np.ndarray]) -> list[list[list[float]]]:
        return [
            [[round(float(u), 4), round(float(v), 4)] for u, v in st]
            for st in pts_list
            if len(st)
        ]

    def make_bullet(self, indent: float, hollow: bool = False) -> list[list[list[float]]]:
        bx = self.MARGIN_LEFT + indent * 0.44 + float(self.rng.uniform(-0.015, 0.015) * self.j)
        by = self.y - 0.068 + float(self.rng.normal(0, 0.007) * self.j)
        t = np.linspace(0, 2 * np.pi, 11)
        r = 0.026 if hollow else 0.020
        pts = np.column_stack([bx + r * np.cos(t), by + r * np.sin(t)])
        if hollow:
            return self._pack_pts([pts])
        inner = np.column_stack([bx + 0.009 * np.cos(t), by + 0.009 * np.sin(t)])
        return self._pack_pts([pts, inner])

    def make_checkbox(self, indent: float, checked: bool = False) -> list[list[list[float]]]:
        bx = self.MARGIN_LEFT + indent * 0.34 + float(self.rng.uniform(-0.012, 0.012) * self.j)
        by = self.y - 0.135 + float(self.rng.normal(0, 0.006) * self.j)
        s = 0.135
        wob = lambda: float(self.rng.normal(0, 0.004) * self.j)
        box = np.array([
            [bx + wob(), by + wob()],
            [bx + s + wob(), by + wob()],
            [bx + s + wob(), by + s + wob()],
            [bx + wob(), by + s + wob()],
            [bx + wob(), by + wob()],
        ])
        strokes = [box]
        if checked:
            check = np.array([
                [bx + 0.025, by + 0.072],
                [bx + 0.058, by + 0.110],
                [bx + 0.125, by + 0.020],
            ])
            strokes.append(check)
        return self._pack_pts(strokes)

    def make_quote_bar(self) -> list[list[list[float]]]:
        qx = self.MARGIN_LEFT + 0.14 + float(self.rng.normal(0, 0.006) * self.j)
        y0 = self.y - 0.21
        y1 = self.y + 0.10
        xs = np.array([qx, qx + float(self.rng.normal(0, 0.005) * self.j), qx])
        ys = np.array([y0, 0.5 * (y0 + y1), y1])
        return self._pack_pts([np.column_stack([xs, ys])])

    def make_question_badge(self) -> list[list[list[float]]]:
        """Hand-drawn subtle bracket/dot in the left margin to mark a user question."""
        qx = self.MARGIN_LEFT - 0.18 + float(self.rng.normal(0, 0.005) * self.j)
        y0 = self.y - 0.22
        y1 = self.y + 0.09
        bracket = np.array([
            [qx + 0.06, y0],
            [qx, y0 + 0.02],
            [qx, y1 - 0.02],
            [qx + 0.06, y1],
        ])
        return self._pack_pts([bracket])

    def make_underline(self, x0: float, x1: float, y_base: float, double: bool = False) -> list[list[list[float]]]:
        if x1 <= x0 + 0.05:
            return []
        n = max(10, int((x1 - x0) * 14))
        xs = np.linspace(x0 - 0.02, x1 + 0.04, n)
        phase = float(self.rng.uniform(0, 2 * np.pi))
        ys = y_base + 0.068 + self.line_slope * (xs - self.line_start_x) + 0.006 * self.j * np.sin(xs * 2.2 + phase)
        strokes = [np.column_stack([xs, ys])]
        if double:
            ys2 = ys + 0.030 + 0.003 * self.j * np.cos(xs * 2.7 + phase)
            strokes.append(np.column_stack([xs + 0.02, ys2]))
        return self._pack_pts(strokes)

    def make_rule(self) -> list[list[list[float]]]:
        x0 = self.MARGIN_LEFT + float(self.rng.uniform(0.0, 0.05) * self.j)
        x1 = self.MARGIN_LEFT + self.writing_width - float(self.rng.uniform(0.0, 0.08) * self.j)
        xs = np.linspace(x0, x1, 28)
        phase = float(self.rng.uniform(0, 2 * np.pi))
        ym = self.y - 0.05
        ys = ym + 0.006 * self.j * np.sin(xs * 1.4 + phase)
        return self._pack_pts([np.column_stack([xs, ys])])

    def place_word(
        self,
        raw_pts: np.ndarray | None,
        text: str,
        scale: float = 1.0,
        indent: float = 0.0,
        fixed_x: float | None = None,
        advance: bool = True,
        bold: bool = False,
        italic: bool = False,
        code: bool = False,
        on_wrap_quote: bool = False,
    ) -> tuple[list[list[list[float]]], list[list[list[float]]] | None]:
        """Place a word on the notebook page. Returns ``(word_strokes, wrapped_quote_bar_or_None)``."""
        if raw_pts is None or len(raw_pts) == 0:
            return [], None

        pts = np.asarray(raw_pts, dtype=float).copy()
        pts[:, 0] -= pts[:, 0].min()

        eff_scale = self.WORD_SCALE * scale * (1.05 if bold else (0.96 if code else 1.0))
        w_scale = eff_scale * (float(self.rng.uniform(0.94, 1.07)) if self.j else 1.0)
        angle = float(self.rng.normal(0, 0.024) * self.j)
        c, s = np.cos(angle), np.sin(angle)
        xy = pts[:, :2] * w_scale
        if italic:
            xy[:, 0] = xy[:, 0] - 0.16 * xy[:, 1]
        pts[:, :2] = xy @ np.array([[c, s], [-s, c]])
        pts[:, 0] -= pts[:, 0].min()
        width = float(pts[:, 0].max()) if len(pts) else 0.0

        wrapped_bar = None
        if fixed_x is None:
            if self.line_words and self.x + width > self.soft_limit:
                self.newline(indent=indent, gap_mult=1.0)
                if on_wrap_quote:
                    wrapped_bar = self.make_quote_bar()
            px = self.x
        else:
            px = fixed_x

        dy = float(self.rng.normal(0, 0.012) * self.j) + self.line_slope * (px - self.line_start_x)
        pts[:, 0] += px
        pts[:, 1] += self.y + dy

        if advance:
            extra = 0.038 if text.endswith((".", "!", "?", ",", ";", ":")) else 0.0
            sp = (
                float(np.clip(self.rng.normal(self.BASE_SPACE + extra, 0.022 * self.j), 0.08, 0.24))
                if self.j
                else (self.BASE_SPACE + extra)
            )
            self.x = px + width + sp * scale
            self.line_words.append((px, px + width))

        self.has_content = True
        return self._pack_pts(_to_stroke_arrays(pts)), wrapped_bar
