"""High-speed word inference engine backed directly by original PenGPT (.pt) checkpoints.

Loads ``pengpt.py`` checkpoints in full float32 precision with exact ``PenTransformer``,
``ScribeTokenizer``, and ``ByteTokenizer`` semantics, while eliminating per-token PyTorch
module dispatch overhead via vectorized prefix prefill, pre-packed BLAS weights, and
filtered cross-attention contexts.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import Optional

import numpy as np

from pengpt import (
    DIRECTIONS,
    DOWN,
    UP,
    SampleParams,
    _smooth_strokes,
    curves,
    load_for_sampling,
    source_id,
    write as reference_write,
)

_EPS = np.float32(np.finfo(np.float32).eps)


def _rms_norm(x: np.ndarray) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True, dtype=np.float32)
    return x / np.sqrt(ms + _EPS)


def _softmax_1d(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def _apply_rotary(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return np.concatenate([x1 * cos + x2 * sin, x2 * cos - x1 * sin], axis=-1)


@dataclass
class _LayerWeights:
    attn_q_T: np.ndarray
    attn_k_T: np.ndarray
    attn_v_T: np.ndarray
    attn_proj_T: np.ndarray
    attn_q_norm: np.ndarray
    attn_k_norm: np.ndarray
    cross_q_T: np.ndarray
    cross_k_T: np.ndarray
    cross_v_T: np.ndarray
    cross_proj_T: np.ndarray
    cross_q_norm: np.ndarray
    cross_k_norm: np.ndarray
    fc_T: np.ndarray
    fc_out_T: np.ndarray


class FastPenEngine:
    """Fast CPU float32 inference engine using original PenGPT ``.pt`` checkpoints.

    Produces numerically equivalent logits and identical greedy (``temperature=0``)
    tokens to ``pengpt.PenTransformer.generate`` and ``pengpt.write``, at a fraction
    of the latency.
    """

    def __init__(self, checkpoint_path: str):
        self.checkpoint_path = os.path.abspath(checkpoint_path)
        self.model, self.dataset, self.data_cfg, self.ckpt = load_for_sampling(
            self.checkpoint_path, device="cpu"
        )
        self.model.eval()
        self.cfg = self.model.cfg
        self.tok = self.dataset.stroke_tok
        self.writers = [w for w in self.dataset.sources]
        self.max_text_length = int(self.data_cfg.max_text_length)
        self.max_seq_length = int(self.data_cfg.max_seq_length)
        self.block_size = int(self.cfg.block_size)
        self.n_layer = int(self.cfg.n_layer)
        self.n_head = int(self.cfg.n_head)
        self.n_embd = int(self.cfg.n_embd)
        self.hd = self.n_embd // self.n_head
        self.inv_sqrt_hd = np.float32(self.hd ** -0.5)
        self.pen_pos_bands = int(self.cfg.pen_pos_bands)
        self.pen_rotary = bool(self.cfg.pen_rotary)
        self.label_drop = float(self.data_cfg.label_drop)
        self.n_sources = int(self.cfg.n_sources)
        self.grid = float(self.tok.grid)
        self.PAD = int(self.tok.PAD)
        self.END = int(self.tok.END)
        self.WORD = int(self.tok.WORD)
        self.BOS = int(self.tok.BOS)

        # Verify whether fast path supports this architecture (byte context, standard PenTransformer)
        self.supports_fast = (
            self.cfg.arch == "pen"
            and self.cfg.context_slots == 0
            and not self.pen_rotary
        )

        # Pre-extract contiguous float32 weights from the original PenTransformer
        sd = self.model
        self.tok_emb = np.ascontiguousarray(sd.tok_emb.weight.detach().numpy(), dtype=np.float32)
        self.ctx_emb = np.ascontiguousarray(sd.ctx_emb.weight.detach().numpy(), dtype=np.float32)
        self.ctx_pos_emb = np.ascontiguousarray(sd.ctx_pos_emb.weight.detach().numpy(), dtype=np.float32)
        self.source_emb = (
            np.ascontiguousarray(sd.source_emb.weight.detach().numpy(), dtype=np.float32)
            if self.n_sources > 0
            else None
        )
        self.pen_deltas = np.ascontiguousarray(sd.pen_deltas.detach().numpy(), dtype=np.int64)
        self.pen_pos_proj_T = (
            np.ascontiguousarray(sd.pen_pos_proj.weight.detach().numpy().T, dtype=np.float32)
            if self.pen_pos_bands > 0
            else None
        )
        self.pen_freq = (
            (np.pi / (2.0 ** (np.arange(self.pen_pos_bands, dtype=np.float32) + 1.0))).astype(np.float32)
            if self.pen_pos_bands > 0
            else None
        )
        self.resid_scale = np.ascontiguousarray(sd.resid_scale.detach().numpy(), dtype=np.float32)
        self.x0_scale = np.ascontiguousarray(sd.x0_scale.detach().numpy(), dtype=np.float32)
        self.head_T = np.ascontiguousarray(sd.head.weight.detach().numpy().T, dtype=np.float32)

        self.layers: list[_LayerWeights] = []
        for blk in sd.blocks:
            ak, av = blk.attn.kv.weight.detach().numpy().split(self.n_embd, axis=0) if False else np.split(
                blk.attn.kv.weight.detach().numpy(), 2, axis=0
            )
            ck, cv = np.split(blk.cross_attn.kv.weight.detach().numpy(), 2, axis=0)
            self.layers.append(
                _LayerWeights(
                    attn_q_T=np.ascontiguousarray(blk.attn.q.weight.detach().numpy().T, dtype=np.float32),
                    attn_k_T=np.ascontiguousarray(ak.T, dtype=np.float32),
                    attn_v_T=np.ascontiguousarray(av.T, dtype=np.float32),
                    attn_proj_T=np.ascontiguousarray(blk.attn.proj.weight.detach().numpy().T, dtype=np.float32),
                    attn_q_norm=np.ascontiguousarray(blk.attn.q_norm.weight.detach().numpy(), dtype=np.float32),
                    attn_k_norm=np.ascontiguousarray(blk.attn.k_norm.weight.detach().numpy(), dtype=np.float32),
                    cross_q_T=np.ascontiguousarray(blk.cross_attn.q.weight.detach().numpy().T, dtype=np.float32),
                    cross_k_T=np.ascontiguousarray(ck.T, dtype=np.float32),
                    cross_v_T=np.ascontiguousarray(cv.T, dtype=np.float32),
                    cross_proj_T=np.ascontiguousarray(blk.cross_attn.proj.weight.detach().numpy().T, dtype=np.float32),
                    cross_q_norm=np.ascontiguousarray(blk.cross_attn.q_norm.weight.detach().numpy(), dtype=np.float32),
                    cross_k_norm=np.ascontiguousarray(blk.cross_attn.k_norm.weight.detach().numpy(), dtype=np.float32),
                    fc_T=np.ascontiguousarray(blk.fc.weight.detach().numpy().T, dtype=np.float32),
                    fc_out_T=np.ascontiguousarray(blk.fc_out.weight.detach().numpy().T, dtype=np.float32),
                )
            )

        # Precompute rotary cos/sin tables for the full block_size
        inv_freq = (10_000.0 ** -(np.arange(0, self.hd, 2, dtype=np.float32) / self.hd)).astype(np.float32)
        angles = np.outer(np.arange(self.block_size, dtype=np.float32), inv_freq)
        self.cos = np.ascontiguousarray(np.cos(angles), dtype=np.float32)
        self.sin = np.ascontiguousarray(np.sin(angles), dtype=np.float32)

        # Pre-expand every stroke token ID -> flat list of base tokens for O(1) decode lookup
        self._expanded: list[list[int]] = []
        for tid in range(self.tok.vocab_size):
            self._expanded.append(self.tok.expand([tid]))

        # Cache blank context K/V per source_id when classifier-free guidance is active
        self._blank_kv_cache: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
        self._lock = threading.Lock()

    def available_writers(self) -> list[str]:
        return [w for w in self.writers if w]

    def resolve_writer(self, writer: str) -> str:
        if writer and writer in self.writers:
            return writer
        if "sam" in self.writers:
            return "sam"
        named = self.available_writers()
        return named[0] if named else ""

    def supports_text(self, text: str) -> bool:
        return len(text.encode("utf-8")) <= self.max_text_length

    def _embed_one(self, tok_id: int, pen_xy: np.ndarray) -> np.ndarray:
        x = self.tok_emb[tok_id]
        if self.pen_pos_bands > 0:
            angles = pen_xy[:, None].astype(np.float32) * self.pen_freq
            feat = np.concatenate([np.sin(angles), np.cos(angles)], axis=1).ravel()
            x = x + feat @ self.pen_pos_proj_T
        return _rms_norm(x)

    def _embed_batch(self, tok_ids: np.ndarray, pen_xy: np.ndarray) -> np.ndarray:
        x = self.tok_emb[tok_ids]
        if self.pen_pos_bands > 0:
            angles = pen_xy[..., None].astype(np.float32) * self.pen_freq
            feat = np.concatenate([np.sin(angles), np.cos(angles)], axis=-1).reshape(len(tok_ids), -1)
            x = x + feat @ self.pen_pos_proj_T
        return _rms_norm(x)

    def _encode_context_kv(self, text: str, src_id: int) -> list[tuple[np.ndarray, np.ndarray]]:
        ids = self.dataset.encode_text(text)
        valid = ids != 0
        if not valid.any() and self.n_sources == 0:
            valid = np.ones(1, dtype=bool)
        if valid.any():
            pos = np.flatnonzero(valid)
            ctx_vecs = _rms_norm(self.ctx_emb[ids[pos]] + self.ctx_pos_emb[pos])
        else:
            ctx_vecs = np.zeros((0, self.n_embd), dtype=np.float32)

        if self.n_sources > 0:
            src_vec = _rms_norm(self.source_emb[src_id])[None, :]
            c = np.concatenate([src_vec, ctx_vecs], axis=0) if len(ctx_vecs) else src_vec
        else:
            c = ctx_vecs

        kv_list: list[tuple[np.ndarray, np.ndarray]] = []
        for L in self.layers:
            ck = (c @ L.cross_k_T).reshape(-1, self.n_head, self.hd).swapaxes(0, 1)
            ck = _rms_norm(ck) * L.cross_k_norm[None, None, :]
            cv = (c @ L.cross_v_T).reshape(-1, self.n_head, self.hd).swapaxes(0, 1)
            kv_list.append((np.ascontiguousarray(ck), np.ascontiguousarray(cv)))
        return kv_list

    def _get_blank_kv(self, src_id: int) -> list[tuple[np.ndarray, np.ndarray]]:
        cached = self._blank_kv_cache.get(src_id)
        if cached is None:
            cached = self._encode_context_kv("", src_id)
            self._blank_kv_cache[src_id] = cached
        return cached

    def decode_tokens(self, tokens: np.ndarray, smooth: bool = True) -> np.ndarray:
        """Decode BPE stroke tokens using pre-expanded paths and original smoothing/curves."""
        points: list[tuple[int, int, float]] = []
        x = 0
        y = 0
        down = False
        expanded = self._expanded
        for tok in np.asarray(tokens, dtype=np.int64).ravel():
            if tok >= self.PAD:
                continue
            for t in expanded[int(tok)]:
                if t == DOWN:
                    down = True
                    points.append((x, y, 1.0))
                elif t == UP:
                    if down:
                        points.append((x, y, 0.0))
                    down = False
                elif 0 <= t < 8:
                    x += int(DIRECTIONS[t, 0])
                    y += int(DIRECTIONS[t, 1])
                    if down:
                        points.append((x, y, 1.0))
        if not points:
            return np.zeros((0, 3), dtype=float)
        out = np.array(points, dtype=float)
        out[:, :2] *= self.grid
        return curves(_smooth_strokes(out), self.grid) if smooth else out

    def generate_fast(
        self,
        text: str,
        writer: str = "",
        prefix: tuple | list = (),
        temperature: float = 0.45,
        top_k: Optional[int] = None,
        guidance: Optional[float] = None,
        max_tokens: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Generate stroke tokens and decoded trajectories for ``text`` conditioned on ``prefix``."""
        if not self.supports_fast:
            return self.generate_reference(
                text, writer=writer, prefix=prefix, temperature=temperature, top_k=top_k, guidance=guidance
            )

        w_name = self.resolve_writer(writer) if writer else ""
        src_id = source_id(self.dataset, w_name) if w_name else 0
        g = (2.0 if self.label_drop > 0 else 1.0) if guidance is None else float(guidance)
        if g != 1.0 and self.label_drop <= 0:
            g = 1.0

        seq_list = [self.BOS] + [int(t) for word in prefix for t in (*word, self.WORD, self.WORD)]
        T0 = len(seq_list)
        cap = min(self.max_seq_length, self.block_size, 180)
        if max_tokens is not None:
            cap = min(self.max_seq_length, self.block_size, int(max_tokens))
        if T0 >= cap - 1:
            seq_list = [self.BOS]
            T0 = 1

        cross_streams = [self._encode_context_kv(text, src_id)]
        if g != 1.0:
            cross_streams.append(self._get_blank_kv(src_id))
        S = len(cross_streams)

        K = np.empty((self.n_layer, S, self.n_head, cap, self.hd), dtype=np.float32)
        V = np.empty((self.n_layer, S, self.n_head, cap, self.hd), dtype=np.float32)

        # 1) Vectorized batched prefill for all T0 initial tokens ([BOS] + prior word)
        seq_arr = np.array(seq_list, dtype=np.int64)
        pen_xy_all = np.cumsum(self.pen_deltas[seq_arr], axis=0)
        x0_batch = self._embed_batch(seq_arr, pen_xy_all)  # [T0, C]
        cos_prefill = self.cos[:T0][None, :, :]  # [1, T0, hd/2]
        sin_prefill = self.sin[:T0][None, :, :]
        causal_mask = np.triu(np.full((T0, T0), -1e9, dtype=np.float32), k=1) if T0 > 1 else None

        x_streams = [x0_batch.copy() for _ in range(S)]
        for i, L in enumerate(self.layers):
            rs = self.resid_scale[i]
            xs = self.x0_scale[i]
            for s in range(S):
                xs_cur = rs * x_streams[s] + xs * x0_batch
                a = _rms_norm(xs_cur)
                q = _rms_norm((a @ L.attn_q_T).reshape(T0, self.n_head, self.hd).swapaxes(0, 1)) * L.attn_q_norm[None, None, :]
                k = _rms_norm((a @ L.attn_k_T).reshape(T0, self.n_head, self.hd).swapaxes(0, 1)) * L.attn_k_norm[None, None, :]
                v = (a @ L.attn_v_T).reshape(T0, self.n_head, self.hd).swapaxes(0, 1)
                q = _apply_rotary(q, cos_prefill, sin_prefill)
                k = _apply_rotary(k, cos_prefill, sin_prefill)
                K[i, s, :, :T0, :] = k
                V[i, s, :, :T0, :] = v

                scores = (q @ k.swapaxes(-1, -2)) * self.inv_sqrt_hd
                if causal_mask is not None:
                    scores = scores + causal_mask[None, :, :]
                attn_w = _softmax_1d(scores)
                y = (attn_w @ v).swapaxes(0, 1).reshape(T0, self.n_embd)
                xs_cur = xs_cur + y @ L.attn_proj_T

                ck, cv = cross_streams[s][i]
                cq = _rms_norm((_rms_norm(xs_cur) @ L.cross_q_T).reshape(T0, self.n_head, self.hd).swapaxes(0, 1)) * L.cross_q_norm[None, None, :]
                c_scores = (cq @ ck.swapaxes(-1, -2)) * self.inv_sqrt_hd
                c_w = _softmax_1d(c_scores)
                cy = (c_w @ cv).swapaxes(0, 1).reshape(T0, self.n_embd)
                xs_cur = xs_cur + cy @ L.cross_proj_T

                fc_h = np.maximum(_rms_norm(xs_cur) @ L.fc_T, 0.0)
                x_streams[s] = xs_cur + (fc_h * fc_h) @ L.fc_out_T

        def _sample_from_x(last_vecs: list[np.ndarray]) -> int:
            logits_list = []
            for s in range(S):
                lgt = 15.0 * np.tanh((_rms_norm(last_vecs[s]) @ self.head_T) / 15.0)
                logits_list.append(lgt)
            if S == 1:
                mixed = logits_list[0]
            else:
                # Match log_softmax mixing in PenTransformer.generate
                ls = []
                for lgt in logits_list:
                    m = lgt - np.max(lgt)
                    ls.append(m - np.log(np.sum(np.exp(m))))
                mixed = ls[1] + g * (ls[0] - ls[1])

            if temperature > 0.0:
                scaled = mixed / float(temperature)
                if top_k is not None and top_k > 0 and top_k < len(scaled):
                    kth = np.partition(scaled, -top_k)[-top_k]
                    scaled = np.where(scaled < kth, -np.inf, scaled)
                probs = _softmax_1d(scaled)
                r = rng or np.random.default_rng()
                return int(r.choice(len(probs), p=probs))
            return int(np.argmax(mixed))

        pen_xy = pen_xy_all[-1].copy()
        nxt = _sample_from_x([xs[-1] for xs in x_streams])
        generated: list[int] = [nxt]

        # 2) Autoregressive token loop starting at T0 (no wasted prefix iterations!)
        if nxt != self.END:
            for t in range(T0, cap - 1):
                pen_xy = pen_xy + self.pen_deltas[nxt]
                x0 = self._embed_one(nxt, pen_xy)
                cos_t = self.cos[t]
                sin_t = self.sin[t]
                xs_step = [x0.copy() for _ in range(S)]
                t_end = t + 1
                for i, L in enumerate(self.layers):
                    rs = self.resid_scale[i]
                    xs = self.x0_scale[i]
                    for s in range(S):
                        x = rs * xs_step[s] + xs * x0
                        a = _rms_norm(x)
                        q = _rms_norm((a @ L.attn_q_T).reshape(self.n_head, self.hd)) * L.attn_q_norm[None, :]
                        k = _rms_norm((a @ L.attn_k_T).reshape(self.n_head, self.hd)) * L.attn_k_norm[None, :]
                        v = (a @ L.attn_v_T).reshape(self.n_head, self.hd)
                        q = _apply_rotary(q, cos_t, sin_t)
                        k = _apply_rotary(k, cos_t, sin_t)
                        K[i, s, :, t, :] = k
                        V[i, s, :, t, :] = v

                        k_slice = K[i, s, :, :t_end, :]
                        v_slice = V[i, s, :, :t_end, :]
                        scores = (k_slice @ q[..., None])[..., 0] * self.inv_sqrt_hd
                        w = _softmax_1d(scores)
                        y = (w[:, None, :] @ v_slice).reshape(self.n_embd)
                        x = x + y @ L.attn_proj_T

                        ck, cv = cross_streams[s][i]
                        cq = _rms_norm((_rms_norm(x) @ L.cross_q_T).reshape(self.n_head, self.hd)) * L.cross_q_norm[None, :]
                        c_scores = (ck @ cq[..., None])[..., 0] * self.inv_sqrt_hd
                        c_w = _softmax_1d(c_scores)
                        cy = (c_w[:, None, :] @ cv).reshape(self.n_embd)
                        x = x + cy @ L.cross_proj_T

                        fc_h = np.maximum(_rms_norm(x) @ L.fc_T, 0.0)
                        xs_step[s] = x + (fc_h * fc_h) @ L.fc_out_T

                nxt = _sample_from_x(xs_step)
                generated.append(nxt)
                if nxt == self.END:
                    break

        arr = np.array(generated, dtype=np.int64)
        done = bool(arr.size and arr[-1] == self.END)
        new = arr[:-1] if done else arr
        new = new[new != self.PAD]
        splits = np.flatnonzero(new == self.WORD)
        raw_words = [u[u != self.WORD] for u in np.split(new, splits)]
        word_tokens = [u for u in raw_words if len(u)]
        if not done and len(word_tokens) > 1:
            word_tokens = word_tokens[:-1]
        points_list = [self.decode_tokens(wt, smooth=True) for wt in word_tokens]
        return points_list, word_tokens

    def generate_batch(
        self,
        texts: list[str],
        writer: str = "",
        temperature: float = 0.45,
        top_k: Optional[int] = None,
        guidance: Optional[float] = None,
        max_tokens: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> list[tuple[Optional[np.ndarray], list[np.ndarray]]]:
        """Generate handwriting strokes for a batch of words in one vectorized NumPy pass."""
        if not texts:
            return []
        if not self.supports_fast or len(texts) == 1:
            out: list[tuple[Optional[np.ndarray], list[np.ndarray]]] = []
            for txt in texts:
                if not txt:
                    out.append((None, []))
                    continue
                pts_l, toks_l = self.generate_fast(
                    txt,
                    writer=writer,
                    temperature=temperature,
                    top_k=top_k,
                    guidance=guidance,
                    max_tokens=max_tokens,
                    rng=rng,
                )
                out.append((pts_l[0] if pts_l else None, toks_l))
            return out

        w_name = self.resolve_writer(writer) if writer else ""
        src_id = source_id(self.dataset, w_name) if w_name else 0
        g = (2.0 if self.label_drop > 0 else 1.0) if guidance is None else float(guidance)
        if g != 1.0 and self.label_drop <= 0:
            g = 1.0

        # Filter non-empty strings while remembering original slots
        indexed = []
        for idx_orig, raw_t in enumerate(texts):
            t_clean = raw_t.strip()
            if not t_clean:
                continue
            if not self.supports_text(t_clean):
                t_clean = t_clean.encode("utf-8")[: self.max_text_length].decode("utf-8", errors="ignore")
            if t_clean:
                indexed.append((idx_orig, t_clean))

        results: list[tuple[Optional[np.ndarray], list[np.ndarray]]] = [(None, []) for _ in texts]
        if not indexed:
            return results

        B = len(indexed)
        batch_texts = [t for _, t in indexed]
        if g != 1.0:
            batch_texts = batch_texts + [""] * B
        S_B = len(batch_texts)

        ctx_list = []
        max_t = 0
        for txt in batch_texts:
            ids = self.dataset.encode_text(txt)
            valid = ids != 0
            if not valid.any() and self.n_sources == 0:
                valid = np.ones(1, dtype=bool)
            if valid.any():
                pos = np.flatnonzero(valid)
                cv = _rms_norm(self.ctx_emb[ids[pos]] + self.ctx_pos_emb[pos])
            else:
                cv = np.zeros((0, self.n_embd), dtype=np.float32)
            if self.n_sources > 0:
                sv = _rms_norm(self.source_emb[src_id])[None, :]
                c = np.concatenate([sv, cv], axis=0) if len(cv) else sv
            else:
                c = cv
            ctx_list.append(c)
            if len(c) > max_t:
                max_t = len(c)

        C_pad = np.zeros((S_B, max_t, self.n_embd), dtype=np.float32)
        C_mask = np.full((S_B, 1, max_t), -1e9, dtype=np.float32)
        for b, c in enumerate(ctx_list):
            C_pad[b, : len(c)] = c
            C_mask[b, 0, : len(c)] = 0.0

        ck_all: list[np.ndarray] = []
        cv_all: list[np.ndarray] = []
        for L in self.layers:
            ck = (C_pad @ L.cross_k_T).reshape(S_B, max_t, self.n_head, self.hd).transpose(0, 2, 1, 3)
            ck = _rms_norm(ck) * L.cross_k_norm[None, None, None, :]
            cv = (C_pad @ L.cross_v_T).reshape(S_B, max_t, self.n_head, self.hd).transpose(0, 2, 1, 3)
            ck_all.append(np.ascontiguousarray(ck.swapaxes(-1, -2)))
            cv_all.append(np.ascontiguousarray(cv))

        cap = min(self.max_seq_length, self.block_size, 180)
        if max_tokens is not None:
            cap = min(self.max_seq_length, self.block_size, int(max_tokens))

        K = np.empty((self.n_layer, S_B, self.n_head, cap, self.hd), dtype=np.float32)
        V = np.empty((self.n_layer, S_B, self.n_head, cap, self.hd), dtype=np.float32)
        toks = np.full(S_B, self.BOS, dtype=np.int64)
        pen_xy = np.zeros((S_B, 2), dtype=np.int64)
        done = np.zeros(B, dtype=bool)
        out = np.full((B, cap - 1), self.PAD, dtype=np.int64)
        r = rng or np.random.default_rng()
        last_t = 0

        for t in range(cap - 1):
            pen_xy += self.pen_deltas[toks]
            x0 = self._embed_batch(toks, pen_xy)
            x = x0
            cos_t = self.cos[t][None, None, :]
            sin_t = self.sin[t][None, None, :]
            t_end = t + 1
            for i, L in enumerate(self.layers):
                x = self.resid_scale[i] * x + self.x0_scale[i] * x0
                a = _rms_norm(x)
                q = _rms_norm((a @ L.attn_q_T).reshape(S_B, self.n_head, self.hd)) * L.attn_q_norm[None, None, :]
                k = _rms_norm((a @ L.attn_k_T).reshape(S_B, self.n_head, self.hd)) * L.attn_k_norm[None, None, :]
                v = (a @ L.attn_v_T).reshape(S_B, self.n_head, self.hd)
                q = _apply_rotary(q, cos_t, sin_t)
                k = _apply_rotary(k, cos_t, sin_t)
                K[i, :, :, t, :] = k
                V[i, :, :, t, :] = v

                sc = (K[i, :, :, :t_end, :] @ q[..., None])[..., 0] * self.inv_sqrt_hd
                w = _softmax_1d(sc)
                y = (w[:, :, None, :] @ V[i, :, :, :t_end, :]).reshape(S_B, self.n_embd)
                x = x + y @ L.attn_proj_T

                cq = _rms_norm((_rms_norm(x) @ L.cross_q_T).reshape(S_B, self.n_head, self.hd)) * L.cross_q_norm[None, None, :]
                csc = (cq[:, :, None, :] @ ck_all[i])[:, :, 0, :] * self.inv_sqrt_hd + C_mask
                cw = _softmax_1d(csc)
                cy = (cw[:, :, None, :] @ cv_all[i]).reshape(S_B, self.n_embd)
                x = x + cy @ L.cross_proj_T

                h = np.maximum(_rms_norm(x) @ L.fc_T, 0.0)
                x = x + (h * h) @ L.fc_out_T

            lgt = 15.0 * np.tanh((_rms_norm(x) @ self.head_T) / 15.0)
            if g != 1.0:
                m = lgt - np.max(lgt, axis=-1, keepdims=True)
                ls = m - np.log(np.sum(np.exp(m), axis=-1, keepdims=True))
                mixed = ls[B:] + g * (ls[:B] - ls[B:])
            else:
                mixed = lgt

            if temperature > 0.0:
                scaled = mixed / float(temperature)
                if top_k is not None and top_k > 0 and top_k < scaled.shape[-1]:
                    kth = np.partition(scaled, -top_k, axis=-1)[:, [-top_k]]
                    scaled = np.where(scaled < kth, -np.inf, scaled)
                probs = _softmax_1d(scaled)
                cdf = np.cumsum(probs, axis=-1)
                u = r.random((B, 1))
                nxt = np.minimum((cdf < u).sum(axis=-1), probs.shape[-1] - 1)
            else:
                nxt = np.argmax(mixed, axis=-1)

            out[:, t] = np.where(done, self.PAD, nxt)
            done |= nxt == self.END
            last_t = t + 1
            if g != 1.0:
                toks = np.concatenate([nxt, nxt])
            else:
                toks = nxt
            if done.all():
                break

        for b, (orig_idx, _) in enumerate(indexed):
            row = out[b, :last_t]
            end_pos = np.flatnonzero(row == self.END)
            has_end = bool(end_pos.size)
            if has_end:
                row = row[: end_pos[0]]
            row = row[row != self.PAD]
            splits = np.flatnonzero(row == self.WORD)
            parts = [u[u != self.WORD] for u in np.split(row, splits)]
            parts = [u for u in parts if len(u)]
            if not has_end and len(parts) > 1:
                parts = parts[:-1]
            pts = self.decode_tokens(parts[0], smooth=True) if parts else None
            results[orig_idx] = (pts, parts)
        return results

    def generate_reference(
        self,
        text: str,
        writer: str = "",
        prefix: tuple | list = (),
        temperature: float = 0.45,
        top_k: Optional[int] = None,
        guidance: Optional[float] = None,
        seed: int = 42,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Reference PyTorch ``pengpt.write`` path using the exact original module."""
        import torch

        torch.manual_seed(seed)
        w_name = self.resolve_writer(writer) if writer else ""
        params = SampleParams(
            temperature=max(temperature, 1e-6) if temperature > 0 else 1.0,
            top_k=top_k,
            do_sample=temperature > 0,
            max_tokens=self.max_seq_length - 1,
            guidance=guidance,
            source=w_name,
            seed=seed,
        )
        return reference_write(self.model, self.dataset, text, params=params, prefix=prefix)

    def write_word(
        self,
        word: str,
        writer: str = "",
        prior_words: Optional[list[str]] = None,
        prior_tokens: Optional[list[np.ndarray]] = None,
        temperature: float = 0.45,
        top_k: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
        use_reference: bool = False,
        seed: int = 42,
    ) -> tuple[Optional[np.ndarray], list[str], list[np.ndarray]]:
        """Write one word conditioned on ``prior_words``/``prior_tokens`` for natural slant."""
        if not word:
            return None, prior_words or [], prior_tokens or []

        pw = list(prior_words or [])
        pt = list(prior_tokens or [])
        prompt = " ".join(pw + [word]) if pw else word
        if not self.supports_text(prompt):
            pw, pt = [], []
            prompt = word
            if not self.supports_text(prompt):
                # Truncate very long tokens cleanly to max_text_length UTF-8 bytes
                raw_b = prompt.encode("utf-8")[: self.max_text_length]
                prompt = raw_b.decode("utf-8", errors="ignore")

        with self._lock:
            fn = self.generate_reference if use_reference else self.generate_fast
            kwargs = dict(writer=writer, prefix=pt, temperature=temperature, top_k=top_k)
            if not use_reference:
                kwargs["rng"] = rng
            else:
                kwargs["seed"] = seed
            pts_list, toks_list = fn(prompt, **kwargs)
            if not toks_list and pw:
                kwargs["prefix"] = ()
                pts_list, toks_list = fn(word, **kwargs)

        if not toks_list:
            return None, [], []
        return pts_list[0], [word], [toks_list[0]]
