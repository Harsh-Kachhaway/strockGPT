"""Tests for FastPenEngine parity against original pengpt.py and word inference latency."""

import time
from pathlib import Path

import numpy as np
import pytest

from app.fast_pen import FastPenEngine

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINTS = ROOT / "checkpoints"


@pytest.mark.parametrize(
    "ckpt_name,writer,word",
    [
        ("hand.pt", "sam", "Hello"),
        ("cursive.pt", "sam", "Hello"),
        ("harsh.pt", "harsh", "Notebook"),
        ("hindi.pt", "harsh", "नमस्ते"),
    ],
)
def test_greedy_exact_parity_with_original_pengpt(ckpt_name, writer, word):
    ckpt = CHECKPOINTS / ckpt_name
    eng = FastPenEngine(str(ckpt))

    pts_fast, toks_fast = eng.generate_fast(word, writer=writer, temperature=0.0)
    pts_ref, toks_ref = eng.generate_reference(word, writer=writer, temperature=0.0)

    assert len(toks_fast) == len(toks_ref) >= 1
    for tf, tr, pf, pr in zip(toks_fast, toks_ref, pts_fast, pts_ref):
        assert np.array_equal(tf, tr)
        assert np.allclose(pf, pr, atol=1e-6)


def test_prefix_prefill_parity_with_original_pengpt():
    eng = FastPenEngine(str(CHECKPOINTS / "cursive.pt"))
    _, toks_first = eng.generate_fast("morning", writer="sam", temperature=0.0)

    pts_fast, toks_fast = eng.generate_fast("morning coffee", writer="sam", prefix=toks_first, temperature=0.0)
    pts_ref, toks_ref = eng.generate_reference("morning coffee", writer="sam", prefix=toks_first, temperature=0.0)

    assert np.array_equal(toks_fast[0], toks_ref[0])
    assert np.allclose(pts_fast[0], pts_ref[0], atol=1e-6)


def test_fast_engine_beats_original_reference_speed():
    eng = FastPenEngine(str(CHECKPOINTS / "cursive.pt"))
    words = ["neural", "networks", "learn", "quickly"]

    # Reference original pengpt.py timing
    pw, pt = [], []
    t0 = time.perf_counter()
    for w in words:
        _, pw, pt = eng.write_word(w, writer="sam", prior_words=pw, prior_tokens=pt, temperature=0.0, use_reference=True)
    ref_time = time.perf_counter() - t0

    # FastPenEngine timing
    pw, pt = [], []
    t1 = time.perf_counter()
    for w in words:
        _, pw, pt = eng.write_word(w, writer="sam", prior_words=pw, prior_tokens=pt, temperature=0.0, use_reference=False)
    fast_time = time.perf_counter() - t1

    assert fast_time < ref_time * 0.4, f"Expected >2.5x speedup, got ref={ref_time:.3f}s fast={fast_time:.3f}s"


def test_batched_generation_exact_greedy_parity():
    eng = FastPenEngine(str(CHECKPOINTS / "cursive.pt"))
    words = ["neural", "networks", "learn", "fast"]
    batch_res = eng.generate_batch(words, writer="sam", temperature=0.0)
    assert len(batch_res) == len(words)
    for w, (pb, tb) in zip(words, batch_res):
        pf, tf = eng.generate_fast(w, writer="sam", temperature=0.0)
        assert np.array_equal(tb[0], tf[0])
        assert np.allclose(pb, pf[0], atol=1e-6)
