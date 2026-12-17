"""CLI launcher for PenGPT Notebook."""

from __future__ import annotations

import argparse
import os
import sys

# Single-threaded BLAS eliminates multi-thread barrier overhead on small transformer matrices
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

# Ensure pen_notebook root is on sys.path regardless of where run.py is invoked
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def main():
    parser = argparse.ArgumentParser(description="Launch the PenGPT Notebook server.")
    parser.add_argument("--checkpoint", default="", help="Checkpoint filename in checkpoints/ or path to .pt file")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8096)
    args = parser.parse_args()

    from app.server import ENGINES, app
    import uvicorn

    if args.checkpoint:
        ENGINES.set_active(args.checkpoint)
    ckpt_name, eng = ENGINES.get()
    print(f"PenGPT Notebook ready: http://{args.host}:{args.port}")
    print(f"Checkpoint: {ckpt_name} | Writers: {len(eng.available_writers())}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
