"""Export original PenGPT .pt checkpoints into compact .penpack binary files for browser inference."""

from __future__ import annotations

import json
import os
import struct
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = ROOT.parent / "pen_notebook"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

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


def pack_checkpoint(pt_path: Path, out_path: Path, bits: int = 8) -> dict:
    ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=True)
    m = ckpt["model_config"]
    d = ckpt["data_config"]
    assert m.get("arch", "pen") == "pen"
    assert not m.get("context_slots") and not m.get("pen_rotary")

    # Collect raw tensors in row-major order, quantizing 2D float32 matrices to int8 + per-row scale
    tensors_meta = []
    chunks = []
    cursor = 0
    qmax = 2 ** (bits - 1) - 1

    def add_array(name: str, arr: np.ndarray, quantize: bool = False):
        nonlocal cursor
        arr = np.ascontiguousarray(arr)
        if quantize and arr.ndim == 2 and arr.dtype == np.float32:
            scale = np.maximum(np.abs(arr).max(axis=1, keepdims=True), 1e-12) / qmax
            q = np.rint(arr / scale).astype(np.int8)
            add_array(name, q, quantize=False)
            add_array(name + ".scale", scale.ravel().astype(np.float32), quantize=False)
            return

        if arr.dtype == np.int64:
            arr = arr.astype(np.int32)
        elif arr.dtype not in (np.float32, np.int8, np.int16, np.int32):
            arr = arr.astype(np.float32)

        dtype_str = {
            np.dtype("float32"): "f32",
            np.dtype("int8"): "i8",
            np.dtype("int16"): "i16",
            np.dtype("int32"): "i32",
        }[arr.dtype]

        raw = arr.tobytes()
        pad = (-len(raw)) % 4
        if pad:
            raw = raw + b"\x00" * pad

        tensors_meta.append({
            "name": name,
            "dtype": dtype_str,
            "shape": list(arr.shape),
            "offset": cursor,
            "byteLength": arr.nbytes,
        })
        chunks.append(raw)
        cursor += len(raw)

    for raw_name, tensor in ckpt["model"].items():
        name = raw_name.replace("source_emb.", "writer_emb.")
        arr = tensor.detach().cpu().numpy()
        if name == "pen_deltas":
            add_array(name, arr.astype(np.int32), quantize=False)
        elif name in ("tok_emb.weight", "ctx_emb.weight", "ctx_pos_emb.weight", "writer_emb.weight"):
            # Keep embeddings quantized per-row if 2D for massive size savings (especially 1193-row writer_emb)
            add_array(name, arr.astype(np.float32), quantize=True)
        elif arr.ndim == 2 and arr.dtype == np.float32:
            add_array(name, arr, quantize=True)
        else:
            add_array(name, arr.astype(np.float32), quantize=False)

    writers = [str(w) for w in ckpt.get("sources", ckpt.get("writers", []))]
    merges = np.array(ckpt.get("merges", []), dtype=np.int32).reshape(-1, 3).tolist()

    header = {
        "format": 1,
        "meta": {
            "n_layer": int(m["n_layer"]),
            "n_head": int(m["n_head"]),
            "n_embd": int(m["n_embd"]),
            "bands": int(m["pen_pos_bands"]),
            "block_size": int(m["block_size"]),
            "vocab_size": int(m["vocab_size"]),
            "n_sources": int(m.get("n_sources", len(writers))),
            "grid": float(d["grid"]),
            "max_text_length": int(d["max_text_length"]),
            "text_end": bool(d.get("text_end", False)),
            "max_seq_length": int(d["max_seq_length"]),
            "label_drop": float(d.get("label_drop", 0.0)),
        },
        "writers": writers,
        "merges": merges,
        "tensors": tensors_meta,
    }

    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad_h = (-len(header_bytes)) % 4
    header_padded = header_bytes + b" " * pad_h

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(b"PENP")
        f.write(struct.pack("<I", len(header_padded)))
        f.write(header_padded)
        for ch in chunks:
            f.write(ch)

    wset = set(w for w in writers if w)
    labels = {k: v for k, v in CURATED_WRITER_LABELS.items() if k in wset}
    return {
        "file": out_path.name,
        "sizeBytes": out_path.stat().st_size,
        "writers": len(wset),
        "defaultWriter": "rs8ap" if "rs8ap" in wset else ("sam" if "sam" in wset else next(iter(wset), "")),
        "writerLabels": labels,
        "asciiOnly": not ("hi" in out_path.stem.lower() or int(d["max_text_length"]) >= 100),
    }


def main():
    ckpt_dir = SRC_ROOT / "checkpoints"
    out_dir = ROOT / "models"
    order = ["hand.pt", "harsh.pt", "cursive.pt", "hindi.pt"]
    entries = []
    for name in order:
        p = ckpt_dir / name
        if not p.is_file():
            continue
        out_file = out_dir / (p.stem + ".penpack")
        info = pack_checkpoint(p, out_file)
        entries.append({"id": out_file.name, "label": p.stem, **info})
        print(f"Exported {out_file.name}: {info['sizeBytes'] / 1024:.1f} KB ({info['writers']} writers)")

    manifest = {
        "defaultModel": entries[0]["id"] if entries else "",
        "models": entries,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Wrote models/manifest.json")


if __name__ == "__main__":
    main()
