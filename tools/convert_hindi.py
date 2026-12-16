import argparse
import json
import os
import sys
import zipfile
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from strokes import lengths, resample, save_strokes

SHORT_LETTERS = set("acemnorsuvwxz")
TARGET_INK_HEIGHT = 0.22  # matches pengpt.INK_HEIGHT


def load_raw(path):
    if path.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            fn = [n for n in z.namelist() if n.endswith(".json") and not n.startswith("__")][0]
            return json.loads(z.read(fn))
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def clean_resample(st, spacing):
    u = st[np.concatenate([[True], (np.diff(st, axis=0) != 0).any(1)])]
    if spacing <= 0 or len(u) < 2:
        return u
    total = float(lengths(u)[-1])
    if total <= 0:
        return u[:1]
    return resample(u, max(1, int(np.ceil(total / spacing))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default=os.path.join("..", "cursivetransformer", "data", "bigbank_3500.json.zip"))
    p.add_argument("--output", default=os.path.join("data", "bigbank.hand.parquet"))
    p.add_argument("--resample", type=float, default=0.01)
    args = p.parse_args()

    raw = load_raw(args.input)
    parsed = []
    for i, item in enumerate(raw):
        meta = item["metadata"]
        label = meta.get("asciiSequence", "").strip()
        if len(label.split()) != 1:
            continue
        writer = (meta.get("author") or "").strip().lower()
        aspect = float(meta.get("aspectRatio", 1.0))

        pts = np.asarray(item["points"], dtype=np.float64)
        if len(pts) == 0:
            continue

        ends = np.flatnonzero(pts[:, 2] == 0)
        if len(ends) == 0 or ends[-1] != len(pts) - 1:
            ends = np.r_[ends, len(pts) - 1]
        starts = np.r_[0, ends[:-1] + 1]

        strokes = []
        for a, b in zip(starts, ends + 1):
            seg = pts[a:b]
            if len(seg) and (seg[:, 2] == 1).any():
                xy = seg[:, :2].copy()
                xy[:, 0] *= aspect
                strokes.append(xy)

        if strokes:
            parsed.append({"id": f"{writer}/{i}", "label": label, "writer": writer, "strokes": strokes})

    heights, bottoms = [], []
    for r in parsed:
        if len(r["label"]) >= 2 and set(r["label"]) <= SHORT_LETTERS:
            ys = np.concatenate(r["strokes"])[:, 1]
            if len(ys) >= 3:
                heights.append(np.quantile(ys, 0.98) - np.quantile(ys, 0.02))
                bottoms.append(np.quantile(ys, 0.98))

    if heights:
        raw_x_height = float(np.median(heights))
        raw_baseline = float(np.median(bottoms))
        scale = TARGET_X_HEIGHT / raw_x_height
        print(f"Raw median x-height={raw_x_height:.4f}, baseline={raw_baseline:.4f}, scale={scale:.4f}")
    else:
        sizes = [np.ptp(np.concatenate(r["strokes"])[:, 1]) for r in parsed]
        bottoms = [np.quantile(np.concatenate(r["strokes"])[:, 1], 0.98) for r in parsed]
        raw_size = float(np.median(sizes))
        raw_baseline = float(np.median(bottoms))
        scale = TARGET_INK_HEIGHT / raw_size
        print(f"Raw median ink-height={raw_size:.4f}, baseline={raw_baseline:.4f}, scale={scale:.4f}")
    records = []
    for r in parsed:
        x_min = min(st[:, 0].min() for st in r["strokes"])
        norm_strokes = [
            clean_resample(
                np.column_stack([(st[:, 0] - x_min) * scale, (st[:, 1] - raw_baseline) * scale]),
                args.resample,
            ).tolist()
            for st in r["strokes"]
        ]
        records.append({"id": r["id"], "label": r["label"], "writer": r["writer"], "strokes": norm_strokes})

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    save_strokes(records, args.output)
    print(f"Saved {len(records)} words to {args.output}")


if __name__ == "__main__":
    main()