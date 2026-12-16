import argparse
import ctypes
from ctypes import wintypes
import os
import random
import sys
import numpy as np
from scipy.ndimage import convolve
from skimage.morphology import skeletonize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from strokes import lengths, resample, save_strokes

gdi32 = ctypes.windll.gdi32
user32 = ctypes.windll.user32

TARGET_INK_HEIGHT = 0.22
BOTTOM_MARKS = set("ुूृ्")


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG), ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD),
    ]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]


class RECT(ctypes.Structure):
    _fields_ = [("left", wintypes.LONG), ("top", wintypes.LONG), ("right", wintypes.LONG), ("bottom", wintypes.LONG)]


class GDIRenderer:
    def __init__(self, font_name="Nirmala UI", font_px=110, width=1100, height=260):
        self.w, self.h = width, height
        self.hdc = gdi32.CreateCompatibleDC(0)
        bmi = BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = width
        bmi.bmiHeader.biHeight = -height
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        self.bits = ctypes.c_void_p()
        self.hbmp = gdi32.CreateDIBSection(self.hdc, ctypes.byref(bmi), 0, ctypes.byref(self.bits), None, 0)
        self.old_bmp = gdi32.SelectObject(self.hdc, self.hbmp)
        self.hfont = gdi32.CreateFontW(-font_px, 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 4, 0, font_name)
        self.old_font = gdi32.SelectObject(self.hdc, self.hfont)
        self.brush = gdi32.CreateSolidBrush(0x00FFFFFF)
        gdi32.SetTextColor(self.hdc, 0x00000000)
        gdi32.SetBkMode(self.hdc, 1)

    def render(self, text):
        rect = RECT(0, 0, self.w, self.h)
        user32.FillRect(self.hdc, ctypes.byref(rect), self.brush)
        user32.DrawTextW(self.hdc, text, len(text), ctypes.byref(rect), 0x825)
        buf = ctypes.string_at(self.bits.value, self.w * self.h * 4)
        img = np.frombuffer(buf, dtype=np.uint8).reshape(self.h, self.w, 4)
        return img[:, :, 0] < 160

    def close(self):
        gdi32.SelectObject(self.hdc, self.old_font)
        gdi32.SelectObject(self.hdc, self.old_bmp)
        gdi32.DeleteObject(self.hfont)
        gdi32.DeleteObject(self.hbmp)
        gdi32.DeleteObject(self.brush)
        gdi32.DeleteDC(self.hdc)


NEIGHBORS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def trace_skeleton(mask):
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return []
    y0, y1 = max(0, ys.min() - 2), min(mask.shape[0], ys.max() + 3)
    x0, x1 = max(0, xs.min() - 2), min(mask.shape[1], xs.max() + 3)
    skel = skeletonize(mask[y0:y1, x0:x1])
    deg = convolve(skel.astype(np.int32), np.ones((3, 3), np.int32), mode="constant") - 1
    unvisited = set(zip(*np.nonzero(skel)))
    strokes = []

    while unvisited:
        ends = [p for p in unvisited if deg[p] <= 1]
        cur = min(ends if ends else unvisited, key=lambda p: (p[1], p[0]))
        unvisited.remove(cur)
        path, prev_dir = [cur], None
        while True:
            nbrs = [(cur[0] + dy, cur[1] + dx) for dy, dx in NEIGHBORS if (cur[0] + dy, cur[1] + dx) in unvisited]
            if not nbrs:
                break
            if prev_dir is None:
                nxt = min(nbrs, key=lambda p: (-(p[1] - cur[1]), abs(p[0] - cur[0])))
            else:
                def score(p):
                    dy, dx = p[0] - cur[0], p[1] - cur[1]
                    n = (dy * dy + dx * dx) ** 0.5
                    return -(dy * prev_dir[0] + dx * prev_dir[1]) / n
                nxt = min(nbrs, key=score)
            dy, dx = nxt[0] - cur[0], nxt[1] - cur[1]
            n = (dy * dy + dx * dx) ** 0.5
            prev_dir = (dy / n, dx / n)
            cur = nxt
            unvisited.remove(cur)
            path.append(cur)
        st = np.array([[c + x0, r + y0] for r, c in path], dtype=np.float64)
        if len(st) >= 2 or not strokes:
            strokes.append(st)
    return strokes


def clean_resample(st, spacing=0.01):
    u = st[np.concatenate([[True], (np.diff(st, axis=0) != 0).any(1)])]
    if spacing <= 0 or len(u) < 2:
        return u
    total = float(lengths(u)[-1])
    return u[:1] if total <= 0 else resample(u, max(1, int(np.ceil(total / spacing))))


def build_wordbank(n_words, seed=42):
    rng = random.Random(seed)
    bases = list("कखगघचछजझटठडढणतथदधनपफबभमयरलवशषसहड़ढ़") + ["क्ष", "त्र", "ज्ञ", "श्र", "प्र", "क्र", "स्त", "न्त"]
    vowels = list("अआइईउऊऋएऐओऔ")
    matras = ["", "ा", "ि", "ी", "ु", "ू", "ृ", "े", "ै", "ो", "ौ", "ं", "ँ"]
    common = [
        "कमल","घर","जल","मन","नल","फल","रथ","सब","हम","कल","राम","नाम","काम","पानी","किताब","दिल",
        "नीला","फूल","सूरज","पेड़","मेरा","पैसा","ओस","कौन","कृपा","खेल","गाँव","घड़ी","चाँद","छत",
        "झील","टमाटर","ठंड","डगर","ढक्कन","धूप","भाई","याद","वन","शहर","हवा","नमस्ते","भारत","ज्ञान",
        "प्रेम","देश","भाषा","लिखना","पढ़ना","सुबह","शाम","रात","दोस्त","समय","आकाश","धरती","नदी","पहाड़",
    ]
    words = list(common)
    # Guarantee every base x every matra appears in real-shaped combinations
    syllables = [b + m for b in bases for m in matras]
    rng.shuffle(syllables)
    for i in range(0, len(syllables) - 1, 2):
        words.append(syllables[i] + syllables[i + 1])
    while len(words) < n_words:
        k = rng.choice([2, 2, 3, 3, 4])
        parts = [rng.choice(vowels if j == 0 and rng.random() < 0.15 else bases) for j in range(k)]
        w = "".join(p + ("" if p in vowels else rng.choice(matras)) for p in parts)
        if rng.random() < 0.08:
            w += rng.choice(["।", ",", "?", "!"])
        words.append(w)
    return list(dict.fromkeys(words))[:n_words]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--words", default="", help="optional UTF-8 wordlist file (one word per line)")
    p.add_argument("--n", type=int, default=2500)
    p.add_argument("--output", default=os.path.join("data", "synth_hi.hand.parquet"))
    args = p.parse_args()

    if args.words:
        words = [w.strip() for w in open(args.words, encoding="utf-8") if len(w.strip().split()) == 1]
    else:
        words = build_wordbank(args.n)

    renderer = GDIRenderer()
    parsed = []
    for i, w in enumerate(words):
        sts = trace_skeleton(renderer.render(w))
        if sts:
            parsed.append({"id": f"synth_hi/{i}", "label": w, "writer": "synth_hi", "strokes": sts})
        if (i + 1) % 500 == 0:
            print(f"Rendered {i + 1}/{len(words)} words...")
    renderer.close()

    sizes = [np.ptp(np.concatenate(r["strokes"])[:, 1]) for r in parsed]
    plain = [np.quantile(np.concatenate(r["strokes"])[:, 1], 0.98) for r in parsed if not (set(r["label"]) & BOTTOM_MARKS)]
    raw_size = float(np.median(sizes))
    raw_baseline = float(np.median(plain or [np.quantile(np.concatenate(r["strokes"])[:, 1], 0.98) for r in parsed]))
    scale = TARGET_INK_HEIGHT / raw_size
    print(f"Raw median ink-height={raw_size:.2f}px, baseline={raw_baseline:.2f}px, scale={scale:.5f}")

    records = []
    for r in parsed:
        x_min = min(st[:, 0].min() for st in r["strokes"])
        norm_strokes = [
            clean_resample(np.column_stack([(st[:, 0] - x_min) * scale, (st[:, 1] - raw_baseline) * scale])).tolist()
            for st in r["strokes"]
        ]
        records.append({"id": r["id"], "label": r["label"], "writer": r["writer"], "strokes": norm_strokes})

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    save_strokes(records, args.output)
    print(f"Saved {len(records)} words to {args.output}")


if __name__ == "__main__":
    main()