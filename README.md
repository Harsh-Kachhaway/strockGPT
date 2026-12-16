# Training Pen (Handwriting) From Scratch

Minimal standalone workspace for training, evaluating, packing, and running inference on the PenGPT handwriting model (`hand`).

## Folder Structure

```text
TRANING PEN FROM SCRATCH/
├── pengpt.py          # Core training loop, ScribeTokenizer, ByteTokenizer, PenTransformer, Muon, CLI
├── strokes.py         # .hand.parquet I/O, coordinate normalization, curve smoothing, plotting
├── utils.py           # Hardware profiles (--profile) and presets (--preset)
├── pyproject.toml     # Dependencies & pytest config
├── data/              # Put your *.hand.parquet dataset files here
├── inference/
│   └── pen.py         # Export .pt -> .npz and NumPy-only handwriting inference (SVG output)
├── tools/
│   └── pack.py        # Mixed-precision (3-8 bit) checkpoint packer
└── tests/
    └── test_hand.py   # Handwriting tokenizer, dataset, model & training tests
```

## Quickstart

1. Install dependencies:
   ```bash
   pip install -e ".[dev]"
   ```
2. Verify the codebase works:
   ```bash
   pytest tests/test_hand.py
   ```
3. Prepare your `.hand.parquet` dataset in `data/` (single-word labels, no spaces, >= 20 rows) and check coordinates:
   ```bash
   python pengpt.py check --dataset data/mine.hand.parquet
   ```
4. Train from scratch:
   ```bash
   python pengpt.py train --profile cpu --model hand --dataset data/mine.hand.parquet --out_dir out/mine
   ```
   *(Replace `--profile cpu` with `m5`, `a100`, `8xa100`, `h100`, or `8xh100` depending on your hardware; for Hindi/non-ASCII text, also pass `--max_text_length 120`.)*
5. Sample or pack for NumPy-only inference:
   ```bash
   python pengpt.py sample --checkpoint out/mine/best.pt --text "Hello world" --out out/sample.png
   python inference/pen.py export --checkpoint out/mine/best.pt --out mine.npz --bits 8
   python inference/pen.py write "Hello world" --model mine.npz --out mine.svg
   ```
