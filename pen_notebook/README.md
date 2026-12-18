# PenGPT Studio

A polished, standalone handwriting notebook powered by the **original PenGPT** (`.pt` checkpoints, `PenTransformer`, `ScribeTokenizer`, and `ByteTokenizer`), a fast float32 word-inference engine, structured Markdown layout, and streaming support for both **local LLMs** and **cloud APIs**.

## Project Structure

```text
pen_notebook/
├── run.py                  # Server launcher (`python run.py`)
├── pengpt.py               # Original PenGPT model, tokenizers & checkpoint utilities
├── strokes.py              # Original stroke normalization & plotting utilities
├── utils.py                # Hardware profiles & presets
├── checkpoints/            # Original PenGPT .pt checkpoints (hand.pt with 1,192 authors, cursive, harsh, hindi)
├── app/
│   ├── fast_pen.py         # Fast float32 original-weight single & batched word inference engine
│   ├── markdown_schema.py  # Structured Markdown schema & LLM system prompt
│   ├── layout.py           # Dense multi-page notebook layout (headings, lists, quotes, rules)
│   ├── pipeline.py         # Batched Markdown-to-stroke Q&A event processor
│   ├── llm.py              # Async streaming adapters (Ollama, LM Studio, OpenAI, Anthropic, Gemini)
│   └── server.py           # Concurrent FastAPI SSE streaming & session server
├── static/                 # Distraction-free Notebook UI
└── tests/                  # Parity, speed, layout, and API tests
```

## Quickstart

From inside the `pen_notebook/` root folder:

```bash
pip install -e ".[dev]"
python run.py
```

Then open `http://127.0.0.1:8096` in your browser.

### Options

- Choose a starting checkpoint: `python run.py --checkpoint harsh.pt --port 8096`
- Open **Settings** in the top bar to switch:
  - **AI Providers**: Local Ollama, LM Studio / llama.cpp OpenAI server, OpenAI-compatible APIs, Anthropic Claude, or Google Gemini.
  - **Handwriting Checkpoints & Writers**: Switch live between `harsh.pt`, `cursive.pt`, and `hindi.pt`.
  - **Inference Engine**: `Fast Original PenGPT` (vectorized prefill + BLAS float32) or `Reference PyTorch` (`pengpt.write`).

## Structured Markdown Schema

Both the AI system prompt and **Write Markdown** mode support:

- `# Title` (scaled with double hand-drawn underline)
- `## Section` / `### Subheading`
- `- Bullet` and `  - Nested bullet`
- `1. Numbered step` (handwritten markers)
- `- [ ] Task` / `- [x] Done` (hand-drawn checkboxes)
- `> Blockquote` (hand-drawn margin bar)
- `---` (hand-drawn divider rule)
- Inline `**bold**`, `*italic*`, and `` `code` ``

## Running Tests

From inside `pen_notebook/`:

```bash
pytest
```

## Credits

- **PenGPT Model & 1,192-Author Weights**: [greydanus/pengpt](https://github.com/greydanus/pengpt) by Sam Greydanus
- **PenGPT Studio & Fast CPU Engine**: [Harsh-Kachhaway/strockGPT](https://github.com/Harsh-Kachhaway/strockGPT) by Harsh Kachhaway
