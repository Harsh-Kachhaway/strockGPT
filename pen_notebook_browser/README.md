# PenGPT Studio — Browser Edition (`pen_notebook_browser`)

A **100% frontend-only** version of PenGPT Studio. No Python or Node backend server is required: PenGPT handwriting synthesis runs inside a **Web Worker** on the visitor's own CPU, weights cache locally in **IndexedDB**, and the browser streams responses directly from **Local Ollama**, **LM Studio**, **OpenRouter**, **Groq**, **OpenAI**, **DeepSeek**, **Anthropic Claude**, **Google Gemini**, or any custom OpenAI-compatible endpoint.

Includes a custom **Tokens-to-Ink** SVG mark & metadata (`favicon.svg`, `manifest.webmanifest`, `vercel.json`), editable **System Prompt** presets, and an editable **AI Notes** panel with `.md` file import and one-click **Write Ink** handwriting synthesis.

## Folder Structure

```text
pen_notebook_browser/
├── index.html                  # Standalone entry page (SEO/OG metadata + SVG logo + Studio UI)
├── styles.css                  # Obsidian-mint Dark / Sage-white Light themes & morph animations
├── favicon.svg                 # Bespoke Tokens-to-Ink vector brand mark
├── manifest.webmanifest        # PWA / web app metadata manifest
├── vercel.json                 # Static cache headers for .penpack models & assets
├── models/
│   ├── manifest.json           # Model catalog + curated author preset names
│   ├── hand.penpack            # ~6.0 MB (1,192 authors from greydanus/pengpt)
│   ├── harsh.penpack           # ~453 KB
│   ├── cursive.penpack         # ~453 KB
│   └── hindi.penpack           # ~1.8 MB (Devanagari)
├── js/
│   ├── pen_engine.js           # Pure JS Float32 PenGPT transformer + ScribeTokenizer + Chaikin curves
│   ├── pen_worker.js           # Web Worker + IndexedDB weight cache
│   ├── markdown_layout.js      # Structured Markdown schema + multi-page NotebookLayout
│   ├── llm_client.js           # Browser-direct streaming (Ollama, OpenRouter, Groq, OpenAI, DeepSeek, Claude, Gemini)
│   └── app.js                  # Studio UI, editable System Prompt & AI Notes, .md import, SVG export
├── tools/
│   └── export_web_models.py    # Export original .pt checkpoints -> .penpack binary files
└── tests/
    └── test_browser_engine.mjs # Node.js tests for .penpack loading, generation, layout, & Markdown
```

## Run Locally or Deploy Anywhere

Serve `pen_notebook_browser/` with any static file server (opening `file://` directly blocks ES module Workers):

```powershell
cd "c:\Users\harsh\Desktop\TRANING PEN FROM SCRATCH\pen_notebook_browser"
python -m http.server 8097
```

Then open `http://127.0.0.1:8097` (or deploy the `pen_notebook_browser/` folder straight to **GitHub Pages**, **Cloudflare Pages**, **Vercel**, or **Netlify**).

### Using Local Ollama From a Static Frontend

Browsers require Ollama to allow cross-origin requests from your frontend URL:

```powershell
$env:OLLAMA_ORIGINS = "*"
ollama serve
```

## Running Tests

```powershell
cd "c:\Users\harsh\Desktop\TRANING PEN FROM SCRATCH\pen_notebook_browser"
node tests/test_browser_engine.mjs
```

## Credits

- **PenGPT Model & 1,192-Author Weights**: [greydanus/pengpt](https://github.com/greydanus/pengpt) by Sam Greydanus
- **PenGPT Studio & Browser Engine**: [Harsh-Kachhaway/strockGPT](https://github.com/Harsh-Kachhaway/strockGPT) by Harsh Kachhaway
