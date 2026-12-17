"""Structured Markdown schema, LLM system prompt, and inline span parser."""

from __future__ import annotations

import re
from dataclasses import dataclass

MARKDOWN_SCHEMA_SYSTEM = """You are writing study notes that will be rendered live in real cursive handwriting on a ruled notebook page.
Follow this clean Markdown writing schema strictly:
- Start with one `# Title` (3-6 words).
- Organize into 1-3 short `## Section` headings as needed.
- Use `- ` bullet points (or `1. ` numbered steps, or `- [ ] ` / `- [x] ` checkboxes) with short, crisp lines.
- Optionally include one `> Key takeaway` quote line or `---` divider.
- You may use `**bold**` sparingly for 1-2 key terms, or `` `code` `` for identifiers.
- Do NOT use Markdown tables, code fences (```), images, or emojis.
- Keep the total response concise and well-structured (around 60-110 words unless the user asks for more detail)."""

DEFAULT_PROMPT = (
    "Write clean study notes on how gradient descent works: "
    "include a title, key intuition, 3 steps, and a short takeaway."
)

DEFAULT_DEMO_MD = """# How Neural Nets Learn
Every prediction starts with a guess, then improves step by step.

## Core Loop
- Forward pass computes a prediction from **weights**.
- Loss measures how far off the guess was.
- Backprop nudges each weight downhill!

## Three Steps
1. Measure the error on a small batch.
2. Compute gradients via the chain rule.
3. Update weights with a small **learning rate**.

---

> Small, steady steps beat giant leaps.

- [x] Understand forward pass
- [ ] Practice gradient update"""

_UNICODE_REPLACEMENTS = str.maketrans({
    "’": "'",
    "‘": "'",
    "“": '"',
    "”": '"',
    "—": "--",
    "–": "-",
    "…": "...",
    "•": "-",
    "·": "-",
    "×": "x",
    "÷": "/",
    "→": "->",
    "←": "<-",
    "⇒": "=>",
    "≤": "<=",
    "≥": ">=",
    "≠": "!=",
    "\u00a0": " ",
})

_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_NUMBERED_RE = re.compile(r"^(\d+[.)])\s+(.*)$")
_CHECKBOX_RE = re.compile(r"^[-*]\s+\[([ xX])\]\s+(.*)$")
_NESTED_BULLET_RE = re.compile(r"^(\s{2,})[-*]\s+(.*)$")


@dataclass
class LineSpec:
    kind: str  # h1 | h2 | h3 | bullet | subbullet | checkbox | numbered | quote | hr | blank | para
    body: str
    scale: float
    indent: float
    marker: str = ""
    checked: bool = False


@dataclass
class WordSpan:
    text: str
    bold: bool = False
    italic: bool = False
    code: bool = False


def sanitize_word(word: str, ascii_only: bool = True) -> str:
    """Normalize punctuation and optionally strip non-ASCII characters."""
    w = word.translate(_UNICODE_REPLACEMENTS)
    if ascii_only:
        w = w.encode("ascii", errors="ignore").decode("ascii")
    return w.strip()


def parse_line_header(raw_line: str) -> LineSpec:
    """Classify a Markdown line into a structured notebook block specification."""
    stripped = raw_line.rstrip("\r\n")
    s_left = stripped.lstrip()
    s = stripped.strip()
    if not s:
        return LineSpec("blank", "", 1.0, 0.0)
    if re.match(r"^[-*_]{3,}$", s):
        return LineSpec("hr", "", 1.0, 0.0)
    if s_left.startswith("### "):
        return LineSpec("h3", s_left[4:].strip(), 1.08, 0.0)
    if s_left.startswith("## "):
        return LineSpec("h2", s_left[3:].strip(), 1.18, 0.0)
    if s_left.startswith("# "):
        return LineSpec("h1", s_left[2:].strip(), 1.36, 0.0)

    cb = _CHECKBOX_RE.match(s_left)
    if cb:
        return LineSpec("checkbox", cb.group(2).strip(), 1.0, 0.48, checked=(cb.group(1).lower() == "x"))

    nb = _NESTED_BULLET_RE.match(stripped)
    if nb:
        return LineSpec("subbullet", nb.group(2).strip(), 0.96, 0.80, marker="o")

    if s_left.startswith("- ") or s_left.startswith("* "):
        return LineSpec("bullet", s_left[2:].strip(), 1.0, 0.44, marker="•")

    num = _NUMBERED_RE.match(s_left)
    if num:
        return LineSpec("numbered", num.group(2).strip(), 1.0, 0.56, marker=num.group(1))

    if s_left.startswith("> "):
        return LineSpec("quote", s_left[2:].strip(), 0.98, 0.42)
    if s == ">":
        return LineSpec("blank", "", 1.0, 0.0)

    # Ignore markdown code fence lines so they don't get written literally
    if s_left.startswith("```"):
        return LineSpec("blank", "", 1.0, 0.0)

    return LineSpec("para", s, 1.0, 0.0)


def can_resolve_header_prefix(buf: str) -> bool:
    """Return True once ``buf`` has enough characters to unambiguously classify its Markdown line type."""
    if not buf:
        return False
    s_left = buf.lstrip()
    if not s_left:
        return False
    if s_left.startswith(("# ", "## ", "### ", "> ", "```")):
        return True
    if s_left.startswith(("- ", "* ")):
        if len(s_left) >= 6:
            return True
        if not "- [ ] ".startswith(s_left) and not "- [x] ".startswith(s_left) and not "* [ ] ".startswith(s_left) and not "* [x] ".startswith(s_left):
            return True
        return False
    if re.match(r"^\s{2,}[-*]\s$", buf):
        return True
    if re.match(r"^\d+[.)]\s$", s_left):
        return True
    if re.match(r"^[-*_]+$", s_left):
        return False  # wait until we see non-marker text or newline (e.g. '---' or '**bold')
    # If line starts with '#', '-', '*', or '>', only keep buffering while it could still become a block prefix
    if s_left[0] == "#":
        return not re.match(r"^#{1,3}$", s_left)
    if s_left[0] in ("-", "*"):
        return len(s_left) >= 2 and s_left[1] != " "
    if s_left[0] == ">":
        return len(s_left) >= 2 and s_left[1] != " "
    if re.match(r"^\d+[.)]?$", s_left):
        return False
    return len(s_left) >= 2


def parse_inline_word(raw_word: str, ascii_only: bool = True) -> WordSpan | None:
    """Strip inline Markdown delimiters from a single whitespace-delimited token and record its style."""
    if not raw_word:
        return None
    w = _LINK_RE.sub(r"\1", raw_word)
    bold = False
    italic = False
    code = False

    # Preserve trailing punctuation outside delimiters, e.g. **weights**.
    m = re.match(r"^([(\[\"']*)(\*\*|__|`)?(.*?)(\*\*|__|`)?([.,!?;:)\"'\]]*)$", w)
    if m:
        pre, open_d, core, close_d, post = m.groups()
        if open_d and close_d and open_d == close_d:
            if open_d in ("**", "__"):
                bold = True
            elif open_d == "`":
                code = True
            w = f"{pre}{core}{post}"

    if not bold and not code:
        m_it = re.match(r"^([(\[\"']*)(\*|_)(.+?)(\*|_)([.,!?;:)\"'\]]*)$", w)
        if m_it and m_it.group(2) == m_it.group(4):
            italic = True
            w = f"{m_it.group(1)}{m_it.group(3)}{m_it.group(5)}"

    # Strip any lingering unbalanced markdown markers (e.g. multi-word **bold span**)
    if w.startswith(("**", "__")):
        bold = True
        w = w[2:]
    if w.endswith(("**", "__")):
        bold = True
        w = w[:-2]
    if w.startswith("`") and not w.endswith("`"):
        code = True
        w = w[1:]
    elif w.endswith("`") and not w.startswith("`"):
        code = True
        w = w[:-1]
    if len(w) > 1 and w.startswith("*") and not w.endswith("*"):
        italic = True
        w = w[1:]
    elif len(w) > 1 and w.endswith("*") and not w.startswith("*"):
        italic = True
        w = w[:-1]

    cleaned = sanitize_word(w, ascii_only=ascii_only)
    if not cleaned:
        return None
    return WordSpan(text=cleaned, bold=bold, italic=italic, code=code)
