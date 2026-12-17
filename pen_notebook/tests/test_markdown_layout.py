"""Tests for Markdown schema parsing and multi-page NotebookLayout."""

import numpy as np

from app.layout import NotebookLayout
from app.markdown_schema import (
    can_resolve_header_prefix,
    parse_inline_word,
    parse_line_header,
)


def test_parse_line_header_blocks():
    assert parse_line_header("# Title").kind == "h1"
    assert parse_line_header("## Section").kind == "h2"
    assert parse_line_header("### Sub").kind == "h3"
    assert parse_line_header("- item").kind == "bullet"
    assert parse_line_header("  - nested").kind == "subbullet"
    cb_open = parse_line_header("- [ ] todo")
    assert cb_open.kind == "checkbox" and not cb_open.checked
    cb_done = parse_line_header("- [x] done")
    assert cb_done.kind == "checkbox" and cb_done.checked
    num = parse_line_header("2. second step")
    assert num.kind == "numbered" and num.marker == "2."
    assert parse_line_header("> Key insight").kind == "quote"
    assert parse_line_header("---").kind == "hr"
    assert parse_line_header("Plain text").kind == "para"


def test_streaming_header_prefix_resolution():
    assert not can_resolve_header_prefix("- [")
    assert can_resolve_header_prefix("- [x] ")
    assert can_resolve_header_prefix("# ")
    assert can_resolve_header_prefix("1. ")
    assert can_resolve_header_prefix("**bold")
    assert not can_resolve_header_prefix("---")


def test_parse_inline_word_styles_and_sanitization():
    w_bold = parse_inline_word("**weights**.")
    assert w_bold is not None and w_bold.text == "weights." and w_bold.bold

    w_it = parse_inline_word("*italic*")
    assert w_it is not None and w_it.text == "italic" and w_it.italic

    w_code = parse_inline_word("`loss_fn`")
    assert w_code is not None and w_code.text == "loss_fn" and w_code.code

    w_link = parse_inline_word("[Docs](https://example.com)")
    assert w_link is not None and w_link.text == "Docs"

    w_smart = parse_inline_word("“hello”—world", ascii_only=True)
    assert w_smart is not None and w_smart.text == '"hello"--world'

    w_hi = parse_inline_word("नमस्ते", ascii_only=False)
    assert w_hi is not None and w_hi.text == "नमस्ते"


def test_notebook_layout_pagination_and_markers():
    layout = NotebookLayout(jitter=0.0, seed=1)
    assert layout.page == 0
    for _ in range(30):
        layout.newline()
    assert layout.page >= 1

    fake_word = np.array([[0.0, 0.0, 1.0], [0.5, 0.0, 1.0], [0.5, -0.1, 1.0]])
    sts, _ = layout.place_word(fake_word, "hello")
    assert len(sts) == 1
    assert len(layout.make_checkbox(0.48, checked=True)) == 2
    assert len(layout.make_underline(0.7, 2.5, 1.0, double=True)) == 2
    assert len(layout.make_rule()) == 1
