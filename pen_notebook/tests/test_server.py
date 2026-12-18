"""Integration tests for EngineManager, session persistence, Q&A append, and multi-page streaming."""

import re

from app.pipeline import NotebookStreamProcessor
from app.server import (
    CheckpointSwitchRequest,
    ENGINES,
    PreviewWriterRequest,
    SESSIONS,
    index,
    preview_writer,
    switch_checkpoint,
)


def test_engine_manager_and_checkpoint_switch():
    checkpoints = ENGINES.list_checkpoints()
    assert "hand.pt" in checkpoints
    assert "cursive.pt" in checkpoints
    assert "harsh.pt" in checkpoints
    assert "hindi.pt" in checkpoints

    res_hand = switch_checkpoint(CheckpointSwitchRequest(checkpoint="hand.pt"))
    assert res_hand["checkpoint"] == "hand.pt"
    assert len(res_hand["writers"]) > 1000
    assert res_hand["writers"][0] == "rs8ap"
    assert res_hand["writer_labels"]["rs8ap"] == "Neat Lecture"
    assert res_hand["writer_labels"]["sam"] == "Sam (Signature)"

    prev = preview_writer(PreviewWriterRequest(checkpoint="hand.pt", writer="sam", text="Quick fox"))
    assert prev["writer"] == "sam"
    assert len(prev["strokes"]) > 0

    res = switch_checkpoint(CheckpointSwitchRequest(checkpoint="cursive.pt"))
    assert res["checkpoint"] == "cursive.pt"
    assert "sam" in res["writers"]

    html_resp = index()
    assert html_resp.status_code == 200


def test_markdown_stream_pipeline_and_qa_append_multipage():
    _, eng = ENGINES.get("cursive.pt")
    sess = SESSIONS.get_or_create("test_qa_sess", jitter=0.5, seed=7, reset=True)
    layout = sess["layout"]

    # Turn 1: Question + structured Markdown answer
    proc1 = NotebookStreamProcessor(
        eng,
        layout=layout,
        writer="sam",
        temperature=0.0,
        jitter=0.5,
        seed=7,
        ascii_only=True,
        use_reference=False,
    )
    q_events = proc1.write_question("How do nets learn?")
    q_kinds = [p["kind"] for ev, p in q_events if ev == "stroke"]
    assert "question_badge" in q_kinds
    assert "question" in q_kinds

    md = "# Title\n- First **point**\n> Takeaway\n---\n- [x] Done"
    chunks = re.findall(r"\n|-\s\[[ xX]\]\s|#{1,3}\s|\S{1,4}|\s+", md)
    events = proc1.feed_many(chunks)
    events.extend(proc1.finalize())

    kinds = [p["kind"] for ev, p in events if ev == "stroke"]
    assert "h1" in kinds
    assert "underline" in kinds
    assert "bullet" in kinds
    assert "quote_bar" in kinds
    assert "rule" in kinds
    assert "checkbox" in kinds

    y_after_turn1 = layout.y

    # Turn 2: Append another Q&A without clearing; should continue below Turn 1 and spill across pages
    proc2 = NotebookStreamProcessor(
        eng,
        layout=layout,
        writer="sam",
        temperature=0.0,
        jitter=0.5,
        seed=9,
        ascii_only=True,
        use_reference=False,
    )
    proc2.begin_turn_gap()
    assert layout.y > y_after_turn1 or layout.page > 0
    long_md = "\n".join(f"- Line {i} with several words on this notebook sheet." for i in range(1, 38))
    ev2 = proc2.feed_many([long_md])
    ev2.extend(proc2.finalize())
    done2 = [p for ev, p in ev2 if ev == "done"][0]
    assert done2["pages"] >= 2
    SESSIONS.clear("test_qa_sess")
