import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
import render


def test_board_for_legal_moves_only():
    assert "data:image/svg+xml" in render.board("1. e4 e5 2. Nf3 Nc6 3. Bb5")
    assert render.board("1. e4 e5 2. Nf6") == ""


def test_titles_for_positions_without_a_name():
    assert render._title({"Opening": "Haggis gambit"}) == "Haggis gambit"
    assert render._title({"Moves": "1. e4 e5"}, "## 1...e5 \u00b7 Open Game") == "Open Game"
    assert render._title({"Moves": "1. e4 e5 2. Nf3"}, "## History") == "Position after 2. Nf3"
    assert render._title({"Moves": "1. e4 e5"}) == "Position after 1...e5"


def test_text_is_escaped_everywhere():
    bad = "<img src=x onerror=alert(1)>"
    result = {"answer": bad, "calls": 1, "tokens": 1, "latency": 1.0, "hit_limit": False,
              "chunks": [{"chunk_id": "d1#0", "score": 0.5, "text": f"Moves: 1. e4 | Opening: {bad}\n{bad}"}]}
    step = {"step": 1, "tool": "keyword_search", "args": '{"query": "<img src=x>"}',
            "output": f"[d1#0] Moves: 1. e4 | Opening: {bad}\n{bad}"}
    page = render.rag_panel(result=result) + render.agent_panel([step], result=result) + render.rag_panel(error=bad)
    assert "<img src=x" not in page and "&lt;img" in page


def test_agent_panel_shows_every_tool_call():
    items = [{"step": 1, "tool": "list_documents", "args": '{"eco": "D16"}', "output": "2 documents match\nd1 | x"},
             {"step": 2, "tool": "read_document", "args": "{}", "output": "No document 'x'."}]
    page = render.agent_panel(items, status="Reading")
    assert "List documents" in page and "eco: D16" in page and "2 documents match" in page and "Read document" in page
    assert "Wrote the answer" not in page
