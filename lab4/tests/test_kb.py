"""Run from lab4/ after build_index.py:  python -m pytest -q"""
import asyncio
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
import systems
from corpus import _plain, make_chunks
from kb import KnowledgeBase, norm_moves, tokenize


@pytest.fixture(scope="module")
def kb():
    return KnowledgeBase()


def test_cleaning_keeps_text_and_drops_markup():
    raw = "'''2. b4''' is [[Chess Opening Theory/1. c4|sharp]].<ref>{{cite book|last=Lalic|title=Budapest}}</ref>"
    assert _plain(raw) == "2. b4 is sharp. [ref: Lalic, Budapest]"


def test_move_notation_is_normalised():
    assert tokenize("4.e4 Nxe5") == tokenize("4. e4 Nxe5") == ["e4", "nxe5"]
    assert norm_moves("1.e4 c5 2. Nf3") == norm_moves("1. e4 c5 2.Nf3")


def test_chunks_cover_documents_and_match_index(kb):
    assert {c["doc_id"] for c in kb.chunks} == set(kb.docs)
    assert kb.col.count() == len(kb.chunks) == len(make_chunks(list(kb.docs.values())))


def test_both_searches_return_chunks_from_the_same_set(kb):
    ids = {c["chunk_id"] for c in kb.chunks}
    for hits in (kb.semantic_search("Haggis gambit history"), kb.keyword_search("Haggis gambit history")):
        assert len(hits) == 5 and all(h["chunk_id"] in ids for h in hits)
        assert "d2119" in {h["doc_id"] for h in hits}


def test_list_documents_filters_by_moves(kb):
    out = kb.list_documents(text="gambit", moves_prefix="1.e4 c6")
    assert out.startswith("4 documents match") and "Dinic" in out


def test_unknown_document_is_a_message_not_a_crash(kb):
    assert "No document" in kb.read_document("x")


def test_agent_gets_exactly_the_four_search_tools(kb):
    tools = asyncio.run(systems.build_tools(kb).list_tools())
    assert {t.name for t in tools} == {"semantic_search", "keyword_search", "read_document", "list_documents"}


def _fake_claude(*events):
    return lambda *a, **kw: iter(events)


USAGE = {"input_tokens": 1, "cache_creation_input_tokens": 10, "cache_read_input_tokens": 100, "output_tokens": 5}


def test_step_limit_is_reported_as_no_answer(monkeypatch):
    monkeypatch.setattr(systems, "claude", _fake_claude(
        {"type": "assistant", "message": {"id": "m1", "usage": USAGE, "content": [
            {"type": "tool_use", "id": "t1", "name": "mcp__kb__list_documents", "input": {"eco": "D16"}}]}},
        {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "t1", "content": "hits"}]}},
        {"type": "result", "subtype": "error_max_turns", "is_error": True, "usage": USAGE, "duration_ms": 1500,
         "total_cost_usd": 0.1}))
    r = systems._final(systems.run_model("s", "q"))
    assert r["hit_limit"] and r["answer"].startswith("No answer")
    assert (r["calls"], r["tokens"], r["latency"]) == (1, 116, 1.5)
    assert r["steps"] == [{"step": 1, "tool": "list_documents", "args": '{"eco": "D16"}', "output": "hits"}]


def test_api_errors_are_raised(monkeypatch):
    monkeypatch.setattr(systems, "claude", _fake_claude(
        {"type": "result", "subtype": "success", "is_error": True, "result": "usage limit"}))
    with pytest.raises(RuntimeError, match="usage limit"):
        systems.bare("q")


def test_sources_of_reference_answers_exist(kb):
    for q in json.loads((Path(__file__).parents[1] / "questions.json").read_text()):
        assert all(d in kb.docs for d in q["source_docs"])
