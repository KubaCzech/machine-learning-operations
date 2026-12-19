"""Run from lab4/ after build_index.py:  python -m pytest -q"""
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


def test_bad_tool_calls_become_messages_not_crashes(kb):
    assert "No document" in systems.run_tool(kb, "read_document", '{"doc_id": "x"}')
    for name, args in (("read_document", "{}"), ("keyword_search", "not json"), ("keyword_search", "[1]")):
        assert "Bad tool call" in systems.run_tool(kb, name, args)
    assert "Unknown tool" in systems.run_tool(kb, "rm", "{}")


def test_agent_stops_at_step_limit(kb, monkeypatch):
    from types import SimpleNamespace as NS
    seen = []

    def fake_chat(messages, **kw):
        seen.append(kw["tool_choice"])
        use = {"input": 1, "output": 1, "cached": 0, "latency": 0.0}
        if kw["tool_choice"] == "none":
            return NS(content="gave up", tool_calls=None), use
        call = NS(id="1", function=NS(name="list_documents", arguments=json.dumps({"eco": "D16"})))
        return NS(content="", tool_calls=[call]), use

    monkeypatch.setattr(systems, "chat", fake_chat)
    r = systems.agent(kb, "loop forever")
    assert r["hit_limit"] and r["calls"] == systems.MAX_STEPS and r["answer"] == "gave up"


def test_sources_of_reference_answers_exist(kb):
    for q in json.loads((Path(__file__).parents[1] / "questions.json").read_text()):
        assert all(d in kb.docs for d in q["source_docs"])
