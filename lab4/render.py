"""HTML for the two result panels."""
import base64
import json
import re
from functools import lru_cache
from html import escape

import chess
import chess.svg
from markdown_it import MarkdownIt

MARKDOWN = MarkdownIt("commonmark", {"html": False, "breaks": True}).enable("table")
BOARD_COLORS = {"square light": "#eceedd", "square dark": "#7d9f78",
                "square light lastmove": "#dfe08f", "square dark lastmove": "#b3bd58"}
TOOLS = {"semantic_search": "Semantic search", "keyword_search": "Keyword search",
         "read_document": "Read document", "list_documents": "List documents"}


@lru_cache(2000)
def board(moves: str) -> str:
    """<img> of the position after these moves, or '' if they cannot be played."""
    position = chess.Board()
    try:
        for san in re.sub(r"\d+\.+", " ", moves).split():
            position.push_san(san)
    except ValueError:
        return ""
    svg = chess.svg.board(position, coordinates=False, colors=BOARD_COLORS,
                          lastmove=position.peek() if position.move_stack else None)
    return f'<img class="board" alt="Board after {escape(moves)}" src="data:image/svg+xml;base64,{base64.b64encode(svg.encode()).decode()}">'


def _header(line: str) -> dict:
    """'Moves: 1. e4 | Opening: X | ECO: B00' -> {'Moves': '1. e4', ...}"""
    return dict(part.split(": ", 1) for part in line.split(" | ") if ": " in part)


def _title(h: dict, body: str = "") -> str:
    """Opening name; else the page's own heading ('3...h5 · Wagenbach Defense'); else the last move."""
    name = h.get("Opening") or h.get("Page")
    if name:
        return name
    heading = re.match(r"\s*#+\s*(.+)", body)
    if heading and re.search(r"(?i)defen[cs]e|gambit|variation|attack|opening|game|system|line", heading[1]):
        return heading[1].split(" · ")[-1].strip()
    last = re.search(r"(\d+)\. (\S+)(?: (\S+))?$", h.get("Moves", ""))
    if not last:
        return "Untitled position"
    return f"Position after {last[1]}...{last[3]}" if last[3] else f"Position after {last[1]}. {last[2]}"


def _prose(text: str) -> str:
    """Wikibook text: headings bold, line breaks kept."""
    lines = []
    for line in re.sub(r"(?m)^(#.*)\n+", r"\1\n", text).strip().split("\n"):
        heading = re.match(r"#+\s*(.*)", line)
        lines.append(f"<b>{escape(heading[1])}</b>" if heading else escape(line))
    return "\n".join(lines)


def _source(text: str, note: str = "") -> str:
    first, _, body = text.partition("\n")
    h = _header(first)
    title = _title(h, body)
    moves = h.get("Moves", "")
    meta = "".join(f"<span>{escape(x)}</span>" for x in (h.get("ECO") and f"ECO {h['ECO']}", note) if x)
    line = f'<div class="moves">{escape(moves)}</div>' if moves else ""
    body = re.sub(r"^\s*#+[^\n]*" + re.escape(title) + r"\s*(?:\n|$)", "", body)  # do not repeat the title
    if len(body) > 150 or body.strip().count("\n") > 2:
        passage = f'<details class="passage"><summary><span class="clamp">{_prose(body)}</span></summary></details>'
    else:
        passage = f'<div class="passage clamp">{_prose(body)}</div>' if body.strip() else ""
    return (f'<article class="source">{board(moves) if moves else ""}<div class="source-text">'
            f'<div class="source-head"><strong>{escape(title)}</strong><span class="meta">{meta}</span></div>{line}'
            f"{passage}</div></article>")


def _split_chunks(output: str) -> list[tuple[str, str]]:
    """Undo systems.format_chunks: [(chunk_id, text), ...]"""
    found = [re.match(r"\[(d\d+#\d+)\] (.*)", c, re.S) for c in output.split("\n\n---\n\n")]
    return [(m[1], m[2]) for m in found if m]


def _tool_call(s: dict) -> str:
    try:
        args = json.loads(s["args"])
    except ValueError:
        args = {}
    chunks = _split_chunks(s["output"]) if s["tool"].endswith("search") else []
    if chunks:
        names = list(dict.fromkeys(_title(_header(t.split("\n")[0]), t.partition("\n")[2]) for _, t in chunks))
        summary = f"{len(chunks)} passages: {', '.join(names)}"
        body = "".join(_source(t, cid) for cid, t in chunks)
    else:
        lines = s["output"].split("\n")
        summary = (_title(_header(lines[0])) if s["tool"] == "read_document" and ": " in lines[0] else lines[0])[:160]
        shown = s["output"] if len(s["output"]) <= 6000 else s["output"][:6000] + "\n(shortened here, the agent saw all of it)"
        body = f'<div class="raw">{_prose(shown)}</div>'
    query = args.pop("query", None) or ", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in args.items())
    return (f'<div class="call"><div class="call-head"><span class="tool">{escape(TOOLS.get(s["tool"], s["tool"]))}</span>'
            f'<q>{escape(str(query))}</q></div>'
            f'<details class="found"><summary>{escape(summary)}</summary><div>{body}</div></details></div>')


def steps(items: list[dict], done: bool) -> str:
    out = ""
    for n in sorted({s["step"] for s in items}):
        calls = "".join(_tool_call(s) for s in items if s["step"] == n)
        out += f'<li><span class="dot">{n}</span>{calls}</li>'
    if done:
        last = max((s["step"] for s in items), default=0) + 1
        out += f'<li class="end"><span class="dot">{last}</span><div class="call">Wrote the answer</div></li>'
    return f'<ol class="steps">{out}</ol>'


def _figures(r: dict | None) -> str:
    values = (f"{r['calls']}", f"{r['tokens']:,}", f"{r['latency']:.1f} s") if r else ("–",) * 3
    labels = ("model call" if r and r["calls"] == 1 else "model calls", "tokens", "time")
    return '<dl class="figures">' + "".join(f"<div><dd>{v}</dd><dt>{k}</dt></div>" for v, k in zip(values, labels)) + "</dl>"


def panel(side: str, *, status="", error="", result=None, evidence="", evidence_title="") -> str:
    """side: 'rag' or 'agent'."""
    name, how, piece = {
        "rag": ("RAG", "One search, top 5 passages, one model call", "♙"),
        "agent": ("Agent", "Searches in a loop until it has enough, at most 10 model calls", "♟"),
    }[side]
    if error:
        answer = f'<p class="error" role="alert">{escape(error)}</p>'
    elif result:
        answer = MARKDOWN.render(result["answer"])
    elif status:
        answer = f'<p class="working" role="status">{escape(status)}</p>'
    else:
        answer = '<p class="idle">Ask a question to see the answer here.</p>'
    proof = f'<section class="evidence"><h3>{evidence_title}</h3>{evidence}</section>' if evidence else ""
    return (f'<div class="panel {side}"><header><span class="piece" aria-hidden="true">{piece}</span>'
            f'<div><h2>{name}</h2><p>{how}</p></div></header>{_figures(result)}'
            f'<div class="answer">{answer}</div>{proof}</div>')


def rag_panel(**state) -> str:
    r = state.get("result")
    if r:
        state |= {"evidence_title": "What the search returned",
                  "evidence": "".join(_source(c["text"], f"similarity {c['score']:.2f}") for c in r["chunks"])}
    return panel("rag", **state)


def agent_panel(items=(), **state) -> str:
    done = bool(state.get("result")) and not state["result"]["hit_limit"]
    if items or done:
        state |= {"evidence_title": "What the agent did", "evidence": steps(list(items), done)}
    return panel("agent", **state)
