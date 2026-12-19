"""Bare LLM, System A (RAG) and System B (agent). Same model, same knowledge base.

The model runs through the Claude Code CLI (`claude -p`) with every built-in tool switched off, so it has no web,
no files and no shell. The agent's only tools are the four search tools below, served from this process over MCP.
"""
import json
import logging
import os
import socket
import subprocess
import tempfile
import threading
import time
from functools import lru_cache

import uvicorn
from mcp.server.fastmcp import FastMCP

from kb import KnowledgeBase

MODEL = os.getenv("LLM_MODEL") or "claude-haiku-5-5"
TOP_K = 5
MAX_STEPS = 10  # model calls per question
TIMEOUT = 300

STYLE = ("Answer in at most a few sentences, or a list if the question asks for one. "
         "Give concrete names, dates and moves.")
BARE_PROMPT = f"You answer questions about chess openings. {STYLE} If you do not know, say so."
RAG_PROMPT = f"""You answer questions about chess openings using ONLY the excerpts you are given. They come from the \
wikibook "Chess Opening Theory". {STYLE}
If the excerpts do not contain the answer, say that it is not in the data. Never fill gaps from memory."""
AGENT_PROMPT = f"""You answer questions about chess openings using ONLY the wikibook "Chess Opening Theory", which you \
reach through tools. Each document covers one position, identified by its move sequence.

How to work:
- Search before answering. For names, games, dates and exact moves start with keyword_search; for ideas use semantic_search.
- Questions often need facts from several documents: find the first fact, then search for the next one.
- For "how many" or "list all" questions use list_documents, and several searches with different wording.
- If one search fails, rephrase or switch tool. Open a document with read_document if a chunk looks cut off.
- You have at most {MAX_STEPS} steps, the last one being your answer. Stop as soon as you have enough evidence.

{STYLE} If the data does not contain the answer after a real search, say that it is not in the data. \
Never fill gaps from memory."""


def format_chunks(chunks):
    return "\n\n---\n\n".join(f"[{c['chunk_id']}] {c['text']}" for c in chunks) or "No results."


def build_tools(kb: KnowledgeBase, **settings) -> FastMCP:
    server = FastMCP("kb", stateless_http=True, log_level="ERROR", **settings)

    @server.tool(structured_output=False)
    def semantic_search(query: str, k: int = 5) -> str:
        """Vector search over text chunks. Good for ideas and paraphrases, weak for exact names. k: 1-10 chunks."""
        return format_chunks(kb.semantic_search(query, k))

    @server.tool(structured_output=False)
    def keyword_search(query: str, k: int = 5) -> str:
        """BM25 search over the same chunks. Good for exact names, players, years, ECO codes and moves.
        query: a few distinctive words. k: 1-10 chunks."""
        return format_chunks(kb.keyword_search(query, k))

    @server.tool(structured_output=False)
    def read_document(doc_id: str, page: int = 1) -> str:
        """Read a whole document, e.g. doc_id 'd0123'. Long ones come in pages."""
        return kb.read_document(doc_id, page)

    @server.tool(structured_output=False)
    def list_documents(text: str = "", moves_prefix: str = "", eco: str = "") -> str:
        """Count and list documents by their header (moves, opening name, aliases, ECO, parent opening).
        Filters are combined with AND, give at least one. text: substring of the header, e.g. 'gambit'.
        moves_prefix: only positions starting with these moves, e.g. '1. e4 c6'. eco: e.g. 'B01'."""
        return kb.list_documents(text, moves_prefix, eco)

    return server


@lru_cache
def tool_server(kb: KnowledgeBase) -> str:
    """Start the tool server once, on a free local port. Returns the CLI's --mcp-config value."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    logging.getLogger("mcp").setLevel(logging.ERROR)
    app = build_tools(kb, host="127.0.0.1", port=port).streamable_http_app()
    server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
    threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True).start()
    while not server.started:
        time.sleep(0.05)
    return json.dumps({"mcpServers": {"kb": {"type": "http", "url": f"http://127.0.0.1:{port}/mcp"}}})


def claude(system_prompt, prompt, mcp_config=None):
    """Run the CLI in an empty directory and yield its JSON events."""
    cmd = ["claude", "-p", "--model", MODEL, "--system-prompt", system_prompt,
           "--tools", "", "--strict-mcp-config", "--setting-sources", "", "--disable-slash-commands",
           "--no-session-persistence", "--output-format", "stream-json", "--verbose"]
    if mcp_config:
        cmd += ["--mcp-config", mcp_config, "--allowedTools", "mcp__kb", "--max-turns", str(MAX_STEPS)]
    with tempfile.TemporaryDirectory() as empty, tempfile.TemporaryFile("w+") as err:
        p = subprocess.Popen(cmd, cwd=empty, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True)
        timer = threading.Timer(TIMEOUT, p.kill)
        timer.start()
        try:
            p.stdin.write(prompt)
            p.stdin.close()
            finished = False
            for line in p.stdout:
                event = json.loads(line)
                if event["type"] == "system" and event.get("subtype") == "init":
                    foreign = [t for t in event["tools"] if not t.startswith("mcp__kb__")]
                    if foreign or len(event["tools"]) != (4 if mcp_config else 0):
                        raise RuntimeError(f"Model is not isolated, it was given: {event['tools']}")
                finished |= event["type"] == "result"
                yield event
            if not finished:
                err.seek(0)
                raise RuntimeError(f"claude stopped without a result: {err.read()[-500:]}")
        finally:
            timer.cancel()
            p.kill()
            p.wait()


def run_model(system_prompt, prompt, mcp_config=None):
    """Yield ("step", ...) for every tool call, then ("final", ...) with the answer and the usage."""
    inputs, steps, pending = {}, [], {}  # inputs: one entry per model call
    for e in claude(system_prompt, prompt, mcp_config):
        if e["type"] == "assistant":
            m = e["message"]
            u = m["usage"]
            cached = u.get("cache_read_input_tokens", 0)
            inputs[m["id"]] = {"input": u["input_tokens"] + u.get("cache_creation_input_tokens", 0) + cached,
                               "cached": cached}
            for block in m["content"]:
                if block["type"] == "tool_use":
                    pending[block["id"]] = {"step": len(inputs), "tool": block["name"].removeprefix("mcp__kb__"),
                                            "args": json.dumps(block["input"], ensure_ascii=False)}
        elif e["type"] == "user" and isinstance(e["message"]["content"], list):
            for block in e["message"]["content"]:
                if block["type"] == "tool_result" and block["tool_use_id"] in pending:
                    c = block["content"]
                    text = c if isinstance(c, str) else "\n".join(x.get("text", "") for x in c)
                    steps.append({**pending.pop(block["tool_use_id"]), "output": text})
                    yield "step", steps[-1]
        elif e["type"] == "result":
            hit_limit = e["subtype"] == "error_max_turns"
            if e.get("is_error") and not hit_limit:
                raise RuntimeError(e.get("result") or e["subtype"])
            u = e["usage"]
            yield "final", {
                "answer": "No answer: step limit reached." if hit_limit else e["result"].strip(),
                "calls": len(inputs), "hit_limit": hit_limit, "latency": e["duration_ms"] / 1000,
                "tokens": u["input_tokens"] + u["cache_creation_input_tokens"] + u["cache_read_input_tokens"]
                + u["output_tokens"],
                "cached_tokens": u["cache_read_input_tokens"], "output_tokens": u["output_tokens"],
                "cost_usd": e["total_cost_usd"], "per_call": list(inputs.values()), "steps": steps}


def _final(events):
    return [value for kind, value in events if kind == "final"][-1]


def bare(question):
    return _final(run_model(BARE_PROMPT, question))


def rag(kb: KnowledgeBase, question):
    start = time.perf_counter()
    chunks = kb.semantic_search(question, TOP_K)
    search_time = time.perf_counter() - start
    out = _final(run_model(RAG_PROMPT, f"Excerpts:\n\n{format_chunks(chunks)}\n\nQuestion: {question}"))
    return {**out, "latency": out["latency"] + search_time, "chunks": chunks}


def agent_steps(kb: KnowledgeBase, question):
    yield from run_model(AGENT_PROMPT, question, tool_server(kb))


def agent(kb: KnowledgeBase, question):
    return _final(agent_steps(kb, question))
