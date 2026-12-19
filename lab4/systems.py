"""Bare LLM, System A (RAG) and System B (agent). Same model, same knowledge base."""
import json
import os
import re
import time

from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, OpenAI

from kb import KnowledgeBase

load_dotenv()
# Kilo Code's gateway answers its free models without any key or account.
BASE_URL = os.getenv("LLM_BASE_URL") or "https://api.kilo.ai/api/gateway"
MODEL = os.getenv("LLM_MODEL") or "nvidia/nemotron-3.5-lightning:free"
API_KEY = os.getenv("LLM_API_KEY") or "anonymous"
TOP_K = 5
MAX_STEPS = 10

client = OpenAI(base_url=BASE_URL, api_key=API_KEY, timeout=120, max_retries=0)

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
- You have at most {MAX_STEPS} steps. Stop as soon as you have enough evidence.

{STYLE} If the data does not contain the answer after a real search, say that it is not in the data. \
Never fill gaps from memory."""


def _tool(name, description, required=(), **props):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": props, "required": list(required)}}}


TOOLS = [
    _tool("semantic_search", "Vector search over text chunks. Good for ideas and paraphrases, weak for exact names.",
          ["query"], query={"type": "string"}, k={"type": "integer", "description": "chunks to return, 1-10, default 5"}),
    _tool("keyword_search", "BM25 search over the same chunks. Good for exact names, players, years, ECO codes, moves.",
          ["query"], query={"type": "string", "description": "a few distinctive words"},
          k={"type": "integer", "description": "chunks to return, 1-10, default 5"}),
    _tool("read_document", "Read a whole document (long ones come in pages).", ["doc_id"],
          doc_id={"type": "string", "description": "e.g. 'd0123'"}, page={"type": "integer", "description": "default 1"}),
    _tool("list_documents", "Count and list documents by their header (moves, opening name, aliases, ECO, parent "
          "opening). Filters are combined with AND; give at least one.",
          text={"type": "string", "description": "substring of the header, e.g. 'gambit'"},
          moves_prefix={"type": "string", "description": "only positions starting with these moves, e.g. '1. e4 c6'"},
          eco={"type": "string", "description": "e.g. 'B01'"}),
]


def format_chunks(chunks):
    return "\n\n---\n\n".join(f"[{c['chunk_id']}] {c['text']}" for c in chunks) or "No results."


def chat(messages, **kw):
    """One model call. Waits out rate limits; latency counts only the call that succeeded."""
    for attempt in range(7):
        start = time.perf_counter()
        try:
            r = client.chat.completions.create(model=MODEL, messages=messages, temperature=0, max_tokens=4000, **kw)
            if r.choices and (r.choices[0].message.content or r.choices[0].message.tool_calls):
                u = r.usage
                cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0
                return r.choices[0].message, {"input": u.prompt_tokens, "output": u.completion_tokens,
                                              "cached": cached, "latency": time.perf_counter() - start}
            error = "empty reply"
        except (APIConnectionError, APIStatusError) as e:
            status = getattr(e, "status_code", None)
            headers = e.response.headers if status else {}
            quota_gone = headers.get("x-should-retry") == "false" or float(headers.get("retry-after") or 0) > 120
            if quota_gone or (status and status not in (408, 429) and status < 500):
                raise
            error = e
        time.sleep(min(60, 3 * 2 ** attempt))
    raise RuntimeError(f"LLM call kept failing: {error}")


def _result(answer, calls, **extra):
    return {"answer": re.sub(r"(?s)<think>.*?</think>", "", answer or "").strip(), "calls": len(calls),
            "tokens": sum(c["input"] + c["output"] for c in calls),
            "latency": sum(c["latency"] for c in calls), "per_call": calls, **extra}


def bare(question):
    msg, use = chat([{"role": "system", "content": BARE_PROMPT}, {"role": "user", "content": question}])
    return _result(msg.content, [use])


def rag(kb: KnowledgeBase, question):
    start = time.perf_counter()
    chunks = kb.semantic_search(question, TOP_K)
    search_time = time.perf_counter() - start
    msg, use = chat([{"role": "system", "content": RAG_PROMPT},
                     {"role": "user", "content": f"Excerpts:\n\n{format_chunks(chunks)}\n\nQuestion: {question}"}])
    out = _result(msg.content, [use], chunks=chunks)
    out["latency"] += search_time
    return out


def run_tool(kb: KnowledgeBase, name, raw_args):
    try:
        args = json.loads(raw_args or "{}")
        if name in ("semantic_search", "keyword_search"):
            return format_chunks(getattr(kb, name)(**args))
        if name in ("read_document", "list_documents"):
            return getattr(kb, name)(**args)
        return f"Unknown tool {name!r}"
    except (TypeError, ValueError, AttributeError) as e:
        return f"Bad tool call: {e}"  # the model sees it and can correct itself


def agent_steps(kb: KnowledgeBase, question):
    """The agent loop. Yields every step as it happens, then the final result."""
    messages = [{"role": "system", "content": AGENT_PROMPT}, {"role": "user", "content": question}]
    calls, steps = [], []
    for n in range(1, MAX_STEPS + 1):
        last = n == MAX_STEPS
        if last:
            messages.append({"role": "user", "content": "Step limit reached. Answer now from what you have found."})
        msg, use = chat(messages, tools=TOOLS, tool_choice="none" if last else "auto")
        calls.append(use)
        if last or not msg.tool_calls:
            yield "final", _result(msg.content, calls, steps=steps, hit_limit=last)
            return
        messages.append({"role": "assistant", "content": msg.content or "", "tool_calls": [
            {"id": t.id, "type": "function", "function": {"name": t.function.name, "arguments": t.function.arguments}}
            for t in msg.tool_calls]})
        for t in msg.tool_calls:
            start = time.perf_counter()
            output = run_tool(kb, t.function.name, t.function.arguments)
            use["latency"] += time.perf_counter() - start
            messages.append({"role": "tool", "tool_call_id": t.id, "content": output})
            steps.append({"step": n, "tool": t.function.name, "args": t.function.arguments, "output": output,
                          "thought": (msg.content or getattr(msg, "reasoning", None) or "").strip()})
            yield "step", steps[-1]


def agent(kb: KnowledgeBase, question):
    for kind, value in agent_steps(kb, question):
        if kind == "final":
            return value
