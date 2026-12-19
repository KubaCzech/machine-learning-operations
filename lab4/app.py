"""Side-by-side UI. Usage: python app.py  ->  http://127.0.0.1:7860"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import gradio as gr

from systems import MODEL, KnowledgeBase, agent_steps, rag

kb = KnowledgeBase()
pool = ThreadPoolExecutor(8)
CSS = "pre, pre code { white-space: pre-wrap !important; overflow-wrap: anywhere; }"
QUESTIONS = [q["question"] for q in json.loads((Path(__file__).parent / "questions.json").read_text())]


def stats(r):
    return f"**{r['calls']}** model call(s) · **{r['tokens']:,}** tokens · **{r['latency']:.1f} s**"


def block(text, limit=2500):
    text = text if len(text) <= limit else text[:limit] + "\n[... cut in the UI only]"
    return "~~~~text\n" + text.replace("~~~~", "") + "\n~~~~"


def show_chunks(chunks):
    return "\n\n".join(f"**{i}. `{c['chunk_id']}`** · similarity {c['score']}\n\n{block(c['text'])}"
                       for i, c in enumerate(chunks, 1))


def show_steps(steps):
    return "\n\n".join(
        f"**Step {s['step']}: `{s['tool']}`** `{s['args']}`\n\n"
        + (f"> {' '.join(s['thought'].split())[:400]}\n\n" if s["thought"] else "")
        + f"<details><summary>What came back ({len(s['output']):,} characters)</summary>\n\n{block(s['output'])}\n\n</details>"
        for s in steps)


def ask(question):
    question = (question or "").strip()
    if not question:
        raise gr.Error("Type a question first.")
    out = ["_Searching..._", "", "", "_Thinking..._", "", ""]
    yield out
    rag_job = pool.submit(rag, kb, question)
    rag_shown, steps = False, []

    def fill_rag():
        try:
            r = rag_job.result()
            out[0:3] = [r["answer"], stats(r), show_chunks(r["chunks"])]
        except Exception as e:
            out[0] = f"RAG failed: {e}"

    try:
        for kind, value in agent_steps(kb, question):
            if kind == "step":
                steps.append(value)
                out[5] = show_steps(steps)
            else:
                out[3:5] = [value["answer"], stats(value)]
                out[5] = show_steps(steps) or "_The agent used no tools._"
            if not rag_shown and rag_job.done():
                fill_rag()
                rag_shown = True
            yield out
    except Exception as e:
        out[3] = f"Agent failed: {e}"
    if not rag_shown:
        fill_rag()
    yield out


with gr.Blocks(title="RAG vs. agent: chess openings") as demo:
    gr.Markdown(f"# RAG vs. agent: chess openings\nSame model (`{MODEL}`), same {len(kb.docs):,} wikibook pages, "
                f"same {len(kb.chunks):,} chunks and index.")
    with gr.Row():
        box = gr.Textbox(label="Question", scale=5, autofocus=True)
        button = gr.Button("Ask both", variant="primary", scale=1)
    gr.Examples(QUESTIONS, box, label="Evaluation questions", examples_per_page=6)
    with gr.Row():
        with gr.Column():
            gr.Markdown("## System A: RAG")
            rag_answer, rag_stats = gr.Markdown(), gr.Markdown()
            with gr.Accordion("Retrieved chunks", open=True):
                rag_chunks = gr.Markdown()
        with gr.Column():
            gr.Markdown("## System B: agent")
            agent_answer, agent_stats = gr.Markdown(), gr.Markdown()
            with gr.Accordion("Agent steps", open=True):
                agent_trace = gr.Markdown()
    outputs = [rag_answer, rag_stats, rag_chunks, agent_answer, agent_stats, agent_trace]
    button.click(ask, box, outputs)
    box.submit(ask, box, outputs)

if __name__ == "__main__":
    demo.launch(css=CSS)
