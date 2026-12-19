"""Side-by-side UI. Usage: python app.py  ->  http://127.0.0.1:7860"""
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
from pathlib import Path

import gradio as gr

from render import agent_panel, rag_panel
from systems import KnowledgeBase, agent_steps, rag

ROOT = Path(__file__).parent
kb = KnowledgeBase()
pool = ThreadPoolExecutor(8)
QUESTIONS = json.loads((ROOT / "questions.json").read_text())
CSS = (ROOT / "style.css").read_text()
THEME = gr.themes.Base(font=[gr.themes.GoogleFont("Figtree"), "system-ui", "sans-serif"])
cards = {}  # button id -> question


def ask(question, event: gr.EventData):
    """Runs both systems; yields (question box, RAG panel, agent panel)."""
    question = cards.get(getattr(event.target, "_id", None), question or "").strip()
    if not question:
        raise gr.Error("Type a question or pick one below.")
    left, right = rag_panel(status="Searching and answering"), agent_panel(status="Deciding what to search for")
    yield question, left, right
    job, waiting, steps = pool.submit(rag, kb, question), True, []

    def finish_rag():
        try:
            return rag_panel(result=job.result())
        except Exception as e:
            return rag_panel(error=f"RAG failed: {e}")

    try:
        for kind, value in agent_steps(kb, question):
            if kind == "step":
                steps.append(value)
                right = agent_panel(steps, status="Reading the results")
            else:
                right = agent_panel(steps, result=value)
            if waiting and job.done():
                left, waiting = finish_rag(), False
            yield question, left, right
    except Exception as e:
        right = agent_panel(steps, error=f"Agent failed: {e}")
    if waiting:
        left = finish_rag()
    yield question, left, right


with gr.Blocks(title="RAG vs. agent: chess openings") as demo:
    gr.HTML(f"""<div class="masthead"><h1>RAG vs. agent on chess openings</h1>
        <p>Claude Haiku answers the same question twice from one wikibook: {len(kb.docs):,} positions,
        {len(kb.chunks):,} passages, no internet.</p></div>""", padding=False)
    with gr.Row(elem_classes="askbar"):
        box = gr.Textbox(show_label=False, label="Question", placeholder="Ask about an opening, a player or a game",
                         lines=1, max_lines=4, scale=1, container=False, autofocus=True)
        button = gr.Button("Ask both", variant="primary", scale=0, min_width=130)
    groups = {kind.capitalize(): list(g) for kind, g in groupby(QUESTIONS, key=lambda q: q["type"].split(" (")[0])}
    picker = gr.Radio(list(groups), value=next(iter(groups)), show_label=False, label="Question type",
                      container=False, elem_classes="kinds")
    rows = []
    for n, group in enumerate(groups.values()):
        with gr.Row(elem_classes="cards", visible=n == 0) as row:
            for q in group:
                cards[gr.Button(q["question"], elem_classes="card", min_width=240)._id] = q["question"]
        rows.append(row)
    picker.change(lambda kind: [gr.Row(visible=k == kind) for k in groups], picker, rows,
                  show_progress="hidden", queue=False)
    with gr.Row(elem_classes="results"):
        left = gr.HTML(rag_panel(), padding=False)
        right = gr.HTML(agent_panel(), padding=False)
    # one event for every trigger, so a second click is ignored while an answer is running
    gr.on([button.click, box.submit, *(demo.blocks[i].click for i in cards)], ask, box, [box, left, right],
          show_progress="hidden", trigger_mode="once")

if __name__ == "__main__":
    demo.launch(css=CSS, theme=THEME)
