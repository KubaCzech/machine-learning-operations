# HW4: RAG vs. an agent with search tools

Task: [`homeworks/HOMEWORK4.MD`](../homeworks/HOMEWORK4.MD)

Two question-answering systems over the same source, the wikibook
[Chess Opening Theory](https://en.wikibooks.org/wiki/Chess_Opening_Theory): one page per position, about 2,700 pages.

* **System A, RAG:** embed the question, take the top 5 chunks, make one LLM call.
* **System B, agent:** the same LLM in a hand-written loop (at most 10 steps) with `semantic_search`, `keyword_search`
  (BM25), `read_document` and `list_documents`.

Both use one `KnowledgeBase` object ([kb.py](kb.py)), so documents, chunks and index are identical by construction.

## Run it

Python 3.12, no GPU needed.

```bash
cd lab4
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # any OpenAI-compatible API with tool calling
python build_index.py       # about a minute on CPU
python app.py               # UI on http://127.0.0.1:7860
python evaluate.py          # all questions -> results/results.json, resumes if interrupted
python evaluate.py --table  # results.json + grades.json -> results/table.md
pip install pytest && python -m pytest -q
```

## Data

* `data/raw_pages.json.gz` is the wikitext downloaded by [download.py](download.py) on 2026-12-19. Text by Wikibooks
  contributors, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
* [corpus.py](corpus.py) turns it into 2,703 documents (2.4 million characters, too much for one prompt) and 4,212 chunks
  of about 1,000 characters. Board diagrams are dropped. Every chunk starts with the moves, opening name, ECO code and parent.
* Five pages about the wikibook itself (style guide, indexes) are left out.
* Embeddings: `BAAI/bge-small-en-v1.5` with its query prefix, cosine distance, stored in Chroma.

## Questions

[questions.json](questions.json) has 12 questions with reference answers and source documents: simple lookup, multi-hop,
exact match, aggregation and not in the source. They were committed before any evaluation run.

## Results

Not run to completion yet.
