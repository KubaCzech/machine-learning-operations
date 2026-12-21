# HW4: RAG vs. an agent with search tools

Task: [`homeworks/HOMEWORK4.MD`](../homeworks/HOMEWORK4.MD)

Two question-answering systems over the same source, the wikibook
[Chess Opening Theory](https://en.wikibooks.org/wiki/Chess_Opening_Theory): one page per position, about 2,700 pages.

* **System A, RAG:** embed the question, take the top 5 chunks, make one LLM call.
* **System B, agent:** the same LLM in a loop (Claude Code's, at most 10 model calls) with `semantic_search`, `keyword_search`
  (BM25), `read_document` and `list_documents`.

Both use one `KnowledgeBase` object ([kb.py](kb.py)), so documents, chunks and index are identical by construction.

**The LLM is Claude Haiku 5.5, cut off from everything else.** [systems.py](systems.py) starts `claude -p` in an empty
directory with all built-in tools off, so there is no web, file or shell access. The agent's four tools come from a local
MCP server in the same Python process. Every run checks the model's tool list and stops if anything else is on it.

## Run it

Python 3.12, no GPU needed. The model runs through [Claude Code](https://code.claude.com), so `claude` must be installed
and logged in. No API key is used.

```bash
cd lab4
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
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

| # | Question type | Bare LLM | RAG | Agent | Agent: model calls | Tokens: RAG / Agent | Latency [s]: RAG / Agent |
|---|---|---|---|---|---|---|---|
| 1 | simple lookup | ❌ | ✅ | ✅ | 2 | 2,700 / 8,130 | 1.0 / 2.2 |
| 2 | simple lookup | ❌ | ❌ | ✅ | 2 | 3,359 / 8,668 | 1.5 / 2.7 |
| 3 | simple lookup (paraphrased) | ❌ | ❌ | ✅ | 3 | 2,461 / 16,456 | 1.6 / 3.5 |
| 4 | multi-hop | ❌ | ❌ | ✅ | 3 | 2,996 / 19,198 | 3.5 / 4.2 |
| 5 | multi-hop | ❌ | ✅ | ✅ | 2 | 2,447 / 9,335 | 1.9 / 3.6 |
| 6 | multi-hop (comparison) | ❌ | ✅ | ✅ | 2 | 3,556 / 8,817 | 2.1 / 2.5 |
| 7 | exact match | ❌ | ❌ | ✅ | 2 | 2,844 / 10,753 | 1.1 / 4.9 |
| 8 | exact match | ❌ | ✅ | ⚠️ | 2 | 3,552 / 9,862 | 1.8 / 3.3 |
| 9 | aggregation | ❌ | ❌ | ✅ | 3 | 2,936 / 28,565 | 3.9 / 5.7 |
| 10 | aggregation | ❌ | ⚠️ | ✅ | 3 | 3,072 / 18,468 | 2.2 / 3.6 |
| 11 | not in the source | ✅ | ✅ | ✅ | 3 | 4,376 / 19,822 | 1.3 / 3.6 |
| 12 | not in the source (false premise) | ✅ | ✅ | ✅ | 5 | 2,320 / 36,045 | 1.3 / 6.1 |
| | **Total** (⚠️ = 0.5) | **2/12** | **6.5/12** | **11.5/12** | **32** | **36,619 / 194,119** | **23 / 46** |

Bare LLM = the same model without retrieval or tools: 2/12, and both points are for admitting it does not know.
Full answers, retrieved chunks and agent steps are in [results/results.json](results/results.json). Grades were given by
Claude Opus 5.5 against the reference answers, with reasons in [results/grades.json](results/grades.json). This is one
run; answers vary a little between runs.

* **Agent wins (2, 3, 4, 7, 9, 10):** exact names that embeddings miss, a second search after the first one, and listing.
* **RAG wins (8):** both found the novelty, but the agent garbled the moves leading to it.
* **Wasted effort (12):** 5 model calls to confirm that a made-up gambit is not there. RAG said so in one.
* **Cost:** the agent used 5.3x the tokens and 2x the time. At list prices the 12 questions cost $0.022 against $0.008,
  only 2.7x, because 53% of the agent's input tokens were read from the prompt cache. RAG had no cache hits.

Token counts include about 600 tokens per call that Claude Code adds itself. Latency leaves out the CLI's start-up time.

### Answers and why they were right or wrong

Shortened from the graded run. ✅ right, ⚠️ partly right, ❌ wrong.

| # | Question (short) | RAG answer | Why | Agent answer | Why |
|---|---|---|---|---|---|
| 1 | Who first played the Haggis gambit, against whom, where? | ✅ Johnston v Hosmer, 2nd American Chess Congress, 1871 | The right passage was the top hit | ✅ Same | Found by name |
| 2 | Why is it called the Omega gambit? | ❌ "Not covered" | Search returned other gambits, not the Omega page | ✅ Clyde Nakamura, after the film *The Omega Man* | Searched for the exact name |
| 3 | Which Sicilian line came from an Afghan jail? | ❌ "Not in the excerpts" | The page was not in the top 5; it says "prison", not "jail" | ✅ Jalalabad variation, Sam Sloan | Reworded to "prison" and searched again |
| 4 | Which Ruy Lopez line is named after a player at the Haggis gambit event? | ❌ Could not identify the event | Needs two linked searches, and RAG gets one | ✅ Mackenzie variation, 5. d4 | Found the event, then searched for it |
| 5 | Budapest player's Caro-Kann line: who first played g3 and Bg2? | ✅ Wolf v Winter, 1930 | Found the Caro-Kann page directly, but could not confirm the Budapest link | ✅ Same, and named Breyer | Confirmed both halves |
| 6 | Nimzowitsch attack or Lasker's 6...Na6: which came first? | ✅ Nimzowitsch, 1922 v Hakansson; Lasker, 1925 v Verlinsky | The question names both lines, so one search found both | ✅ Same | One search for each |
| 7 | Where is Egli - Bauer, 1931 cited? | ❌ "Not mentioned" | Vector search missed the rare names | ✅ Budapest Gambit, 4. e4 | Keyword search matched the names |
| 8 | What was Blatny's novelty in Prague 1996? | ✅ 15...Ba6 | The passage was the second hit, and RAG quoted it correctly | ⚠️ 15...Ba6, but with wrong moves before it | Left out both castling moves, so its numbering was off by one |
| 9 | List the Caro-Kann gambits with their own page | ❌ Martian, plus the Exchange Variation | 1 of 4, plus one that is not a gambit page; 5 chunks cannot cover a full list | ✅ Schaeffer, Dinic, Von Hennig, Martian | Used `list_documents` |
| 10 | Which pages mention Saumchurn Guttack? | ⚠️ King's Indian only | 1 of 2, and it warned there might be more | ✅ King's Indian and Accelerated Dragon | Keyword search found both |
| 11 | How much prize money did Mackenzie win? | ✅ "Not in the data" | Did not guess | ✅ Same | Checked several searches first |
| 12 | Who introduced the Zakopane Gambit? (made up) | ✅ "Not mentioned" | Correct in one call | ✅ Same | Correct, but took 5 calls and 36,045 tokens |

RAG's five wrong answers and its partial one all came from retrieval: the passages it needed were not in the top 5. It usually
said so; only in question 9 did it give a wrong answer. The agent's one slip was the opposite: it had the right passage but
added extra moves and got them wrong.

Two grades are debatable: RAG on 5 (right names and year, but it never confirmed the player was Breyer) and the agent on 8 (the
novelty itself is right).

## UI

**Question 4, the agent beats RAG:**

![Multi-hop question](screenshots/multi_hop.png)

**Question 8, RAG beats the agent:** in this separate run the agent leaves out the castling moves again.

![Exact-match question](screenshots/exact_match.png)
