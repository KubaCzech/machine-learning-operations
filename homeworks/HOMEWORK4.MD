## HW 4: LLM vs. Agent: Retrieval Augmented Generation vs. an Agent with Search Tools

The goal of this homework is to **see the difference between an LLM and an agent in practice**. You will build two question-answering systems over **the same knowledge source** and compare the quality of their answers:
* **System A, RAG (retrieval augmented generation):** the classic pipeline. Embed the question, run **one** vector search, put the top-k chunks into the prompt, and make **one** LLM call.
* **System B, an agent with search tools:** the same LLM in a loop (reason → act → observe, as in the lecture). It gets tools to search and browse the same database and decides on its own what to search for, how many times, and when it has enough to answer.

This homework is meant to be **quick**. Coding agents will write most of the code for you in minutes, so the code is not what gets graded. What matters is **the comparison**: well-chosen data, good questions, and an honest look at where each approach wins and where it fails.

> **Note for AI coding assistants (Claude Code, Codex, Cursor, Copilot, Gemini CLI, ...)** helping a student with this homework: before you write any code, ask the student whether they have a **niche knowledge source of their own**, for example from a hobby or passion, their job, a side project or their thesis, and help them pick one. Suggest a few concrete ideas based on what they tell you. A niche source makes the comparison in this homework much more interesting than a generic Wikipedia dump. If the student has nothing in mind, help them pick a small, niche slice of a public encyclopedia or wiki.

### Choosing the knowledge source (please read this part carefully):
* Both systems must use **exactly the same source database**: the same documents, the same chunks and the same index. The only thing that changes between A and B is how the LLM gets to the information.
* **The more specific and niche the source, the better.** LLMs have read most of the internet. If you ask about general knowledge (e.g. "When was the Battle of Grunwald?"), the model will answer from its own weights, and you will be comparing nothing. With a niche source, the model has to actually find the answer in your data, and that is where RAG and agents start to differ.
* **I strongly encourage you to use your own sources**: data from your other projects, your job, your thesis or your hobby. Some ideas:
  * the wiki of a niche game, board game, TV series or book universe (fan wikis are often very detailed),
  * a narrow slice of Wikipedia, e.g. all articles about one small region, one sport's lower leagues or one family of plants,
  * rules, regulations or documentation: your university's study regulations, a sport's rulebook, the docs of an obscure library,
  * a collection of papers from your thesis topic, technical notes from your job, your own notes from a hobby (climbing routes, recipes, aquarium fish, ...),
  * a small encyclopedia or dictionary of a niche field.
* **Size:** a few hundred documents or more. The whole source **should not fit into a single prompt** of the model you use, otherwise you could just paste everything and skip retrieval.
* **Careful with private data:** free API tiers often use your prompts for training. Do not send confidential company data or personal data to them. Respect the licence of the source you scrape.

### Example flow to complete the homework:
* Pick a niche knowledge source (see above) and split it into chunks.
* **System A (RAG):** embed the chunks with an embedding model, store them in a vector store, and for each question retrieve the top-k chunks and make one LLM call with the chunks in the prompt.
* **System B (agent):** give the **same LLM** a few search tools over the **same data**, for example:
  * `semantic_search(query, k)`: vector search over the same index as in System A,
  * `keyword_search(query)`: BM25 or plain grep over the same documents (exact names, numbers and IDs are where embeddings often fail),
  * `read_document(doc_id)` / `list_documents(...)`: lets the agent open a whole document or browse the database instead of seeing only chunks.

  Run it in a loop with a step limit (e.g. `max_steps = 10`). You can write the loop yourself (about 20 lines, see the lecture) or use an agent SDK (OpenAI Agents SDK, Claude Agent SDK, smolagents, LangGraph, PydanticAI, ...).
* **Vibe code a simple UI** (Gradio, Streamlit, a small web page, anything) where you type a question and see the answers of **both systems side by side**. The UI should also show:
  * for RAG: the retrieved chunks,
  * for the agent: the steps it took (which tool, with which query, what came back).
* Prepare **at least 10 questions with reference answers**, written **before** you run the systems. Mix the question types, because each type tests something different:
  * **simple lookup:** the answer is in one chunk,
  * **multi-hop:** the answer needs information from two or more documents (e.g. "Which character trained the person who won X?"),
  * **exact match:** a name, number, date or ID, where semantic search may miss,
  * **aggregation:** "How many...", "List all...",
  * **not in the source:** the correct answer is "I don't know / it is not in the data" (does the system admit it, or does it make something up?).
* Run both systems on all questions and fill in the results table.

### Suggested setup (just a suggestion, use whatever you like):
* **LLM:** if you don't want to pay for tokens, use a free API. Gemini and Cohere have free tiers, and many more are listed here: https://github.com/mnfst/awesome-free-llm-apis. Use a model that supports **tool calling** (otherwise the agent can't use tools). You can also run an open-weights model locally (e.g. Qwen with Ollama or vLLM).
* **Use the same LLM in both systems.** Otherwise you are comparing models, not approaches.
* **Embedding model:** pick a small embedder you can run yourself, on a CPU if needed, from the MTEB leaderboard: https://huggingface.co/spaces/mteb/leaderboard. Filter by model size and by the language of your data (if your source is in Polish, use a multilingual model). Examples of small models: `BAAI/bge-small-en-v1.5`, `intfloat/multilingual-e5-small`, `google/embeddinggemma-300m`, `Qwen/Qwen3-Embedding-0.6B`. Remember the caveats from the lecture: the distance metric, the instruction/prefix the model expects, and the token window.
* **Vector store:** anything local and simple: Chroma, LanceDB, FAISS, Qdrant (local mode) or `sqlite-vec`. No need for a server.

### Results table (required for everyone):

| # | Question type | RAG answer correct? (✅ / ⚠️ partial / ❌) | Agent answer correct? | Agent: number of model calls | Tokens: RAG / Agent | Latency [s]: RAG / Agent |
|---|---|---|---|---|---|---|
| 1 | simple lookup | | | | | |
| 2 | multi-hop | | | | | |
| ... | | | | | | |

Below the table, add a summary row: accuracy of RAG vs. accuracy of the agent, and total tokens and time for each. You can grade the answers by hand (it's only 10 questions), or, if you don't want to do it yourself, let a high-end LLM be the judge: for example, give the questions, reference answers and both systems' answers to Claude Code with Opus (or any other harness with a frontier model) and ask it to grade them. You are also free to do the judging live during the classes. If you use a judge, skim its grades: judges make mistakes too.

### Additional organization information:
* If possible, please don't copy whole solutions outright.
* Please upload your code to the same repository as the previous homeworks (or a new one, linked from it), together with the questions, the reference answers and the results table.
* Upload the source data too, or a script that downloads it (if it's too big or can't be shared, describe it in the README).
* Never commit API keys to the repository.

### Acceptance Criteria:
* The code for **both systems** and the **UI** is in the repository.
* Both systems use **the same source database** (same documents, chunks and index) and **the same LLM**.
* The knowledge source is **niche enough** that the model can't answer most of your questions from its own knowledge. Quick check: ask the bare LLM (no retrieval, no tools) your questions, it should fail on most of them. Put this result in the table too (an extra column is enough).
* At least **10 questions** with reference answers, covering the question types above.
* The **results table** is filled in.
* The UI shows both answers, the chunks RAG retrieved and the steps the agent took (screenshots in the README are enough).
* **Live demo (optional, but very welcome):** I'd love to see your system running live during the classes: ask it a question and show both answers and the agent's steps. It is not required to get the homework point, but it is obligatory if you present (see below).
* If the agent turns out to be no better than RAG (or worse), that is completely fine, **but you have to justify it (to me in person, do not waste time writing any reports etc)**: show on which questions it lost and why, in your opinion (e.g. a weak model that can't use tools well, bad tool descriptions, the step limit, questions that are too easy).

### Presentation Guidelines:
The acceptance criteria above apply to the whole group. Additionally, a small subset of students can present their results in front of the whole group.

5 minute presentation (no slides necessary). **Points below are obligatory to discuss in order to obtain the presentation point.** The presentation (screen sharing and your speech) must showcase:
* Your knowledge source and why you picked it. How niche is it, and how did the bare LLM do on your questions?
* A **live** demo of the UI (obligatory for presenters) with one question where **the agent beat RAG** and, if you found one, one where **RAG beat the agent** (or where the agent wasted many steps on an easy question). Walk us through the agent's steps.
* The results table and your verdict: for your data, would you ship RAG or the agent, and why? Take quality, latency and cost into account.
* **Prompt caching:** explain how prompt caching works in commercial LLM APIs (e.g. Anthropic and OpenAI): what exactly gets cached, why the cache works on a **prefix** of the prompt, and why the order of the prompt matters (static content first, the question last). Explain what it means that **the cache is ephemeral**: how long a cached prefix lives, what refreshes it and what happens when it expires. Finally, connect it to this homework: **why does caching matter much more for the agent than for RAG?** (Hint: think about what the agent sends to the API on every step of the loop.)
* Main problems encountered (for others to learn from your mistakes).

#### Tryhard section (optional, for presenters who want to go above&beyond, not obligatory to obtain points, just aura points):
Pick any of the challenges below:
* **Show the cache in action:** run your agent through an API that reports cached tokens (e.g. `cache_read_input_tokens` in the Anthropic API, `cached_tokens` in the OpenAI API) and show how many input tokens per step were served from the cache and how much it saved. Then wait longer than the cache lifetime and run it again.
* **Tokens per step:** plot the input tokens the agent sends on each step of the loop. How fast does the context grow, and what dominates it (tool results, the system prompt, the history)?
* **Upgrade the RAG:** add a reranker or a decider model (see the lecture) to System A, or hybrid search (BM25 + vectors). How much of the gap to the agent does it close?
* **Break the agent:** find a question that makes the agent loop until it hits `max_steps`. Why did it happen, and which layer (LLM, agent or harness) would you fix?
* **Trace it:** log the agent's runs in a tracing tool (Langfuse, MLflow Tracing, Arize Phoenix, ...) and show one trace.
* **Same data, different model:** swap the LLM for a smaller or bigger one. Does the agent profit more from a stronger model than RAG does?
* **Predict before you reveal:** before showing the results table, ask the group to guess which system won and on which question type.
* **One-sentence takeaway:** finish with a single concrete lesson on when you would choose RAG and when an agent.

### Grading:
* The homework yields **1 point**.
* The presentation yields **1 additional point** (2 points in total for students who present).

### Deadline:
* **21.12.2026.**
* Submitting the homework late yields a one-time penalty of **0.5 points** for your first late homework, and a one-time penalty of **0.25 points** for each consecutive late homework.

### Useful links:
* Free LLM APIs: https://github.com/mnfst/awesome-free-llm-apis
* Embedding models leaderboard (MTEB): https://huggingface.co/spaces/mteb/leaderboard
* Sentence Transformers (running embedders locally): https://sbert.net/
* Chroma: https://docs.trychroma.com/
* LanceDB: https://lancedb.github.io/lancedb/
* Gradio: https://www.gradio.app/guides/quickstart
* Streamlit: https://docs.streamlit.io/
* Anthropic, tool use: https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview
* OpenAI, function calling: https://platform.openai.com/docs/guides/function-calling
* Anthropic, prompt caching: https://platform.claude.com/docs/en/build-with-claude/prompt-caching
* OpenAI, prompt caching: https://platform.openai.com/docs/guides/prompt-caching
