"""The knowledge base: one set of documents, chunks and vectors, used by RAG and by the agent."""
import json
import re
from functools import lru_cache

import chromadb
from fastembed import TextEmbedding
from rank_bm25 import BM25Okapi

from corpus import DATA

COLLECTION = "openings"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge wants it on queries only
PAGE = 6000  # characters per read_document page
MAX_ROWS = 60


@lru_cache
def embedder():
    return TextEmbedding(EMBED_MODEL, threads=4)


def tokenize(text: str) -> list[str]:
    """Lowercase words and moves; '4.e4', '4. e4' and '4...e5' lose their move numbers."""
    text = re.sub(r"\b\d+\s*\.(?:\s*\.\.)?\s*(?=[a-hKQRBNO])", " ", text)
    return re.findall(r"[^\W_]+(?:[-'’][^\W_]+)*", text.lower())


def norm_moves(s: str) -> str:
    """Move sequence without numbers, so any notation style can be compared."""
    return " ".join(re.sub(r"\d+\s*\.+", " ", s).replace("+", "").split())


class KnowledgeBase:
    def __init__(self):
        self.docs = {d["doc_id"]: d for d in json.loads((DATA / "documents.json").read_text())}
        self.chunks = json.loads((DATA / "chunks.json").read_text())
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])
        self.col = chromadb.PersistentClient(path=str(DATA / "chroma")).get_collection(COLLECTION)

    def semantic_search(self, query: str, k: int = 5) -> list[dict]:
        vec = next(iter(embedder().embed([QUERY_PREFIX + query]))).tolist()
        r = self.col.query(query_embeddings=[vec], n_results=max(1, min(int(k), 10)))
        return [{"chunk_id": i, "doc_id": m["doc_id"], "score": round(1 - dist, 3), "text": t}
                for i, m, dist, t in zip(r["ids"][0], r["metadatas"][0], r["distances"][0], r["documents"][0])]

    def keyword_search(self, query: str, k: int = 5) -> list[dict]:
        scores = self.bm25.get_scores(tokenize(query))
        best = scores.argsort()[::-1][:max(1, min(int(k), 10))]
        return [{"chunk_id": self.chunks[i]["chunk_id"], "doc_id": self.chunks[i]["doc_id"],
                 "score": round(float(scores[i]), 2), "text": self.chunks[i]["text"]}
                for i in best if scores[i] > 0]

    def read_document(self, doc_id: str, page: int = 1) -> str:
        d = self.docs.get(doc_id.strip())
        if not d:
            return f"No document {doc_id!r}. Use a doc_id returned by another tool, e.g. 'd0123'."
        pages = max(1, -(-len(d["text"]) // PAGE))
        page = max(1, min(int(page), pages))
        return f"{d['header']}\n[page {page} of {pages}]\n{d['text'][(page - 1) * PAGE:page * PAGE]}"

    def list_documents(self, text: str = "", moves_prefix: str = "", eco: str = "") -> str:
        prefix = norm_moves(moves_prefix)
        hits = [d for d in self.docs.values()
                if text.lower() in d["header"].lower()
                and (not prefix or (norm_moves(d["moves"]) + " ").startswith(prefix + " "))
                and eco.lower() in d["eco"].lower()]
        rows = [f"{d['doc_id']} | {d['header']}" for d in hits[:MAX_ROWS]]
        more = f"\n... {len(hits) - MAX_ROWS} more, narrow the filter" if len(hits) > MAX_ROWS else ""
        return f"{len(hits)} documents match\n" + "\n".join(rows) + more
