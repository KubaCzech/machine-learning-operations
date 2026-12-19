"""Embed the chunks and store them in Chroma. Usage: python build_index.py"""
import json
import time

import chromadb

from corpus import DATA, load_documents, make_chunks
from kb import COLLECTION, embedder


def main():
    docs = load_documents()
    chunks = make_chunks(docs)
    (DATA / "documents.json").write_text(json.dumps(docs, ensure_ascii=False))
    (DATA / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False))
    total = sum(len(d["text"]) for d in docs)
    print(f"{len(docs)} documents, {total:,} characters, {len(chunks)} chunks", flush=True)

    client = chromadb.PersistentClient(path=str(DATA / "chroma"))
    if COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    col = client.create_collection(COLLECTION, configuration={"hnsw": {"space": "cosine"}})
    start = time.time()
    chunks.sort(key=lambda c: len(c["text"]))  # similar lengths per batch = less padding
    texts = [c["text"] for c in chunks]
    vectors = [v.tolist() for v in embedder().embed(texts, batch_size=32, parallel=4)]
    for i in range(0, len(chunks), 1000):
        batch = chunks[i:i + 1000]
        col.add(ids=[c["chunk_id"] for c in batch], documents=texts[i:i + 1000],
                metadatas=[{"doc_id": c["doc_id"]} for c in batch], embeddings=vectors[i:i + 1000])
    print(f"{col.count()} vectors stored in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
