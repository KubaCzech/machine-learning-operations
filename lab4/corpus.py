"""Raw wikitext -> clean documents -> chunks. Shared by both systems."""
import gzip
import html
import json
import re
from pathlib import Path

import mwparserfromhell as mw

DATA = Path(__file__).parent / "data"
PREFIX = "Chess Opening Theory"
# Pages about the wikibook itself or huge link dumps, not about openings.
SKIP = {"Great Big Opening Survey", "How to navigate this wikibook", "Local manual of style",
        "Pachinko Index", "Super theory table"}
MAX_CHUNK = 1000  # characters; chess notation is token-dense and the embedder reads 512 tokens


def _moves(path: str) -> str:
    """'1. e4/1...c5/2. Nf3' -> '1. e4 c5 2. Nf3'"""
    return re.sub(r"\d+\.\.\.\s*", "", path.replace("/", " "))


def _plain(text) -> str:
    """Wikitext fragment -> plain text."""
    code = mw.parse(str(text))
    # RECURSE_OTHERS: look inside <ref> tags, but not for templates nested in templates
    for t in code.filter_templates(recursive=code.RECURSE_OTHERS):
        name = re.sub(r"[\s_]+", " ", str(t.name)).strip().lower()
        params = {str(p.name).strip(): str(p.value) for p in t.params}
        if name in ("chess/not", "chesspunc"):
            new = f"[{params.get('1') or params.get('') or '='}]"
        elif name == "chess/theory table":
            rows = []
            for i in range(1, 60):
                if f"line{i}" in params or f"name{i}" in params:
                    rows.append("* " + ": ".join(filter(None, (
                        _plain(params.get(f"name{i}", "")),
                        _plain(params.get(f"line{i}", "")) + " " + _plain(params.get(f"eval{i}", ""))))))
            new = "\n" + "\n".join(rows) + "\n"
        elif name == "chess/board":
            new = "\n" + _plain(params.get("caption", "")) + "\n"
        elif name.startswith("cite") or name == "citation":
            new = ", ".join(_plain(params[k]) for k in
                            ("last", "first", "author", "title", "publisher", "year", "date") if params.get(k))
        elif name in ("quote", "w"):
            new = _plain(params.get("1", ""))
        else:
            new = ""  # board diagrams, navigation, stub notices
        code.replace(t, new)
    s = str(code)
    s = re.sub(r"<!--.*?-->", "", s, flags=re.S)
    s = re.sub(r"<ref[^>/]*/>", "", s)
    s = re.sub(r"<ref[^>]*>(.*?)</ref>", r" [ref: \1]", s, flags=re.S)
    s = re.sub(r"\[\[(?:File|Image|Category):[^\]]*\]\]", "", s)
    s = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", s)
    s = re.sub(r"\[https?://\S+\s+([^\]]*)\]", r"\1", s)
    s = re.sub(r"</?(?:br|tr|p|div|table|blockquote|li)[^>]*>", "\n", s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"'{2,}|__[A-Z]+__", "", s)
    s = html.unescape(s).replace("\xa0", " ")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r" ?\n ?", "\n", s)
    return re.sub(r"\n{3,}", "\n\n", s).strip()


def _metadata(raw: str) -> dict:
    """Pull name / ECO / parent / aliases out of the position box."""
    meta = {}
    for t in mw.parse(raw).filter_templates(recursive=False):
        if not re.match(r"(chess opening\s+theory/position|chess position)\s*$",
                        str(t.name).replace("_", " ").strip().lower()):
            continue
        for p in t.params:
            key, val = str(p.name).strip().lower(), re.sub(r"\s+", " ", _plain(p.value)).strip()
            if key in ("eco", "parent", "aka", "name") and val:
                meta.setdefault({"aka": "aliases"}.get(key, key), val)
            elif not p.showkey and "name" not in meta and re.search(r"[a-z]{3}", val) and len(val) < 120:
                meta["name"] = val
        break
    return meta


def load_documents() -> list[dict]:
    with gzip.open(DATA / "raw_pages.json.gz", "rt", encoding="utf-8") as f:
        pages = json.load(f)
    docs = []
    for i, p in enumerate(pages):
        path = p["title"][len(PREFIX):].strip("/ ")
        if path in SKIP:
            continue
        raw = p["wikitext"]
        meta = _metadata(raw)
        body = _plain(raw)
        # drop empty boilerplate headings ("== See also ==" with nothing below)
        body = re.sub(r"(?m)^=+\s*(References|See also|Theory table|External links)\s*=+\s*(?=\n+=|\Z)", "", body)
        body = re.sub(r"(?m)^(=+)\s*(.*?)\s*\1$", r"## \2", body)
        is_line = bool(re.match(r"\d+\.", path))
        head = [f"Moves: {_moves(path)}" if is_line else f"Page: {path or 'Introduction'}"]
        for key, label in (("name", "Opening"), ("aliases", "Also known as"), ("eco", "ECO"), ("parent", "Parent")):
            if meta.get(key):
                head.append(f"{label}: {meta[key]}")
        docs.append({"doc_id": f"d{i:04d}", "moves": _moves(path) if is_line else "",
                     "name": meta.get("name") or (path or "Introduction" if not is_line else ""),
                     "eco": meta.get("eco", ""), "header": " | ".join(head),
                     "text": re.sub(r"\n{3,}", "\n\n", body).strip()})
    return docs


def _pieces(text: str):
    """Paragraphs; over-long ones are split at sentence or line ends, then hard-split."""
    for para in re.split(r"\n\n+", text):
        while len(para) > MAX_CHUNK:
            cut = max(para.rfind("\n", 0, MAX_CHUNK), para.rfind(". ", 0, MAX_CHUNK) + 1)
            if cut < MAX_CHUNK // 3:
                cut = para.rfind(" ", 0, MAX_CHUNK)
            if cut <= 0:
                cut = MAX_CHUNK
            yield para[:cut].strip()
            para = para[cut:].strip()
        if para.strip():
            yield para.strip()


def make_chunks(docs: list[dict]) -> list[dict]:
    """Greedy paragraph packing. Every chunk starts with its document's header line."""
    chunks = []
    for d in docs:
        parts, cur = [], ""
        for piece in _pieces(d["text"]):
            if cur and len(cur) + len(piece) + 2 > MAX_CHUNK:
                parts.append(cur)
                cur = piece
            else:
                cur = f"{cur}\n\n{piece}".strip()
        parts.append(cur)
        for n, part in enumerate(parts):
            chunks.append({"chunk_id": f"{d['doc_id']}#{n}", "doc_id": d["doc_id"],
                           "text": f"{d['header']}\n{part}".strip()})
    return chunks
