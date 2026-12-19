"""Download the raw wikitext of the Wikibooks book "Chess Opening Theory" (CC BY-SA 4.0).

Usage: python download.py   ->  data/raw_pages.json.gz
"""
import gzip
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://en.wikibooks.org/w/api.php"
HEADERS = {"User-Agent": "opening-rag-homework/0.1 (educational; generic client)"}
OUT = Path(__file__).parent / "data" / "raw_pages.json.gz"


def call(**params):
    body = urllib.parse.urlencode({**params, "format": "json", "formatversion": 2}).encode()
    for attempt in range(8):
        try:
            with urllib.request.urlopen(urllib.request.Request(API, body, HEADERS), timeout=90) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 503):
                raise
            wait = int(e.headers.get("Retry-After") or 0) or 10 * (attempt + 1)
            print(f"  HTTP {e.code}, waiting {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError("Wikibooks keeps rate-limiting us, try again later")


def main():
    titles, cont = [], {}
    while cont is not None:
        d = call(action="query", list="allpages", apprefix="Chess Opening Theory",
                 apfilterredir="nonredirects", aplimit=500, **cont)
        titles += [p["title"] for p in d["query"]["allpages"]]
        cont = d.get("continue")
    print(len(titles), "titles", flush=True)

    pages = []
    for i in range(0, len(titles), 50):
        d = call(action="query", prop="revisions", rvprop="ids|content", rvslots="main",
                 titles="|".join(titles[i:i + 50]))
        for p in d["query"]["pages"]:
            if p.get("revisions"):
                rev = p["revisions"][0]
                pages.append({"title": p["title"], "revid": rev["revid"],
                              "wikitext": rev["slots"]["main"]["content"]})
        if i % 500 == 0:
            print(len(pages), flush=True)
        time.sleep(1.5)

    pages.sort(key=lambda p: p["title"])
    OUT.parent.mkdir(exist_ok=True)
    with gzip.open(OUT, "wt", encoding="utf-8") as f:
        json.dump(pages, f, ensure_ascii=False)
    print(f"{len(pages)} pages, {sum(len(p['wikitext']) for p in pages):,} characters -> {OUT}")


if __name__ == "__main__":
    main()
