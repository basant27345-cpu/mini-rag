"""Minimal eval: ingest the eval doc, ask 5 gold questions, report success rate and retrieval hit rate.

Usage:  python eval/run_eval.py [BASE_URL]      (default http://localhost:8000)
"""
import json
import pathlib
import sys

import httpx

base = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
root = pathlib.Path(__file__).parent.parent
gold = json.loads((root / "eval" / "gold_set.json").read_text())
doc = (root / gold["document_file"]).read_text()

with httpx.Client(timeout=120, base_url=base) as c:
    r = c.post("/api/ingest", json={"title": gold["document_title"], "text": doc})
    r.raise_for_status()
    print("ingested:", r.json())

    answer_ok = retrieval_ok = retrieval_total = 0
    for p in gold["pairs"]:
        d = c.post("/api/query", json={"query": p["q"]}).json()
        ans = d.get("answer", "").lower()
        ok = all(k.lower() in ans for k in p["expect"])
        answer_ok += ok
        if p["source_contains"]:
            retrieval_total += 1
            hit = any(p["source_contains"].lower() in s["text"].lower() for s in d.get("sources", []))
            retrieval_ok += hit
        else:
            hit = None
        best = max((x["relevance"] for x in d.get("sources", [])), default=d.get("best_relevance"))
        print(f"{'PASS' if ok else 'FAIL'}  retrieval_hit={hit}  best_relevance={best}  {p['q']}")

n = len(gold["pairs"])
print(f"\nAnswer success rate: {answer_ok}/{n} = {answer_ok / n:.0%}")
print(f"Retrieval hit rate (answerable Qs): {retrieval_ok}/{retrieval_total} = {retrieval_ok / max(retrieval_total, 1):.0%}")
