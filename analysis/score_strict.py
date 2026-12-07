"""Strict scoring (main answer only) beside the official scoring, on the v9 test sample. Post-lock, descriptive, 05/12/2026.

The official scorers accept the gold answer's aliases (MuSiQue answer_aliases; 2WikiMultihopQA id_aliases.json and demonyms).
Strict scoring keeps only the dataset's main answer field, with the same normalisation and the same EM function. Systems and
predictions exactly as in the paper's main table (read by score_oracle_routing.predictions), plus Logbook. No model call.

    PYTHONPATH=src .venv/bin/python -W ignore analysis/score_strict.py   ->  results/strict_scores.json
"""
import json
import sys

from engine import config
from engine.ingest.dataset import DatasetSplit

sys.path.insert(0, str(config.ROOT / "analysis"))
import score_benchmark500 as sb  # noqa: E402  (locked; only its functions are used)
import score_oracle_routing as so  # noqa: E402

SHOW = ["no retrieval", "TASR", "Iter-RetGen", "FLARE", "Search-R1", "IRCoT", "Logbook"]


def main():
    out = {"note": "written by analysis/score_strict.py; post-lock, descriptive. official: answer + aliases (+ demonyms for 2Wiki); "
                   "strict: the main answer only", "cells": {}}
    for model, suf in (("llama", ""), ("qwen", "_qwen")):
        for ds in ("musique", "2wiki"):
            L = sb.load(sb.D / f"engine_v9_open_hybrid{suf}_benchmark500/{ds}/trace.jsonl")
            ids = sorted(L); assert len(ids) == 500
            keys = {k.question_id: k for k in DatasetSplit(ds, "dev").answer_keys()}
            oid = {q: keys[q].original_id for q in ids}
            gold = sb.c.gold_answers(ds, "dev"); score = sb.c.make_scorer(ds)
            P = so.predictions(model, suf, ds, ids, oid)
            P["Logbook"] = {q: L[q]["final_answer"] for q in ids}
            cell = {}
            for s in SHOW:
                if s not in P:
                    continue
                off = 100 * sum(score(P[s][q] or "", gold[oid[q]])["em"] for q in ids) / 500
                st = 100 * sum(score(P[s][q] or "", [keys[q].answers[0]])["em"] for q in ids) / 500
                cell[s] = {"official": off, "strict": st, "gap": off - st}
            out["cells"][f"{model}_{ds}"] = cell
    json.dump(out, open(config.ROOT / "results/strict_scores.json", "w"), indent=1, ensure_ascii=False)
    for k, cell in out["cells"].items():
        print(f"=== {k}: " + " | ".join(f"{s} {v['official']:.1f}->{v['strict']:.1f}" for s, v in cell.items()))


if __name__ == "__main__":
    main()
