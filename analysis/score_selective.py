"""Selective-QA view of recording versus blocking, from existing test-sample traces (no new runs; descriptive, post-lock).
For Logbook (locked v9 run; 14B from outputs/postlock) and the gate ablation (outputs/postlock/engine_v9_gate_*), per setting:
  chain: coverage (share of questions the chain answers: a non-empty answer, not 'None', not withheld) and accuracy (EM) on the
         answered questions; full system: the same after the selection step.
  Logbook's chain answers split by the final status: verified (all used facts supported) against unverified, with EM of each.
Same official EM with aliases as score_benchmark500.py.
Run: PYTHONPATH=src .venv/bin/python -W ignore analysis/score_selective.py  ->  results/selective_scores.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from score_benchmark500 import load, c, D  # noqa: E402
from engine import config  # noqa: E402
from engine.ingest.dataset import DatasetSplit  # noqa: E402

R = config.ROOT
PL = R / "outputs/postlock"
CELLS = [("llama", "musique", "", D), ("llama", "2wiki", "", D), ("qwen", "musique", "_qwen", D), ("qwen", "2wiki", "_qwen", D),
         ("qwen14", "musique", "_qwen14", PL)]


def answered(a, part):
    if not a or a.strip() in ("", "None"):
        return False
    return not (part.get("stop_reason") == "insufficient_evidence")


def view(T, ids, s, part_name):
    out = {}
    n = len(ids)
    ans = [q for q in ids if answered((T[q].get(part_name) or {}).get("final_answer") if part_name else T[q]["final_answer"],
                                      (T[q].get(part_name) or {}) if part_name else {})]
    get = (lambda q: (T[q].get(part_name) or {}).get("final_answer")) if part_name else (lambda q: T[q]["final_answer"])
    em_all = sum(s(get(q), q) for q in ids)
    em_ans = sum(s(get(q), q) for q in ans)
    out.update(coverage=100 * len(ans) / n, acc_answered=100 * em_ans / max(len(ans), 1), em=100 * em_all / n, answered=len(ans))
    return out


def main():
    res = {"note": "written by analysis/score_selective.py; descriptive, post-lock; do not edit by hand", "cells": {}}
    for model, ds, suf, base in CELLS:
        lb = load(base / f"engine_v9_open_hybrid{suf}_benchmark500/{ds}/trace.jsonl")
        gt = load(PL / f"engine_v9_gate_open_hybrid{suf}_benchmark500/{ds}/trace.jsonl")
        ids = sorted(lb); assert len(ids) == 500 and sorted(gt) == ids
        keys = {k.question_id: k for k in DatasetSplit(ds, "dev").answer_keys()}
        gold = c.gold_answers(ds, "dev"); score = c.make_scorer(ds)
        s = lambda a, q: score(a or "", gold[keys[q].original_id])["em"]  # noqa: E731
        cell = {"logbook_chain": view(lb, ids, s, "multi"), "gate_chain": view(gt, ids, s, "multi"),
                "logbook_full": view(lb, ids, s, None), "gate_full": view(gt, ids, s, None)}
        ver, unv = [], []
        for q in ids:
            m = lb[q].get("multi") or {}
            if not answered(m.get("final_answer"), m):
                continue
            (unv if m.get("unverified") else ver).append(s(m.get("final_answer"), q))
        cell["logbook_chain_by_status"] = {"verified_n": len(ver), "verified_em": 100 * sum(ver) / max(len(ver), 1),
                                           "unverified_n": len(unv), "unverified_em": 100 * sum(unv) / max(len(unv), 1)}
        res["cells"][f"{model}_{ds}"] = cell
    json.dump(res, open(R / "results/selective_scores.json", "w"), indent=1)
    for k, x in res["cells"].items():
        f = lambda v: f"cov {v['coverage']:.1f} acc|ans {v['acc_answered']:.1f} EM {v['em']:.1f}"  # noqa: E731
        b = x["logbook_chain_by_status"]
        print(f"=== {k}\n  chain  Logbook {f(x['logbook_chain'])} | gate {f(x['gate_chain'])}"
              f"\n  full   Logbook {f(x['logbook_full'])} | gate {f(x['gate_full'])}"
              f"\n  Logbook chain answers: verified {b['verified_n']} EM {b['verified_em']:.1f} | unverified {b['unverified_n']} "
              f"EM {b['unverified_em']:.1f}")


if __name__ == "__main__":
    main()
