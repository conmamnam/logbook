"""Which record tells which answer to trust: the fact verifier's status against two-branch agreement (descriptive, post-lock,
no new runs). Logbook's locked test traces, per setting, on the chain's answered questions (definition of score_selective.py):
EM of chain answers that are verified (every used fact supported) or not, that agree with the single-step answer or not
(controller.agreement_kind: equal after normalisation or whole-word containment), and the four crossed groups.
Same official EM with aliases as score_benchmark500.py.
Run: PYTHONPATH=src .venv/bin/python -W ignore analysis/score_signal.py  ->  results/signal_scores.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from score_benchmark500 import load, c, D  # noqa: E402
from score_selective import answered  # noqa: E402
from engine import config  # noqa: E402
from engine.hosts.controller import agreement_kind  # noqa: E402
from engine.ingest.dataset import DatasetSplit  # noqa: E402

R = config.ROOT
CELLS = [("llama", "musique", ""), ("llama", "2wiki", ""), ("qwen", "musique", "_qwen"), ("qwen", "2wiki", "_qwen")]


def grp(xs):
    return {"n": len(xs), "share": None, "em": 100 * sum(xs) / len(xs) if xs else None}


def main():
    res = {"note": "written by analysis/score_signal.py; descriptive, post-lock; do not edit by hand", "cells": {}}
    for model, ds, suf in CELLS:
        T = load(D / f"engine_v9_open_hybrid{suf}_benchmark500/{ds}/trace.jsonl"); ids = sorted(T)
        keys = {k.question_id: k for k in DatasetSplit(ds, "dev").answer_keys()}
        gold = c.gold_answers(ds, "dev"); score = c.make_scorer(ds)
        s = lambda a, q: int(score(a or "", gold[keys[q].original_id])["em"])  # noqa: E731
        g = {k: [] for k in ("all", "verified", "unverified", "agree", "disagree",
                             "verified_agree", "verified_disagree", "unverified_agree", "unverified_disagree")}
        for q in ids:
            m = T[q].get("multi") or {}
            if not answered(m.get("final_answer"), m):
                continue
            e = s(m["final_answer"], q)
            v = "unverified" if m.get("unverified") else "verified"
            a = "agree" if agreement_kind(m["final_answer"], (T[q].get("single") or {}).get("final_answer")) else "disagree"
            for k in ("all", v, a, f"{v}_{a}"):
                g[k].append(e)
        cell = {k: grp(x) for k, x in g.items()}
        for k in cell:
            cell[k]["share"] = 100 * cell[k]["n"] / cell["all"]["n"]
        res["cells"][f"{model}_{ds}"] = cell
    json.dump(res, open(R / "results/signal_scores.json", "w"), indent=1)
    for k, x in res["cells"].items():
        f = lambda n: f"{n}: {x[n]['n']} ({x[n]['share']:.0f}%) EM {x[n]['em']:.1f}" if x[n]["n"] else f"{n}: 0"  # noqa: E731
        print(f"=== {k}\n  " + " | ".join(f(n) for n in ("all", "verified", "unverified", "agree", "disagree"))
              + "\n  " + " | ".join(f(n) for n in ("verified_agree", "verified_disagree", "unverified_agree", "unverified_disagree")))


if __name__ == "__main__":
    main()
