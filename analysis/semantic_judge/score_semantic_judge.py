"""Accuracy judged by meaning (paper appendix "Judging Answers by Meaning", Table 11), its validation, and its stability.

    python analysis/semantic_judge/score_semantic_judge.py      # after analysis/semantic_judge/collect.py has written answers.jsonl

Inputs (this folder):
  answers.jsonl          every answer of every system in the main table (written by collect.py from outputs/), with official EM
  items.jsonl, key.jsonl the blinded judging items (one per dataset, question and distinct non-empty answer not correct under EM)
                         and the answers each item covers; collect.py rewrites both byte-identically
  judge_rubric.md        the rubric given to the judge, fixed before judging
  verdicts.jsonl         the judge's verdicts, frozen before system names were restored (sha256 checked below)
  human_labels_200.jsonl one author's labels of 200 random items (seed 7, stratified by dataset), made without the verdicts
  stability_100.jsonl    a re-judgement of 100 random items (seed 11) in a new session and a new order
Judged accuracy of an answer: correct under EM, or judged correct with the gold not flagged as questionable; empty answers are
incorrect. Logbook - IRCoT: paired bootstrap 95% interval (10,000 resamples, seed 42), descriptive.
Output: results/semantic_judge_scores.json and a printed table.
"""
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VERDICTS_SHA256 = "da46eb0e8c999fe1b9c054eecb3334a16defe5ebf5975c010619f3d2348e2f4c"


def jl(name):
    return [json.loads(x) for x in open(HERE / name, encoding="utf-8") if x.strip()]


def kappa(a, b):
    n = len(a); po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in set(a) | set(b))
    return {"n": n, "agreement": po, "kappa": (po - pe) / (1 - pe) if pe < 1 else 1.0}


def main():
    digest = hashlib.sha256((HERE / "verdicts.jsonl").read_bytes()).hexdigest()
    assert digest == VERDICTS_SHA256, "verdicts.jsonl differs from the frozen verdicts"
    V = {v["item"]: v for v in jl("verdicts.jsonl")}
    items = {x["item"]: x for x in jl("items.jsonl")}
    assert set(V) == set(items)
    rows = jl("answers.jsonl")
    item_of = {r: k["item"] for k in jl("key.jsonl") for r in k["rows"]}

    cells = defaultdict(lambda: defaultdict(dict))   # (llm, dataset) -> system -> qid -> (em, judged)
    for i, r in enumerate(rows):
        if r["em"]:
            j = 1
        elif not r["answer"].strip():
            j = 0
        else:
            v = V[item_of[i]]; j = int(v["verdict"] == "correct" and not v["gold_questionable"])
        cells[(r["llm"], r["dataset"])][r["system"]][r["qid"]] = (r["em"], j)

    out = {"note": "written by analysis/semantic_judge/score_semantic_judge.py; do not edit by hand",
           "verdicts_sha256": digest, "cells": {}}
    for (llm, ds), systems in cells.items():
        res = {}
        for s, qs in systems.items():
            n = len(qs); assert n == 500
            res[s] = {"em": 100 * sum(e for e, _ in qs.values()) / n, "judged": 100 * sum(j for _, j in qs.values()) / n}
        L, I = systems["Logbook"], systems["IRCoT"]; ids = sorted(L)
        for name, k in (("em", 0), ("judged", 1)):
            d = [L[q][k] - I[q][k] for q in ids]; rnd = random.Random(42)
            boot = sorted(100 * sum(d[rnd.randrange(len(d))] for _ in d) / len(d) for _ in range(10000))
            res[f"Logbook_minus_IRCoT_{name}"] = {"diff": 100 * sum(d) / len(d), "lo": boot[250], "hi": boot[9749]}
        out["cells"][f"{llm}_{ds}"] = res

    H = {x["item"]: x for x in jl("human_labels_200.jsonl")}; ids = list(H)
    out["human_validation"] = {
        "verdict": kappa([H[i]["verdict"] for i in ids], [V[i]["verdict"] for i in ids]),
        "scored_outcome": kappa([H[i]["verdict"] == "correct" and not H[i]["gold_questionable"] for i in ids],
                                [V[i]["verdict"] == "correct" and not V[i]["gold_questionable"] for i in ids]),
        "gold_questionable_flag": kappa([H[i]["gold_questionable"] for i in ids], [V[i]["gold_questionable"] for i in ids])}
    S = {x["item"]: x for x in jl("stability_100.jsonl")}; ids = list(S)
    out["stability"] = kappa([S[i]["verdict"] for i in ids], [V[i]["verdict"] for i in ids])
    norm = lambda s: re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()  # noqa: E731
    groups = defaultdict(list)
    for i, it in items.items():
        groups[(tuple(sorted(it["gold"])), norm(it["answer"]))].append(i)
    multi = [g for g in groups.values() if len(g) > 1]
    out["consistency"] = {"groups_same_gold_same_answer": len(multi),
                          "groups_with_mixed_verdicts": sum(len({V[i]["verdict"] for i in g}) > 1 for g in multi)}

    (ROOT / "results").mkdir(exist_ok=True)
    json.dump(out, open(ROOT / "results/semantic_judge_scores.json", "w"), indent=1, ensure_ascii=False)
    for cell, res in out["cells"].items():
        print(f"== {cell}")
        for s, x in res.items():
            if "minus" in s:
                print(f"  {s}: {x['diff']:+.1f} [{x['lo']:+.1f}, {x['hi']:+.1f}]")
            else:
                print(f"  {s:13s} EM {x['em']:5.1f}  judged {x['judged']:5.1f}")
    hv = out["human_validation"]
    print(f"human: verdict kappa {hv['verdict']['kappa']:.3f} ({100 * hv['verdict']['agreement']:.1f}%), scored outcome kappa "
          f"{hv['scored_outcome']['kappa']:.3f}, flag kappa {hv['gold_questionable_flag']['kappa']:.3f}")
    print(f"stability: {100 * out['stability']['agreement']:.0f}% | consistency: {out['consistency']}")


if __name__ == "__main__":
    main()
