"""Scale check with Qwen2.5-14B on benchmark500 MuSiQue (amendment 3, post-lock descriptive): the gate and hidden-status ablations
against Logbook, on the Self-Ask branch and on the full engine, exactly as ablations 2 and 3 (the 7B rows reproduce those tables);
IRCoT 14B from results/ircot_qwen14_scores.json (score_ircot_qwen14.py). Written to results/scale14_scores.json.
Run: PYTHONPATH=src .venv/bin/python -W ignore analysis/score_scale14.py
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from score_benchmark500 import paired, load, cost, c  # noqa: E402
from engine.ingest.dataset import DatasetSplit  # noqa: E402

P = Path(__file__).resolve().parents[1]; D = P / "outputs/postlock"
BASE = {"qwen": P / "outputs/main/engine_v9_open_hybrid_qwen_benchmark500/musique/trace.jsonl",
        "qwen14": D / "engine_v9_open_hybrid_qwen14_benchmark500/musique/trace.jsonl"}
keys = {k.question_id: k for k in DatasetSplit("musique", "dev").answer_keys()}
gold = c.gold_answers("musique", "dev"); score = c.make_scorer("musique")


def cell(base, abl):
    A, G = load(base), load(abl); ids = sorted(A); assert sorted(G) == ids and len(ids) == 500
    em = lambda T, f: [score(f(T[q]) or "", gold[keys[q].original_id])["em"] for q in ids]  # noqa: E731
    br = lambda t: (t.get("multi") or {}).get("final_answer"); fu = lambda t: t["final_answer"]  # noqa: E731
    a_b, g_b, a_f, g_f = em(A, br), em(G, br), em(A, fu), em(G, fu)
    out = {"branch_em": [sum(a_b) / 500, sum(g_b) / 500], "full_em": [sum(a_f) / 500, sum(g_f) / 500],
           "branch_vs_logbook": paired(g_b, a_b), "full_vs_logbook": paired(g_f, a_f),
           "withheld": [sum(1 for q in ids if not br(A[q])), sum(1 for q in ids if not br(G[q]))],
           "tokens": [cost(A, ids)["prompt_tokens_mean"], cost(G, ids)["prompt_tokens_mean"]]}
    cp = abl.parent / "cpu_path_question_ids.txt"
    if cp.exists():
        cpu = cp.read_text().split(); out["cpu_path"] = [len(cpu), sum(g_f[ids.index(q)] for q in cpu)]
    return out


res = {"note": "written by analysis/score_scale14.py; do not edit by hand", "cells": {}}
for m, suf in (("qwen", "_qwen"), ("qwen14", "_qwen14")):
    res["cells"][m] = {ab: cell(BASE[m], D / f"engine_v9_{ab}_open_hybrid{suf}_benchmark500/musique/trace.jsonl") for ab in ("gate", "nostatus")}
res["ircot14"] = json.load(open(P / "results/ircot_qwen14_scores.json"))
cp = D / "engine_v9_open_hybrid_qwen14_benchmark500/musique/cpu_path_question_ids.txt"
res["logbook14_cpu_path"] = len(cp.read_text().split())
(P / "results/scale14_scores.json").write_text(json.dumps(res, indent=1))
for m, x in res["cells"].items():
    for ab, r in x.items():
        b, f = r["branch_vs_logbook"], r["full_vs_logbook"]
        print(f"{m} {ab}: branch {b['diff']:+.1f} [{b['lo']:+.1f},{b['hi']:+.1f}] ({b['better']}/{b['worse']}) full {f['diff']:+.1f} [{f['lo']:+.1f},{f['hi']:+.1f}] cpu {r.get('cpu_path')}")
