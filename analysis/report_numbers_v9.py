"""Numbers of the Logbook (v9) research report that the locked scoring scripts do not produce, computed from the locked test
sample traces (outputs/main) and the post-lock scores (results/postlock_scores.json). Read-only on every run folder.
Descriptive and post hoc: none of these numbers is part of the registered hypotheses.

    PYTHONPATH=src .venv/bin/python -W ignore analysis/report_numbers_v9.py

Per cell (LLM x dataset), written to results/report_numbers_v9.json:
  behaviour   Self-Ask (state mode) behaviour: Missing refusals, conflict refusals, withheld, untraceable and unverified answers,
              fact statuses, malformed facts, verification retrievals, verifier-induced drift (same function as for v8).
  routes      share of questions per decision route, and how often the chosen branch is right when exactly one branch is right.
  tau_curve   the early exit replayed from the same traces (outcome_v6 also applies the v9 agreement rule).
  robustness  EM with Llama and with Qwen of every system scored on the test sample (Logbook, IRCoT and the post-lock systems).
"""
import collections
import json
import sys

from engine import config
from engine.hosts.controller import outcome_v6
from engine.ingest.dataset import DatasetSplit

sys.path.insert(0, str(config.ROOT / "analysis"))
import trace_stats as r8  # noqa: E402  (behaviour(), scorer helpers)

R = config.ROOT / "results"; B9 = config.ROOT / "outputs/main"
DS = ("musique", "2wiki"); LLMS = {"llama": "", "qwen": "_qwen"}


def cell(model, ds):
    T = {t["question_id"]: t for t in r8.jl(B9 / f"engine_v9_open_hybrid{LLMS[model]}_benchmark500/{ds}/trace.jsonl")}
    ids = sorted(T); n = len(ids)
    score = r8.c.make_scorer(ds); gold = r8.c.gold_answers(ds, "dev")
    keys = {k.question_id: k for k in DatasetSplit(ds, "dev").answer_keys()}
    em_of = lambda a, q: score(a or "", gold[keys[q].original_id])["em"]  # noqa: E731
    route = lambda q: T[q]["verifier"]["reason"]  # noqa: E731
    routes = collections.Counter(route(q) for q in ids)
    sel = collections.defaultdict(lambda: [0, 0])          # route -> [chosen branch right, exactly one branch right]
    for q in ids:
        s, m = em_of(T[q]["single"]["final_answer"], q), em_of((T[q].get("multi") or {}).get("final_answer"), q)
        if s != m:
            sel[route(q)][1] += 1; sel[route(q)][0] += em_of(T[q]["final_answer"], q)
    curve = []
    for tau in (0.9, 0.99, 1.0):
        o = [outcome_v6(T[q], tau) for q in ids]
        curve.append({"tau": tau, "em": sum(em_of(x["answer"], q) for x, q in zip(o, ids)) / n,
                      "exit_share": sum(not x["escalated"] for x in o) / n,
                      "prompt_tokens": sum(T[q]["totals"]["prompt_tokens"] if x["escalated"]
                                           else T[q]["single"]["totals"]["prompt_tokens"] for x, q in zip(o, ids)) / n})
    replay = sum(em_of(outcome_v6(T[q], 1.0)["answer"], q) == em_of(T[q]["final_answer"], q) for q in ids)
    return {"n": n, "behaviour": r8.behaviour(T, ids, em_of), "routes": dict(routes),
            "selection": {k: {"right": v[0], "one_right": v[1]} for k, v in sel.items()},
            "tau_curve": curve, "replay_matches_trace_em": replay}


def robustness():
    B = json.load(open(R / "benchmark500_scores.json"))["cells"]; P = json.load(open(R / "postlock_scores.json"))["cells"]
    out = {}
    for ds in DS:
        rows = {"Logbook": {m: B[f"{m}_{ds}"]["em"]["v9"] for m in LLMS}, "IRCoT": {m: B[f"{m}_{ds}"]["em"]["ircot"] for m in LLMS}}
        for m in LLMS:
            for name, x in P.get(f"{m}_{ds}", {}).get("systems", {}).items():
                if "em" in x:
                    rows.setdefault(name, {})[m] = (x.get("extracted") or x)["em"]
        out[ds] = rows
    return out


ABLATIONS = {"plain_self_ask": "engine_v6_open_hybrid", "gate": "engine_v9_gate_open_hybrid", "nostatus": "engine_v9_nostatus_open_hybrid"}


def ablations(model, ds):
    """Each ablation against Logbook on the same questions: the Self-Ask branch alone (branch vs branch) and the full cascade."""
    T9 = {t["question_id"]: t for t in r8.jl(B9 / f"engine_v9_open_hybrid{LLMS[model]}_benchmark500/{ds}/trace.jsonl")}
    ids = sorted(T9)
    score = r8.c.make_scorer(ds); gold = r8.c.gold_answers(ds, "dev")
    keys = {k.question_id: k for k in DatasetSplit(ds, "dev").answer_keys()}
    em_of = lambda a, q: score(a or "", gold[keys[q].original_id])["em"]  # noqa: E731
    br = lambda T: [em_of((T[q].get("multi") or {}).get("final_answer"), q) for q in ids]  # noqa: E731
    fu = lambda T: [em_of(T[q]["final_answer"], q) for q in ids]  # noqa: E731
    b9, f9 = br(T9), fu(T9)
    out = {"logbook": {"branch_em": sum(b9) / len(ids), "full_em": sum(f9) / len(ids),
                       "branch_tokens": sum(cl["prompt_tokens"] for q in ids for cl in (T9[q].get("multi") or {}).get("calls", [])) / len(ids),
                       "full_tokens": sum(T9[q]["totals"]["prompt_tokens"] for q in ids) / len(ids)}}
    for name, run in ABLATIONS.items():
        p = config.ROOT / f"outputs/postlock/{run}{LLMS[model]}_benchmark500/{ds}/trace.jsonl"
        T = {t["question_id"]: t for t in r8.jl(p)}
        if sorted(T) != ids:
            out[name] = {"status": f"unfinished ({len(T)}/{len(ids)})"}; continue
        b, f = br(T), fu(T)
        out[name] = {"branch_em": sum(b) / len(ids), "full_em": sum(f) / len(ids),
                     "branch_vs_logbook": r8.paired(b, b9), "full_vs_logbook": r8.paired(f, f9),
                     "branch_tokens": sum(cl["prompt_tokens"] for q in ids for cl in (T[q].get("multi") or {}).get("calls", [])) / len(ids),
                     "full_tokens": sum(T[q]["totals"]["prompt_tokens"] for q in ids) / len(ids),
                     "withheld": sum((T[q].get("multi") or {}).get("final_answer") is None for q in ids)}
    return out


def main():
    out = {"note": "written by analysis/report_numbers_v9.py; descriptive, post hoc", "cells": {}, "ablations": {}}
    for m in LLMS:
        for ds in DS:
            out["cells"][f"{m}_{ds}"] = cell(m, ds)
            out["ablations"][f"{m}_{ds}"] = ablations(m, ds)
            print(m, ds, "replay matches", out["cells"][f"{m}_{ds}"]["replay_matches_trace_em"], flush=True)
    out["robustness"] = robustness()
    json.dump(out, open(R / "report_numbers_v9.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: {"routes": v["routes"], "selection": v["selection"], "tau": v["tau_curve"]} for k, v in out["cells"].items()}, indent=0)[:4000])


if __name__ == "__main__":
    main()
