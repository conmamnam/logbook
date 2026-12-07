"""benchmark500 scoring, decisive test of engine v9 (docs/protocol/preregistration.md sections 5, 9, 12, 13; lock record
docs/protocol/lock_record.md). Written and locked before the first benchmark500 question.
    baselines/ircot/env/.venv/bin/python analysis/ircot_cut_benchmark500.py llama     (then qwen; IRCoT first-sentence cut)
    PYTHONPATH=src .venv/bin/python -W ignore analysis/score_benchmark500.py
    PYTHONPATH=src .venv/bin/python -W ignore analysis/complementarity.py --root outputs/main --sample benchmark500

Per cell (Llama / Qwen x MuSiQue / 2Wiki), official EM / F1 (dev split, official gold with aliases, as final500):
- H1 (primary): v9 minus IRCoT EM, paired 95% bootstrap (10,000 resamples, seed 42), exact McNemar; "better" if the lower bound
  is above 0, "worse" if the upper bound is below 0, "comparable" if the interval contains 0 and lies within +-5 points, else
  "inconclusive"; McNemar p-values Holm-corrected over the four cells.
- H2 (primary): v9 mean prompt tokens below half of IRCoT's.
- v9 minus v8 (secondary): the same interval and McNemar (Holm over its four cells, reported).
- H3 (complementarity): v9 cascade minus Self-Ask alone (same v9 traces), the same interval and McNemar, Holm over four cells;
  the rest of section 12 comes from complementarity.py.
Cost: mean / p90 prompt tokens, LLM calls, LLM seconds and wall seconds per question. Written to results/benchmark500_scores.json.
"""
import json
import random
import sys
from math import comb

from engine import config
from engine.ingest.dataset import DatasetSplit

sys.path.insert(0, str(config.ROOT / "baselines/shared/scoring"))
import compare_ircot as c  # noqa: E402

D = config.ROOT / "outputs/main"
NAME = {"musique": "musique", "2wiki": "2wikimultihopqa"}


def paired(a, b):
    n = len(a); d = [x - y for x, y in zip(a, b)]; rng = random.Random(42)
    boots = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(10000))
    better, worse = sum(x > 0 for x in d), sum(x < 0 for x in d)
    k, m = min(better, worse), better + worse
    p = min(1.0, 2 * sum(comb(m, i) for i in range(k + 1)) / 2 ** m) if m else 1.0
    lo, hi = boots[249] * 100, boots[9749] * 100
    verdict = "better" if lo > 0 else "worse" if hi < 0 else "comparable" if lo >= -5 and hi <= 5 else "inconclusive"
    return {"diff": sum(d) / n * 100, "lo": lo, "hi": hi, "better": better, "worse": worse, "mcnemar_p": p, "verdict": verdict}


def holm(pvals: dict) -> dict:
    order = sorted(pvals, key=pvals.get); m = len(order); out, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        out[k] = running
    return out


def load(path):
    return {json.loads(x)["question_id"]: json.loads(x) for x in open(path)}


def cost(T, ids):
    n = len(ids); toks = sorted(T[q]["totals"]["prompt_tokens"] for q in ids)
    llm = sum(sum(cl["prefill_ms"] + cl["generation_ms"] for b in ("single", "multi") for cl in (T[q].get(b) or {}).get("calls", []))
              + sum(cl["prefill_ms"] + cl["generation_ms"] for cl in (T[q].get("arbiter") or {}).get("calls", [])) for q in ids)
    return {"prompt_tokens_mean": sum(toks) / n, "prompt_tokens_p90": toks[int(0.9 * (n - 1))],
            "llm_calls_mean": sum(T[q]["totals"]["llm_calls"] for q in ids) / n, "llm_s": llm / 1000 / n,
            "wall_s": sum(T[q]["wall_ms"] for q in ids) / 1000 / n}


def main():
    out = {"note": "written by analysis/score_benchmark500.py; do not edit by hand", "cells": {}}
    for model, suf in (("llama", ""), ("qwen", "_qwen")):
        cut_path = D / f"ircot_benchmark500_{model}/ircot_cut_benchmark500.json"
        cut = json.load(open(cut_path)) if cut_path.exists() else {}
        for ds in ("musique", "2wiki"):
            p9 = D / f"engine_v9_open_hybrid{suf}_benchmark500/{ds}/trace.jsonl"
            p8 = D / f"engine_v8_open_hybrid{suf}_benchmark500/{ds}/trace.jsonl"
            if not (p9.exists() and p8.exists() and ds in cut):
                print(f"{model} {ds}: not finished"); continue
            V9, V8 = load(p9), load(p8)
            keys = {k.question_id: k for k in DatasetSplit(ds, "dev").answer_keys()}
            ids = sorted(V9); assert len(ids) == 500 and sorted(V8) == ids, "incomplete run"
            gold = c.gold_answers(ds, "dev"); score = c.make_scorer(ds)
            oid = {q: keys[q].original_id for q in ids}; ir = cut[ds]
            assert all(oid[q] in ir for q in ids), "IRCoT misses questions"
            s = lambda a, q: score(a or "", gold[oid[q]])  # noqa: E731
            em = lambda f: [s(f(q), q)["em"] for q in ids]  # noqa: E731
            f1 = lambda f: sum(s(f(q), q)["f1"] for q in ids) / len(ids)  # noqa: E731
            v9, v8, irc = em(lambda q: V9[q]["final_answer"]), em(lambda q: V8[q]["final_answer"]), em(lambda q: ir[oid[q]])
            sa = em(lambda q: (V9[q]["multi"] or {}).get("final_answer"))
            calls = [json.loads(x) for x in open(D / f"runs_vm/benchmark500_{model}/llm_calls_ircot_{model}_{ds}.jsonl")]
            n = len(ids)
            ir_cost = {"prompt_tokens_mean": sum(x["prompt_tokens"] for x in calls) / n, "llm_calls_mean": len(calls) / n,
                       "llm_s": sum(x["total_duration_ns"] for x in calls) / 1e9 / n}
            c9 = cost(V9, ids)
            out["cells"][f"{model}_{ds}"] = {
                "n": n,
                "em": {"v9": sum(v9) / n, "v8": sum(v8) / n, "ircot": sum(irc) / n, "v9_selfask_alone": sum(sa) / n},
                "f1": {"v9": f1(lambda q: V9[q]["final_answer"]), "v8": f1(lambda q: V8[q]["final_answer"]),
                       "ircot": f1(lambda q: ir[oid[q]])},
                "H1_v9_minus_ircot": paired(v9, irc), "v9_minus_v8": paired(v9, v8), "H3_v9_minus_selfask": paired(v9, sa),
                "H2": {"v9_tokens": c9["prompt_tokens_mean"], "ircot_tokens": ir_cost["prompt_tokens_mean"],
                       "ratio": c9["prompt_tokens_mean"] / ir_cost["prompt_tokens_mean"],
                       "holds": c9["prompt_tokens_mean"] < ir_cost["prompt_tokens_mean"] / 2},
                "cost": {"v9": c9, "v8": cost(V8, ids), "ircot": ir_cost}}
    for test in ("H1_v9_minus_ircot", "v9_minus_v8", "H3_v9_minus_selfask"):
        ps = {k: x[test]["mcnemar_p"] for k, x in out["cells"].items()}
        if len(ps) == 4:
            for k, adj in holm(ps).items():
                out["cells"][k][test]["holm_p"] = adj
    json.dump(out, open(config.ROOT / "results/benchmark500_scores.json", "w"), indent=1, ensure_ascii=False)
    for k, x in out["cells"].items():
        h1, vv, h3, h2 = x["H1_v9_minus_ircot"], x["v9_minus_v8"], x["H3_v9_minus_selfask"], x["H2"]
        print(f"=== {k}: EM v9 {x['em']['v9']:.3f} | IRCoT {x['em']['ircot']:.3f} | v8 {x['em']['v8']:.3f} | Self-Ask {x['em']['v9_selfask_alone']:.3f}")
        print(f"  H1 v9 - IRCoT {h1['diff']:+.1f} [{h1['lo']:+.1f}, {h1['hi']:+.1f}] {h1['verdict']}; {h1['better']}/{h1['worse']}; "
              f"McNemar p {h1['mcnemar_p']:.3g} (Holm {h1.get('holm_p', float('nan')):.3g})")
        print(f"  H2 tokens v9 {h2['v9_tokens']:,.0f} = {h2['ratio'] * 100:.0f}% of IRCoT's -> {'holds' if h2['holds'] else 'does not hold'}")
        print(f"  v9 - v8 {vv['diff']:+.1f} [{vv['lo']:+.1f}, {vv['hi']:+.1f}]; {vv['better']}/{vv['worse']}; p {vv['mcnemar_p']:.3g} (Holm {vv.get('holm_p', float('nan')):.3g})")
        print(f"  H3 v9 - Self-Ask {h3['diff']:+.1f} [{h3['lo']:+.1f}, {h3['hi']:+.1f}]; {h3['better']}/{h3['worse']}; p {h3['mcnemar_p']:.3g} (Holm {h3.get('holm_p', float('nan')):.3g})")


if __name__ == "__main__":
    main()
