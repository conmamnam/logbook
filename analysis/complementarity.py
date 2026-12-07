"""Complementarity of the two branches and the selection step (docs/protocol/preregistration.md, section 12).

    PYTHONPATH=src .venv/bin/python -W ignore analysis/complementarity.py --root outputs/main --sample benchmark500

For each finished cell (engine_v9_open_hybrid[_qwen]_<sample>/<dataset>/trace.jsonl under --root): official EM of single-step,
Self-Ask alone (its own answer, none when withheld) and the cascade; the oracle (either branch right) and complementarity
(oracle minus the better branch). Discordant questions: (a) single-step right and Self-Ask wrong, (b) Self-Ask right and
single-step wrong. Rescue = share of (a) the cascade gets right; keep = share of (b) it gets right; selection accuracy =
(rescued + kept) / (a + b), against 0.5 for a coin flip between the two answers (exact two-sided binomial test, 95% bootstrap
interval, 10,000 resamples, seed 42) and against always-Self-Ask (b / (a + b)) and always-single-step (a / (a + b)).
Strata from the datasets' own labels, never from our outputs: MuSiQue hop count (2 against 3-4, from the original id),
2Wiki question type. Mechanism on the rescued questions: gold answer present in the 10 single-step evidence sentences (cover
match), Self-Ask's failure (no answer / untraceable / traceable but wrong) and the cascade's route.
benchmark500 is scored on the dev split with the official gold (aliases, as final500); other samples on the tuning split.
Written to results/complementarity_<sample>.json. pilot500 is development data: its numbers are exploratory; the confirmatory test
is benchmark500 (section 12).
"""
import argparse
import collections
import json
import math
import os
import random
import sys

from engine import config
from engine.ingest.dataset import DatasetSplit

sys.path.insert(0, str(config.ROOT / "analysis"))
from trace_stats import cover, gold_fn, c  # noqa: E402

DEV_SAMPLES = ("benchmark500",)   # dev split, official gold with aliases (as final500); other samples: tuning split


def split_of(sample: str) -> str:
    return "dev" if sample in DEV_SAMPLES else "tuning"


def gold_for(dataset: str, split: str):
    if split == "tuning":
        return gold_fn(dataset)
    keys = {k.question_id: k for k in DatasetSplit(dataset, "dev").answer_keys()}
    official = c.gold_answers(dataset, "dev")
    return lambda q: official[keys[q].original_id]

RUNS = {"llama": "engine_v9_open_hybrid", "qwen": "engine_v9_open_hybrid_qwen"}


def binom_two_sided(k: int, n: int) -> float:
    if n == 0:
        return 1.0
    probs = [math.comb(n, i) / 2 ** n for i in range(n + 1)]
    return min(1.0, sum(p for p in probs if p <= probs[k] * (1 + 1e-9)))


def boot_share(flags: list, seed: int = 42) -> tuple:
    if not flags:
        return (None, None)
    rng = random.Random(seed); n = len(flags)
    vals = sorted(sum(flags[rng.randrange(n)] for _ in range(n)) / n for _ in range(10000))
    return (vals[249], vals[9749])


def stratum_of(dataset: str, key) -> str:
    if dataset == "musique":
        return "2hop" if key.original_id.startswith("2hop") else "3-4hop"
    return key.type or "unknown"


def discordant(rows: list) -> dict:
    a = [r for r in rows if r["single"] and not r["multi"]]
    b = [r for r in rows if r["multi"] and not r["single"]]
    flags = [r["cascade"] for r in a + b]
    k, n = sum(flags), len(flags)
    lo, hi = boot_share(flags)
    return {"a_single_only": len(a), "b_selfask_only": len(b), "rescued": sum(r["cascade"] for r in a),
            "kept": sum(r["cascade"] for r in b), "rescue_rate": sum(r["cascade"] for r in a) / len(a) if a else None,
            "keep_rate": sum(r["cascade"] for r in b) / len(b) if b else None,
            "selection_accuracy": k / n if n else None, "ci95": [lo, hi], "binomial_p_vs_coin": binom_two_sided(k, n),
            "always_selfask": len(b) / n if n else None, "always_single": len(a) / n if n else None}


def cell(dataset: str, path: str, split: str = "tuning") -> dict:
    keys = {k.question_id: k for k in DatasetSplit(dataset, split).answer_keys()}
    g = gold_for(dataset, split); score = c.make_scorer(dataset)
    em = lambda a, q: bool(score(a or "", g(q))["em"])  # noqa: E731
    traces = [json.loads(x) for x in open(path)]
    rows = []
    for t in traces:
        q = t["question_id"]; multi = t.get("multi") or {}
        evidence = " ".join(r["text"] for h in t["single"].get("hops", []) for r in h["retrieval"]["results"])
        rows.append({"q": q, "stratum": stratum_of(dataset, keys[q]), "route": t["confidence_level"],
                     "single": em(t["single"]["final_answer"], q), "multi": em(multi.get("final_answer"), q),
                     "cascade": em(t["final_answer"], q), "gold_in_single_evidence": bool(cover(evidence, g(q))),
                     "selfask_answer": multi.get("final_answer"), "selfask_untraceable": bool(multi.get("untraceable"))})
    n = len(rows)
    share = lambda f: sum(f(r) for r in rows) / n  # noqa: E731
    out = {"n": n, "em_single": share(lambda r: r["single"]), "em_selfask": share(lambda r: r["multi"]),
           "em_cascade": share(lambda r: r["cascade"]), "oracle": share(lambda r: r["single"] or r["multi"]),
           "cascade_right_neither_branch": sum(r["cascade"] and not r["single"] and not r["multi"] for r in rows)}
    out["complementarity"] = out["oracle"] - max(out["em_single"], out["em_selfask"])
    out["discordant"] = discordant(rows)
    out["strata"] = {s: {"n": len(rs), **discordant(rs)} for s, rs in
                     sorted(collections.defaultdict(list, {k: [r for r in rows if r["stratum"] == k]
                                                           for k in {r["stratum"] for r in rows}}).items())}
    rescued = [r for r in rows if r["single"] and not r["multi"] and r["cascade"]]
    fail = lambda r: "no_answer" if r["selfask_answer"] is None else "untraceable" if r["selfask_untraceable"] else "traceable_wrong"  # noqa: E731
    out["mechanism_rescued"] = {"n": len(rescued),
                                "gold_in_single_evidence": sum(r["gold_in_single_evidence"] for r in rescued),
                                "selfask_failure": dict(collections.Counter(fail(r) for r in rescued)),
                                "routes": dict(collections.Counter(r["route"] for r in rescued))}
    lost = [r for r in rows if r["multi"] and not r["single"] and not r["cascade"]]
    out["mechanism_lost"] = {"n": len(lost), "routes": dict(collections.Counter(r["route"] for r in lost))}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="outputs/main")
    p.add_argument("--sample", default="benchmark500")
    args = p.parse_args()
    root = config.ROOT / args.root
    result = {"note": "written by analysis/complementarity.py; exploratory on development data unless the sample is "
                      "benchmark500 (docs/protocol/preregistration.md section 12)", "sample": args.sample, "cells": {}}
    for llm, run in RUNS.items():
        for ds in ("musique", "2wiki"):
            path = root / f"{run}_{args.sample}" / ds / "trace.jsonl"
            if not path.exists() or sum(1 for _ in open(path)) < 500:
                continue
            result["cells"][f"{llm}_{ds}"] = cell(ds, str(path), split_of(args.sample))
    pooled = [r for r in result["cells"].values()]
    if pooled:
        k = sum(x["discordant"]["rescued"] + x["discordant"]["kept"] for x in pooled)
        n = sum(x["discordant"]["a_single_only"] + x["discordant"]["b_selfask_only"] for x in pooled)
        result["pooled"] = {"cells": len(pooled), "discordant": n, "selected_right": k, "selection_accuracy": k / n,
                            "binomial_p_vs_coin": binom_two_sided(k, n)}
    out = config.ROOT / "results" / f"complementarity_{args.sample}.json"
    json.dump(result, open(out, "w"), indent=1, ensure_ascii=False)
    for name, x in result["cells"].items():
        d = x["discordant"]
        print(f"\n{name} n={x['n']}: single {x['em_single']:.3f} selfask {x['em_selfask']:.3f} cascade {x['em_cascade']:.3f} "
              f"oracle {x['oracle']:.3f} complementarity +{x['complementarity'] * 100:.1f}")
        print(f"  discordant a={d['a_single_only']} b={d['b_selfask_only']}  rescued {d['rescued']}/{d['a_single_only']}  "
              f"kept {d['kept']}/{d['b_selfask_only']}  selection {d['selection_accuracy']:.3f} "
              f"[{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}] p={d['binomial_p_vs_coin']:.2g}  "
              f"(coin 0.5, always-SA {d['always_selfask']:.3f}, always-single {d['always_single']:.3f})")
        for s, v in x["strata"].items():
            sel = f"{v['selection_accuracy']:.3f}" if v["selection_accuracy"] is not None else "-"
            print(f"    {s:<18} n={v['n']:<4} a={v['a_single_only']:<3} b={v['b_selfask_only']:<3} rescued {v['rescued']:<3} "
                  f"kept {v['kept']:<3} selection {sel}")
        m = x["mechanism_rescued"]
        print(f"  rescued: gold in single evidence {m['gold_in_single_evidence']}/{m['n']}; Self-Ask failure "
              f"{m['selfask_failure']}; routes {m['routes']}")
        print(f"  lost (Self-Ask right, cascade wrong): {x['mechanism_lost']}")
    if "pooled" in result:
        print(f"\npooled: {result['pooled']}")
    print(f"\n-> {os.path.relpath(out, config.ROOT)}")


if __name__ == "__main__":
    main()
