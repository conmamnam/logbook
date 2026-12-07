"""Amendment 7 (docs/protocol/post_lock_plan.md, owner 05/12/2026, written before any number was computed): oracle routing over
the baselines. Offline and descriptive: no model call, no router fitted. Reads the saved test-sample predictions exactly as the
paper's main table reports them (IRCoT after its first-sentence cut; Iter-RetGen and FLARE after amendment 4's extraction) and
scores them with the locked scorer (official EM with aliases and demonyms).

    PYTHONPATH=src .venv/bin/python -W ignore analysis/score_oracle_routing.py   ->  results/oracle_routing_scores.json
"""
import json
import sys
from collections import Counter

from engine import config
from engine.ingest.dataset import DatasetSplit

sys.path.insert(0, str(config.ROOT / "analysis"))
import score_benchmark500 as sb  # noqa: E402  (locked; only its functions are used)
import score_postlock as sp  # noqa: E402  (only its readers are used)

R = config.ROOT
MAIN = ["no retrieval", "TASR", "Iter-RetGen", "FLARE", "IRCoT", "Search-R1"]
EXTRA = ["fixed-k=2", "fixed-k=4", "plain Self-Ask"]


def predictions(model, suf, ds, ids, oid):
    """{system: {question_id: answer}} for every baseline that has 500 predictions in this setting."""
    P = {}
    cut = json.load(open(sb.D / f"ircot_benchmark500_{model}/ircot_cut_benchmark500.json"))[ds]
    P["IRCoT"] = {q: cut[oid[q]] for q in ids}
    for label, prefix, which in (("no retrieval", "noret", "final"), ("fixed-k=2", "fixed_k2_open_hybrid", "multi"),
                                 ("fixed-k=4", "fixed_k4_open_hybrid", "multi"), ("plain Self-Ask", "engine_v6_open_hybrid", "multi")):
        p = sp.run_path(prefix, suf, ds)
        T = sb.load(p)
        assert sorted(T) == ids, (label, len(T))
        P[label] = {q: (T[q]["final_answer"] if which == "final" else (T[q].get("multi") or {}).get("final_answer")) for q in ids}
    for label, name in (("Iter-RetGen", "iterretgen"), ("FLARE", "flare"), ("TASR", "tasr"), ("Search-R1", "searchr1")):
        d = sp.P / f"{name}_{model}/{ds}"
        if not d.exists():
            continue
        xp = d / "extracted/predictions_extracted.jsonl"
        if xp.exists():   # amendment 4: the extracted answer is what the main table reports
            X = {json.loads(x)["id"]: json.loads(x)["pred"] for x in open(xp)}
        else:
            X = sp.adapter_preds(d)
        assert all(oid[q] in X for q in ids), label
        P[label] = {q: X[oid[q]] for q in ids}
    return P


def qtype(ds, key):
    return key.type[0] + " hops" if ds == "musique" else key.type


def main():
    out = {"note": "written by analysis/score_oracle_routing.py; amendment 7, post-lock, descriptive; oracle numbers are upper "
                   "bounds, not systems", "cells": {}}
    for model, suf in (("llama", ""), ("qwen", "_qwen")):
        for ds in ("musique", "2wiki"):
            L = sb.load(sb.D / f"engine_v9_open_hybrid{suf}_benchmark500/{ds}/trace.jsonl")
            ids = sorted(L); assert len(ids) == 500
            keys = {k.question_id: k for k in DatasetSplit(ds, "dev").answer_keys()}
            oid = {q: keys[q].original_id for q in ids}
            gold = sb.c.gold_answers(ds, "dev"); score = sb.c.make_scorer(ds)
            right = lambda a, q: bool(score(a or "", gold[oid[q]])["em"])  # noqa: E731
            P = predictions(model, suf, ds, ids, oid)
            ok = {s: {q for q in ids if right(a[q], q)} for s, a in P.items()}
            lb = {q for q in ids if right(L[q]["final_answer"], q)}
            one = {q for q in ids if right((L[q].get("single") or {}).get("final_answer"), q)}
            chain = {q for q in ids if right((L[q].get("multi") or {}).get("final_answer"), q)}
            main_pool = [s for s in MAIN if s in ok]
            all_pool = main_pool + EXTRA
            union = lambda pool: set().union(*(ok[s] for s in pool))  # noqa: E731
            om, oa = union(main_pool), union(all_pool)
            pct = lambda n: 100 * n / 500  # noqa: E731
            everyone = {**{s: ok[s] for s in all_pool}, "Logbook": lb}
            only = {s: len(v - set().union(*(w for t, w in everyone.items() if t != s))) for s, v in everyone.items()}
            best = max(all_pool, key=lambda s: len(ok[s]))
            best_main = max(main_pool, key=lambda s: len(ok[s]))
            types = Counter(qtype(ds, keys[q]) for q in ids)
            by_type = {}
            for t in sorted(types):
                Q = {q for q in ids if qtype(ds, keys[q]) == t}
                by_type[t] = {"n": len(Q), "logbook": 100 * len(lb & Q) / len(Q),
                              "oracle_main": 100 * len(om & Q) / len(Q), "oracle_all": 100 * len(oa & Q) / len(Q),
                              "best_single": {s: 100 * len(ok[s] & Q) / len(Q) for s in all_pool},
                              "oracle_all_plus_logbook": 100 * len((oa | lb) & Q) / len(Q)}
            out["cells"][f"{model}_{ds}"] = {
                "pools": {"main": main_pool, "all": all_pool},
                "em": {**{s: pct(len(ok[s])) for s in all_pool}, "Logbook": pct(len(lb))},
                "best_single_main": [best_main, pct(len(ok[best_main]))], "best_single_all": [best, pct(len(ok[best]))],
                "oracle_main": pct(len(om)), "oracle_all": pct(len(oa)),
                "oracle_main_plus_logbook": pct(len(om | lb)), "oracle_all_plus_logbook": pct(len(oa | lb)),
                "logbook_share_of_oracle_main": 100 * len(lb & om) / len(om),
                "logbook_share_of_oracle_all": 100 * len(lb & oa) / len(oa),
                "only_logbook_vs_all": len(lb - oa), "baselines_right_logbook_wrong_all": len(oa - lb),
                "only_logbook_vs_main": len(lb - om), "baselines_right_logbook_wrong_main": len(om - lb),
                "nobody": len(set(ids) - oa - lb), "only_this_system": only,
                "logbook_branch_oracle": pct(len(one | chain)), "logbook_one_pass": pct(len(one)), "logbook_chain": pct(len(chain)),
                "by_type": by_type}
    json.dump(out, open(R / "results/oracle_routing_scores.json", "w"), indent=1, ensure_ascii=False)
    for k, x in out["cells"].items():
        e = x["em"]
        print(f"=== {k}: Logbook {e['Logbook']:.1f} | best main {x['best_single_main'][0]} {x['best_single_main'][1]:.1f} | "
              f"best all {x['best_single_all'][0]} {x['best_single_all'][1]:.1f}")
        print(f"  oracle main {x['oracle_main']:.1f} (+Logbook {x['oracle_main_plus_logbook']:.1f}) | oracle all {x['oracle_all']:.1f} "
              f"(+Logbook {x['oracle_all_plus_logbook']:.1f}) | Logbook branch oracle {x['logbook_branch_oracle']:.1f}")
        print(f"  Logbook gets {x['logbook_share_of_oracle_main']:.1f}% of main-oracle questions, {x['logbook_share_of_oracle_all']:.1f}% of all-oracle")
        print(f"  only Logbook (vs all) {x['only_logbook_vs_all']} | some baseline right, Logbook wrong {x['baselines_right_logbook_wrong_all']} "
              f"| nobody {x['nobody']}")
        print("  only this system: " + ", ".join(f"{s} {n}" for s, n in sorted(x['only_this_system'].items(), key=lambda z: -z[1])))
        for t, v in x["by_type"].items():
            b = max(v["best_single"], key=v["best_single"].get)
            print(f"    {t:18s} n={v['n']:3d} Logbook {v['logbook']:5.1f} best {b} {v['best_single'][b]:5.1f} oracle main {v['oracle_main']:5.1f} all {v['oracle_all']:5.1f}")


if __name__ == "__main__":
    main()
