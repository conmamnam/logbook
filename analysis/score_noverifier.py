"""Amendment 6 (docs/protocol/post_lock_plan.md, owner 04/12/2026, written before the runs): Logbook without the fact verifier.
Post-lock, descriptive. engine_v9_noverifier_open_hybrid[_qwen] (outputs/postlock) against Logbook (the locked v9 run) and
against the hidden-status ablation (amendment 2), benchmark500, same scoring as score_benchmark500.py (official EM/F1 with
aliases, paired 95% bootstrap with 10,000 resamples and seed 42, exact McNemar, Holm over the four settings). Full system and
chain alone; chain coverage (share answered, as in score_selective.py) and EM on answered questions; cost; the offline replay
(results/replay_amendment6.json) for comparison.
Pre-fixed reading (amendment 6): EM within Logbook's interval in every setting -> the verifier's contribution is the recorded
status, not accuracy; EM below with the interval under zero somewhere -> the verifier also helps accuracy through its actions;
EM significantly above -> the verifier costs accuracy and its value is the status alone.
Run: PYTHONPATH=src .venv/bin/python -W ignore analysis/score_noverifier.py   ->  results/noverifier_scores.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from score_benchmark500 import paired, holm, load, cost, c, D  # noqa: E402
from score_selective import answered as sel_answered  # noqa: E402
from engine import config  # noqa: E402
from engine.ingest.dataset import DatasetSplit  # noqa: E402

R = config.ROOT
PL = R / "outputs/postlock"


def main():
    rep = json.load(open(R / "results/replay_amendment6.json"))["ablations"]["no_verifier"]
    out = {"note": "written by analysis/score_noverifier.py; do not edit by hand (amendment 6, post-lock, descriptive)",
           "cells": {}}
    for model, suf in (("llama", ""), ("qwen", "_qwen")):
        for ds in ("musique", "2wiki"):
            V = load(PL / f"engine_v9_noverifier_open_hybrid{suf}_benchmark500/{ds}/trace.jsonl")
            L = load(D / f"engine_v9_open_hybrid{suf}_benchmark500/{ds}/trace.jsonl")
            H = load(PL / f"engine_v9_nostatus_open_hybrid{suf}_benchmark500/{ds}/trace.jsonl")
            ids = sorted(L); assert len(ids) == 500 and sorted(V) == ids == sorted(H), "incomplete run"
            keys = {k.question_id: k for k in DatasetSplit(ds, "dev").answer_keys()}
            gold = c.gold_answers(ds, "dev"); score = c.make_scorer(ds)
            s = lambda a, q: score(a or "", gold[keys[q].original_id])  # noqa: E731
            full = lambda T: (lambda q: T[q]["final_answer"])  # noqa: E731
            chain = lambda T: (lambda q: (T[q].get("multi") or {}).get("final_answer"))  # noqa: E731
            em = lambda f: [int(s(f(q), q)["em"]) for q in ids]  # noqa: E731
            f1 = lambda f: 100 * sum(s(f(q), q)["f1"] for q in ids) / 500  # noqa: E731

            def answered(T):  # same definition as score_selective.py: non-empty, not 'None', not withheld
                a = [q for q in ids if sel_answered(chain(T)(q), T[q].get("multi") or {})]
                return {"coverage": 100 * len(a) / 500,
                        "em_answered": 100 * sum(int(s(chain(T)(q), q)["em"]) for q in a) / max(1, len(a))}

            ev, el, eh = em(full(V)), em(full(L)), em(full(H))
            evc, elc, ehc = em(chain(V)), em(chain(L)), em(chain(H))
            st = [h.get("status") for q in ids for h in ((V[q].get("multi") or {}).get("hops") or [])]
            r = rep[f"{model}_{ds}"]
            out["cells"][f"{model}_{ds}"] = {
                "errors": sum(1 for q in ids if V[q].get("error")),
                "hop_statuses": {x: st.count(x) for x in set(st)},
                "em": {"noverifier": sum(ev) / 5, "logbook": sum(el) / 5, "hidden": sum(eh) / 5,
                       "noverifier_chain": sum(evc) / 5, "logbook_chain": sum(elc) / 5, "hidden_chain": sum(ehc) / 5},
                "f1": {"noverifier": f1(full(V)), "logbook": f1(full(L)), "hidden": f1(full(H)),
                       "noverifier_chain": f1(chain(V)), "logbook_chain": f1(chain(L)), "hidden_chain": f1(chain(H))},
                "chain_answered": {"noverifier": answered(V), "logbook": answered(L), "hidden": answered(H)},
                "noverifier_minus_logbook": paired(ev, el), "noverifier_minus_logbook_chain": paired(evc, elc),
                "noverifier_minus_hidden": paired(ev, eh), "noverifier_minus_hidden_chain": paired(evc, ehc),
                "replay_delta": {"full": r["full"]["delta"], "chain": r["chain"]["delta"]},
                "cost": {"noverifier": cost(V, ids), "logbook": cost(L, ids), "hidden": cost(H, ids)}}
    for test in ("noverifier_minus_logbook", "noverifier_minus_logbook_chain",
                 "noverifier_minus_hidden", "noverifier_minus_hidden_chain"):
        for k, adj in holm({k: x[test]["mcnemar_p"] for k, x in out["cells"].items()}).items():
            out["cells"][k][test]["holm_p"] = adj
    json.dump(out, open(R / "results/noverifier_scores.json", "w"), indent=1, ensure_ascii=False)
    fmt = lambda p: f"{p['diff']:+.1f} [{p['lo']:+.1f}, {p['hi']:+.1f}] {p['better']}/{p['worse']} p={p['mcnemar_p']:.3g} Holm={p['holm_p']:.3g}"  # noqa: E731,E501
    for k, x in out["cells"].items():
        e, f, a, cs = x["em"], x["f1"], x["chain_answered"], x["cost"]
        print(f"=== {k} (errors {x['errors']}, statuses {x['hop_statuses']})")
        print(f"  EM full: no-verifier {e['noverifier']:.1f} | Logbook {e['logbook']:.1f} | hidden {e['hidden']:.1f};"
              f" chain {e['noverifier_chain']:.1f} | {e['logbook_chain']:.1f} | {e['hidden_chain']:.1f}")
        print(f"  F1 full: {f['noverifier']:.1f} | {f['logbook']:.1f} | {f['hidden']:.1f};"
              f" chain {f['noverifier_chain']:.1f} | {f['logbook_chain']:.1f} | {f['hidden_chain']:.1f}")
        print(f"  vs Logbook full  {fmt(x['noverifier_minus_logbook'])}   replay {x['replay_delta']['full']:+.1f}")
        print(f"  vs Logbook chain {fmt(x['noverifier_minus_logbook_chain'])}   replay {x['replay_delta']['chain']:+.1f}")
        print(f"  vs hidden full   {fmt(x['noverifier_minus_hidden'])}")
        print(f"  vs hidden chain  {fmt(x['noverifier_minus_hidden_chain'])}")
        print("  chain coverage/EM-answered " + " | ".join(f"{nm} {v['coverage']:.1f}/{v['em_answered']:.1f}" for nm, v in a.items()))
        print("  tokens/calls/LLM s " + " | ".join(f"{nm} {v['prompt_tokens_mean']:,.0f}/{v['llm_calls_mean']:.2f}/{v['llm_s']:.1f}"
                                                  for nm, v in cs.items()))


if __name__ == "__main__":
    main()
