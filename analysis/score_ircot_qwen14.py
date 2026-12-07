"""IRCoT with Qwen2.5-14B on benchmark500 MuSiQue (amendment 3, scale check), scored exactly as IRCoT 7B in score_benchmark500.py:
first-sentence cut (ircot_cut_benchmark500.py), official EM / F1 with aliases, paired bootstrap + exact McNemar against Logbook 14B.
Cost from the IRCoT LLM call log; the single call logged at 12:59 UTC belongs to the start that stopped on the model-name setting
(docs/protocol/post_lock_plan.md, 12:59) and is excluded.
Run: baselines/ircot/env/.venv/bin/python analysis/ircot_cut_benchmark500.py is not used (its input folder is fixed to outputs/main);
the cut is done here with the same function. Needs spacy: run with the IRCoT env for the cut step (--cut), then this repository's environment.
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "outputs/postlock"
CUT = D / "ircot_benchmark500_qwen14/ircot_cut_benchmark500.json"

if "--cut" in sys.argv:
    sys.path.insert(0, str(ROOT / "baselines/shared/scoring")); sys.path.insert(0, str(ROOT / "baselines/ircot/adapter"))
    import official_score
    from first_sentence import cut
    p = D / "ircot_benchmark500_qwen14/ircot_qa_qwen14_musique_p1.json"
    out = {"musique": {q: cut(official_score.as_string(v)) for q, v in json.loads(p.read_text()).items()}}
    CUT.write_text(json.dumps(out)); print({k: len(v) for k, v in out.items()}); sys.exit()

sys.path.insert(0, str(ROOT / "analysis"))
from score_benchmark500 import paired, load, cost, c  # noqa: E402
from engine.ingest.dataset import DatasetSplit  # noqa: E402

ds = "musique"
V9 = load(D / f"engine_v9_open_hybrid_qwen14_benchmark500/{ds}/trace.jsonl")
ids = sorted(V9); assert len(ids) == 500
keys = {k.question_id: k for k in DatasetSplit(ds, "dev").answer_keys()}
gold = c.gold_answers(ds, "dev"); score = c.make_scorer(ds)
oid = {q: keys[q].original_id for q in ids}; ir = json.load(open(CUT))[ds]
assert all(oid[q] in ir for q in ids), "IRCoT misses questions"
s = lambda a, q: score(a or "", gold[oid[q]])  # noqa: E731
v9 = [s(V9[q]["final_answer"], q)["em"] for q in ids]; irc = [s(ir[oid[q]], q)["em"] for q in ids]
f1 = lambda f: sum(s(f(q), q)["f1"] for q in ids) / 500  # noqa: E731
calls = [json.loads(x) for x in open(D / "runs_vm/benchmark500_qwen14/llm_calls_ircot_qwen14_musique.jsonl")]
calls = [x for x in calls if x["time"] >= "2026-12-02T13:02:44"]
ir_cost = {"prompt_tokens_mean": sum(x["prompt_tokens"] for x in calls) / 500, "llm_calls_mean": len(calls) / 500,
           "llm_s": sum(x["total_duration_ns"] for x in calls) / 1e9 / 500}
c9 = cost(V9, ids); h1 = paired(v9, irc)
res = {"em": {"v9": sum(v9) / 500, "ircot": sum(irc) / 500},
       "f1": {"v9": f1(lambda q: V9[q]["final_answer"]), "ircot": f1(lambda q: ir[oid[q]])},
       "v9_minus_ircot": h1, "cost": {"v9": c9, "ircot": ir_cost}, "token_ratio": c9["prompt_tokens_mean"] / ir_cost["prompt_tokens_mean"]}
(ROOT / "results/ircot_qwen14_scores.json").write_text(json.dumps(res, indent=1))
print(f"EM Logbook {res['em']['v9']:.3f} | IRCoT {res['em']['ircot']:.3f}; F1 {res['f1']['v9']:.3f} | {res['f1']['ircot']:.3f}")
print(f"Logbook - IRCoT {h1['diff']:+.1f} [{h1['lo']:+.1f}, {h1['hi']:+.1f}] {h1['verdict']}; {h1['better']}/{h1['worse']}; p {h1['mcnemar_p']:.3g}")
print(f"tokens Logbook {c9['prompt_tokens_mean']:,.0f} vs IRCoT {ir_cost['prompt_tokens_mean']:,.0f} = {res['token_ratio']*100:.0f}%; "
      f"calls {c9['llm_calls_mean']:.1f} vs {ir_cost['llm_calls_mean']:.1f}; LLM s {c9['llm_s']:.1f} vs {ir_cost['llm_s']:.1f}")
