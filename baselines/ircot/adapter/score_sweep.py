"""Score the hyperparameter sweep on the tuning questions with upstream's own evaluation
(evaluate.py: load_ground_truths + evaluate_by_dicts, DropAnswerEmAndF1, as run.py uses to pick the best configuration),
on the primary-row answers (first_sentence.cut) and on upstream's answers. Best = highest answer F1 on the primary row;
ties keep the first configuration in upstream's loop order (bm25_retrieval_count, then distractor_count, ascending).
Also lists every answer the cut changes.
    cd work && ../env/.venv/bin/python ../adapter/score_sweep.py <system_dataset prefix, e.g. ircot_qa_llama_musique> <out.json>"""
import copy, json, os, re, sys
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import evaluate as up
from first_sentence import cut

prefix, out = sys.argv[1], sys.argv[2]
ds = "musique" if prefix.endswith("musique") else "2wikimultihopqa"
gold_path = f"processed_data/{ds}/dev_subsampled.jsonl"
cfgs = sorted([f for f in os.listdir("instantiated_configs") if f.startswith(prefix + "____prompt_set_1___")],
              key=lambda f: tuple(int(x) for x in re.findall(r"__(\d+)", f.split("prompt_set_1")[1])))
rows, changes = [], []
for cfg in cfgs:
    name = cfg[:-len(".jsonnet")]
    pred_path = f"predictions/sweep/{name}.json"
    if not os.path.exists(pred_path):
        rows.append({"config": name, "status": "missing"}); continue
    config = up.load_experiment_config(f"instantiated_configs/{cfg}")
    gold = up.load_ground_truths(copy.deepcopy(config), gold_path)
    raw = up.load_predictions(pred_path)
    if len(raw) != len(gold):
        rows.append({"config": name, "status": f"{len(raw)}/{len(gold)} answers"}); continue
    cutp = {q: cut(a) for q, a in raw.items()}
    m_raw = up.evaluate_by_dicts("answer", gold, raw)
    m_cut = up.evaluate_by_dicts("answer", gold, cutp)
    changed = [q for q in raw if cutp[q] != str(raw[q]).strip().rstrip(".")]
    for q in changed:
        changes.append({"config": name, "qid": q, "before": raw[q], "after": cutp[q]})
    k, d = re.findall(r"__(\d+)", name.split("prompt_set_1")[1])
    rows.append({"config": name, "bm25_retrieval_count": int(k), "distractor_count": int(d),
                 "f1_cut": m_cut["f1"], "em_cut": m_cut["em"], "f1_upstream": m_raw["f1"], "em_upstream": m_raw["em"],
                 "answers_cut": len(changed)})
done = [r for r in rows if "f1_cut" in r]
def best(key):
    b = None
    for r in done:
        if b is None or r[key] > b[key]:
            b = r
    return b
result = {"prefix": prefix, "configs": rows, "complete": len(done) == len(cfgs),
          "best_primary": best("f1_cut"), "best_upstream": best("f1_upstream"), "changed_answers": changes}
json.dump(result, open(out, "w"), indent=1, ensure_ascii=False)
for r in rows:
    if "f1_cut" in r:
        print(f"K={r['bm25_retrieval_count']} d={r['distractor_count']}: F1 cut {r['f1_cut']:.3f} (EM {r['em_cut']:.3f}) | upstream {r['f1_upstream']:.3f} (EM {r['em_upstream']:.3f}) | cut {r['answers_cut']}")
    else:
        print(r)
print("best (primary, cut):", result["best_primary"]["config"].split("prompt_set_1___")[1], result["best_primary"]["f1_cut"])
print("best (upstream answers):", result["best_upstream"]["config"].split("prompt_set_1___")[1], result["best_upstream"]["f1_upstream"])
