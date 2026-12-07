"""Score an engine run on IRCoT's 500 test questions with the official scripts and compare it with IRCoT's released predictions.

    ../../ircot/env/.venv/bin/python compare_ircot.py --dataset musique --engine export_musique.json --out result_musique.json

--engine is a JSON file of answers per question keyed by original id (the analysis scripts call the functions instead).

Per question, answer EM, F1, precision and recall are computed with the official scoring functions themselves, imported from
../official_evaluation (2WikiMQA: 2wikimultihop_evaluate_v1.1.py, gold answer plus its Wikidata aliases, each metric maximised
over the gold answers as that script does; MuSiQue: metrics/answer.py of the official repo, gold answer plus answer_aliases).
MuSiQue's official script reports only EM and F1; precision and recall are taken from the same token overlap with MuSiQue's
own normalisation, maximised over the gold answers as the 2WikiMQA script does. The dataset means of EM and F1 (and precision
and recall for 2WikiMQA) are checked against official_score.py, which runs the official script as IRCoT does; the script stops
if they differ.

Compared systems (released test predictions, ../downloads/ircot_predictions/x/predictions): IRCoT with Flan-T5-XL and
Flan-T5-Large, OneR with Codex and Flan-T5-Large, prompt sets 1-3 each. Each is reported as the mean of its three prompt sets,
as in the IRCoT paper. Paired bootstrap over questions (2,000 resamples, seed 42, 95% interval) of each engine row against
each prompt set, for EM and F1.
"""

import argparse
import importlib.util
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import official_score  # noqa: E402

OFFICIAL = HERE.parent / "official_evaluation"
PREDICTIONS = HERE.parent / "downloads/ircot_predictions/x/predictions"
NAME = {"musique": "musique", "2wiki": "2wikimultihopqa"}
SYSTEMS = ["ircot_qa_flan_t5_xl", "ircot_qa_flan_t5_large", "oner_qa_codex", "oner_qa_flan_t5_large"]
PROMPT_SETS = {"p1": "best", "p2": "best_p1_to_p2", "p3": "best_p1_to_p3"}
METRICS = ["em", "f1", "precision", "recall"]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def gold_answers(dataset, split="dev"):
    """original id -> list of gold answer strings, as the official script builds them (split = train: MuSiQue's train file,
    for the fresh test sample)."""
    gold = {}
    if dataset == "musique":
        with open(official_score.raw_path("musique", split), encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                gold[record["id"]] = [record["answer"]] + record["answer_aliases"]
        return gold
    official_score.raw_path(NAME[dataset], split)  # stops for a split without a raw file
    aliases = {}
    with open(official_score.ALIASES_2WIKI, encoding="utf-8") as f:
        for line in f:
            one = json.loads(line)
            aliases[one["Q_id"]] = set(one["aliases"] + one["demonyms"])
    with open(official_score.RAW["2wikimultihopqa"], encoding="utf-8") as f:
        for record in json.load(f):
            answers = {record["answer"]}
            if record["answer_id"] in aliases and aliases[record["answer_id"]]:
                answers.update(aliases[record["answer_id"]])
            gold[record["_id"]] = sorted(answers)
    return gold


def make_scorer(dataset):
    if dataset == "2wiki":
        module = load_module("wiki2_eval", OFFICIAL / "2wikimultihopqa" / "2wikimultihop_evaluate_v1.1.py")

        def score(prediction, golds):
            metrics = {"em": 0, "f1": 0, "prec": 0, "recall": 0}
            module.update_answer(metrics, prediction, golds)
            return {"em": metrics["em"], "f1": metrics["f1"], "precision": metrics["prec"], "recall": metrics["recall"]}
        return score
    sys.path.insert(0, str(OFFICIAL / "musique"))
    answer = load_module("musique_answer", OFFICIAL / "musique" / "metrics" / "answer.py")

    def overlap(prediction, gold):
        pred_tokens, gold_tokens = answer.get_tokens(prediction), answer.get_tokens(gold)
        if len(pred_tokens) == 0 or len(gold_tokens) == 0:
            same = float(pred_tokens == gold_tokens)
            return same, same
        common = sum((answer.collections.Counter(pred_tokens) & answer.collections.Counter(gold_tokens)).values())
        return common / len(pred_tokens), common / len(gold_tokens)

    def score(prediction, golds):
        em = answer.metric_max_over_ground_truths(answer.compute_exact, prediction, golds)
        f1 = answer.metric_max_over_ground_truths(answer.compute_f1, prediction, golds)
        pairs = [overlap(prediction, gold) for gold in golds]
        return {"em": float(em), "f1": float(f1), "precision": max(p for p, _ in pairs), "recall": max(r for _, r in pairs)}
    return score


def paired_bootstrap(first, second, rounds=2000, seed=42):
    rng = random.Random(seed)
    size = len(first)
    differences = []
    for _ in range(rounds):
        total = 0.0
        for _ in range(size):
            index = rng.randrange(size)
            total += first[index] - second[index]
        differences.append(total / size)
    differences.sort()
    mean = sum(a - b for a, b in zip(first, second)) / size
    return {"difference": mean, "low": differences[int(0.025 * rounds)], "high": differences[int(0.975 * rounds)]}


def mean(values):
    return sum(values) / len(values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=sorted(NAME))
    parser.add_argument("--engine", required=True)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    engine = json.loads(Path(args.engine).read_text(encoding="utf-8"))
    ids = sorted(engine["rows"])
    gold = gold_answers(args.dataset)
    score = make_scorer(args.dataset)
    name = NAME[args.dataset]

    answers = {}  # system -> {qid: answer}
    for row in engine["rows"][ids[0]]:
        answers["engine/" + row] = {q: engine["rows"][q][row]["answer"] for q in ids}
    for system in SYSTEMS:
        for prompt_set, folder in PROMPT_SETS.items():
            path = PREDICTIONS / f"{system}_{name}____{system.split('_qa_')[0]}_qa____{name}_to_{name}__{folder}" / \
                f"prediction__{name}_to_{name}__test_subsampled.json"
            released = json.loads(path.read_text(encoding="utf-8"))
            if set(released) != set(ids):
                raise SystemExit(f"{path.parent.name}: question ids differ from the engine's")
            answers[f"{system}/{prompt_set}"] = {q: official_score.as_string(released[q]) for q in ids}

    per_question = {}
    summary = {}
    for system, predicted in answers.items():
        values = {metric: [] for metric in METRICS}
        for q in ids:
            one = score(predicted[q], gold[q])
            for metric in METRICS:
                values[metric].append(one[metric])
        per_question[system] = values
        summary[system] = {metric: mean(values[metric]) for metric in METRICS}
        official = official_score.score(name, predicted, args.python)
        for metric in official:
            if metric != "count" and abs(round(summary[system][metric], 3) - official[metric]) > 0.0015:
                raise SystemExit(f"{system}: per-question {metric} {summary[system][metric]:.4f} != official {official[metric]}")
        summary[system]["official"] = official

    for system in SYSTEMS:
        summary[system + "/mean3"] = {metric: mean([summary[f"{system}/{p}"][metric] for p in PROMPT_SETS])
                                      for metric in METRICS}

    retrieval = {}
    for row in engine["rows"][ids[0]]:
        one = {}
        for key in ("llm_calls", "prompt_tokens", "completion_tokens", "r5", "r_shown", "r_paragraphs"):
            one[key] = mean([engine["rows"][q][row][key] for q in ids])
        for key in ("escalated", "abstained"):
            if key in engine["rows"][ids[0]][row]:
                one[key] = mean([float(engine["rows"][q][row][key]) for q in ids])
        retrieval["engine/" + row] = one

    comparisons = {}
    for row in ("accurate", "accurate_abstain", "economical", "self_ask", "single"):
        for system in SYSTEMS[:2] + SYSTEMS[2:]:
            for prompt_set in PROMPT_SETS:
                for metric in ("em", "f1"):
                    key = f"engine/{row} vs {system}/{prompt_set} {metric}"
                    comparisons[key] = paired_bootstrap(per_question["engine/" + row][metric],
                                                        per_question[f"{system}/{prompt_set}"][metric])

    result = {"dataset": args.dataset, "questions": len(ids), "engine_run": engine["run"], "answers": summary,
              "engine_cost_and_recall": retrieval, "comparisons": comparisons}
    Path(args.out).write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"{args.dataset}: {len(ids)} questions; per-question means match the official script for every system")


if __name__ == "__main__":
    main()
