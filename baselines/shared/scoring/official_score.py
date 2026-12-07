"""Score answer predictions with the official scripts exactly as IRCoT's `evaluate.py --official` does.

    python official_score.py --dataset musique --predictions <prediction json: {question_id: answer}> [--out metrics.json]
    python official_score.py --dataset musique --split train --predictions <...>   (MuSiQue fresh500, drawn from train)

Mirrors `official_evaluate_by_dicts` of IRCoT (upstream commit 3c1820f, evaluate.py): the gold records of the questions are
taken from the raw dev file of the dataset (the 500 test questions of IRCoT are drawn from the dev split), the predictions
get the same dummy support fields, the official script runs in its own directory, and the reported numbers are rounded to
three decimals as IRCoT rounds them. Official scripts: ../official_evaluation/<dataset> at the commits of IRCoT's
download/official_eval.sh. split = train takes the gold records from MuSiQue's raw train file instead (used by an earlier
test of the study, not by the reported runs); the official
script reads them the same way. HotpotQA needs hotpot_dev_distractor_v1.json (not downloaded yet).
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASELINES = HERE.parent.parent
OFFICIAL = HERE.parent / "official_evaluation"
RAW = {
    "musique": BASELINES / "shared/downloads/musique/x/data/musique_ans_v1.0_dev.jsonl",
    "2wikimultihopqa": BASELINES / "shared/downloads/2wiki/x/data_ids/dev.json",
    "hotpotqa": BASELINES / "shared/downloads/hotpotqa/hotpot_dev_distractor_v1.json",
}
RAW_SPLIT = {("musique", "train"): BASELINES / "shared/downloads/musique/x/data/musique_ans_v1.0_train.jsonl"}
ALIASES_2WIKI = BASELINES.parent / "datasets/2wiki/id_aliases.json"


def as_string(prediction):
    if isinstance(prediction, list):
        return str(prediction[0]) if len(prediction) == 1 else " ".join(str(e) for e in prediction)
    return str(prediction)


def raw_path(dataset: str, split: str = "dev") -> Path:
    if split == "dev":
        return RAW[dataset]
    if (dataset, split) not in RAW_SPLIT:
        raise SystemExit(f"no raw file for {dataset} {split}")
    return RAW_SPLIT[dataset, split]


def score(dataset: str, predictions: dict, python: str, split: str = "dev") -> dict:
    predictions = {qid: as_string(p) for qid, p in predictions.items()}
    ids = list(predictions)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        gold_path, pred_path, out_path = tmp / "gold", tmp / "pred", tmp / "out"
        if dataset == "musique":
            keyed = {}
            with open(raw_path(dataset, split), encoding="utf-8") as f:
                for line in f:
                    record = json.loads(line)
                    keyed[record["id"]] = record
            gold_path.write_text("".join(json.dumps(keyed[q]) + "\n" for q in ids), encoding="utf-8")
            pred_path.write_text("".join(json.dumps({"id": q, "predicted_answer": predictions[q],
                                                     "predicted_support_idxs": [0, 1], "predicted_answerable": True}) + "\n"
                                         for q in ids), encoding="utf-8")
            command = [python, "evaluate_v1.0.py", str(pred_path), str(gold_path), "--output_filepath", str(out_path)]
        elif dataset in ("2wikimultihopqa", "hotpotqa"):
            original = json.loads(raw_path(dataset, split).read_text(encoding="utf-8"))
            wanted = set(ids)
            gold_path.write_text(json.dumps([d for d in original if d["_id"] in wanted]), encoding="utf-8")
            data = {"answer": predictions, "sp": {q: [["", 0]] for q in ids}}
            if dataset == "2wikimultihopqa":
                data["evidence"] = {q: ["", "", ""] for q in ids}
                command = [python, "2wikimultihop_evaluate_v1.1.py", str(pred_path), str(gold_path), str(ALIASES_2WIKI)]
            else:
                command = [python, "hotpot_evaluate_v1.py", str(pred_path), str(gold_path)]
            pred_path.write_text(json.dumps(data), encoding="utf-8")
        else:
            raise SystemExit(f"unknown dataset {dataset}")
        if dataset == "musique":
            subprocess.run(command, cwd=OFFICIAL / dataset, check=True, stdout=subprocess.DEVNULL)
            raw = json.loads(out_path.read_text())
            return {"f1": round(raw["answer_f1"], 3), "em": round(raw["answer_em"], 3), "count": len(ids)}
        result = subprocess.run(command, cwd=OFFICIAL / dataset, check=True, capture_output=True, text=True)
        text = result.stdout.strip()  # IRCoT reads the whole output file
        if dataset == "2wikimultihopqa":
            raw = json.loads(text)
            return {"f1": round(raw["f1"] / 100, 3), "em": round(raw["em"] / 100, 3), "precision": round(raw["prec"] / 100, 3),
                    "recall": round(raw["recall"] / 100, 3), "count": len(ids)}
        raw = eval(text)  # the HotpotQA script prints a Python dict, read with eval() by IRCoT too
        return {"f1": round(raw["f1"], 3), "em": round(raw["em"], 3), "precision": round(raw["prec"], 3),
                "recall": round(raw["recall"], 3), "count": len(ids)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=sorted(RAW))
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--split", default="dev", choices=["dev", "train"])
    parser.add_argument("--out")
    args = parser.parse_args()
    metrics = score(args.dataset, json.loads(Path(args.predictions).read_text(encoding="utf-8")), args.python, args.split)
    print(json.dumps(metrics))
    if args.out:
        Path(args.out).write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
