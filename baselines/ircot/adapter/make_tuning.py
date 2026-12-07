"""Tuning questions for IRCoT's hyperparameter sweep, drawn from the train split instead of upstream's dev_subsampled.

    python make_tuning.py --processed ../../shared/downloads/ircot_processed/x/processed_data --out ../configs/tuning

For each dataset, 100 questions (the size of upstream's dev_subsampled) are drawn with seed 42 from IRCoT's own processed
train file (processed_data/<dataset>/train.jsonl, same format as the test file), leaving out the questions whose annotated
chains are IRCoT's prompt demonstrations (annotated_only_train.jsonl). Writes <out>/<dataset>/dev_subsampled.jsonl (the name
IRCoT's sweep reads) and dev_subsampled.meta.json (rule, seed, source SHA-256, question ids).
"""

import argparse
import hashlib
import json
import random
from pathlib import Path

DATASETS = ["hotpotqa", "2wikimultihopqa", "musique"]
SIZE = 100
SEED = 42


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", required=True)
    parser.add_argument("--out", default="../configs/tuning")
    args = parser.parse_args()
    for dataset in DATASETS:
        folder = Path(args.processed) / dataset
        demonstrations = set()
        with open(folder / "annotated_only_train.jsonl", encoding="utf-8") as f:
            for line in f:
                demonstrations.add(json.loads(line)["question_id"])
        lines = []
        with open(folder / "train.jsonl", encoding="utf-8") as f:
            for line in f:
                if json.loads(line)["question_id"] not in demonstrations:
                    lines.append(line)
        chosen = random.Random(SEED).sample(lines, SIZE)
        out = Path(args.out) / dataset
        out.mkdir(parents=True, exist_ok=True)
        (out / "dev_subsampled.jsonl").write_text("".join(chosen), encoding="utf-8")
        meta = {"dataset": dataset, "rule": f"{SIZE} questions of IRCoT's processed train.jsonl, prompt demonstrations "
                                           "(annotated_only_train.jsonl) left out, random.Random(42).sample",
                "seed": SEED, "train_sha256": sha256(folder / "train.jsonl"), "candidates": len(lines),
                "demonstrations_left_out": len(demonstrations),
                "question_ids": [json.loads(line)["question_id"] for line in chosen]}
        (out / "dev_subsampled.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"{dataset}: {SIZE} of {len(lines)} train questions ({len(demonstrations)} demonstrations left out)")


if __name__ == "__main__":
    main()
