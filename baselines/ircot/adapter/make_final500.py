"""IRCoT's input for the sealed final500 samples (25/11/2026): processed_data/<ircot name>/final500.jsonl, in IRCoT's processed
format, for the question ids of configs/samples/<dataset>_final500.txt (dev split). No question text is printed.

The transform is upstream's processing_scripts (process_musique.py, process_2wikimultihopqa.py) applied to one raw dev instance;
it is checked against IRCoT's own processed test_subsampled.jsonl records (also drawn from dev) on every question id they share
with the dev file, and the script stops on any difference.
    PYTHONPATH=src python baselines/ircot/adapter/make_final500.py   (imported by make_benchmark500.py)
"""
import datetime, hashlib, json, sys
from pathlib import Path

from engine import config
from engine.eval.samples import read_sample
from engine.eval.fresh_sample import process_2wiki
from engine.ingest.dataset import DatasetSplit

BASE = config.ROOT / "baselines"
PROCESSED = BASE / "shared/downloads/ircot_processed/x/processed_data"
NAME = {"musique": "musique", "2wiki": "2wikimultihopqa"}


def read_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def process_musique(raw: dict) -> dict:
    """upstream processing_scripts/process_musique.py, one instance."""
    number_to_answer, sentences = {}, []
    for index, step in enumerate(raw["question_decomposition"]):
        question = step["question"]
        for n in range(1, 10):
            if f"#{n}" in step["question"] and n in number_to_answer:
                question = question.replace(f"#{n}", number_to_answer[n])
        number_to_answer[index + 1] = step["answer"]
        sentences.append(" >>>> ".join([question.strip(), step["answer"].strip()]))
    return {"question_id": raw["id"], "question_text": raw["question"],
            "contexts": [{"idx": i, "paragraph_text": p["paragraph_text"].strip(), "title": p["title"].strip(),
                          "is_supporting": p["is_supporting"]} for i, p in enumerate(raw["paragraphs"])],
            "answers_objects": [{"number": "", "date": {"day": "", "month": "", "year": ""}, "spans": [raw["answer"]]}],
            "reasoning_steps": sentences}


def main():
    for ds, name in NAME.items():
        split = DatasetSplit(ds, "dev")
        original_of = {item["question_id"]: item["parsed"]["original_id"] for item in split.items}
        raws = read_jsonl(split.path) if ds == "musique" else json.loads(split.path.read_text(encoding="utf-8"))
        raw_of = {(r["id"] if ds == "musique" else r["_id"]): r for r in raws}
        transform = process_musique if ds == "musique" else process_2wiki
        checked = 0
        for ref in read_jsonl(PROCESSED / name / "test_subsampled.jsonl"):
            if ref["question_id"] in raw_of:
                mine = transform(raw_of[ref["question_id"]])
                keys = ("question_text", "answers_objects", "reasoning_steps") if ds == "musique" else ("question_text", "answers_objects")  # test_subsampled contexts are remapped by upstream subsampling
                if any(mine[k] != ref[k] for k in keys):
                    sys.exit(f"{ds}: transform differs from IRCoT's processed record {ref['question_id']}")
                checked += 1
        ids = read_sample(ds, "final500")
        records = [transform(raw_of[original_of[q]]) for q in ids]
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
        out = BASE / "ircot/work/processed_data" / name / "final500.jsonl"
        out.write_text(text, encoding="utf-8")
        meta = {"dataset": ds, "sample": "final500", "n": len(records), "source_file": str(split.path.relative_to(config.ROOT)),
                "source_sha256": split.sha256, "transform": "upstream processing_scripts, one instance",
                "transform_checked_on_ircot_test_records": checked,
                "sample_sha256": hashlib.sha256("".join(q + "\n" for q in ids).encode()).hexdigest(),
                "ircot_input_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "created_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}
        out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(ds, {k: meta[k] for k in ("n", "transform_checked_on_ircot_test_records", "ircot_input_sha256")})


if __name__ == "__main__":
    main()
