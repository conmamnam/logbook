"""IRCoT's input for the benchmark500 samples (28/11/2026, decisive test of engine v9, docs/protocol/preregistration.md section 5):
processed_data/<ircot name>/benchmark500.jsonl, built exactly as make_final500.py builds final500.jsonl (upstream's
processing_scripts applied to one raw dev instance, checked against IRCoT's own processed test records), for the question ids of
configs/samples/<dataset>_benchmark500.txt. No question text is printed.
    PYTHONPATH=src python baselines/ircot/adapter/make_benchmark500.py
"""
import datetime
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_final500 as base  # noqa: E402

from engine import config  # noqa: E402
from engine.eval.samples import read_sample  # noqa: E402
from engine.ingest.dataset import DatasetSplit  # noqa: E402

SAMPLE = "benchmark500"


def main():
    for ds, name in base.NAME.items():
        split = DatasetSplit(ds, "dev")
        original_of = {item["question_id"]: item["parsed"]["original_id"] for item in split.items}
        raws = base.read_jsonl(split.path) if ds == "musique" else json.loads(split.path.read_text(encoding="utf-8"))
        raw_of = {(r["id"] if ds == "musique" else r["_id"]): r for r in raws}
        transform = base.process_musique if ds == "musique" else base.process_2wiki
        checked = 0
        for ref in base.read_jsonl(base.PROCESSED / name / "test_subsampled.jsonl"):
            if ref["question_id"] in raw_of:
                mine = transform(raw_of[ref["question_id"]])
                keys = ("question_text", "answers_objects", "reasoning_steps") if ds == "musique" else ("question_text", "answers_objects")
                if any(mine[k] != ref[k] for k in keys):
                    sys.exit(f"{ds}: transform differs from IRCoT's processed record {ref['question_id']}")
                checked += 1
        ids = read_sample(ds, SAMPLE)
        records = [transform(raw_of[original_of[q]]) for q in ids]
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
        out = base.BASE / "ircot/work/processed_data" / name / f"{SAMPLE}.jsonl"
        out.write_text(text, encoding="utf-8")
        meta = {"dataset": ds, "sample": SAMPLE, "n": len(records), "source_file": str(split.path.relative_to(config.ROOT)),
                "source_sha256": split.sha256, "transform": "upstream processing_scripts, one instance (make_final500.py)",
                "transform_checked_on_ircot_test_records": checked,
                "sample_sha256": hashlib.sha256("".join(q + "\n" for q in ids).encode()).hexdigest(),
                "ircot_input_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "created_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}
        out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(ds, {k: meta[k] for k in ("n", "transform_checked_on_ircot_test_records", "sample_sha256", "ircot_input_sha256")})


if __name__ == "__main__":
    main()
