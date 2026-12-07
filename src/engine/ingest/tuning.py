"""Make the tuning set: sample from train by the rules in the [tuning] section of the dataset configuration.

The tuning set is for choosing parameters; dev is used only to report the final results. The sample is drawn to match the dev distribution:
- stratify_by = "<field>": the number of questions per group follows the dev proportions exactly (largest-remainder method);
  stratify_by = "type" takes the question type through the adapter (for MuSiQue the id prefix, e.g. "3hop1");
- filter = {<field> = "<value>"}: only questions satisfying the condition (e.g. HotpotQA: level = "hard").

    uv run python -m engine.ingest.tuning --dataset 2wiki
"""

import argparse
import datetime
import json
import math
import random
from collections import Counter

from engine import config
from engine.ingest.dataset import ADAPTERS, file_sha256, read_records, write_records


def group_of(record: dict, adapter, field: str) -> str:
    if field == "type":
        return adapter.question_type(record)
    return record[field]


def quotas(dev_counts: Counter, n: int) -> dict:
    """Split n questions among the groups by the dev proportions, with the largest-remainder method."""
    total = sum(dev_counts.values())
    exact = {}
    result = {}
    for group, count in dev_counts.items():
        exact[group] = n * count / total
        result[group] = math.floor(exact[group])

    # The missing questions go to the groups with the largest remainders (ties broken by group name, so it is always deterministic).
    remainders = []
    for group in exact:
        remainders.append((exact[group] - result[group], group))
    remainders.sort(reverse=True)
    missing = n - sum(result.values())
    for i in range(missing):
        group = remainders[i][1]
        result[group] += 1
    return result


def apply_filter(train: list[dict], dev: list[dict], conditions: dict) -> tuple[list[int], list[dict]]:
    """Positions of the train questions satisfying the condition, and dev filtered by the same condition (to get the proportions right)."""
    pool = list(range(len(train)))
    for field, value in conditions.items():
        kept = []
        for index in pool:
            if train[index].get(field) == value:
                kept.append(index)
        pool = kept

        dev_kept = []
        for record in dev:
            if record.get(field) == value:
                dev_kept.append(record)
        if len(dev_kept) > 0:
            dev = dev_kept
    return pool, dev


def sample_stratified(train, pool, dev, adapter, field, n, seed, dataset):
    dev_counts = Counter()
    for record in dev:
        dev_counts[group_of(record, adapter, field)] += 1
    target = quotas(dev_counts, n)

    picked = []
    for group in sorted(target):
        members = []
        for index in pool:
            if group_of(train[index], adapter, field) == group:
                members.append(index)
        need = target[group]
        if len(members) < need:
            raise SystemExit(f"group {group} has only {len(members)} questions, {need} needed")
        rng = random.Random(f"{seed}|{dataset}|{group}")
        picked.extend(rng.sample(members, need))
    return picked, target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()

    cfg = config.load(args.dataset)
    tuning_cfg = cfg["tuning"]
    seed = cfg["project"]["seed"]
    adapter = ADAPTERS[cfg["dataset"]["adapter"]]
    field = tuning_cfg.get("stratify_by")

    source_path = config.ROOT / tuning_cfg["source"]
    source_digest = file_sha256(source_path)
    expected_digest = tuning_cfg.get("source_sha256", "")
    if expected_digest != "" and source_digest != expected_digest:
        raise SystemExit(f"the source file does not match the recorded hash: {source_path}")

    train = read_records(source_path)
    dev_all = read_records(config.ROOT / cfg["splits"]["dev"]["file"])
    pool, dev = apply_filter(train, dev_all, tuning_cfg.get("filter", {}))

    if field:
        picked, target = sample_stratified(train, pool, dev, adapter, field, tuning_cfg["n"], seed, args.dataset)
    else:
        target = None
        rng = random.Random(f"{seed}|{args.dataset}")
        picked = rng.sample(pool, tuning_cfg["n"])
    picked.sort()

    items = []
    for index in picked:
        items.append(train[index])

    # Checks: no duplicate ids, no overlap with dev, the right quota for each group.
    tuning_ids = set()
    for record in items:
        tuning_ids.add(adapter.original_id(record))
    if len(tuning_ids) != len(items):
        raise SystemExit("the tuning set has duplicate ids")
    dev_ids = set()
    for record in dev_all:
        dev_ids.add(adapter.original_id(record))
    overlap = tuning_ids & dev_ids
    if len(overlap) > 0:
        raise SystemExit(f"{len(overlap)} tuning questions overlap dev")

    got = None
    if field:
        got = Counter()
        for record in items:
            got[group_of(record, adapter, field)] += 1
        if dict(got) != target:
            raise SystemExit(f"questions per group {dict(got)} differ from the quota {target}")

    out_path = config.ROOT / cfg["splits"]["tuning"]["file"]
    write_records(out_path, items)
    out_digest = file_sha256(out_path)

    meta = {
        "dataset": args.dataset,
        "source": tuning_cfg["source"],
        "source_sha256": source_digest,
        "source_rows": len(train),
        "filter": tuning_cfg.get("filter", {}),
        "eligible_rows": len(pool),
        "stratify_by": field,
        "quotas": target,
        "n": tuning_cfg["n"],
        "seed": seed,
        "source_indices": picked,
        "output_sha256": out_digest,
        "created_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    base_name = out_path.name.rsplit(".", 1)[0]
    meta_path = out_path.with_name(base_name + ".meta.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    if got is None:
        groups_text = "-"
    else:
        groups_text = str(dict(got))
    print(f"wrote {out_path.relative_to(config.ROOT)}: {len(items)} questions from {len(pool)} eligible questions | groups: {groups_text}")
    print(f"sha256 = {out_digest}")


if __name__ == "__main__":
    main()
