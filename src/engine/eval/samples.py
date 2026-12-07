"""Draw the question samples, stratified by question type. Tuning samples are for choosing the engine's design and
parameters; dev samples are only for reporting results.

- pilot500 (tuning): half of each question type of the tuning set (rounded by the largest-remainder method), used to choose.
  The other 500 tuning questions are the pool for few-shot examples, so an example is never a question being measured.
- check (tuning, --check): the rest of tuning minus the few-shot examples, used to check a choice made on pilot500.
- dev1000 (dev): 1,000 questions in exactly the question-type proportions of the whole dev set.
- dev1000b (dev, --dev1000b): 1,000 dev questions NOT in dev1000, in the question-type proportions of the remaining part, with
  the same seeding scheme (the string "<seed>|<benchmark>|dev1000b|<question type>").
- dev1000c (dev, --dev1000c): as above but excluding both dev1000 and dev1000b; 1,000 questions, or all remaining questions
  when fewer are left (MuSiQue has 417 left).
- confirm500 (--confirm500; configs/plan_engine_v5_prompts.json): 500 questions never used before, locked until engine v5 has
  been chosen on pilot500. HotpotQA and 2WikiMultihopQA: dev questions in no earlier sample (dev1000, dev1000b, dev1000c,
  ircot500). MuSiQue (dev exhausted): answerable train questions outside the tuning file that share no single-hop component id
  (the numbers of the MuSiQue id) with any tuning question outside pilot500 (the check sample and the current examples: every
  question a few-shot example, old or new, can come from). A MuSiQue type with fewer such questions than its quota is taken
  whole (4hop2: 5 of 13; decided by the project owner, 13/11/2026), so the MuSiQue sample has 492 questions. Quotas in the proportions of
  the whole dev set; seed string "<seed>|<benchmark>|confirm|<question type>".
The three dev samples are disjoint, so each held-out evaluation uses questions never seen before.

Each question type has its own random generator, seeded from the string "<seed>|<benchmark>|<sample>|<question type>": changing the
quota of one type does not change the sample of the others. Question types are used only for sampling; the system never sees them.

    uv run python -m engine.eval.samples --dataset hotpotqa
    uv run python -m engine.eval.samples --dataset hotpotqa --check
    uv run python -m engine.eval.samples --dataset hotpotqa --dev1000b
    uv run python -m engine.eval.samples --dataset hotpotqa --dev1000c
"""

import argparse
import datetime
import json
import random
from collections import Counter

from engine import config
from engine.ingest.dataset import DatasetSplit, file_sha256
from engine.ingest.tuning import quotas

# Sample name → (source split, number of questions).
SAMPLES = {
    "pilot500": ("tuning", 500),
    "dev1000": ("dev", 1000),
}


def sample_path(dataset: str, sample: str):
    return config.ROOT / "configs" / "samples" / f"{dataset}_{sample}.txt"


def read_sample(dataset: str, sample: str) -> list[str]:
    """Sorted list of the question_ids of a sample."""
    path = sample_path(dataset, sample)
    question_ids = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip() != "":
                question_ids.append(line.strip())
    return question_ids


def ids_by_group(split: DatasetSplit) -> dict:
    """Question type → list of question_ids (in question_id order, so the generator's input is always the same)."""
    groups = {}
    for key in split.answer_keys():
        if key.type not in groups:
            groups[key.type] = []
        groups[key.type].append(key.question_id)
    for group in groups:
        groups[group].sort()
    return groups


def draw(groups: dict, n: int, seed: int, dataset: str, sample: str) -> tuple[list[str], dict, dict]:
    group_sizes = Counter()
    for group in groups:
        group_sizes[group] = len(groups[group])
    target = quotas(group_sizes, n)

    picked = []
    seeds = {}
    for group in sorted(target):
        seed_text = f"{seed}|{dataset}|{sample}|{group}"
        seeds[group] = seed_text
        rng = random.Random(seed_text)
        chosen = rng.sample(groups[group], target[group])
        picked.extend(chosen)
    picked.sort()
    return picked, target, seeds


def write_sample(dataset: str, sample: str, split: DatasetSplit, picked: list[str], target: dict, seeds: dict):
    path = sample_path(dataset, sample)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for question_id in picked:
            f.write(question_id + "\n")

    meta = {
        "dataset": dataset,
        "sample": sample,
        "source_split": split.split,
        "source_file": str(split.path.relative_to(config.ROOT)),
        "source_sha256": split.sha256,
        "source_rows": len(split),
        "n": len(picked),
        "stratify_by": "type",
        "quotas": target,
        "seeds": seeds,
        "sha256": file_sha256(path),
        "created_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    meta_path = path.with_name(path.name.replace(".txt", ".meta.json"))
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {path.relative_to(config.ROOT)}: {len(picked)} questions | quota {target} | sha256 {meta['sha256']}")


def write_check_sample(dataset: str) -> None:
    """Check sample: the part of tuning not in the pilot sample and not a few-shot example.

    A choice made on the pilot sample is checked on this sample (never used for choosing). Needs
    configs/prompts/fewshot_<dataset>.json first, because the few-shot examples are removed.
    """
    split = DatasetSplit(dataset, "tuning")
    pilot = set(read_sample(dataset, "pilot500"))
    fewshot_path = config.ROOT / "configs" / "prompts" / f"fewshot_{dataset}.json"
    fewshot = json.loads(fewshot_path.read_text(encoding="utf-8"))
    examples = set()
    for example in fewshot["examples"]:
        examples.add(example["question_id"])

    picked = []
    for item in split.items:
        question_id = item["question_id"]
        if question_id not in pilot and question_id not in examples:
            picked.append(question_id)
    picked.sort()

    path = sample_path(dataset, "check")
    with open(path, "w", encoding="utf-8") as f:
        for question_id in picked:
            f.write(question_id + "\n")
    meta = {
        "dataset": dataset,
        "sample": "check",
        "rule": "tuning minus the pilot500 sample minus the few-shot examples",
        "source_sha256": split.sha256,
        "fewshot_file": str(fewshot_path.relative_to(config.ROOT)),
        "fewshot_sha256": file_sha256(fewshot_path),
        "n": len(picked),
        "sha256": file_sha256(path),
        "created_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    meta_path = path.with_name(path.name.replace(".txt", ".meta.json"))
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {path.relative_to(config.ROOT)}: {len(picked)} questions | sha256 {meta['sha256']}")


def write_dev1000b(dataset: str) -> None:
    """Second dev sample: 1,000 dev questions not in dev1000, stratified by question type."""
    if sample_path(dataset, "dev1000b").exists():
        raise SystemExit("the dev1000b sample already exists; it is not drawn again")
    cfg = config.load(dataset)
    split = DatasetSplit(dataset, "dev")
    used = set(read_sample(dataset, "dev1000"))
    groups = {}
    full_groups = ids_by_group(split)
    for group in full_groups:
        remaining = []
        for question_id in full_groups[group]:
            if question_id not in used:
                remaining.append(question_id)
        if len(remaining) > 0:
            groups[group] = remaining
    picked, target, seeds = draw(groups, 1000, cfg["project"]["seed"], dataset, "dev1000b")
    if len(set(picked)) != len(picked):
        raise SystemExit("the sample has duplicate question_ids")
    for question_id in picked:
        if question_id in used:
            raise SystemExit("the dev1000b sample overlaps dev1000")
    write_sample(dataset, "dev1000b", split, picked, target, seeds)


def write_dev1000c(dataset: str) -> None:
    """Third dev sample: at most 1,000 dev questions not in dev1000 or dev1000b, stratified by question type."""
    if sample_path(dataset, "dev1000c").exists():
        raise SystemExit("the dev1000c sample already exists; it is not drawn again")
    cfg = config.load(dataset)
    split = DatasetSplit(dataset, "dev")
    used = set(read_sample(dataset, "dev1000")) | set(read_sample(dataset, "dev1000b"))
    groups = {}
    remaining_total = 0
    full_groups = ids_by_group(split)
    for group in full_groups:
        remaining = []
        for question_id in full_groups[group]:
            if question_id not in used:
                remaining.append(question_id)
        if len(remaining) > 0:
            groups[group] = remaining
            remaining_total += len(remaining)
    n = 1000
    if remaining_total < n:
        n = remaining_total
    picked, target, seeds = draw(groups, n, cfg["project"]["seed"], dataset, "dev1000c")
    if len(set(picked)) != len(picked):
        raise SystemExit("the sample has duplicate question_ids")
    for question_id in picked:
        if question_id in used:
            raise SystemExit("the dev1000c sample overlaps dev1000 or dev1000b")
    write_sample(dataset, "dev1000c", split, picked, target, seeds)


def write_confirm500(dataset: str) -> None:
    """Confirmation sample of the engine v5 plan (see the module docstring)."""
    if sample_path(dataset, "confirm500").exists():
        raise SystemExit("the confirm500 sample already exists; it is not drawn again")
    cfg = config.load(dataset)
    dev_groups = ids_by_group(DatasetSplit(dataset, "dev"))
    dev_counts = Counter()
    for group in dev_groups:
        dev_counts[group] = len(dev_groups[group])
    target = quotas(dev_counts, 500)
    if dataset == "musique":
        split = DatasetSplit(dataset, "train")
        tuning = DatasetSplit(dataset, "tuning")
        tuning_ids = {item["question_id"] for item in tuning.items}
        pilot = set(read_sample(dataset, "pilot500"))
        components = set()
        for item in tuning.items:
            if item["question_id"] in pilot:
                continue
            components |= set(item["parsed"]["original_id"].split("__")[1].split("_"))
        groups = {}
        for item in split.items:
            original = item["parsed"]["original_id"]
            if item["question_id"] in tuning_ids or set(original.split("__")[1].split("_")) & components:
                continue
            groups.setdefault(original.split("__")[0], []).append(item["question_id"])
    else:
        split = DatasetSplit(dataset, "dev")
        used = set()
        for name in ("dev1000", "dev1000b", "dev1000c", "ircot500"):
            if sample_path(dataset, name).exists():
                used |= set(read_sample(dataset, name))
        groups = {}
        for group in dev_groups:
            remaining = [question_id for question_id in dev_groups[group] if question_id not in used]
            if remaining:
                groups[group] = remaining
    picked, seeds = [], {}
    for group in sorted(target):
        pool = sorted(groups.get(group, []))
        if len(pool) < target[group]:
            if dataset != "musique":
                raise SystemExit(f"only {len(pool)} questions of type {group} available, {target[group]} needed")
            print(f"{group}: only {len(pool)} questions available for a quota of {target[group]}; all are taken")
            target[group] = len(pool)
        seed_text = f"{cfg['project']['seed']}|{dataset}|confirm|{group}"
        seeds[group] = seed_text
        picked.extend(random.Random(seed_text).sample(pool, target[group]))
    picked.sort()
    if len(set(picked)) != len(picked):
        raise SystemExit("the sample has duplicate question_ids")
    write_sample(dataset, "confirm500", split, picked, target, seeds)


def write_final500(dataset: str) -> None:
    """Sample for the decisive test of a future engine (rule of the project owner, 22/11/2026): drawn before that engine is
    designed and never looked at. All benchmarks: answerable dev questions, 500 in the question-type proportions of the whole
    dev set, seed string "<seed>|<benchmark>|final500|<question type>", excluding IRCoT's prompt demonstrations and IRCoT's own
    dev tuning questions (its released dev_subsampled).
    HotpotQA and 2WikiMultihopQA: also excluding every question of an earlier dev sample (dev1000, dev1000b, dev1000c, ircot500,
    confirm500, fresh500), so the questions were never used in this project. MuSiQue: dev questions are allowed although the dev
    set was used during development (owner's decision, 22/11/2026), but a question sharing a single-hop component id (the
    numbers of the MuSiQue id) with a few-shot example is excluded: the engine's example pool (tuning questions outside pilot500)
    and IRCoT's demonstrations, whose sub-questions appear verbatim in prompts. Only question_ids are written; nothing about the
    questions is printed."""
    if sample_path(dataset, "final500").exists():
        raise SystemExit("the final500 sample already exists; it is not drawn again")
    cfg = config.load(dataset)
    split = DatasetSplit(dataset, "dev")
    dev_groups = ids_by_group(split)
    target = quotas(Counter({group: len(ids) for group, ids in dev_groups.items()}), 500)
    original_of = {key.question_id: key.original_id for key in split.answer_keys()}
    ircot_name = {"hotpotqa": "hotpotqa", "2wiki": "2wikimultihopqa", "musique": "musique"}[dataset]
    processed = config.ROOT.parent / "baselines/shared/downloads/ircot_processed/x/processed_data" / ircot_name
    demo_file = processed / "annotated_only_train.jsonl"
    demos = {json.loads(line)["question_id"] for line in open(demo_file, encoding="utf-8") if line.strip()}
    used = {q for q, original in original_of.items() if original in demos}
    reasons = {"ircot_demonstration": len(used)}
    ircot_dev_tuning = processed / "dev_subsampled.jsonl"  # IRCoT's own 100 dev tuning questions (upstream release)
    if ircot_dev_tuning.exists():
        tuned = {json.loads(line)["question_id"] for line in open(ircot_dev_tuning, encoding="utf-8") if line.strip()}
        extra = {q for q, original in original_of.items() if original in tuned} - used
        reasons["ircot_dev_tuning"] = len(extra)
        used |= extra
    if dataset == "musique":
        comps = lambda original: set(original.split("__")[1].split("_"))  # noqa: E731
        pilot = set(read_sample(dataset, "pilot500"))
        example_components = set().union(*(comps(d) for d in demos))
        for item in DatasetSplit(dataset, "tuning").items:
            if item["question_id"] not in pilot:
                example_components |= comps(item["parsed"]["original_id"])
        shared = {q for q, original in original_of.items() if comps(original) & example_components}
        reasons["shares_component_with_a_few_shot_example"] = len(shared - used)
        used |= shared
    else:
        earlier = set()
        for name in ("dev1000", "dev1000b", "dev1000c", "ircot500", "confirm500", "fresh500"):
            if sample_path(dataset, name).exists():
                earlier |= set(read_sample(dataset, name))
        reasons["in_an_earlier_sample"] = len(earlier - used)
        used |= earlier
    picked, seeds = [], {}
    for group in sorted(target):
        pool = sorted(q for q in dev_groups.get(group, []) if q not in used)
        if len(pool) < target[group]:
            raise SystemExit(f"type quota cannot be met ({len(pool)} < {target[group]})")
        seed_text = f"{cfg['project']['seed']}|{dataset}|final500|{group}"
        seeds[group] = seed_text
        picked.extend(random.Random(seed_text).sample(pool, target[group]))
    picked.sort()
    if len(set(picked)) != len(picked) or set(picked) & used:
        raise SystemExit("duplicate or excluded question_ids in the sample")
    path = sample_path(dataset, "final500")
    path.write_text("".join(q + "\n" for q in picked), encoding="utf-8")
    meta = {"dataset": dataset, "sample": "final500", "source_split": "dev", "source_file": str(split.path.relative_to(config.ROOT)),
            "source_sha256": split.sha256, "dev_questions": len(original_of), "excluded": reasons, "n": len(picked),
            "stratify_by": "type", "quotas": target, "seeds": seeds, "sha256": file_sha256(path),
            "sealed": "question_ids only; not to be read before the decisive test",
            "created_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}
    path.with_name(path.name.replace(".txt", ".meta.json")).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {path.relative_to(config.ROOT)}: {len(picked)} question_ids of {len(original_of)} dev questions, excluded {reasons}, sha256 {meta['sha256'][:16]}")


def write_benchmark500(dataset: str) -> None:
    """Sample for the decisive test of engine v9 (owner, 27/11/2026: "rút 500 dev mỗi bộ đặt tên benchmark500"), drawn before
    v9 is designed and never looked at. Same rule as final500 (answerable dev questions, 500 in the question-type proportions of
    the whole dev set, seed string "<seed>|<benchmark>|benchmark500|<question type>", excluding IRCoT's demonstrations and its
    dev tuning questions; MuSiQue also excludes questions sharing a single-hop component with a few-shot example), and in
    addition excluding every question of final500 (all benchmarks) and of ircot500 (MuSiQue: its questions were error-analysed
    during engine v6). HotpotQA and 2WikiMultihopQA keep final500's exclusion of every earlier dev sample. Only question_ids are
    written; nothing about the questions is printed."""
    if sample_path(dataset, "benchmark500").exists():
        raise SystemExit("the benchmark500 sample already exists; it is not drawn again")
    cfg = config.load(dataset)
    split = DatasetSplit(dataset, "dev")
    dev_groups = ids_by_group(split)
    target = quotas(Counter({group: len(ids) for group, ids in dev_groups.items()}), 500)
    original_of = {key.question_id: key.original_id for key in split.answer_keys()}
    ircot_name = {"hotpotqa": "hotpotqa", "2wiki": "2wikimultihopqa", "musique": "musique"}[dataset]
    processed = config.ROOT.parent / "baselines/shared/downloads/ircot_processed/x/processed_data" / ircot_name
    demos = {json.loads(line)["question_id"] for line in open(processed / "annotated_only_train.jsonl", encoding="utf-8") if line.strip()}
    used = {q for q, original in original_of.items() if original in demos}
    reasons = {"ircot_demonstration": len(used)}
    ircot_dev_tuning = processed / "dev_subsampled.jsonl"
    if ircot_dev_tuning.exists():
        tuned = {json.loads(line)["question_id"] for line in open(ircot_dev_tuning, encoding="utf-8") if line.strip()}
        extra = {q for q, original in original_of.items() if original in tuned} - used
        reasons["ircot_dev_tuning"] = len(extra)
        used |= extra
    if dataset == "musique":
        comps = lambda original: set(original.split("__")[1].split("_"))  # noqa: E731
        pilot = set(read_sample(dataset, "pilot500"))
        example_components = set().union(*(comps(d) for d in demos))
        for item in DatasetSplit(dataset, "tuning").items:
            if item["question_id"] not in pilot:
                example_components |= comps(item["parsed"]["original_id"])
        shared = {q for q, original in original_of.items() if comps(original) & example_components}
        reasons["shares_component_with_a_few_shot_example"] = len(shared - used)
        used |= shared
        names = ("final500", "ircot500")
    else:
        names = ("dev1000", "dev1000b", "dev1000c", "ircot500", "confirm500", "fresh500", "final500")
    earlier = set()
    for name in names:
        if sample_path(dataset, name).exists():
            earlier |= set(read_sample(dataset, name))
    reasons["in_an_earlier_sample"] = len(earlier - used)
    used |= earlier
    picked, seeds = [], {}
    for group in sorted(target):
        pool = sorted(q for q in dev_groups.get(group, []) if q not in used)
        if len(pool) < target[group]:
            raise SystemExit(f"type quota cannot be met ({len(pool)} < {target[group]})")
        seed_text = f"{cfg['project']['seed']}|{dataset}|benchmark500|{group}"
        seeds[group] = seed_text
        picked.extend(random.Random(seed_text).sample(pool, target[group]))
    picked.sort()
    if len(set(picked)) != len(picked) or set(picked) & used:
        raise SystemExit("duplicate or excluded question_ids in the sample")
    path = sample_path(dataset, "benchmark500")
    path.write_text("".join(q + "\n" for q in picked), encoding="utf-8")
    meta = {"dataset": dataset, "sample": "benchmark500", "source_split": "dev", "source_file": str(split.path.relative_to(config.ROOT)),
            "source_sha256": split.sha256, "dev_questions": len(original_of), "excluded": reasons, "excluded_samples": list(names),
            "n": len(picked), "stratify_by": "type", "quotas": target, "seeds": seeds, "sha256": file_sha256(path),
            "sealed": "question_ids only; not to be read before the decisive test of engine v9",
            "created_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}
    path.with_name(path.name.replace(".txt", ".meta.json")).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {path.relative_to(config.ROOT)}: {len(picked)} question_ids of {len(original_of)} dev questions, excluded {reasons}, sha256 {meta['sha256'][:16]}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--check", action="store_true", help="only make the check sample (needs the few-shot prompts)")
    parser.add_argument("--dev1000b", action="store_true", help="only make the second dev sample")
    parser.add_argument("--dev1000c", action="store_true", help="only make the third dev sample")
    parser.add_argument("--confirm500", action="store_true", help="only make the confirmation sample of the engine v5 plan")
    parser.add_argument("--final500", action="store_true", help="only make the sealed sample for a future decisive test")
    parser.add_argument("--benchmark500", action="store_true", help="only make the sealed sample for the decisive test of engine v9")
    args = parser.parse_args()

    if args.final500:
        write_final500(args.dataset)
        return
    if args.benchmark500:
        write_benchmark500(args.dataset)
        return

    if args.confirm500:
        write_confirm500(args.dataset)
        return

    if args.dev1000c:
        write_dev1000c(args.dataset)
        return

    if args.dev1000b:
        write_dev1000b(args.dataset)
        return

    if args.check:
        write_check_sample(args.dataset)
        return

    cfg = config.load(args.dataset)
    seed = cfg["project"]["seed"]

    for sample in SAMPLES:
        split_name, n = SAMPLES[sample]
        split = DatasetSplit(args.dataset, split_name)
        groups = ids_by_group(split)
        picked, target, seeds = draw(groups, n, seed, args.dataset, sample)

        # Check: no duplicates, the right quota for each type.
        if len(set(picked)) != len(picked):
            raise SystemExit("the sample has duplicate question_ids")
        got = Counter()
        type_of = {}
        for group in groups:
            for question_id in groups[group]:
                type_of[question_id] = group
        for question_id in picked:
            got[type_of[question_id]] += 1
        if dict(got) != target:
            raise SystemExit(f"questions per type {dict(got)} differ from the quota {target}")

        write_sample(args.dataset, sample, split, picked, target, seeds)


if __name__ == "__main__":
    main()
