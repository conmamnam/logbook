"""Load the context sentences of a split into Qdrant.

    uv run python -m engine.ingest.to_qdrant --dataset hotpotqa --split dev
    uv run python -m engine.ingest.to_qdrant --dataset hotpotqa --split dev --limit 100 --collection hotpotqa_trial --recreate
    uv run python -m engine.ingest.to_qdrant --dataset 2wiki --split tuning --append --snapshot
"""

import argparse
import datetime
import json
import random
import time
from collections import Counter

from qdrant_client import QdrantClient

from engine import config
from engine.ingest.dataset import DatasetSplit, make_question_id
from engine.ingest.embedding import Embedder, with_title
from engine.ingest.qdrant_store import create_collection, point, pool_filter, question_ids_filter

LABEL_FIELDS = {"answer", "answers", "supporting", "supporting_facts", "type", "level", "original_id"}


# ---------------------------------------------------------------- checks before loading

def check_question_ids(ds: DatasetSplit, keys: list) -> None:
    scheme = ds.cfg["ids"]["scheme"]
    seen = set()
    for key in keys:
        if key.question_id in seen:
            raise SystemExit(f"duplicate question_id: {key.question_id}")
        seen.add(key.question_id)
        if key.question_id != make_question_id(ds.dataset, key.original_id, scheme):
            raise SystemExit(f"question_id does not follow the rule in the configuration: {key.question_id}")


def check_sentence_ids(sentences: list) -> None:
    seen = set()
    for sentence in sentences:
        if sentence.sentence_id in seen:
            raise SystemExit(f"duplicate sentence_id: {sentence.sentence_id}")
        seen.add(sentence.sentence_id)


def find_unresolved_supporting(keys: list, sentences: list) -> list:
    """Gold supporting sentences (or paragraphs) not found in the pool. This is a problem of the source data, only reported."""
    sentence_keys = set()
    paragraph_keys = set()
    for sentence in sentences:
        sentence_keys.add((sentence.question_id, sentence.title, sentence.sentence_index))
        paragraph_keys.add((sentence.question_id, sentence.paragraph_index))

    unresolved = []
    for key in keys:
        for gold in key.supporting:
            if gold.get("sentence_index") is None:
                # Datasets scored by paragraph (MuSiQue): the paragraph only has to exist.
                if (key.question_id, gold["paragraph_index"]) not in paragraph_keys:
                    unresolved.append((key.question_id, gold["title"], gold["paragraph_index"]))
            else:
                if (key.question_id, gold["title"], gold["sentence_index"]) not in sentence_keys:
                    unresolved.append((key.question_id, gold["title"], gold["sentence_index"]))
    return unresolved


def has_duplicate_titles(question) -> bool:
    titles = set()
    for paragraph in question.paragraphs:
        titles.add(paragraph.title)
    return len(titles) < len(question.paragraphs)


def gold_paragraph_positions(question, key) -> set:
    """Positions of the supporting paragraphs in the pool, to see whether paragraph order leaks the answer."""
    by_index = True
    for gold in key.supporting:
        if "paragraph_index" not in gold:
            by_index = False

    positions = set()
    if by_index:
        for gold in key.supporting:
            positions.add(gold["paragraph_index"])
        return positions

    # HotpotQA / 2Wiki: supporting sentences are given by title; take the first position of that title in the pool.
    first_position = {}
    for paragraph in question.paragraphs:
        if paragraph.title not in first_position:
            first_position[paragraph.title] = paragraph.paragraph_index
    for gold in key.supporting:
        if gold["title"] in first_position:
            positions.add(first_position[gold["title"]])
    return positions


def pre_checks(ds: DatasetSplit, limit: int) -> dict:
    keys = list(ds.answer_keys(limit))
    questions = list(ds.questions(limit))
    sentences = list(ds.context_sentences(limit))

    check_question_ids(ds, keys)
    check_sentence_ids(sentences)
    unresolved = find_unresolved_supporting(keys, sentences)

    empty_sentences = 0
    for sentence in sentences:
        if sentence.text.strip() == "":
            empty_sentences += 1

    supporting_total = 0
    for key in keys:
        supporting_total += len(key.supporting)

    duplicate_title_pools = 0
    position_counts = Counter()
    for question, key in zip(questions, keys):
        if has_duplicate_titles(question):
            duplicate_title_pools += 1
        for position in gold_paragraph_positions(question, key):
            position_counts[position] += 1

    total_positions = sum(position_counts.values())
    if total_positions == 0:
        total_positions = 1
    position_pct = {}
    for position in sorted(position_counts):
        position_pct[position] = round(100 * position_counts[position] / total_positions, 1)

    return {
        "questions": len(keys),
        "sentences": len(sentences),
        "empty_sentences": empty_sentences,
        "supporting_total": supporting_total,
        "supporting_unresolved": len(unresolved),
        "supporting_unresolved_examples": unresolved[:5],
        "pools_with_duplicate_titles": duplicate_title_pools,
        "gold_paragraph_position_pct": position_pct,
    }


# ---------------------------------------------------------------- checks after loading

def payload_keys(points) -> set:
    keys = set()
    for p in points:
        for name in p.payload:
            keys.add(name)
    return keys


def post_checks(client: QdrantClient, name: str, ds: DatasetSplit, limit: int, expected: int, allowed: set) -> dict:
    """expected = number of points before loading + number of sentences of this split (splits do not share ids)."""
    count = client.count(name, exact=True).count
    if count != expected:
        raise SystemExit(f"point count {count} differs from the expected count {expected}")

    sample, _ = client.scroll(name, limit=1000, with_payload=True)
    found_keys = payload_keys(sample)
    if len(found_keys - allowed) > 0:
        raise SystemExit(f"the payload has fields outside the allowed list: {found_keys - allowed}")
    if len(found_keys & LABEL_FIELDS) > 0:
        raise SystemExit("the payload has an answer field")

    # Round trip: the pools of 20 random questions read back from Qdrant must match the source data sentence by sentence.
    expected_pools = {}
    for s in ds.context_sentences(limit):
        if s.question_id not in expected_pools:
            expected_pools[s.question_id] = set()
        expected_pools[s.question_id].add((s.paragraph_index, s.sentence_index, s.title, s.text))

    question_ids = sorted(expected_pools)
    picked = random.Random(0).sample(question_ids, min(20, len(question_ids)))
    for question_id in picked:
        points, _ = client.scroll(name, scroll_filter=pool_filter(question_id), limit=1000, with_payload=True)
        stored = set()
        for p in points:
            stored.add((p.payload["paragraph_index"], p.payload["sentence_index"], p.payload["title"], p.payload["text"]))
        if stored != expected_pools[question_id]:
            raise SystemExit(f"the pool of {question_id} in Qdrant differs from the source file")

    return {
        "points": count,
        "payload_fields": sorted(found_keys),
        "round_trip_questions_checked": len(picked),
    }


# ---------------------------------------------------------------- loading

def prepare_collection(client: QdrantClient, name: str, ds: DatasetSplit, args, dimension: int) -> int:
    """Create the collection if it does not exist. Returns the number of points present before loading."""
    if args.recreate and args.append:
        raise SystemExit("do not use --recreate together with --append")

    existing = 0
    if args.resume:
        # Resume an interrupted load of this split: keep its points already present and load only the missing ones.
        if not client.collection_exists(name):
            raise SystemExit(f"collection {name} does not exist; nothing to resume")
        question_ids = []
        for question in ds.questions(args.limit):
            question_ids.append(question.question_id)
        already = client.count(name, count_filter=question_ids_filter(question_ids), exact=True).count
        existing = client.count(name, exact=True).count - already
        print(f"resuming: {already} points of this split already present")
        return existing
    if client.collection_exists(name):
        if args.append:
            existing = client.count(name, exact=True).count
            question_ids = []
            for question in ds.questions(args.limit):
                question_ids.append(question.question_id)
            already = client.count(name, count_filter=question_ids_filter(question_ids), exact=True).count
            if already > 0:
                raise SystemExit(f"collection {name} already holds {already} points of this split; not loading again")
        elif args.recreate:
            client.delete_collection(name)
        else:
            raise SystemExit(f"collection {name} already exists; add --recreate to reload or --append to add a split")

    if not client.collection_exists(name):
        create_collection(client, name, dimension)
    return existing


def missing_only(client: QdrantClient, name: str, block: list) -> list:
    """The sentences of block whose point is not yet in the collection (used when resuming)."""
    present = set()
    for i in range(0, len(block), 1000):
        ids = []
        for s in block[i:i + 1000]:
            ids.append(s.sentence_id)
        for found in client.retrieve(name, ids=ids, with_payload=False, with_vectors=False):
            present.add(str(found.id))
    missing = []
    for s in block:
        if str(s.sentence_id) not in present:
            missing.append(s)
    return missing


def upload(client: QdrantClient, name: str, cfg: dict, embedder: Embedder, sentences: list, chunk_size: int,
           resume: bool = False) -> dict:
    """Embed and upload to Qdrant chunk by chunk so that not all vectors are held in memory."""
    timing = {"embed_dense_s": 0.0, "embed_sparse_s": 0.0, "upsert_s": 0.0}
    batch_size = cfg["qdrant"]["upsert_batch_size"]

    for start in range(0, len(sentences), chunk_size):
        block = sentences[start:start + chunk_size]
        if resume:
            block = missing_only(client, name, block)
            if len(block) == 0:
                print(f"skipped {min(start + chunk_size, len(sentences))}/{len(sentences)} sentences (already loaded)")
                continue
        plain_texts = []
        titled_texts = []
        for s in block:
            plain_texts.append(s.text.strip())
            titled_texts.append(with_title(cfg, s.title, s.text))

        t = time.perf_counter()
        dense_plain = embedder.dense_passages(plain_texts)
        dense_titled = embedder.dense_passages(titled_texts)
        timing["embed_dense_s"] += time.perf_counter() - t

        t = time.perf_counter()
        if cfg["sparse"]["use_title"]:
            sparse = embedder.sparse_passages(titled_texts)
        else:
            sparse = embedder.sparse_passages(plain_texts)
        timing["embed_sparse_s"] += time.perf_counter() - t

        t = time.perf_counter()
        points = []
        for i in range(len(block)):
            points.append(point(block[i], dense_plain[i], dense_titled[i], sparse[i]))
        for i in range(0, len(points), batch_size):
            client.upsert(name, points=points[i:i + batch_size], wait=True)
        timing["upsert_s"] += time.perf_counter() - t

        done = min(start + chunk_size, len(sentences))
        print(f"loaded {done}/{len(sentences)} sentences")
    return timing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--limit", type=int, default=0, help="load only the first N questions (trial run)")
    parser.add_argument("--collection", default="", help="collection name instead of the configured one (trial run)")
    parser.add_argument("--recreate", action="store_true", help="delete the old collection if it exists")
    parser.add_argument("--append", action="store_true", help="add a split to an existing collection (e.g. tuning after dev)")
    parser.add_argument("--resume", action="store_true", help="continue an interrupted load of this split, loading only missing points")
    parser.add_argument("--snapshot", action="store_true", help="take a snapshot after loading")
    parser.add_argument("--chunk", type=int, default=20000, help="sentences per embed + upsert chunk")
    args = parser.parse_args()

    t0 = time.perf_counter()
    ds = DatasetSplit(args.dataset, args.split)
    cfg = ds.cfg
    name = args.collection
    if name == "":
        name = cfg["dataset"]["collection"]

    pre = pre_checks(ds, args.limit)
    print("checks before loading:", json.dumps(pre, ensure_ascii=False))

    client = QdrantClient(url=cfg["qdrant"]["url"], timeout=120)
    existing = prepare_collection(client, name, ds, args, cfg["embedding"]["dimension"])

    embedder = Embedder(cfg)
    sentences = list(ds.context_sentences(args.limit))
    timing = upload(client, name, cfg, embedder, sentences, args.chunk, args.resume)

    allowed = set(cfg["qdrant"]["payload_fields"])
    post = post_checks(client, name, ds, args.limit, existing + len(sentences), allowed)
    post["points_before"] = existing
    print("checks after loading:", json.dumps(post, ensure_ascii=False))

    snapshot = None
    if args.snapshot:
        snapshot = client.create_snapshot(name).name

    rounded_timing = {}
    for key in timing:
        rounded_timing[key] = round(timing[key], 1)
    rounded_timing["total_s"] = round(time.perf_counter() - t0, 1)

    limit_value = None
    if args.limit > 0:
        limit_value = args.limit

    info = {
        "dataset": args.dataset,
        "split": args.split,
        "setting": cfg["dataset"]["setting"],
        "collection": name,
        "limit": limit_value,
        "source_file": cfg["splits"][args.split]["file"],
        "source_sha256": ds.sha256,
        "uuid_namespace": cfg["project"]["uuid_namespace"],
        "seed": cfg["project"]["seed"],
        "embedding": cfg["embedding"],
        "sparse": cfg["sparse"],
        "device": embedder.device,
        "qdrant_version": client.info().version,
        "snapshot": snapshot,
        "checks_before": pre,
        "checks_after": post,
        "timing": rounded_timing,
        "created_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    out_path = config.ROOT / cfg["ingest"]["build_info_dir"] / f"{name}_{args.split}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print("time:", rounded_timing, "| record:", out_path.relative_to(config.ROOT))


if __name__ == "__main__":
    main()
