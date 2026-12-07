"""Open-corpus document lists, built as IRCoT builds its retrieval corpora (retriever_server/build_index.py of
StonyBrookNLP/ircot, commit 3c1820f), so that the engine and the baselines search exactly the same documents.

    uv run python -m engine.ingest.open_corpus --dataset musique --source <folder with the six MuSiQue v1.0 files> \
        --out data/open_corpus/musique

Rules (copied from IRCoT, not changed):
- 2wiki: every paragraph of the "context" of every question in train.json, dev.json, test.json (release data_ids), in that
  order; title = context[0], text = " ".join(context[1]); a paragraph is skipped when "title + ' ' + text" was seen before
  (across the three files). Expected: 430,225 documents.
- musique: every paragraph of "paragraphs" in musique_ans_v1.0_{dev,test,train}.jsonl and musique_full_v1.0_{dev,test,train}.jsonl;
  title = paragraph["title"], text = paragraph["paragraph_text"]; same deduplication. Expected: 139,416 documents.
- hotpotqa: one document per line of the Wikipedia abstracts dump (enwiki-20171001, files */wiki_*.bz2); title =
  instance["title"], text = " ".join(sentence.strip() for sentence in instance["text"]); no deduplication. Expected: 5,233,329.

Writes <out>/corpus.jsonl ({"doc_id", "title", "text", "sentences"}; sentences are the dataset's own sentence list for 2wiki
and hotpotqa, and the engine's pysbd split (engine.ingest.adapter_musique.split_sentences) for musique, which has whole
paragraphs only; text stays exactly IRCoT's document text, doc_id = first 16 hex characters of SHA-256 of "title + ' ' + text",
with the position appended for hotpotqa where duplicates are kept) and <out>/corpus.meta.json (rule, source files with
SHA-256, document count, expected count, whether they match). Stops if the count differs from the expected one, unless
--allow-count-mismatch is given (for trials on incomplete sources; the meta file then records the mismatch).
"""

import argparse
import bz2
import glob
import hashlib
import json
from datetime import datetime
from pathlib import Path

from engine import config
from engine.ingest.adapter_musique import split_sentences

EXPECTED = {"2wiki": 430225, "musique": 139416, "hotpotqa": 5233329}
FILES = {
    "2wiki": ["train.json", "dev.json", "test.json"],
    "musique": ["musique_ans_v1.0_dev.jsonl", "musique_ans_v1.0_test.jsonl", "musique_ans_v1.0_train.jsonl",
                "musique_full_v1.0_dev.jsonl", "musique_full_v1.0_test.jsonl", "musique_full_v1.0_train.jsonl"],
}


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def key_of(title: str, text: str) -> str:
    return hashlib.sha256(" ".join([title, text]).encode("utf-8")).hexdigest()


def paragraphs_2wiki(source: Path):
    for name in FILES["2wiki"]:
        with open(source / name, encoding="utf-8") as f:
            for instance in json.load(f):
                for paragraph in instance["context"]:
                    yield paragraph[0], " ".join(paragraph[1]), [s.strip() for s in paragraph[1] if s.strip()]


def paragraphs_musique(source: Path):
    for name in FILES["musique"]:
        with open(source / name, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                for paragraph in json.loads(line)["paragraphs"]:
                    yield paragraph["title"], paragraph["paragraph_text"], None


def paragraphs_hotpotqa(source: Path):
    for path in sorted(glob.glob(str(source / "*" / "wiki_*.bz2"))):
        with bz2.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                instance = json.loads(line)
                sentences = [sentence.strip() for sentence in instance["text"] if sentence.strip()]
                yield instance["title"], " ".join(sentence.strip() for sentence in instance["text"]), sentences


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=sorted(EXPECTED))
    parser.add_argument("--source", required=True, help="folder with the source files of the dataset")
    parser.add_argument("--out", required=True, help="output folder (relative to the project root)")
    parser.add_argument("--allow-count-mismatch", action="store_true")
    args = parser.parse_args()

    source = Path(args.source).resolve()
    out = config.ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.dataset == "hotpotqa":
        sources = sorted(glob.glob(str(source / "*" / "wiki_*.bz2")))
        reader = paragraphs_hotpotqa(source)
        deduplicate = False
    else:
        sources = [str(source / name) for name in FILES[args.dataset]]
        missing = [s for s in sources if not Path(s).exists()]
        if missing:
            raise SystemExit("missing source files: " + ", ".join(missing))
        reader = paragraphs_2wiki(source) if args.dataset == "2wiki" else paragraphs_musique(source)
        deduplicate = True

    seen = set()
    count = 0
    skipped = 0
    with open(out / "corpus.jsonl", "w", encoding="utf-8") as f:
        for position, (title, text, sentences) in enumerate(reader):
            key = key_of(title, text)
            if deduplicate:
                if key in seen:
                    skipped += 1
                    continue
                seen.add(key)
                doc_id = key[:16]
            else:
                doc_id = f"{key[:16]}-{position}"
            if sentences is None:
                sentences = split_sentences(text)
            f.write(json.dumps({"doc_id": doc_id, "title": title, "text": text, "sentences": sentences},
                               ensure_ascii=False) + "\n")
            count += 1

    meta = {"dataset": args.dataset, "rule": "IRCoT retriever_server/build_index.py (StonyBrookNLP/ircot @ 3c1820f)",
            "deduplicated_on": "title + ' ' + text" if deduplicate else None, "documents": count,
            "duplicates_skipped": skipped, "expected": EXPECTED[args.dataset], "count_matches": count == EXPECTED[args.dataset],
            "sources": [{"file": s, "sha256": sha256_file(s)} for s in sources],
            "corpus_sha256": sha256_file(out / "corpus.jsonl"), "created_at": datetime.now().astimezone().isoformat()}
    (out / "corpus.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{args.dataset}: {count} documents ({skipped} duplicates skipped), expected {EXPECTED[args.dataset]}")
    if count != EXPECTED[args.dataset] and not args.allow_count_mismatch:
        raise SystemExit("document count differs from IRCoT's; the corpus is not accepted")


if __name__ == "__main__":
    main()
