"""Central data handler: read the source file once, assign ids, and hand each consumer exactly its part of the data.

- The engine receives Question (no answer).
- Qdrant ingestion receives ContextSentence.
- Evaluation receives AnswerKey; the engine must never call answer_keys().
"""

import hashlib
import json
import uuid
from dataclasses import dataclass

from engine import config
from engine.ingest import adapter_2wiki, adapter_hotpotqa, adapter_musique, adapter_musique_full

# Each adapter provides three functions: parse(raw), original_id(raw), question_type(raw).
ADAPTERS = {
    "hotpotqa": adapter_hotpotqa,
    "2wiki": adapter_2wiki,
    "musique": adapter_musique,
    "musique_full": adapter_musique_full,
}


@dataclass(frozen=True)
class Paragraph:
    paragraph_index: int
    title: str


@dataclass(frozen=True)
class Question:
    question_id: str
    split: str
    question: str
    paragraphs: tuple[Paragraph, ...]


@dataclass(frozen=True)
class ContextSentence:
    sentence_id: str
    question_id: str
    paragraph_index: int
    title: str
    sentence_index: int
    text: str


@dataclass(frozen=True)
class AnswerKey:
    question_id: str
    original_id: str
    original_index: int
    type: str | None
    answers: tuple[str, ...]
    supporting: tuple[dict, ...]
    extra: dict


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def read_records(path) -> list[dict]:
    """Source file as JSON (one list) or JSONL (one question per line)."""
    if str(path).endswith(".jsonl"):
        records = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip() != "":
                    records.append(json.loads(line))
        return records
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_records(path, records: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        if str(path).endswith(".jsonl"):
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        else:
            f.write(json.dumps(records, ensure_ascii=False))


def make_question_id(dataset: str, original_id: str, scheme: str) -> str:
    """Depends only on the original id: no seed, no ordering, so no mapping table needs to be stored."""
    if scheme == "original":
        return f"{dataset}:{original_id}"
    if scheme == "hash":
        short_hash = hashlib.sha1(original_id.encode("utf-8")).hexdigest()[:12]
        return f"{dataset}:{short_hash}"
    raise ValueError(f"invalid scheme: {scheme}")


def question_id_of(item: dict) -> str:
    return item["question_id"]


class DatasetSplit:
    def __init__(self, dataset: str, split: str):
        self.cfg = config.load(dataset)
        self.dataset = dataset
        self.split = split

        split_cfg = self.cfg["splits"][split]
        self.path = config.ROOT / split_cfg["file"]
        self.sha256 = file_sha256(self.path)
        if split_cfg["sha256"] != "" and self.sha256 != split_cfg["sha256"]:
            raise ValueError(f"the source file does not match the recorded hash: {self.path}")

        adapter = ADAPTERS[self.cfg["dataset"]["adapter"]]
        scheme = self.cfg["ids"]["scheme"]
        self.namespace = uuid.UUID(self.cfg["project"]["uuid_namespace"])

        # Each element: question_id, position in the source file, and the question as parsed by the adapter.
        self.items = []
        raw_records = read_records(self.path)
        for original_index, raw in enumerate(raw_records):
            parsed = adapter.parse(raw)
            question_id = make_question_id(dataset, parsed["original_id"], scheme)
            self.items.append({"question_id": question_id, "original_index": original_index, "parsed": parsed})

        # Sorted by question_id so that the order does not depend on the order in the source file.
        self.items.sort(key=question_id_of)

    def selected_items(self, limit: int) -> list[dict]:
        """limit = 0 means take everything."""
        if limit == 0:
            return self.items
        return self.items[:limit]

    def sentence_id(self, question_id: str, paragraph_index: int, sentence_index: int) -> str:
        key = f"{self.dataset}|{question_id}|{paragraph_index}|{sentence_index}"
        return str(uuid.uuid5(self.namespace, key))

    def questions(self, limit: int = 0):
        for item in self.selected_items(limit):
            parsed = item["parsed"]
            paragraphs = []
            for paragraph_index, paragraph in enumerate(parsed["paragraphs"]):
                paragraphs.append(Paragraph(paragraph_index, paragraph["title"]))
            yield Question(item["question_id"], self.split, parsed["question"], tuple(paragraphs))

    def context_sentences(self, limit: int = 0):
        for item in self.selected_items(limit):
            question_id = item["question_id"]
            for paragraph_index, paragraph in enumerate(item["parsed"]["paragraphs"]):
                for sentence_index, text in enumerate(paragraph["sentences"]):
                    yield ContextSentence(
                        sentence_id=self.sentence_id(question_id, paragraph_index, sentence_index),
                        question_id=question_id,
                        paragraph_index=paragraph_index,
                        title=paragraph["title"],
                        sentence_index=sentence_index,
                        text=text,
                    )

    def answer_keys(self, limit: int = 0):
        """For evaluation and analysis only."""
        for item in self.selected_items(limit):
            parsed = item["parsed"]
            yield AnswerKey(
                question_id=item["question_id"],
                original_id=parsed["original_id"],
                original_index=item["original_index"],
                type=parsed["type"],
                answers=tuple(parsed["answers"]),
                supporting=tuple(parsed["supporting"]),
                extra=parsed["extra"],
            )

    def __len__(self):
        return len(self.items)
