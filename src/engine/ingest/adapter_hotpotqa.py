"""Read one HotpotQA item (official JSON) into the common format."""


def original_id(raw: dict) -> str:
    return raw["_id"]


def question_type(raw: dict) -> str:
    return raw.get("type")


def read_paragraphs(raw: dict) -> list[dict]:
    # Sentences are kept verbatim, including leading spaces; they are not re-split (the evaluator uses the original sentence indices).
    paragraphs = []
    for title, sentences in raw["context"]:
        paragraphs.append({"title": title, "sentences": list(sentences)})
    return paragraphs


def read_supporting(raw: dict) -> list[dict]:
    supporting = []
    for title, sentence_index in raw["supporting_facts"]:
        supporting.append({"title": title, "sentence_index": sentence_index})
    return supporting


def parse(raw: dict) -> dict:
    return {
        "original_id": original_id(raw),
        "question": raw["question"],
        "paragraphs": read_paragraphs(raw),
        "answers": [raw["answer"]],
        "supporting": read_supporting(raw),
        "type": question_type(raw),
        "extra": {"level": raw.get("level")},
    }
