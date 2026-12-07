"""Read one 2WikiMultihopQA item (data_ids release, official JSON) into the common format."""


def original_id(raw: dict) -> str:
    return raw["_id"]


def question_type(raw: dict) -> str:
    return raw.get("type")


def read_paragraphs(raw: dict) -> list[dict]:
    # Sentences are kept verbatim and not re-split. Paragraphs repeated in the same pool are kept as in the original data.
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
        # Alternative spellings of the answer are handled by the v1.1 evaluator through id_aliases.json.
        "answers": [raw["answer"]],
        "supporting": read_supporting(raw),
        "type": question_type(raw),
        # Evaluation-only fields: the gold reasoning chain and the Wikidata entity ids (gold bridge entities).
        "extra": {
            "answer_id": raw.get("answer_id"),
            "entity_ids": raw.get("entity_ids"),
            "evidences": raw.get("evidences"),
            "evidences_id": raw.get("evidences_id"),
        },
    }
