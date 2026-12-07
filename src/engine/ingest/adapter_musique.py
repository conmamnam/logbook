"""Read one MuSiQue item (Answerable version, official JSONL) into the common format.

MuSiQue only has whole paragraphs, so they must be split into sentences. Splitting uses pysbd by character offset: each
sentence is a verbatim slice of the original paragraph (including trailing whitespace), so joining the sentences gives
back the original paragraph. The MuSiQue evaluator scores evidence by paragraph, so splitting does not affect scores.
"""

import pysbd

SEGMENTER = pysbd.Segmenter(language="en", clean=False, char_span=True)


def original_id(raw: dict) -> str:
    return raw["id"]


def question_type(raw: dict) -> str:
    """Number of hops and structure, from the id prefix (e.g. "3hop1"). Only used for sampling and analysis; the engine never sees it."""
    prefix = raw["id"].split("__")[0]
    return prefix


def sentence_starts(text: str) -> list[int]:
    """Character offset where each sentence starts; always includes 0, no duplicates, increasing."""
    starts = {0}
    for span in SEGMENTER.segment(text):
        starts.add(span.start)
    return sorted(starts)


def split_sentences(text: str) -> list[str]:
    starts = sentence_starts(text)
    sentences = []
    for i in range(len(starts)):
        begin = starts[i]
        if i + 1 < len(starts):
            end = starts[i + 1]
        else:
            end = len(text)
        piece = text[begin:end]
        if piece != "":
            sentences.append(piece)

    # Joining must give back the original paragraph exactly: no character lost or added.
    if "".join(sentences) != text:
        raise ValueError("sentence splitting lost or added characters")
    return sentences


def read_paragraphs(raw: dict) -> list[dict]:
    paragraphs = []
    for position, paragraph in enumerate(raw["paragraphs"]):
        if paragraph["idx"] != position:
            raise ValueError(f"paragraph idx does not match its position in question {raw['id']}")
        sentences = split_sentences(paragraph["paragraph_text"])
        paragraphs.append({"title": paragraph["title"], "sentences": sentences})
    return paragraphs


def read_answers(raw: dict) -> list[str]:
    answers = [raw["answer"]]
    for alias in raw.get("answer_aliases", []):
        answers.append(alias)
    return answers


def read_supporting(raw: dict) -> list[dict]:
    # Evidence is at paragraph level: the evaluator uses the paragraph idx, not sentence indices.
    supporting = []
    for paragraph in raw["paragraphs"]:
        if paragraph["is_supporting"]:
            supporting.append({"title": paragraph["title"], "paragraph_index": paragraph["idx"], "sentence_index": None})
    return supporting


def parse(raw: dict) -> dict:
    return {
        "original_id": original_id(raw),
        "question": raw["question"],
        "paragraphs": read_paragraphs(raw),
        "answers": read_answers(raw),
        "supporting": read_supporting(raw),
        "type": question_type(raw),
        # Evaluation-only fields: the gold decomposition (intermediate answers, supporting paragraph per step, #k references).
        "extra": {"question_decomposition": raw["question_decomposition"]},
    }
