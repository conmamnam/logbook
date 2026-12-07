"""Read one item of MuSiQue Full (with unanswerable questions) into the common format.

MuSiQue Full has two items per question with the same original id: one answerable and one unanswerable (the pool has a
needed evidence paragraph removed and replaced by another paragraph). So that each item has its own question_id, the id
used in the system is the original id followed by "|answerable" or "|unanswerable"; the original id is kept in
extra["source_id"] for export to the official evaluator, which scores pairs sharing an id. Sentence splitting, answers
and evidence reuse the adapter of the Answerable version.
"""

from engine.ingest import adapter_musique

ANSWERABLE = "answerable"
UNANSWERABLE = "unanswerable"


def original_id(raw: dict) -> str:
    if raw["answerable"]:
        return raw["id"] + "|" + ANSWERABLE
    return raw["id"] + "|" + UNANSWERABLE


def question_type(raw: dict) -> str:
    """Number of hops and structure, as for the Answerable version; only used for analysis."""
    return adapter_musique.question_type(raw)


def parse(raw: dict) -> dict:
    parsed = adapter_musique.parse(raw)
    parsed["original_id"] = original_id(raw)
    parsed["extra"]["source_id"] = raw["id"]
    parsed["extra"]["answerable"] = raw["answerable"]
    return parsed
