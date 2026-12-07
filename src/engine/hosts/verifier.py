"""Answer verifier: the verification score of an answer on the evidence sentences that the answer relied on (concat signal).

The premise is every evidence sentence (title-prefixed, duplicates removed) joined into one passage and truncated at 512
tokens; the hypothesis is the original question followed by the answer. The score is the NLI model's entailment
probability, from 0 to 1. An empty or "not found" answer, or an answer with no evidence sentence, scores 0.

supported(): an answer is confirmed when entailment is the most probable of the three labels (entailment, neutral,
contradiction); no parameter. Used by the abstention step ("insufficient information") of the controller.

The controller (engine.hosts.controller) records the three label probabilities in the trace, so the scorer recomputes nothing.
"""

from engine.hosts.nli import NliModel
from engine.hosts.self_ask import is_not_found, with_title

MAX_LENGTH = 512


def premises_of(cfg: dict, results: list[dict]) -> list[str]:
    premises = []
    for result in results:
        text = with_title(cfg, result["title"], result["text"])
        if text not in premises:
            premises.append(text)
    return premises


class AnswerVerifier:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.nli = NliModel(cfg, MAX_LENGTH)

    def labels(self, question: str, answer, results: list[dict]) -> tuple[dict | None, float]:
        """Probabilities of the three labels for the answer (None if the answer is empty, "not found" or has no evidence), and the time (ms)."""
        if answer is None or answer.strip() == "" or is_not_found(answer):
            return None, 0.0
        premises = premises_of(self.cfg, results)
        if len(premises) == 0:
            return None, 0.0
        scores, elapsed_ms = self.nli.score([" ".join(premises)], question + " " + answer)
        return scores[0], elapsed_ms

    def score(self, question: str, answer, results: list[dict]) -> tuple[float, float]:
        """Concat score (entailment probability) of the answer, and the scoring time (ms)."""
        labels, elapsed_ms = self.labels(question, answer, results)
        if labels is None:
            return 0.0, elapsed_ms
        return labels["entailment"], elapsed_ms


def supported(labels) -> bool:
    """An answer is confirmed when entailment is the most probable label; no labels (empty answer) means not confirmed."""
    if labels is None:
        return False
    for name in labels:
        if labels[name] > labels["entailment"]:
            return False
    return True
