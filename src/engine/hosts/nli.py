"""The NLI model (DeBERTa-v3-large fine-tuned on MNLI, FEVER, ANLI, LingNLI and WANLI).

For each (premise, hypothesis) pair the model gives the probabilities of three labels: entailment, neutral and contradiction.
Two parts of the engine use it:
- the answer verifier (engine.hosts.verifier) scores a whole answer on its evidence;
- Self-Ask (engine.hosts.self_ask) scores each hop's evidence sentences, to record which sentence the hop relies on
  (the sentence with the highest entailment), which becomes the supporting fact of that hop.
"""

import time

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from engine.device import pick_device


class NliModel:
    def __init__(self, cfg: dict, max_length: int):
        self.max_length = max_length
        self.batch_size = cfg["nli"]["batch_size"]

        self.device = pick_device()
        name = cfg["nli"]["model"]
        revision = cfg["nli"]["revision"]
        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        self.model = AutoModelForSequenceClassification.from_pretrained(name, revision=revision)
        self.model.to(self.device)
        self.model.eval()

        # Read the label names from the model's configuration, without assuming fixed positions.
        self.labels = []
        for index in range(len(self.model.config.id2label)):
            self.labels.append(self.model.config.id2label[index].lower())
        if "entailment" not in self.labels:
            raise ValueError(f"the model has no entailment label: {self.labels}")

    def score(self, premises: list[str], hypothesis: str) -> tuple[list[dict], float]:
        """Three label probabilities for each premise (same order), and the run time (ms)."""
        started = time.perf_counter()
        scores = []
        for begin in range(0, len(premises), self.batch_size):
            batch = premises[begin:begin + self.batch_size]
            hypotheses = []
            for _ in batch:
                hypotheses.append(hypothesis)
            inputs = self.tokenizer(
                batch, hypotheses, truncation=True, max_length=self.max_length, padding=True, return_tensors="pt"
            )
            inputs = inputs.to(self.device)
            with torch.no_grad():
                logits = self.model(**inputs).logits
            probabilities = torch.softmax(logits.float(), dim=-1).cpu().tolist()
            for row in probabilities:
                one = {}
                for index in range(len(self.labels)):
                    one[self.labels[index]] = row[index]
                scores.append(one)
        elapsed_ms = (time.perf_counter() - started) * 1000
        return scores, elapsed_ms


    def score_pairs(self, pairs: list[tuple[str, str]]) -> tuple[list[dict], float]:
        """Three label probabilities for each (premise, hypothesis) pair (same order), and the run time (ms)."""
        started = time.perf_counter()
        scores = []
        for begin in range(0, len(pairs), self.batch_size):
            batch = pairs[begin:begin + self.batch_size]
            premises = [pair[0] for pair in batch]
            hypotheses = [pair[1] for pair in batch]
            inputs = self.tokenizer(
                premises, hypotheses, truncation=True, max_length=self.max_length, padding=True, return_tensors="pt"
            )
            inputs = inputs.to(self.device)
            with torch.no_grad():
                logits = self.model(**inputs).logits
            for row in torch.softmax(logits.float(), dim=-1).cpu().tolist():
                one = {}
                for index in range(len(self.labels)):
                    one[self.labels[index]] = row[index]
                scores.append(one)
        return scores, (time.perf_counter() - started) * 1000


def relied_index(scores: list[dict]):
    """Index of the sentence with the highest entailment (the first one on ties); None when there is no sentence."""
    best = None
    for index in range(len(scores)):
        if best is None or scores[index]["entailment"] > scores[best]["entailment"]:
            best = index
    return best
