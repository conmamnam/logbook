"""Chain verifier (engine v4 design): verify Self-Ask hop by hop, then verify that the final answer follows from the chain.

The verifier of v3 scores the Self-Ask answer once: every evidence sentence of every hop joined into one premise (truncated at
512 tokens), hypothesis = question + final answer. With more hops or a larger top-k that premise grows long and noisy, and the
truncation drops the evidence of the last hop first. The chain verifier splits the check into short steps, each within what an
off-the-shelf NLI model does well:

1. Each hop goes through the same checks as a final answer, with the follow-up as the question, the intermediate answer as the
   answer and the hop's own retrieved sentences as the evidence:
   - answer form: the intermediate answer is cut at its first sentence end (no LLM call);
   - answer type (engine.hosts.answer_rules): the type the follow-up asks for, and whether the answer has it;
   - grounded: every word of the answer appears in the hop's evidence (for the types that must be grounded);
   - NLI: the hop's evidence (joined) ⊨ follow-up + intermediate answer; supported when entailment is the top label.
   A hop whose answer is "not found" is a dead end (the LLM asked again in another way): it is left out of the chain.
2. The final link: premise = the chain of the hops' claims ("<follow-up> <intermediate answer>." for every hop that is not a
   dead end), hypothesis = question + final answer. It checks that the final answer follows from what the hops found (e.g. the
   final answer "Yes" copied from a checking hop does not answer "Which actor …?").

If every hop is supported by its evidence and the claims entail the final answer, the evidence entails the final answer.
The chain score is the weakest link (minimum entailment); the chain is supported when every hop passes and the final link is
supported. Without step 1 (the "claims only" variant) the premise is written entirely by the LLM, so the final link alone only
checks that the LLM is consistent with itself, not that it is grounded.

The functions build the NLI pairs and combine their labels; the caller runs the NLI model (so pairs can be batched).
"""

from engine.hosts import answer_rules
from engine.hosts.answer_form import cut_at_sentence_end
from engine.hosts.self_ask import is_not_found, with_title

# Answer types whose answer must appear in the evidence (as in engine.hosts.controller).
GROUNDABLE = [answer_rules.PERSON, answer_rules.PLACE, answer_rules.OTHER, answer_rules.DATE, answer_rules.NUMBER]


def is_supported(labels) -> bool:
    """Entailment is the most probable label (engine.hosts.verifier.supported)."""
    if labels is None:
        return False
    for name in labels:
        if labels[name] > labels["entailment"]:
            return False
    return True


def clean_answer(answer) -> str:
    if answer is None:
        return ""
    return cut_at_sentence_end(answer.strip()).strip().rstrip(".").strip()


def hop_evidence(cfg: dict, hop: dict) -> list[str]:
    texts = []
    for result in hop["retrieval"]["results"]:
        text = with_title(cfg, result["title"], result["text"])
        if text not in texts:
            texts.append(text)
    return texts


def hop_check(cfg: dict, hop: dict) -> dict:
    """The rule checks of one hop and its NLI pair (premise, hypothesis); the NLI labels are filled in by the caller."""
    raw = hop.get("intermediate_answer")
    if raw is None or raw.strip() == "" or is_not_found(raw):
        return {"index": hop["index"], "dead_end": True}
    answer = clean_answer(raw)
    follow_up = hop["follow_up"].strip()
    kind = answer_rules.answer_type(follow_up)
    texts = hop_evidence(cfg, hop)
    type_ok = answer_rules.type_ok(answer, kind, follow_up)
    grounded = answer_rules.grounded(answer, texts)
    rules_passed = type_ok and (grounded or kind not in GROUNDABLE)
    return {
        "index": hop["index"],
        "dead_end": False,
        "follow_up": follow_up,
        "answer": answer,
        "kind": kind,
        "type_ok": type_ok,
        "grounded": grounded,
        "rules_passed": rules_passed,
        "premise": " ".join(texts),
        "hypothesis": f"{follow_up} {answer}",
        "labels": None,
    }


def claims_premise(checks: list[dict]) -> str:
    """The hops' claims as one passage: "<follow-up> <answer>." for every hop that is not a dead end."""
    claims = []
    for check in checks:
        if not check["dead_end"]:
            claims.append(f"{check['follow_up']} {check['answer']}.")
    return " ".join(claims)


def relied_premise(cfg: dict, hops: list[dict]) -> str:
    """The sentence each hop relies on (its supporting fact), joined; trace formats of v3 and earlier are both read."""
    texts = []
    for hop in hops:
        index = hop.get("relied_index")
        if index is None and "check" in hop:
            index = hop["check"].get("relied_index")
        if index is None:
            continue
        result = hop["retrieval"]["results"][index]
        text = with_title(cfg, result["title"], result["text"])
        if text not in texts:
            texts.append(text)
    return " ".join(texts)


def final_hypothesis(question: str, answer) -> str:
    return f"{question} {clean_answer(answer)}"


def combine(checks: list[dict], final_labels, gate_hops: bool) -> dict:
    """The chain's score (weakest link) and whether it is supported.

    gate_hops = True: the hops (rules and NLI) and the final link all count. False: only the final link counts."""
    final_entailment = 0.0
    if final_labels is not None:
        final_entailment = final_labels["entailment"]
    live = [check for check in checks if not check["dead_end"]]
    if len(live) == 0 or final_labels is None:
        return {"score": 0.0, "supported": False, "weakest": "no_chain", "hops_passed": 0, "hops": len(live)}
    score = final_entailment
    weakest = "final"
    supported = is_supported(final_labels)
    passed = 0
    for check in live:
        hop_ok = check["rules_passed"] and is_supported(check["labels"])
        passed += hop_ok
        if not gate_hops:
            continue
        hop_entailment = check["labels"]["entailment"] if check["labels"] is not None else 0.0
        if not check["rules_passed"]:
            hop_entailment = 0.0
        if hop_entailment < score:
            score = hop_entailment
            weakest = f"hop{check['index']}"
        if not hop_ok:
            supported = False
    return {"score": score, "supported": supported, "weakest": weakest, "hops_passed": passed, "hops": len(live)}


class ChainVerifier:
    """The chain check of a Self-Ask trace, run live by the controller (engine v4). Shares the NLI model of the answer verifier."""

    def __init__(self, cfg: dict, nli):
        self.cfg = cfg
        self.nli = nli

    def verify(self, question: str, multi: dict):
        """The checks of every hop, the labels of the final link and the chain result; None when Self-Ask made no hop."""
        if len(multi["hops"]) == 0:
            return None
        checks = [hop_check(self.cfg, hop) for hop in multi["hops"]]
        pairs = []
        live = []
        for check in checks:
            if not check["dead_end"]:
                pairs.append((check["premise"], check["hypothesis"]))
                live.append(check)
        claims = claims_premise(checks)
        if claims != "":
            pairs.append((claims, final_hypothesis(question, multi["final_answer"])))
        labels, elapsed_ms = self.nli.score_pairs(pairs) if pairs else ([], 0.0)
        for check, one in zip(live, labels):
            check["labels"] = one
        claims_labels = labels[len(live)] if claims != "" else None
        kept = []
        for check in checks:
            # The premise of a hop is its retrieved evidence, already in the trace.
            kept.append({key: check[key] for key in check if key != "premise"})
        return {"hops": kept, "claims": claims, "claims_labels": claims_labels,
                "result": combine(checks, claims_labels, gate_hops=True), "ms": elapsed_ms}
