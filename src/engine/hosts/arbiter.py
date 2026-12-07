"""Engine v6's arbiter (configs/plan_engine_v6.json, engine_v6_registered; tested as engine_draft.step5): used only when both
branches pass the code rules and disagree.

The LLM sees two evidence blocks and neither branch's reasoning nor answer: evidence set 1 is every sentence Self-Ask retrieved,
hop by hop; evidence set 2 is the 10 sentences single-step read (duplicates removed within a block, page title as at ingestion).
It names a block, reasons and answers the question itself. Its answer is mapped to the branch whose answer it matches better
(SQuAD token F1, higher if above 0 and not tied); otherwise it maps to none and the decision rule falls back.

Format (the amendment of the smoke test): the explanation is generated up to a blank line or either end line, then the two end
lines are appended by code for the model to complete. The three generations are recorded as calls of kind "arbiter".
"""
import collections
import re
import string

from engine.hosts.self_ask import record_call, with_title

PROMPT = ("Two sets of evidence were retrieved for the same question. Read the question, decide which evidence set contains the "
          "facts needed to answer it, reason with that set only, and answer the question. End with \"So the evidence set to use "
          "is: 1\" (or 2), then \"So the final answer is: <short answer>\".\n\n"
          "Evidence set 1:\n{first}\n\nEvidence set 2:\n{second}\n\nQuestion: {question}\n\nExplanation:")
SET_LINE = "\nSo the evidence set to use is:"
FINAL_LINE = "\nSo the final answer is:"


def block(cfg: dict, results: list[dict]) -> list[str]:
    seen = []
    for result in results:
        line = with_title(cfg, result["title"], result["text"])
        if line not in seen:
            seen.append(line)
    return seen


def norm_tokens(text: str) -> list[str]:
    """SQuAD answer normalisation."""
    text = (text or "").lower()
    text = "".join(c for c in text if c not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return text.split()


def f1(a: str, b: str) -> float:
    x, y = norm_tokens(a), norm_tokens(b)
    common = sum((collections.Counter(x) & collections.Counter(y)).values())
    if common == 0:
        return 0.0
    p, r = common / len(x), common / len(y)
    return 2 * p * r / (p + r)


def answer_of(text: str):
    m = re.search(r"final answer is:?\s*(.+)", text, re.I)
    return m.group(1).strip().rstrip(".").strip() if m else None


def set_of(text: str):
    m = re.search(r"evidence set to use is:?\s*\(?([12])\b", text, re.I)
    return int(m.group(1)) if m else None


def mapped(answer, single_answer, multi_answer):
    """'single', 'multi' or None."""
    if not answer:
        return None
    s, m = f1(answer, single_answer), f1(answer, multi_answer)
    if max(s, m) == 0 or s == m:
        return None
    return "single" if s > m else "multi"


class Arbiter:
    def __init__(self, cfg: dict, llm):
        self.cfg = cfg
        self.llm = llm

    def decide(self, question: str, single_results: list[dict], multi_results: list[dict], single_answer, multi_answer) -> dict:
        first = block(self.cfg, multi_results)
        second = block(self.cfg, single_results)
        prompt = PROMPT.format(first="\n".join("- " + s for s in first), second="\n".join("- " + s for s in second),
                               question=question)
        record = {"calls": []}
        text = ""
        result = self.llm.generate(prompt, ["\n\n", "So the evidence set", "So the final answer"], num_predict=200)
        record_call(record, prompt, result, "arbiter")
        text += result["text"].rstrip() + SET_LINE
        result = self.llm.generate(prompt + text, ["\n", "."], num_predict=5)
        record_call(record, prompt + text, result, "arbiter")
        text += result["text"].rstrip() + FINAL_LINE
        result = self.llm.generate(prompt + text, ["\n", " |", "  "], num_predict=30)
        record_call(record, prompt + text, result, "arbiter")
        text += result["text"].rstrip()
        answer = answer_of(text)
        totals = {"llm_calls": len(record["calls"]), "prompt_tokens": 0, "completion_tokens": 0, "llm_ms": 0.0}
        for call in record["calls"]:
            totals["prompt_tokens"] += call["prompt_tokens"]
            totals["completion_tokens"] += call["completion_tokens"]
            totals["llm_ms"] += call["wall_ms"]
        return {"text": text, "answer": answer, "named_set": set_of(text), "mapped": mapped(answer, single_answer, multi_answer),
                "block_sizes": {"multi": len(first), "single": len(second)}, "calls": record["calls"], "totals": totals}
