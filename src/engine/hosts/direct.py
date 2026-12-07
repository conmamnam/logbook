"""Host of the two direct-answer baselines: no-retrieval and single-step.

- no-retrieval ([retrieval] method = "none"): the LLM answers straight from the question, one call.
- single-step: retrieve once with the original question, take the top-k sentences of the pool ([host] top_k), then the LLM answers, one call.

The few-shot prompt uses exactly the 4 example questions of Self-Ask (configs/prompts/fewshot_<dataset>.json) with their final
answers. For single-step, each example's Evidence block is a real retrieval with the example's question, with the same method and
the same k as the run. The prompt is built once at start-up, written to a file in the result folder, and its hash goes into the manifest.

The trace has the same main fields as Self-Ask (calls, hops, final_answer, predicted_evidence, totals) so that the prediction export
and scoring steps are shared. The supporting facts of single-step are all sentences given to the LLM.
"""

import json

from engine import config
from engine.hosts import answer_rules_v6
from engine.hosts.answer_form import MAX_WORDS, control, first_answer_sentence
from engine.hosts.self_ask import EVIDENCE, FINAL, NOT_FOUND_ANSWERS, first_line, normalize_text, record_call, with_title
from engine.ingest.dataset import DatasetSplit


ANSWER = "Answer:"


def fewshot_examples(dataset: str, version: str = "v4") -> list[dict]:
    """Questions and final answers of the few-shot examples, in file order. v4: the Self-Ask examples. v5
    (configs/plan_engine_v5_prompts.json): single-step's own examples (fewshot_v5_single_<dataset>.json), with a reasoning."""
    name = f"fewshot_{dataset}.json" if version == "v4" else f"fewshot_v5_single_{dataset}.json"
    data = json.loads((config.ROOT / "configs" / "prompts" / name).read_text(encoding="utf-8"))
    question_of = {}
    for item in DatasetSplit(dataset, "tuning").items:
        question_of[item["question_id"]] = item["parsed"]["question"]
    examples = []
    for example in data["examples"]:
        examples.append({
            "question_id": example["question_id"],
            "question": question_of[example["question_id"]],
            "final_answer": example["final_answer"],
            "reasoning": example.get("reasoning"),
        })
    return examples


ERAG_PROMPT = ("Answer the question using only the evidence below. Reply with exactly one line: either \"ANSWER: <short answer>\" "
               "(only the name, date, number or yes/no), or \"ABSTAIN: the evidence does not determine the answer\".\n\n"
               "Question: {question}\nEvidence:\n{evidence}\n\nReply:")

# Abstention detector (docs/protocol/preregistration.md section 8): the engine's existing not-found phrases (self_ask.NOT_FOUND_ANSWERS, used
# for Self-Ask intermediate answers since v4) plus general English forms of "the evidence does not say"; matched anywhere in the
# normalised reply. General wording only, no benchmark-specific phrase; false positives and negatives are measured by hand.
ABSTAIN_PHRASES = tuple(p for p in NOT_FOUND_ANSWERS if " " in p) + (
    "cannot determine", "can not determine", "unable to determine", "not possible to determine", "impossible to determine",
    "not enough information", "does not provide", "do not provide", "does not specify", "does not mention", "does not state",
    "no direct information", "not given in", "not stated in")


def is_abstention(text) -> bool:
    normalized = normalize_text(text or "")
    return normalized != "" and any(f" {p} " in f" {normalized} " for p in ABSTAIN_PHRASES)


def after_final(text: str) -> str:
    """v5: the answer is what follows "So the final answer is:" on the generated line (the whole line when the marker is absent)."""
    line = first_line(text)
    position = line.lower().rfind(FINAL.lower())
    if position < 0:
        return line
    return line[position + len(FINAL):].strip()


class DirectHost:
    def __init__(self, cfg: dict, experiment: dict, dataset: str, llm, retriever, fewshot_text: str = None, version: str = "v4"):
        """fewshot_text: a frozen few-shot prompt (open-corpus runs reuse engine v4's, written by its dev runs); otherwise the
        examples are built with real retrieval from their pools."""
        self.cfg = cfg
        self.llm = llm
        self.retriever = retriever
        self.top_k = experiment["host"]["top_k"]
        self.prompt_info = None
        self.version = version
        self.answer_extraction = experiment["host"].get("answer_extraction", "v6")
        # Engine v9 C1 ([host.single] answer_completion = true; docs/protocol/preregistration.md): when the answer line lacks "So the final
        # answer is:", the marker is appended and the LLM writes the answer in one more call (as Self-Ask's state_final). The
        # completion is valid when, cut at a prompt marker and to its first sentence, it is non-empty, at most MAX_WORDS words
        # (the answer-form limit) and of the form the question asks for (answer_rules_v6.form_ok, the existing syntax rules;
        # a format check, not a correctness check); otherwise the original candidate (the whole line, as in v8) is kept and the status is
        # COMPLETION_FAILED. One completion call at most. v5 prompt format only; off by default (v5 to v8 unchanged).
        self.answer_completion = bool(experiment["host"].get("answer_completion", False))
        # Engine v9 format test ([host.single] answer_line = "separate"; docs/protocol/preregistration.md): the examples put "So the final
        # answer is:" on its own line after the reasoning line (prompts direct_fewshot_v9_<dataset>.txt), generation stops at a
        # blank line or a new block instead of the first newline, and the answer is read after the marker. "same" (default) is
        # the v5 to v8 one-line format.
        self.answer_line = experiment["host"].get("answer_line", "same")
        # Expert review of C1 (docs/protocol/preregistration.md section 8): completion_mode "continue" (C1 as before) or "reset" (ERAG);
        # abstain_preserve keeps a refusal as no answer instead of shortening it; answer_line "first" puts the answer first
        # (examples without reasoning, prompts direct_fewshot_v9af_<dataset>.txt). Defaults keep v5 to v9-rev3 unchanged.
        self.completion_mode = experiment["host"].get("completion_mode", "continue")
        self.abstain_preserve = bool(experiment["host"].get("abstain_preserve", False))
        if self.completion_mode not in ("continue", "reset"):
            raise ValueError(f"invalid completion_mode: {self.completion_mode}")
        if self.answer_line not in ("same", "separate", "first"):
            raise ValueError(f"invalid answer_line: {self.answer_line}")
        if fewshot_text is not None:
            self.fewshot = fewshot_text
            return
        blocks = []
        for example in fewshot_examples(dataset, version):
            results = self.retrieve(example["question_id"], example["question"])
            if version == "v5":
                # Change D: one short reasoning from the shown evidence, then the final answer, on the answer line.
                blocks.append(self.question_block(example["question"], results) + " " + example["reasoning"] + " " + FINAL
                              + " " + example["final_answer"])
            else:
                blocks.append(self.question_block(example["question"], results) + " " + example["final_answer"])
        self.fewshot = "\n\n".join(blocks)

    def retrieve(self, question_id: str, question: str) -> list[dict]:
        if self.retriever is None:
            return []
        return self.retriever.search(question_id, question, self.top_k)["results"]

    def question_block(self, question: str, results: list[dict]) -> str:
        lines = ["Question: " + question]
        if self.retriever is not None:
            lines.append(EVIDENCE)
            for result in results:
                lines.append("- " + with_title(self.cfg, result["title"], result["text"]))
        lines.append(ANSWER if self.version == "v5" else FINAL)
        return "\n".join(lines)

    def read(self, question: str, results: list[dict], trace: dict) -> tuple:
        """Engine v6a reader ([host] reader): the single-step prompt (same few-shot, same format) over given evidence sentences,
        here the sentences Self-Ask retrieved at all its hops. One LLM call recorded in trace (plus the answer-form control);
        returns (answer, reasoning)."""
        prompt = self.fewshot + "\n\n" + self.question_block(question, results)
        result = self.llm.generate(prompt, ["\n"])
        record_call(trace, prompt, result, "reader")

        def record(call_prompt, call_result, kind):
            record_call(trace, call_prompt, call_result, kind)

        reasoning = first_line(result["text"])
        raw_answer = after_final(result["text"]) if self.version == "v5" else reasoning
        return control(self.llm, question, raw_answer, trace, record, self.answer_extraction), reasoning

    def answer(self, question) -> dict:
        trace = {
            "question_id": question.question_id,
            "question": question.question,
            "calls": [],
            "hops": [],
            "final_answer": None,
            "final_source": "direct",
            "stop_reason": "direct",
            "error": None,
        }
        retrieval_ms = 0.0
        results = []
        if self.retriever is not None:
            retrieval = self.retriever.search(question.question_id, question.question, self.top_k)
            results = retrieval["results"]
            retrieval_ms = retrieval["ms"]
            trace["hops"].append({"index": 0, "follow_up": question.question, "retrieval": retrieval})

        prompt = self.fewshot + "\n\n" + self.question_block(question.question, results)
        separate = self.version == "v5" and self.answer_line == "separate"
        first = self.version == "v5" and self.answer_line == "first"
        result = self.llm.generate(prompt, ["\n\n", "\nQuestion:", "\nEvidence:"] if separate else ["\n"])
        record_call(trace, prompt, result, "direct_answer")

        def record(call_prompt, call_result, kind):
            record_call(trace, call_prompt, call_result, kind)

        raw_answer = first_line(result["text"])
        marker_found = False
        if separate:
            # The marker on its own line: the answer is the line after it; without it, the reasoning line (as in v8).
            text = result["text"]
            position = text.lower().find(FINAL.lower())
            marker_found = position >= 0
            trace["reasoning"] = raw_answer
            trace["answer_line"] = {"marker_found": marker_found, "raw_output": text}
            if marker_found:
                raw_answer = first_line(text[position + len(FINAL):]).strip() or raw_answer
        if self.version == "v5" and not separate and not first:
            trace["reasoning"] = raw_answer
        completed = False   # a valid completion gave the answer (never classified as an abstention afterwards)
        if self.version == "v5" and not first and not marker_found and self.abstain_preserve and is_abstention(raw_answer) \
                and FINAL.lower() not in raw_answer.lower() and not (self.answer_completion and self.completion_mode == "reset"):
            # The reasoning line itself says the evidence does not determine the answer: no continuation is asked (it would only
            # turn the refusal into an answer, "completion-induced answer legitimisation"); the branch abstains. Under ERAG the
            # fresh read decides instead (it has an explicit ABSTAIN label); the phrase check is used only if its reply is unparseable.
            trace["answer_state"] = "ABSTAIN"
            trace["final_answer"] = None
        elif self.version == "v5" and not first and not marker_found:
            if self.answer_completion and FINAL.lower() not in raw_answer.lower():
                kind = answer_rules_v6.answer_type(question.question)
                if self.completion_mode == "reset":
                    # ERAG (docs/protocol/preregistration.md): a new call on the question and the same evidence, without the first call's
                    # reasoning; the LLM answers or abstains with a label.
                    evidence = "\n".join("- " + with_title(self.cfg, r["title"], r["text"]) for r in results)
                    completion_prompt = ERAG_PROMPT.format(question=question.question, evidence=evidence)
                    completion = self.llm.generate(completion_prompt, ["\n"], num_predict=40)
                    record_call(trace, completion_prompt, completion, "direct_reset_answer")
                    reply = first_line(completion["text"]).strip()
                    label = reply.split(":", 1)[0].strip().upper() if ":" in reply else ""
                    text = (first_answer_sentence(reply.split(":", 1)[1].strip()) or "").strip() if label == "ANSWER" else ""
                    ok = label == "ANSWER" and text != "" and len(text.split()) <= MAX_WORDS \
                        and answer_rules_v6.form_ok(text, kind, question.question)
                    status = "OK" if ok else "ABSTAIN" if label == "ABSTAIN" else "COMPLETION_FAILED"
                else:
                    # C1 continuation: the same prompt, the first call's reasoning and the marker; the LLM writes the answer.
                    completion_prompt = (prompt + " " + raw_answer + ("\n" if separate else " ") + FINAL)
                    completion = self.llm.generate(completion_prompt, ["\n"], num_predict=40)
                    record_call(trace, completion_prompt, completion, "direct_final_answer")
                    text = (first_answer_sentence(first_line(completion["text"]).strip()) or "").strip()
                    ok = text != "" and len(text.split()) <= MAX_WORDS and answer_rules_v6.form_ok(text, kind, question.question)
                    # a completion that says the evidence does not determine the answer is an abstention, not a failure
                    status = "OK" if ok else "ABSTAIN" if self.abstain_preserve and is_abstention(completion["text"]) \
                        else "COMPLETION_FAILED"
                trace["answer_completion"] = {"raw_single_output": raw_answer, "triggered": True, "mode": self.completion_mode,
                                              "completion_output": completion["text"], "status": status,
                                              "candidate_before_completion": raw_answer,
                                              "final_extracted_answer": text if ok else raw_answer}
                completed = ok
                if status == "ABSTAIN" and self.abstain_preserve:
                    trace["answer_state"] = "ABSTAIN"
                    trace["final_answer"] = None
                raw_answer = text if ok else raw_answer
            else:
                raw_answer = after_final(result["text"])
        if trace.get("answer_state") != "ABSTAIN" and self.abstain_preserve and not completed and is_abstention(raw_answer):
            # Abstention preservation (docs/protocol/preregistration.md): a reply saying the evidence does not determine the answer is kept
            # as an abstention (no answer from this branch), never shortened into an answer.
            trace["answer_state"] = "ABSTAIN"
            trace["final_answer"] = None
        if trace.get("answer_state") != "ABSTAIN":
            if self.abstain_preserve:
                trace["answer_state"] = "ANSWER" if (completed or marker_found or first or FINAL.lower() in (result["text"] or "").lower()) \
                    else "UNPARSEABLE"
            trace["final_answer"] = control(self.llm, question.question, raw_answer, trace, record, self.answer_extraction)

        evidence = []
        for item in results:
            evidence.append({"hop": 0, "title": item["title"], "paragraph_index": item["paragraph_index"],
                             "sentence_index": item["sentence_index"]})
        trace["predicted_evidence"] = evidence
        totals = {
            "llm_calls": len(trace["calls"]),
            "hops": len(trace["hops"]),
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "llm_ms": 0.0,
            "retrieval_ms": retrieval_ms,
            "nli_ms": 0.0,
        }
        for call in trace["calls"]:
            totals["prompt_tokens"] += call["prompt_tokens"]
            totals["completion_tokens"] += call["completion_tokens"]
            totals["llm_ms"] += call["wall_ms"]
        trace["totals"] = totals
        return trace
