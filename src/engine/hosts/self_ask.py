"""Self-Ask: the multi-step strategy. The LLM asks itself follow-up questions, each answered from retrieved evidence.

Each round:
1. The LLM writes a follow-up and stops when it reaches "Evidence:" (so that the LLM does not write evidence itself).
2. The system retrieves the top-k sentences of the pool and inserts the Evidence block and the line "Intermediate answer:".
3. The LLM continues in the same call: the intermediate answer, then the next follow-up or the final answer.
The LLM decides itself when to stop: as soon as it writes "So the final answer is: …", that answer is returned. If it writes
neither a follow-up nor a final answer, it is asked for another follow-up. At most max_rounds LLM calls are made, plus
possibly one call of the answer-form control (engine.hosts.answer_form).

Fixed-k (the non-adaptive multi-step baseline, [host.multi] fixed_hops = k > 0): the LLM may not stop before k hops (a
final answer written earlier is dropped and the LLM is asked for another follow-up), and after the k-th hop it must answer
(its own final answer if it wrote one at that hop, otherwise one more call with "So the final answer is:"). With
fixed_hops = 0 (the default) Self-Ask is unchanged.

The question always starts with "Are follow up questions needed here: Yes." so the LLM cannot answer without retrieving.
Each hop's evidence sentences are scored with the NLI model (hypothesis = follow-up + intermediate answer) only to record the
sentence the hop relies on (highest entailment); these sentences are the supporting facts of the answer. The NLI score never
changes what the LLM does.

Engine v6a candidates ([host.multi] flags, off by default so earlier engines are unchanged):
- query_with_answers: a follow-up that lacks the previous hop's intermediate answer (the bridge entity) is searched with that
  answer appended (not for choice and yes/no questions); the LLM still sees its own follow-up.
- final_type_rule: a yes/no final answer to a question that does not ask yes/no (a confirmation hop such as "Was X the twin of Y?
  Yes.") is replaced by the last intermediate answer that is not yes/no.
"""

import hashlib
import re

from engine.hosts import answer_rules
from engine.hosts.answer_form import control
from engine.hosts.nli import relied_index
from engine.names import contains_answer

FOLLOW_UP = "Follow up:"
EVIDENCE = "Evidence:"
INTERMEDIATE = "Intermediate answer:"
FINAL = "So the final answer is:"
REASONING = "Reasoning:"   # engine v7 ([host.multi] final_reasoning): the LLM reasons from its hops, then states the answer
TARGET = "Target:"         # engine v7 state mode ([host.multi] state_memory): what the question asks for
FACTS = "Facts:"           # the atomic facts so far, one added per hop; labels [supported] / [unknown] / [conflicting] set by
FACT = "Fact:"             # the engine from the hop NLI, never by the LLM
DECISION = "Decision:"     # CONTINUE or FINALIZE, written by the LLM, checked by the engine
MISSING = "Missing: the answer to the Target is not among the Facts yet."  # engine v8-GAT A2, written by the engine only
ANSWER_TYPE = "Answer type:"  # engine v8-GAT: written by the engine from the v6 question-syntax rules (target_mode = "verbatim")
DERIVATION = "Derivation:" # how the answer follows from the facts, before "So the final answer is:"
LABEL = re.compile(r"\s*\[(supported|unsupported|unknown|conflicting)\]\s*", re.IGNORECASE)
MEMORY = "Memory:"         # engine v7b ([host.multi] hop_memory): after each hop, the facts so far and what is still needed
MEMORY_DONE = re.compile(r"still needed:\s*(nothing|none)\b", re.IGNORECASE)
STOP_SEQUENCES = [EVIDENCE, INTERMEDIATE, "\nQuestion:"]

# Intermediate answers in which the LLM itself reports finding nothing (compared after normalisation, on the start of the answer).
NOT_FOUND_ANSWERS = (
    "not found", "unknown", "none", "no information", "no answer", "not mentioned", "not available",
    "not provided", "not specified", "cannot be determined", "can not be determined", "insufficient information",
    "there is no information",
)


def with_title(cfg: dict, title: str, text: str) -> str:
    """A sentence joined with its page title, in the same pattern as at ingestion, e.g. "Erik Lund: He was born in Bergen."."""
    return cfg["embedding"]["title_template"].format(title=title, text=text.strip())


def question_block(question: str) -> str:
    return f"Question: {question}\nAre follow up questions needed here: Yes.\n{FOLLOW_UP}"


def evidence_block(cfg: dict, results: list[dict]) -> str:
    lines = [EVIDENCE]
    for result in results:
        lines.append("- " + with_title(cfg, result["title"], result["text"]))
    lines.append(INTERMEDIATE)
    return "\n".join(lines)


def first_line(text: str) -> str:
    return text.strip().split("\n")[0].strip()


def parse_after_answer(text: str, reasoning: bool = False) -> dict:
    """Read what the LLM wrote after "Intermediate answer:".

    E.g. " Erik Lund.\\nFollow up: Where was Erik Lund born?\\n" or " Bergen.\\nSo the final answer is: Bergen."
    With reasoning (engine v7) a "Reasoning: ..." line may come before the final answer, or carry it on the same line; it is
    kept in parsed["reasoning"].
    """
    lines = text.strip().split("\n")
    answer_line = lines[0].strip()
    parsed = {"intermediate_answer": answer_line, "kind": "none", "follow_up": "", "final_answer": ""}
    if reasoning:
        return parse_with_reasoning(lines, parsed)

    # The final answer may sit right on the intermediate answer line.
    if FINAL in answer_line:
        before, after = answer_line.split(FINAL, 1)
        parsed["intermediate_answer"] = before.strip()
        parsed["kind"] = "final"
        parsed["final_answer"] = after.strip()
        return parsed

    for line in lines[1:]:
        stripped = line.strip()
        if stripped.startswith(FOLLOW_UP):
            parsed["kind"] = "follow_up"
            parsed["follow_up"] = stripped[len(FOLLOW_UP):].strip()
            break
        if stripped.startswith(FINAL):
            parsed["kind"] = "final"
            parsed["final_answer"] = stripped[len(FINAL):].strip()
            break
    return parsed


def parse_with_reasoning(lines: list, parsed: dict) -> dict:
    """parse_after_answer for engine v7 prompts (intermediate answer, optional Reasoning line, then a follow-up or the final
    answer)."""
    answer_line = lines[0].strip()
    rest = list(lines[1:])
    for marker in (MEMORY, REASONING, FINAL):   # a memory, reasoning or final answer written on the intermediate answer line
        if marker in answer_line:
            before, after = answer_line.split(marker, 1)
            parsed["intermediate_answer"] = before.strip()
            rest = [marker + after] + rest
            break
    for line in rest:
        stripped = line.strip()
        if stripped.startswith(MEMORY):
            body = stripped[len(MEMORY):].strip()
            for marker in (REASONING, FINAL, FOLLOW_UP):   # the next step written on the memory line
                if marker in body:
                    body, after = body.split(marker, 1)
                    rest.insert(rest.index(line) + 1, marker + after)
                    break
            parsed["memory"] = body.strip()
            continue
        if stripped.startswith(REASONING):
            body = stripped[len(REASONING):].strip()
            if FINAL in body:
                body, after = body.split(FINAL, 1)
                parsed["reasoning"] = body.strip()
                parsed["kind"] = "final"
                parsed["final_answer"] = after.strip()
                break
            parsed["reasoning"] = body
            continue
        if stripped.startswith(FOLLOW_UP):
            parsed["kind"] = "follow_up"
            parsed["follow_up"] = stripped[len(FOLLOW_UP):].strip()
            break
        if stripped.startswith(FINAL):
            parsed["kind"] = "final"
            parsed["final_answer"] = stripped[len(FINAL):].strip()
            break
    return parsed


def answer_type_line(question: str) -> tuple:
    """Engine v8-GAT: the answer type of a question from the v6 question-syntax rules (no new rule) and its wording in the prompt."""
    from engine.hosts import answer_rules_v6
    kind = answer_rules_v6.answer_type(question)
    if kind == answer_rules_v6.CHOICE:
        a, b = answer_rules_v6.options(question)[:2]
        return kind, f"one of the two options named in the question ({a} or {b})"
    return kind, {answer_rules_v6.YES_NO: "yes or no", answer_rules_v6.NUMBER: "a number", answer_rules_v6.DATE: "a date"}.get(
        kind, "the entity or value the question asks for")


def parse_state(text: str) -> dict:
    """Engine v7 state mode: read what the LLM wrote after "Intermediate answer:" (answer, Fact, Decision, then Derivation and
    the final answer, or a follow-up). Markers written on one line are split onto their own lines first."""
    text = text.strip()
    for marker in (FACTS, FACT, DECISION, DERIVATION, FINAL, FOLLOW_UP):   # "Fact:" is not a substring of "Facts:"
        text = text.replace(" " + marker, "\n" + marker)
    lines = [x.strip() for x in text.split("\n") if x.strip()]
    parsed = {"intermediate_answer": lines[0] if lines else "", "fact": "", "decision": "", "derivation": "",
              "kind": "none", "follow_up": "", "final_answer": ""}
    for line in lines[1:]:
        if line.startswith(FACTS) or line.startswith(FACT):
            body = line[len(FACTS):] if line.startswith(FACTS) else line[len(FACT):]
            # The LLM may restate the earlier facts: its new fact is the last one.
            parsed["fact"] = LABEL.sub(" ", body.split(";")[-1]).strip()
        elif line.startswith(DECISION):
            word = line[len(DECISION):].strip().upper()
            parsed["decision"] = "FINALIZE" if word.startswith("FINAL") else "CONTINUE" if word.startswith("CONT") else word
        elif line.startswith(DERIVATION):
            parsed["derivation"] = line[len(DERIVATION):].strip()
        elif line.startswith(FINAL):
            parsed["kind"] = "final"; parsed["final_answer"] = line[len(FINAL):].strip(); break
        elif line.startswith(FOLLOW_UP):
            parsed["kind"] = "follow_up"; parsed["follow_up"] = line[len(FOLLOW_UP):].strip(); break
    return parsed



def normalize_text(text: str) -> str:
    """Lower case, no punctuation, collapsed whitespace; used to recognise "not found" answers."""
    text = re.sub(r"[^\w\s]", " ", text.lower())
    return " ".join(text.split())


def is_not_found(answer: str) -> bool:
    normalized = normalize_text(answer)
    if normalized == "":
        return True
    for phrase in NOT_FOUND_ANSWERS:
        if normalized == phrase or normalized.startswith(phrase + " "):
            return True
    return False


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def record_call(trace: dict, prompt: str, result: dict, kind: str) -> None:
    """Append one LLM call to the trace: its kind, a hash of the prompt, the completion, tokens and times."""
    trace["calls"].append({
        "index": len(trace["calls"]),
        "kind": kind,
        "prompt_sha256": sha256_text(prompt),
        "completion": result["text"],
        "done_reason": result["done_reason"],
        "prompt_tokens": result["prompt_tokens"],
        "completion_tokens": result["completion_tokens"],
        "prefill_ms": result["prefill_ms"],
        "generation_ms": result["generation_ms"],
        "wall_ms": result["wall_ms"],
    })


class SelfAskHost:
    def __init__(self, cfg: dict, experiment: dict, llm, retriever, nli, fewshot: str):
        self.cfg = cfg
        self.llm = llm
        self.retriever = retriever
        self.nli = nli
        self.fewshot = fewshot.rstrip()
        self.max_rounds = experiment["host"]["max_rounds"]
        self.top_k = experiment["host"]["top_k"]
        self.fixed_hops = experiment["host"].get("fixed_hops", 0)
        self.query_with_answers = experiment["host"].get("query_with_answers", False)
        self.final_type_rule = experiment["host"].get("final_type_rule", False)
        self.answer_extraction = experiment["host"].get("answer_extraction", "v6")
        self.final_reasoning = experiment["host"].get("final_reasoning", False)
        self.hop_memory = experiment["host"].get("hop_memory", False)
        self.state_memory = experiment["host"].get("state_memory", False)
        # Post-lock ablation (30/11/2026): False hides the evidence status from the LLM (the Facts line lists the facts without
        # [supported] / [unknown] / [conflicting]); the verifier still runs and the policy still uses the status. Default True (v9).
        self.show_fact_status = experiment["host"].get("show_fact_status", True)
        # Post-lock ablation (amendment 6, 04/12/2026): False runs no fact verifier. No status is computed for a fact (every fact is
        # "not_checked"), so nothing is re-retrieved, no conflicting fact blocks FINALIZE and nothing is withheld for evidence; the
        # hop's sentence scoring (score_hop) and the cascade are unchanged. Needs show_fact_status = false and unknown_policy =
        # "verify" (under "refuse" every unchecked fact would block). Default True (v9).
        self.fact_status = experiment["host"].get("fact_status", True)
        self.support_threshold = experiment["host"].get("support_threshold", 0.5)
        self.max_overrides = experiment["host"].get("max_finalize_overrides", 1)
        self.unsupported_final = experiment["host"].get("unsupported_final", "abstain")
        # "refuse" (v7): a used fact with status unknown blocks FINALIZE like a conflicting one; "verify" (v7.1): the engine
        # re-retrieves evidence for it once (query = the hop's follow-up and answer, no LLM call) and keeps the candidate answer
        # whatever the outcome (marked unverified if still unknown); only conflicting facts are refused.
        self.unknown_policy = experiment["host"].get("unknown_policy", "refuse")
        # "refuse" (v7, v7.1): a conflicting used fact blocks FINALIZE once, then the answer is withheld; "verify" (v7.2): a
        # conflicting fact is treated like an unknown one (one re-retrieval, the candidate is kept), since a contradiction read
        # from one sentence was mostly a different entity or relation on the pilot probe.
        self.conflicting_policy = experiment["host"].get("conflicting_policy", "refuse")
        # Engine v8-GAT A1: "llm" (v7) lets the LLM write the Target (a paraphrase); "verbatim" has the engine write the original
        # question as the Target plus its answer type from the v6 question-syntax rules, so nothing is paraphrased.
        self.target_mode = experiment["host"].get("target_mode", "llm")
        # Engine v8-GAT A2: final-answer checks (ANSWER_TYPE_VALID, FACT_TRACEABLE with provenance, EVIDENCE_GROUNDED, DERIVATION_VALID
        # = NOT_CHECKED); an untraceable FINALIZE is refused once with the fixed Missing line, then kept and marked untraceable.
        self.final_checks = experiment["host"].get("final_checks", False)
        self.max_missing = experiment["host"].get("max_missing_refusals", 1)
        # Engine v8-GAT A3a: "v7" labels a fact from NLI on (follow-up + answer) against each evidence sentence alone; "v8" uses the
        # phase-1 verifier (hosts/fact_verifier.py): a MALFORMED fact gets no NLI (shown and treated as unknown), a WELL_FORMED fact
        # is verbalised deterministically and scored against title + previous + sentence + next sentence of the same paragraph.
        self.verifier = experiment["host"].get("verifier", "v7")
        # Engine v8 (25/11): generation budget of the state-mode calls. The LLM restates the cumulative Facts line before its
        # Decision and final answer, so with long chains the shared budget (num_predict 160) cut the final answer ("La Bella
        # Antonia, Pr"); the stop sequences still end every call where it ended before. None keeps the shared budget.
        self.state_num_predict = experiment["host"].get("state_num_predict")
        if not self.fact_status and (self.show_fact_status or self.unknown_policy != "verify"):
            raise ValueError("fact_status = false needs show_fact_status = false and unknown_policy = \"verify\"")
        if self.hop_memory and not self.final_reasoning:
            raise ValueError("hop_memory needs final_reasoning (the engine v7 prompts)")
        # Prompt file information for the manifest; run.py fills it when building the host.
        self.prompt_info = None

    def call_llm(self, prompt: str, trace: dict, kind: str, stop: list[str]) -> dict:
        if self.state_memory and self.state_num_predict:
            result = self.llm.generate(prompt, stop, num_predict=self.state_num_predict)
        else:
            result = self.llm.generate(prompt, stop)
        record_call(trace, prompt, result, kind)
        return result

    def ask_follow_up(self, prompt: str, trace: dict, kind: str) -> str:
        """The prompt ends with "Follow up:"; returns the follow-up the LLM wrote (empty if it cannot be read)."""
        result = self.call_llm(prompt, trace, kind, STOP_SEQUENCES)
        return first_line(result["text"])

    def score_hop(self, hop: dict) -> None:
        """Record the sentence the hop relies on: the evidence sentence with the highest entailment for the hop's answer."""
        hypothesis = f"{hop['follow_up']} {hop['intermediate_answer']}"
        premises = []
        for result in hop["retrieval"]["results"]:
            premises.append(with_title(self.cfg, result["title"], result["text"]))
        scores, elapsed_ms = self.nli.score(premises, hypothesis)
        hop["hypothesis"] = hypothesis
        hop["nli"] = scores
        hop["nli_ms"] = elapsed_ms
        hop["relied_index"] = relied_index(scores)

    def answer(self, question) -> dict:
        if self.state_memory:
            return self.answer_state(question)
        trace = {
            "question_id": question.question_id,
            "question": question.question,
            "calls": [],
            "hops": [],
            "final_answer": None,
            "final_source": None,
            "stop_reason": None,
            "error": None,
        }
        prompt = self.fewshot + "\n\n" + question_block(question.question)

        follow_up = self.ask_follow_up(prompt, trace, "first_follow_up")
        if follow_up == "":
            self.finish(trace, None, "none", "parse_failure")
            return trace
        prompt += " " + follow_up + "\n"
        # The prompt right after the most recent intermediate answer, used when the rounds run out before the LLM has answered.
        answered_prompt = None

        while True:
            if len(trace["calls"]) >= self.max_rounds:
                self.finish_out_of_rounds(trace, "max_rounds", answered_prompt)
                return trace

            retrieval = self.retriever.search(question.question_id, self.query_of(follow_up, trace), self.top_k)
            hop = {"index": len(trace["hops"]), "follow_up": follow_up, "retrieval": retrieval}
            prompt += evidence_block(self.cfg, retrieval["results"])
            result = self.call_llm(prompt, trace, "answer", STOP_SEQUENCES)
            hop["call_index"] = len(trace["calls"]) - 1
            parsed = parse_after_answer(result["text"], self.final_reasoning)
            hop["intermediate_answer"] = parsed["intermediate_answer"]
            if parsed.get("reasoning"):
                hop["reasoning"] = parsed["reasoning"]
            self.score_hop(hop)
            # What the LLM wrote after the intermediate answer: "follow_up", "final" (its final answer) or "none".
            hop["next"] = parsed["kind"]
            trace["hops"].append(hop)
            prompt += " " + parsed["intermediate_answer"] + "\n"
            if self.hop_memory and parsed.get("memory"):
                # The memory stays in the prompt: at the next hop the LLM reads its own record of the facts so far.
                hop["memory"] = parsed["memory"]
                prompt += f"{MEMORY} {parsed['memory']}\n"
            answered_prompt = prompt

            if self.fixed_hops > 0:
                if parsed["kind"] == "final" and len(trace["hops"]) < self.fixed_hops:
                    # Fixed-k: the LLM may not stop before k hops; its final answer is dropped.
                    parsed["kind"] = "none"
                if len(trace["hops"]) >= self.fixed_hops and parsed["kind"] != "final":
                    self.finish_out_of_rounds(trace, "fixed_hops", answered_prompt)
                    return trace

            if self.hop_memory and parsed["kind"] != "final" and MEMORY_DONE.search(parsed.get("memory") or ""):
                # The LLM's own memory says nothing is still needed: it must state its answer instead of asking further.
                hop["memory_stop"] = True
                self.finish(trace, self.reasoned_final(trace, answered_prompt), "memory_stop", "memory_done")
                return trace
            if parsed["kind"] == "final":
                if parsed.get("reasoning"):
                    trace["final_reasoning"] = parsed["reasoning"]
                self.finish(trace, parsed["final_answer"], "llm_answer", "llm_stop")
                return trace
            if parsed["kind"] == "follow_up" and parsed["follow_up"] != "":
                follow_up = parsed["follow_up"]
                prompt += f"{FOLLOW_UP} {follow_up}\n"
                continue

            # The LLM wrote no next step: ask it for another follow-up.
            if len(trace["calls"]) >= self.max_rounds:
                self.finish_out_of_rounds(trace, "max_rounds", answered_prompt)
                return trace
            prompt += FOLLOW_UP
            follow_up = self.ask_follow_up(prompt, trace, "forced_follow_up")
            if follow_up == "":
                self.finish_out_of_rounds(trace, "parse_failure", answered_prompt)
                return trace
            prompt += " " + follow_up + "\n"

    def status(self, hop: dict) -> str:
        """Engine v7 evidence status of a hop's fact from its NLI (hypothesis = follow-up + answer): "supported" when an evidence
        sentence entails it, "conflicting" when the top-ranked sentence contradicts it, "unknown" otherwise (not found is not
        false)."""
        return self.status_from(hop.get("nli") or [])

    def status_from(self, scores: list) -> str:
        if scores and max(x["entailment"] for x in scores) >= self.support_threshold:
            return "supported"
        if scores and scores[0]["contradiction"] >= self.support_threshold:
            return "conflicting"
        return "unknown"

    @staticmethod
    def used_hops(trace: dict, derivation: str, answer) -> list:
        """Engine v7: the hops the answer rests on: the last hop, and every hop whose intermediate answer appears in the
        derivation or in the final answer. The evidence gate looks only at these, so an unknown fact the derivation does not
        use does not block FINALIZE."""
        if not trace["hops"]:
            return []
        text = normalize_text(f"{derivation or ''} {answer or ''}")
        used = [h for h in trace["hops"][:-1]
                if normalize_text(h["intermediate_answer"] or "") and normalize_text(h["intermediate_answer"]) in text]
        return used + [trace["hops"][-1]]

    def answer_checks(self, trace: dict, answer) -> dict:
        """Engine v8-GAT final-answer checks (configs/v8_design.md, 2.3), deterministic, no LLM call. Provenance comes from the
        hop that produced each fact, never from the Derivation text."""
        from engine.hosts import answer_rules as rules
        from engine.hosts import answer_rules_v6
        question = trace["question"]; kind = answer_rules_v6.answer_type(question)
        norm = lambda x: rules.normalized(x or "")  # noqa: E731
        def same(a, b):
            a, b = norm(a), norm(b)
            return bool(a and b) and (a == b or f" {a} " in f" {b} " or f" {b} " in f" {a} ")
        hops = trace["hops"]
        answering = [h for h in hops if not rules.is_yes_no(h.get("intermediate_answer") or "")
                     and not is_not_found(h.get("intermediate_answer") or "")]
        if kind in (answer_rules_v6.YES_NO,):
            traceable = any(h.get("fact") for h in hops)
            terminal = hops[-1] if hops else None
        elif kind == answer_rules_v6.CHOICE:
            options = answer_rules_v6.options(question)
            text = " ".join(f"{h.get('follow_up', '')} {h.get('fact', '')}" for h in hops)
            traceable = any(same(answer, o) for o in options) and all(f" {norm(o)} " in f" {norm(text)} " for o in options)
            terminal = hops[-1] if hops else None
        else:
            terminal = answering[-1] if answering else None
            obj = (terminal.get("fact") or "").split("=", 1)[1] if terminal and "=" in (terminal.get("fact") or "") else ""
            traceable = terminal is not None and (same(answer, obj) or same(answer, terminal.get("intermediate_answer")))
        used = [terminal] if terminal else []
        used += [h for h in hops if h["index"] in set(trace.get("used_hops", [])) and h is not terminal]
        grounded = bool(used) and all(h.get("status") == "supported" for h in used)
        extraction = kind not in (answer_rules_v6.YES_NO, answer_rules_v6.CHOICE)
        return {"answer_type": kind, "answer_type_valid": answer_rules_v6.form_ok(answer, kind, question),
                "fact_traceable": bool(traceable), "terminal_hop": terminal["index"] if terminal else None,
                "evidence_grounded": grounded, "derivation_valid": "N/A" if extraction else "NOT_CHECKED",
                "answer_class": "extraction" if extraction else "derivation_unchecked"}

    def gated_finish(self, trace: dict, answer, derivation: str, source: str, reason: str) -> dict:
        """Finish unless a used fact lacks support: then (unsupported_final = "abstain") the branch gives no answer and keeps the
        unverified one in the trace, so that the cascade falls back to the other reader."""
        trace["final_reasoning"] = derivation
        used = self.used_hops(trace, derivation, answer)
        trace["used_hops"] = [h["index"] for h in used]
        if self.unknown_policy == "verify":
            for h in used:
                if h["status"] in self.verify_statuses() and not h.get("verify_tried"):
                    h["verify_tried"] = True
                    self.verify_hop(self.current_question, h, trace)
        trace["unverified"] = any(h["status"] != "supported" for h in used)
        if self.final_checks:   # after verification, so evidence_grounded sees the final statuses
            trace["answer_checks"] = self.answer_checks(trace, answer)
            trace["untraceable"] = not trace["answer_checks"]["fact_traceable"]
        if self.unknown_policy != "verify":
            withhold = [h for h in used if h["status"] != "supported"]
        else:
            withhold = [h for h in used if h["status"] == "conflicting" and self.conflicting_policy == "refuse"]
        if self.unsupported_final == "abstain" and withhold:
            trace["unverified_answer"] = answer
            self.finish(trace, None, source, "insufficient_evidence")
            return trace
        self.finish(trace, answer, source, reason)
        return trace

    def sentences_of(self, result: dict):
        """The sentences of the paragraph an evidence sentence comes from, when the retriever can give them."""
        base = getattr(self.retriever, "retriever", self.retriever)
        if hasattr(base, "paragraph_sentences") and isinstance(result.get("sentence_index"), int):
            return base.paragraph_sentences(result, self.current_question.question_id)
        return None

    def v8_premises(self, results: list) -> list:
        from engine.hosts.fact_verifier import context_premise
        return [context_premise(r, self.sentences_of(r)) for r in results]

    def v8_status(self, hop: dict) -> None:
        """Engine v8-GAT A3a phase-1 verifier: parse status, then (WELL_FORMED only) NLI of the verbalised fact against the
        context-window premises. A MALFORMED fact is shown and treated as unknown, and kept apart in the trace."""
        from engine.hosts.fact_verifier import parse_fact, verbalise
        parsed = parse_fact(hop["fact"])
        if parsed is None:
            hop["parse_status"], hop["status_hypothesis"], hop["status"] = "MALFORMED", None, "unknown"
            return
        hypothesis = verbalise(parsed)
        scores, elapsed_ms = self.nli.score(self.v8_premises(hop["retrieval"]["results"]), hypothesis)
        hop["parse_status"], hop["status_hypothesis"], hop["status_nli"] = "WELL_FORMED", hypothesis, scores
        hop["nli_ms"] += elapsed_ms
        hop["status"] = self.status_from(scores)

    def verify_statuses(self) -> tuple:
        return ("unknown", "conflicting") if self.conflicting_policy == "verify" else ("unknown",)

    def verify_hop(self, question, hop: dict, trace: dict) -> None:
        """v7.1 VERIFY: one targeted retrieval for an unknown fact (query = follow-up + intermediate answer), NLI on the new
        evidence with the same hypothesis; the fact becomes supported if an evidence sentence entails it. No LLM call."""
        if self.verifier == "v8" and hop.get("parse_status") == "MALFORMED":
            trace.setdefault("verifications", []).append({"hop": hop["index"], "skipped": "MALFORMED"})
            return
        query = f"{hop['follow_up']} {hop['intermediate_answer']}"
        retrieval = self.retriever.search(question.question_id, query, self.top_k)
        if self.verifier == "v8":
            scores, elapsed_ms = self.nli.score(self.v8_premises(retrieval["results"]), hop["status_hypothesis"])
        else:
            premises = [with_title(self.cfg, r["title"], r["text"]) for r in retrieval["results"]]
            scores, elapsed_ms = self.nli.score(premises, hop["hypothesis"])
        best = max((x["entailment"] for x in scores), default=0.0)
        record = {"hop": hop["index"], "query": query, "best_entailment": best, "nli_ms": elapsed_ms,
                  "retrieval_ms": retrieval.get("ms", 0.0), "results": [r.get("sentence_id") for r in retrieval["results"]]}
        trace.setdefault("verifications", []).append(record)
        if best >= self.support_threshold:
            hop["status"] = "supported"
            hop["verified_by_retrieval"] = True

    def answer_state(self, question) -> dict:
        """Engine v7 state mode. The LLM writes a Target, then per hop a follow-up, the intermediate answer, one Fact and a
        Decision (CONTINUE / FINALIZE), then a Derivation and the final answer. The engine labels each fact [supported] or
        [unknown] / [conflicting] from the hop's NLI and keeps the labelled facts in the prompt (evidence validity). Whether the
        facts suffice is the LLM's Decision; the engine never finalizes because the facts are supported. Checks: FINALIZE while
        a fact is not supported is refused (at most max_finalize_overrides times: the LLM is asked for another follow-up instead).
        Only the facts the answer uses count (used_hops); once the refusals are used up, a final answer whose used facts still
        lack support is withheld (unsupported_final = "abstain": the cascade then uses the other reader). FINALIZE followed by a
        follow-up becomes a final answer (the LLM's own decision is kept). Every hop keeps the NLI scores of all its evidence
        sentences, not only the top-ranked one used for [conflicting]."""
        self.current_question = question
        trace = {"question_id": question.question_id, "question": question.question, "calls": [], "hops": [],
                 "final_answer": None, "final_source": None, "stop_reason": None, "error": None, "overrides": 0}
        if self.target_mode == "verbatim":
            kind, label = answer_type_line(question.question)
            trace["target"], trace["answer_type"] = question.question, kind
            prompt = self.fewshot + "\n\n" + (f"Question: {question.question}\nAre follow up questions needed here: Yes.\n"
                                              f"{TARGET} {question.question}\n{ANSWER_TYPE} {label}\n{FOLLOW_UP}")
            follow_up = ""
        else:
            prompt = self.fewshot + "\n\n" + f"Question: {question.question}\nAre follow up questions needed here: Yes.\n{TARGET}"
            result = self.call_llm(prompt, trace, "target", STOP_SEQUENCES)
            text = result["text"].replace(" " + FOLLOW_UP, "\n" + FOLLOW_UP)
            lines = [x.strip() for x in text.strip().split("\n") if x.strip()]
            target = lines[0] if lines and not lines[0].startswith(FOLLOW_UP) else ""
            trace["target"] = target
            follow_up = next((x[len(FOLLOW_UP):].strip() for x in lines if x.startswith(FOLLOW_UP)), "")
            prompt += " " + target + "\n" + FOLLOW_UP
        if follow_up == "":
            follow_up = self.ask_follow_up(prompt, trace, "first_follow_up")
        if follow_up == "":
            self.finish(trace, None, "none", "parse_failure")
            return trace
        prompt += " " + follow_up + "\n"
        answered_prompt = None
        while True:
            if len(trace["calls"]) >= self.max_rounds:
                return self.state_final(trace, answered_prompt, "max_rounds")
            retrieval = self.retriever.search(question.question_id, self.query_of(follow_up, trace), self.top_k)
            hop = {"index": len(trace["hops"]), "follow_up": follow_up, "retrieval": retrieval}
            prompt += evidence_block(self.cfg, retrieval["results"])
            result = self.call_llm(prompt, trace, "answer", STOP_SEQUENCES)
            hop["call_index"] = len(trace["calls"]) - 1
            parsed = parse_state(result["text"])
            hop["intermediate_answer"] = parsed["intermediate_answer"]
            self.score_hop(hop)
            hop["status"] = self.status(hop) if self.fact_status else "not_checked"
            hop["decision"] = parsed["decision"]
            hop["next"] = parsed["kind"]
            trace["hops"].append(hop)
            prompt += " " + parsed["intermediate_answer"] + "\n"
            hop["fact"] = parsed["fact"] or f"{follow_up} {parsed['intermediate_answer']}"
            if self.verifier == "v8" and self.fact_status:
                self.v8_status(hop)
            # The memory: every fact so far with the engine's evidence status, rewritten after each hop.
            prompt += FACTS + " " + "; ".join(f"{h['fact']} [{h['status']}]" if self.show_fact_status else h["fact"]
                                              for h in trace["hops"]) + "\n"
            answered_prompt = prompt
            finalize = parsed["decision"] == "FINALIZE" or (parsed["decision"] == "" and parsed["kind"] == "final")
            if finalize:
                if self.final_checks and parsed["kind"] == "final":
                    checks = self.answer_checks(trace, parsed["final_answer"])
                    if not checks["fact_traceable"] and trace.get("missing_refusals", 0) < self.max_missing \
                            and len(trace["calls"]) < self.max_rounds:
                        # Premature FINALIZE: the answer is not the object of the terminal fact; one refusal with the fixed line.
                        trace["missing_refusals"] = trace.get("missing_refusals", 0) + 1
                        hop["missing_refusal"] = {"refused_answer": parsed["final_answer"], "checks": checks}
                        prompt += (f"{DECISION} FINALIZE\nSo the final answer is: {parsed['final_answer']}\n{MISSING}\n"
                                   f"{DECISION} CONTINUE\n{FOLLOW_UP}")
                        follow_up = self.ask_follow_up(prompt, trace, "missing_follow_up")
                        if follow_up == "":
                            return self.state_final(trace, answered_prompt, "parse_failure")
                        prompt += " " + follow_up + "\n"
                        continue
                used = self.used_hops(trace, parsed["derivation"], parsed["final_answer"] or parsed["intermediate_answer"])
                if self.unknown_policy == "verify":
                    for h in used:
                        if h["status"] in self.verify_statuses() and not h.get("verify_tried"):
                            h["verify_tried"] = True
                            self.verify_hop(question, h, trace)
                    blocking = [h for h in used if h["status"] == "conflicting" and self.conflicting_policy == "refuse"]
                else:
                    blocking = [h for h in used if h["status"] != "supported"]
                if blocking and trace["overrides"] < self.max_overrides \
                        and len(trace["calls"]) < self.max_rounds:
                    trace["overrides"] += 1
                    hop["finalize_override"] = True
                    prompt += f"{DECISION} CONTINUE\n{FOLLOW_UP}"
                    follow_up = self.ask_follow_up(prompt, trace, "override_follow_up")
                    if follow_up == "":
                        return self.state_final(trace, answered_prompt, "parse_failure")
                    prompt += " " + follow_up + "\n"
                    continue
                if parsed["kind"] == "final":
                    return self.gated_finish(trace, parsed["final_answer"], parsed["derivation"], "llm_answer", "llm_stop")
                return self.state_final(trace, answered_prompt, "finalize_decision")
            if parsed["kind"] == "follow_up" and parsed["follow_up"] != "":
                follow_up = parsed["follow_up"]
                prompt += f"{DECISION} CONTINUE\n{FOLLOW_UP} {follow_up}\n"
                continue
            if len(trace["calls"]) >= self.max_rounds:
                return self.state_final(trace, answered_prompt, "max_rounds")
            prompt += f"{DECISION} CONTINUE\n{FOLLOW_UP}"
            follow_up = self.ask_follow_up(prompt, trace, "forced_follow_up")
            if follow_up == "":
                return self.state_final(trace, answered_prompt, "parse_failure")
            prompt += " " + follow_up + "\n"

    def state_final(self, trace: dict, answered_prompt, reason: str) -> dict:
        """Engine v7 state mode: the LLM writes its Derivation and final answer from the labelled facts (one call; one more if it
        writes no final answer line)."""
        if answered_prompt is None:
            self.finish(trace, None, "none", reason)
            return trace
        base = answered_prompt + f"{DECISION} FINALIZE\n{DERIVATION}"
        result = self.call_llm(base, trace, "final_derivation", ["\n\n", "\nQuestion:", "\nFollow up:"])
        text = result["text"].strip()
        if FINAL in text:
            body, after = text.split(FINAL, 1)
            derivation, answer = body.strip(), first_line(after)
        else:
            derivation = first_line(text)
            result = self.call_llm(base + " " + derivation + "\n" + FINAL, trace, "final_answer", ["\n"])
            answer = first_line(result["text"])
        if answer == "":
            answer = trace["hops"][-1]["intermediate_answer"] if trace["hops"] else None
        return self.gated_finish(trace, answer, derivation, "state_final", reason)

    def query_of(self, follow_up: str, trace: dict) -> str:
        """The retrieval query of a hop: the follow-up, plus (query_with_answers) the previous hop's intermediate answer - the
        bridge entity - when the follow-up does not contain it. Not for choice and yes/no questions, whose hops are parallel
        (one per compared entity) rather than chained."""
        if not self.query_with_answers or not trace["hops"]:
            return follow_up
        if answer_rules.answer_type(trace["question"]) in (answer_rules.CHOICE, answer_rules.YES_NO):
            return follow_up
        answer = (trace["hops"][-1].get("intermediate_answer") or "").strip().rstrip(".")
        if answer == "" or is_not_found(answer) or answer_rules.is_yes_no(answer) or contains_answer(follow_up, answer):
            return follow_up
        return follow_up + " " + answer

    def typed_answer(self, trace: dict, answer):
        """final_type_rule: a yes/no answer to a question that does not ask yes/no becomes the last non-yes/no intermediate answer."""
        if not self.final_type_rule or answer is None or not answer_rules.is_yes_no(answer):
            return answer, False
        if answer_rules.answer_type(trace["question"]) == answer_rules.YES_NO:
            return answer, False
        for hop in reversed(trace["hops"]):
            value = (hop.get("intermediate_answer") or "").strip().rstrip(".")
            if value and not answer_rules.is_yes_no(value) and not is_not_found(value):
                return value, True
        return answer, False

    def finish_out_of_rounds(self, trace: dict, reason: str, answered_prompt) -> None:
        """The rounds ran out (or the LLM cannot continue) before the LLM wrote a final answer: call the LLM once more with
        "So the final answer is:" so that it composes an answer from the hops so far; if that cannot be read, use the last
        intermediate answer."""
        if answered_prompt is None:
            self.finish(trace, None, "none", reason)
            return
        if self.final_reasoning:
            answer = self.reasoned_final(trace, answered_prompt)
        else:
            result = self.call_llm(answered_prompt + FINAL, trace, "final_answer", ["\n"])
            answer = first_line(result["text"])
        if answer != "":
            self.finish(trace, answer, "final_call", reason)
        else:
            self.finish(trace, trace["hops"][-1]["intermediate_answer"], "last_intermediate_answer", reason)

    def reasoned_final(self, trace: dict, answered_prompt: str) -> str:
        """Engine v7: the LLM writes its reasoning from the hops, then the final answer (one call); if it gives no final answer
        line, one more call with "So the final answer is:" after its reasoning."""
        result = self.call_llm(answered_prompt + REASONING, trace, "final_reasoning", ["\n\n", "\nQuestion:", "\nFollow up:"])
        text = result["text"].strip()
        first = first_line(text)
        if FINAL in text:
            body, after = text.split(FINAL, 1)
            trace["final_reasoning"] = body.strip()
            return first_line(after)
        trace["final_reasoning"] = first
        result = self.call_llm(answered_prompt + REASONING + " " + first + "\n" + FINAL, trace, "final_answer", ["\n"])
        return first_line(result["text"])

    def finish(self, trace: dict, answer, source: str, reason: str) -> None:
        def record(prompt, result, kind):
            record_call(trace, prompt, result, kind)

        answer, replaced = self.typed_answer(trace, answer)
        if replaced:
            trace["type_rule_from"] = source
            source = "type_rule"
        trace["final_answer"] = control(self.llm, trace["question"], answer, trace, record, self.answer_extraction)
        trace["final_source"] = source
        trace["stop_reason"] = reason

        # Supporting facts: the sentence each hop relies on.
        evidence = []
        for hop in trace["hops"]:
            if hop["relied_index"] is None:
                continue
            result = hop["retrieval"]["results"][hop["relied_index"]]
            evidence.append({
                "hop": hop["index"],
                "title": result["title"],
                "paragraph_index": result["paragraph_index"],
                "sentence_index": result["sentence_index"],
            })
        trace["predicted_evidence"] = evidence

        totals = {
            "llm_calls": len(trace["calls"]),
            "hops": len(trace["hops"]),
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "llm_ms": 0.0,
            "retrieval_ms": 0.0,
            "nli_ms": 0.0,
        }
        for call in trace["calls"]:
            totals["prompt_tokens"] += call["prompt_tokens"]
            totals["completion_tokens"] += call["completion_tokens"]
            totals["llm_ms"] += call["wall_ms"]
        for hop in trace["hops"]:
            totals["retrieval_ms"] += hop["retrieval"]["ms"]
            totals["nli_ms"] += hop["nli_ms"]
        trace["totals"] = totals
