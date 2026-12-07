"""The controller of the engine: a verifier routes each question between single-step and Self-Ask, chooses the answer, and
abstains when the chosen answer is not supported.

For each question:
1. Run single-step (DirectHost: top-10 sentences, one LLM call).
2. The verifier scores the single-step answer on exactly the sentences given to the LLM. The answer-processing layer
   (engine.hosts.answer_rules) checks that the answer has the type the question asks for and, for names, dates and
   numbers, that it appears in that evidence. If the score ≥ τ and the checks pass, answer at once (one LLM call in total).
3. Otherwise, escalate: run Self-Ask (at most 6 LLM calls) and score its answer on the evidence of every hop it made.
4. Choose the answer:
   - a comparison question that code can answer from the Self-Ask hops ("Who was born first, A or B?") takes that answer;
   - otherwise, if only one of the two answers passes the checks, take it;
   - otherwise take the answer with the higher verifier score (single-step only when strictly higher).
5. Abstention: if the verifier does not support the chosen answer (entailment is not its most probable label), answer
   "insufficient information" instead. The chosen answer is still recorded (candidate_answer).

Two operating points: economical τ = 0.99 (escalates less often) and accurate τ = 1.0 (always escalates, since the score is
below 1). With answer_rules = false the checks are off (steps 2 and 4 use the verifier score only); this is the engine without
its answer-processing layer, kept as the comparison baseline.

Decision "chain" (engine v4, [host] decision = "chain"): after Self-Ask, the chain verifier (engine.hosts.chain_verifier) checks
every hop on its own evidence and that the hops' claims entail the final answer. Two additions to the rule above, nothing else:
- once escalated, a Self-Ask answer that passes its checks and whose chain is supported is chosen (comparison by code first);
- a chosen Self-Ask answer is kept (no abstention) when the concat verifier or the chain supports it.
The rule was fixed on the tuning split (engine.eval.chain_offline, rule "prefer+union"). The trace records "decision" and
"chain", so outcome() replays either rule; a trace without them is replayed with the v3 rule.

Engine v6a reader ([host] reader = true): after Self-Ask, the single-step prompt reads every sentence Self-Ask retrieved (in hop
order, without duplicates) and its answer becomes the Self-Ask branch's answer; Self-Ask's own answer stays in the trace
(multi["self_ask_answer"], with its verifier labels in verifier["self_ask_labels"]) so the choice can be replayed either way.
The reader's call counts in the Self-Ask branch's calls and tokens.

choose() is the decision rule as a pure function, shared by the live controller and by the scorer (engine.eval.score), which
recomputes the economical point from a run at the accurate point. The trace records every input of that rule.

Engine v6 ([host] decision = "v6", configs/plan_engine_v6.json, engine_v6_registered): v6's code rules
(engine.hosts.answer_rules_v6) instead of v5's, no comparison by code, and rule D1 (outcome_v6): early exit as before; the two
branches agreeing; only one passing the rules; both passing and disagreeing goes to the arbiter (engine.hosts.arbiter), falling
back to Self-Ask when its chain is supported, else single-step; none passing gives single-step. Mode "standard" always answers;
mode "safe" abstains only when no branch passes the rules. Self-Ask's whole-evidence NLI is recorded but not used.
"""

from engine.hosts import answer_rules
from engine.hosts import answer_rules_v6
from engine.hosts.self_ask import with_title
from engine.hosts.verifier import supported

DECISIONS = ("v3", "chain", "v6")
MODES = ("standard", "safe")
SINGLE = "single"
MULTI = "multi"
COMPARE = "compare"
# Answer types whose answer must appear in the evidence (yes/no and choice answers need not).
GROUNDABLE = [answer_rules.PERSON, answer_rules.PLACE, answer_rules.OTHER, answer_rules.DATE, answer_rules.NUMBER]


def entailment_of(labels) -> float:
    """Verifier score: the entailment probability, or 0 when the answer is empty or there is no evidence."""
    if labels is None:
        return 0.0
    return labels["entailment"]


def all_results(trace: dict) -> list[dict]:
    """Every evidence sentence retrieved in a trace, in hop order."""
    results = []
    for hop in trace["hops"]:
        for result in hop["retrieval"]["results"]:
            results.append(result)
    return results


def check_side(cfg: dict, question: str, kind: str, part: dict) -> dict:
    """Checks of one branch's answer: the question's type, present in the branch's evidence, and whether it passes."""
    answer = part["final_answer"]
    texts = []
    for result in all_results(part):
        texts.append(with_title(cfg, result["title"], result["text"]))
    type_ok = answer_rules.type_ok(answer, kind, question)
    grounded = answer_rules.grounded(answer, texts)
    passed = type_ok
    if kind in GROUNDABLE and not grounded:
        passed = False
    return {"type_ok": type_ok, "grounded": grounded, "passed": passed}


def check_side_v6(cfg: dict, question: str, kind: str, part: dict) -> dict:
    texts = [with_title(cfg, result["title"], result["text"]) for result in all_results(part)]
    return answer_rules_v6.check(part["final_answer"], kind, question, texts)


def agreement_kind(a, b):
    """Engine v9 C2: "exact" when the two answers are equal after normalisation, "containment" when one contains the other
    (whole words), None otherwise (answer_rules_v6.agree is true for both kinds)."""
    na, nb = answer_rules.normalized(a or ""), answer_rules.normalized(b or "")
    if na == "" or nb == "":
        return None
    if na == nb:
        return "exact"
    return "containment" if (f" {na} " in f" {nb} " or f" {nb} " in f" {na} ") else None


def provenance_ok(multi: dict) -> bool:
    """Engine v9 C2: Self-Ask's answer is traceable to its terminal fact and has the type the question asks for (final-answer
    checks of the state mode); evidence grounding is not required and is never upgraded."""
    checks = (multi or {}).get("answer_checks") or {}
    return multi is not None and multi.get("final_answer") is not None and bool(checks.get("fact_traceable")) \
        and bool(checks.get("answer_type_valid"))


def disagreement_v6(trace: dict, single_passed: bool) -> tuple:
    """Rule D1 when the two answers do not agree (unchanged from engine v6 to v8): only one branch passes the rules -> that
    branch; both pass -> the arbiter if its answer maps to a branch, else the configured fallback; none passes -> single-step."""
    multi_passed = passed_of(trace, MULTI)
    if single_passed != multi_passed:
        return (SINGLE if single_passed else MULTI), "only_one_passes"
    if not single_passed:
        if trace[SINGLE].get("answer_state") == "ABSTAIN":
            # Engine v9 (owner 27/11): the single-step branch refused although it read 10 evidence sentences, so any answer forced
            # from it would be made up; the standard mode gives Self-Ask's answer even if unverified (its withheld candidate when
            # it withheld one); the safe mode abstains.
            return MULTI, "single_abstained"
        return SINGLE, "none_passes"
    arbiter = trace.get("arbiter")
    if arbiter is not None and arbiter["mapped"] is not None:
        return arbiter["mapped"], "arbiter"
    if trace.get("fallback") == "facts":
        # Engine v7.2: the chain verifier is replaced by Self-Ask's own fact statuses (state mode): Self-Ask when every
        # fact its answer uses is supported, else single-step.
        multi = trace[MULTI]
        used = [h for h in multi.get("hops", []) if h["index"] in set(multi.get("used_hops", []))]
        facts_supported = multi["final_answer"] is not None and bool(used) and all(h.get("status") == "supported" for h in used)
        return (MULTI if facts_supported else SINGLE), "facts_or_default"
    if trace.get("fallback") == "facts3":
        # Engine v8-GAT A3b (configs/v8_design.md 2.5): three states from Self-Ask's final-answer checks. A traceable answer
        # is chosen whether its facts are supported or unknown (an unknown status never sends the choice to single-step);
        # an untraceable or withheld answer falls back to single-step.
        multi = trace[MULTI]
        if multi["final_answer"] is not None and "untraceable" not in multi:
            raise ValueError("fallback facts3 needs the Self-Ask final-answer checks (final_checks = true)")
        traceable = multi["final_answer"] is not None and not multi["untraceable"]
        return (MULTI if traceable else SINGLE), "traceable_or_default"
    chain = trace.get("chain")
    chain_supported = chain is not None and bool(chain["result"]["supported"])
    return (MULTI if chain_supported else SINGLE), "chain_or_default"


def outcome_v6(trace: dict, tau: float) -> dict:
    """Engine v6's rule D1, recomputed from a trace (a trace made at the accurate point holds both branches and the arbiter)."""
    agreement_info = None
    single_score = entailment_of(trace["verifier"]["single_labels"])
    single_passed = passed_of(trace, SINGLE)
    escalated = True
    if single_score >= tau and single_passed:
        chosen, reason, escalated = SINGLE, "early_exit", False
    elif trace[MULTI] is None:
        raise ValueError("Self-Ask is needed but did not run")
    else:
        chosen = reason = None
        if answer_rules_v6.agree(trace[SINGLE]["final_answer"], trace[MULTI]["final_answer"]) \
                and trace.get("agreement_pick", "single") != "single":
            kind, prov = agreement_kind(trace[SINGLE]["final_answer"], trace[MULTI]["final_answer"]), provenance_ok(trace[MULTI])
            checks = trace[MULTI].get("answer_checks") or {}
            agreement_info = {"single_answer": trace[SINGLE]["final_answer"], "self_ask_answer": trace[MULTI]["final_answer"],
                              "agreement_kind": kind, "provenance_ok": prov, "fact_traceable": checks.get("fact_traceable"),
                              "answer_type_valid": checks.get("answer_type_valid")}
        if answer_rules_v6.agree(trace[SINGLE]["final_answer"], trace[MULTI]["final_answer"]):
            # Engine v9 C2 ([host] agreement_pick, docs/protocol/preregistration.md): "single" (v6 to v8) keeps single-step's answer;
            # "provenance" keeps Self-Ask's answer on an exact agreement, and on a containment overlap only when Self-Ask's
            # answer is traceable to its terminal fact and of the asked type; otherwise the overlap is treated as a
            # disagreement (rules, arbiter, fallback). An unknown fact stays unverified; nothing is upgraded.
            pick = trace.get("agreement_pick", "single")
            if pick == "single":
                chosen, reason = SINGLE, "agreement"
            elif agreement_info["agreement_kind"] == "exact":
                # The same answer: Self-Ask's string when it has provenance; otherwise the common answer is kept as in v8
                # (single-step's string) on its own route, without claiming provenance.
                chosen, reason = (MULTI, "agreement_exact") if agreement_info["provenance_ok"] else (SINGLE, "agreement_exact_unproven")
            elif agreement_info["provenance_ok"]:
                chosen, reason = MULTI, "agreement_containment"
        if reason is None:
            chosen, reason = disagreement_v6(trace, single_passed)
    calls = trace[SINGLE]["totals"]["llm_calls"]
    if escalated:
        calls += trace[MULTI]["totals"]["llm_calls"]
        if trace.get("arbiter") is not None:
            calls += trace["arbiter"]["totals"]["llm_calls"]
    abstain_safe = reason in ("none_passes", "single_abstained")
    abstain = abstain_safe and trace.get("mode", "standard") == "safe"
    answer = trace[chosen]["final_answer"]
    if reason == "single_abstained" and answer is None:
        answer = trace[MULTI].get("unverified_answer")
    return {"chosen": chosen, "reason": reason, "level": reason, "escalated": escalated, "answer": answer,
            "evidence_of": trace[chosen], "labels": trace["verifier"][chosen + "_labels"], "abstain": abstain,
            "abstain_safe": abstain_safe, "llm_calls": calls,
            "agreement": None if agreement_info is None else {**agreement_info, "selected_branch": chosen, "route": reason}}


def choose(tau: float, single_score: float, single_passed: bool, multi_score, multi_passed, has_compare: bool) -> tuple:
    """The decision rule. Returns (chosen branch, reason, escalated).

    multi_score is None when Self-Ask has not run; the checks count as passed when the answer-processing layer is off."""
    if single_score >= tau and single_passed:
        return SINGLE, "single_accept", False
    if multi_score is None:
        raise ValueError("Self-Ask is needed but did not run")
    if has_compare:
        return COMPARE, "compare_by_code", True
    if single_passed and not multi_passed:
        return SINGLE, "only_single_passed", True
    if multi_passed and not single_passed:
        return MULTI, "only_multi_passed", True
    if single_score > multi_score:
        return SINGLE, "verifier_score", True
    return MULTI, "verifier_score", True


def passed_of(trace: dict, side: str) -> bool:
    if "answer_rules" not in trace:
        return True
    return trace["answer_rules"][side]["passed"]


def compare_inputs_supported(trace: dict) -> bool:
    """Every hop the comparison by code relies on passes the chain verifier's hop check (rules and NLI on its own evidence)."""
    chain = trace.get("chain")
    used = trace[COMPARE].get("input_hops")
    if chain is None or not used:
        return False
    checks = {check["index"]: check for check in chain["hops"]}
    for index in used:
        check = checks.get(index)
        if check is None or check.get("dead_end") or not check["rules_passed"] or not supported(check["labels"]):
            return False
    return True


def outcome(trace: dict, tau: float) -> dict:
    """The engine's decision at threshold tau, recomputed from a trace of this controller (a trace made at the accurate point
    holds both branches, so every τ can be recomputed)."""
    if trace.get("decision") == "v6":
        return outcome_v6(trace, tau)
    single_score = entailment_of(trace["verifier"]["single_labels"])
    multi_score = None
    multi_passed = None
    if trace["multi"] is not None:
        multi_score = entailment_of(trace["verifier"]["multi_labels"])
        multi_passed = passed_of(trace, MULTI)
    has_compare = trace.get(COMPARE) is not None
    chosen, reason, escalated = choose(tau, single_score, passed_of(trace, SINGLE), multi_score, multi_passed, has_compare)
    chain_supported = False
    if trace.get("decision") == "chain" and trace.get("chain") is not None:
        chain_supported = trace["chain"]["result"]["supported"]
    if escalated and chosen != COMPARE and multi_passed and chain_supported and chosen != MULTI:
        chosen = MULTI
        reason = "chain_supported"
    calls = trace["single"]["totals"]["llm_calls"]
    if escalated:
        calls += trace["multi"]["totals"]["llm_calls"]
    labels = trace["verifier"][chosen + "_labels"]
    abstain = not supported(labels)
    if chosen == MULTI and chain_supported:
        abstain = False
    if chosen == COMPARE and trace.get("compare_rule") == "inputs":
        # Engine v5, change G: an exception, as for a Self-Ask answer with a supported chain. An answer of the comparison by code
        # that the NLI check of the whole answer does not support is still kept when every hop it compares passes its chain check
        # (that NLI check cannot compare dates or nationalities). The rule never adds an abstention.
        if abstain and compare_inputs_supported(trace):
            abstain = False
    return {"chosen": chosen, "reason": reason, "escalated": escalated, "answer": trace[chosen]["final_answer"],
            "evidence_of": trace[chosen], "labels": labels, "abstain": abstain, "llm_calls": calls}


class RouteSelectHost:
    def __init__(self, single, multi, verifier, operating_point: str, tau: float, answer_rules_on: bool, cfg: dict,
                 decision: str = "v3", chain=None, compare_rule: str = "nli", reader: bool = False, arbiter=None,
                 mode: str = "standard", fallback: str = "chain", agreement_pick: str = "single"):
        if decision not in DECISIONS:
            raise ValueError(f"invalid decision rule: {decision}")
        if fallback not in ("chain", "facts", "facts3"):
            raise ValueError(f"invalid fallback: {fallback}")
        self.fallback = fallback
        if agreement_pick not in ("single", "provenance"):
            raise ValueError(f"invalid agreement_pick: {agreement_pick}")
        self.agreement_pick = agreement_pick
        if decision in ("chain", "v6") and chain is None and fallback == "chain":
            raise ValueError(f"decision {decision} needs a chain verifier")
        if decision == "v6" and (arbiter is None or not answer_rules_on or reader):
            raise ValueError("decision v6 needs the arbiter and the answer rules, and no v6a reader")
        if mode not in MODES:
            raise ValueError(f"invalid mode: {mode}")
        self.arbiter = arbiter
        self.mode = mode
        self.decision = decision
        self.chain = chain
        if compare_rule not in ("nli", "inputs"):
            raise ValueError(f"invalid compare rule: {compare_rule}")
        self.compare_rule = compare_rule
        self.reader = reader
        self.single = single
        self.multi = multi
        self.verifier = verifier
        self.operating_point = operating_point
        self.tau = tau
        self.answer_rules_on = answer_rules_on
        self.cfg = cfg
        # Prompt file information of the two strategies; run.py fills it when building the host.
        self.prompt_info = None

    def answer(self, question) -> dict:
        single = self.single.answer(question)
        single_labels, single_ms = self.verifier.labels(question.question, single["final_answer"], all_results(single))
        trace = {
            "question_id": question.question_id,
            "question": question.question,
            "strategy": "route_select",
            "operating_point": self.operating_point,
            "tau": self.tau,
            "single": single,
            "multi": None,
            "verifier": {"single_labels": single_labels, "multi_labels": None, "ms": single_ms},
            "error": None,
        }
        if self.decision != "v3":
            trace["decision"] = self.decision
            trace["chain"] = None
        kind = None
        if self.decision == "v6":
            trace["mode"] = self.mode
            trace["arbiter"] = None
            if self.fallback != "chain":
                trace["fallback"] = self.fallback
            if self.agreement_pick != "single":
                trace["agreement_pick"] = self.agreement_pick
            kind = answer_rules_v6.answer_type(question.question)
            trace["answer_rules"] = {"version": "v6", "kind": kind,
                                     SINGLE: check_side_v6(self.cfg, question.question, kind, single), MULTI: None}
        elif self.answer_rules_on:
            kind = answer_rules.answer_type(question.question)
            trace["answer_rules"] = {"kind": kind, SINGLE: check_side(self.cfg, question.question, kind, single),
                                     MULTI: None}
        single_score = entailment_of(single_labels)
        if single_score >= self.tau and passed_of(trace, SINGLE):
            self.finish(trace)
            return trace

        multi = self.multi.answer(question)
        if self.reader:
            self.read(question, multi, trace)
        multi_labels, multi_ms = self.verifier.labels(question.question, multi["final_answer"], all_results(multi))
        trace["multi"] = multi
        trace["verifier"]["multi_labels"] = multi_labels
        trace["verifier"]["ms"] += multi_ms
        if self.chain is not None and self.fallback == "chain":
            trace["chain"] = self.chain.verify(question.question, multi)
            if trace["chain"] is not None:
                trace["verifier"]["ms"] += trace["chain"]["ms"]
        if self.decision == "v6":
            trace["answer_rules"][MULTI] = check_side_v6(self.cfg, question.question, kind, multi)
            both_pass = trace["answer_rules"][SINGLE]["passed"] and trace["answer_rules"][MULTI]["passed"]
            overlap_unresolved = (self.agreement_pick == "provenance"
                                  and agreement_kind(single["final_answer"], multi["final_answer"]) == "containment"
                                  and not provenance_ok(multi))
            if both_pass and (not answer_rules_v6.agree(single["final_answer"], multi["final_answer"]) or overlap_unresolved):
                trace["arbiter"] = self.arbiter.decide(question.question, all_results(single), all_results(multi),
                                                       single["final_answer"], multi["final_answer"])
        elif self.answer_rules_on:
            trace["answer_rules"][MULTI] = check_side(self.cfg, question.question, kind, multi)
            compared = answer_rules.compare_answer(question.question, kind, multi["hops"])
            if compared is not None:
                labels, compare_ms = self.verifier.labels(question.question, compared, all_results(multi))
                trace["verifier"]["ms"] += compare_ms
                trace["verifier"]["compare_labels"] = labels
                trace[COMPARE] = {"final_answer": compared, "predicted_evidence": multi["predicted_evidence"]}
                if self.compare_rule == "inputs":
                    trace["compare_rule"] = "inputs"
                    trace[COMPARE]["input_hops"] = answer_rules.compare_input_hops(question.question, kind, multi["hops"])
        self.finish(trace)
        return trace

    def read(self, question, multi: dict, trace: dict) -> None:
        """The v6a reader: single-step's prompt over Self-Ask's evidence; its answer replaces Self-Ask's own (kept in the trace)."""
        seen = set()
        results = []
        for result in all_results(multi):
            key = (result["title"], result["text"])
            if key not in seen:
                seen.add(key)
                results.append(result)
        multi["self_ask_answer"] = multi["final_answer"]
        multi["self_ask_source"] = multi["final_source"]
        labels, ms = self.verifier.labels(question.question, multi["final_answer"], all_results(multi))
        trace["verifier"]["self_ask_labels"] = labels
        trace["verifier"]["ms"] += ms
        before = len(multi["calls"])
        answer, reasoning = self.single.read(question.question, results, multi)
        multi["reader_reasoning"] = reasoning
        if answer is not None and answer.strip() != "":
            multi["final_answer"] = answer
            multi["final_source"] = "reader"
        for call in multi["calls"][before:]:
            multi["totals"]["llm_calls"] += 1
            multi["totals"]["prompt_tokens"] += call["prompt_tokens"]
            multi["totals"]["completion_tokens"] += call["completion_tokens"]
            multi["totals"]["llm_ms"] += call["wall_ms"]

    def finish(self, trace: dict) -> None:
        result = outcome(trace, self.tau)
        trace["verifier"]["chosen"] = result["chosen"]
        trace["verifier"]["reason"] = result["reason"]
        if "level" in result:
            trace["confidence_level"] = result["level"]
        if result.get("agreement") is not None:   # engine v9 C2: every agreement decision is logged
            trace["agreement_check"] = result["agreement"]
        picked = trace[result["chosen"]]
        trace["candidate_answer"] = picked["final_answer"]
        trace["final_source"] = result["chosen"]
        trace["predicted_evidence"] = picked["predicted_evidence"]
        trace["abstained"] = result["abstain"]
        trace["final_answer"] = result["answer"]   # = picked["final_answer"], except Self-Ask's withheld candidate on route single_abstained
        if result["abstain"]:
            # "insufficient information": no answer is returned; the scorer counts this question as unanswered.
            trace["final_answer"] = None

        parts = [trace[SINGLE]]
        if trace[MULTI] is not None:
            parts.append(trace[MULTI])
        totals = {
            "llm_calls": 0,
            "hops": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "llm_ms": 0.0,
            "retrieval_ms": 0.0,
            "nli_ms": 0.0,
            "verifier_ms": trace["verifier"]["ms"],
        }
        for part in parts:
            for key in ["llm_calls", "hops", "prompt_tokens", "completion_tokens", "llm_ms", "retrieval_ms", "nli_ms"]:
                totals[key] += part["totals"][key]
        if trace.get("arbiter") is not None:
            for key in ["llm_calls", "prompt_tokens", "completion_tokens", "llm_ms"]:
                totals[key] += trace["arbiter"]["totals"][key]
        totals["nli_ms"] += trace["verifier"]["ms"]
        trace["totals"] = totals
