"""Engine v9 switch tests (docs/protocol/preregistration.md), with a scripted fake LLM and synthetic traces: no Ollama, no dataset question.
    PYTHONPATH=src .venv/bin/python -W ignore tests/test_v9_switches.py
C1: marker present -> no extra call; valid completion -> used; empty / long / wrong-form completion -> COMPLETION_FAILED, the
original candidate kept, exactly one extra call. C2: every agreement route, and the v8 default unchanged.
"""
from types import SimpleNamespace

from engine.hosts.controller import MULTI, SINGLE, outcome_v6
from engine.hosts.direct import DirectHost


class FakeLLM:
    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def generate(self, prompt, stop, num_predict=None):
        self.prompts.append(prompt)
        text = self.replies.pop(0)
        return {"text": text, "prompt_tokens": len(prompt.split()), "completion_tokens": len(text.split()), "wall_ms": 1.0,
                "prefill_ms": 0.5, "generation_ms": 0.5, "done_reason": "stop"}


CFG = {"retrieval": {"title_prefix": True}}


def single(replies, question="Which magazine was published first, Amiga World or Byte?", completion=True, line="same", mode="continue",
           abstain=False):
    llm = FakeLLM(replies)
    host = DirectHost(CFG, {"host": {"top_k": 10, "answer_extraction": "v7", "answer_completion": completion, "answer_line": line,
                                     "completion_mode": mode, "abstain_preserve": abstain}},
                      "2wiki", llm, None, fewshot_text="(examples)", version="v5")
    trace = host.answer(SimpleNamespace(question_id="q1", question=question))
    return trace, llm


def c1():
    t, llm = single(["Amiga World came out in 1985. So the final answer is: Amiga World"])
    assert t["final_answer"] == "Amiga World" and len(llm.prompts) == 1 and "answer_completion" not in t, t
    t, llm = single(["Based on the evidence provided, Amiga World was published first.", "Amiga World"])
    ac = t["answer_completion"]
    assert len(llm.prompts) == 2 and ac["status"] == "OK" and t["final_answer"] == "Amiga World", t
    assert llm.prompts[1].endswith("Amiga World was published first. So the final answer is:"), llm.prompts[1][-80:]
    assert ac["raw_single_output"] == "Based on the evidence provided, Amiga World was published first.", ac
    for bad in ("", "Based on the available evidence, I would say that Amiga World was published first in the year 1985."):
        t, llm = single(["Based on the evidence provided, Amiga World was published first.", bad])
        ac = t["answer_completion"]
        assert ac["status"] == "COMPLETION_FAILED" and ac["final_extracted_answer"] == ac["candidate_before_completion"], ac
        assert len([c for c in t["calls"] if c["kind"] == "direct_final_answer"]) == 1, t["calls"]
        assert t["final_answer"], t   # the candidate is kept (then the usual answer-form control), never emptied
    t, llm = single(["The film came out later.", "Yes"], question="When was the director of film X born?")
    assert t["answer_completion"]["status"] == "COMPLETION_FAILED", t["answer_completion"]   # wrong form for a date question
    t, llm = single(["Based on the evidence provided, Amiga World was published first."], completion=False)
    assert len(llm.prompts) == 1 and "answer_completion" not in t   # switch off = v8
    print("C1 ok")


def separate_line():
    t, llm = single(["Amiga World came out in 1985.\nSo the final answer is: Amiga World"], completion=False, line="separate")
    assert t["final_answer"] == "Amiga World" and t["answer_line"]["marker_found"] and len(llm.prompts) == 1, t
    t, llm = single(["Amiga World came out in 1985. So the final answer is: Amiga World"], completion=False, line="separate")
    assert t["final_answer"] == "Amiga World", t   # marker kept on the same line is still read
    t, llm = single(["Based on the evidence provided, Amiga World was published first."], completion=False, line="separate")
    assert not t["answer_line"]["marker_found"] and t["final_answer"].startswith("Based on"), t   # as v8 without the marker
    t, llm = single(["Based on the evidence provided, Amiga World was published first.", "Amiga World"], completion=True, line="separate")
    assert t["final_answer"] == "Amiga World" and llm.prompts[1].endswith("published first.\nSo the final answer is:"), llm.prompts[1][-60:]
    print("separate line ok")


def expert_review():
    refusal = "We cannot determine without additional information about the lifespan of the directors of both films."
    # abstention preserved after a failed continuation: no shortening call, no answer from this branch
    t, llm = single(["To determine which film's director died earlier, we need their lifespans.", refusal], line="separate", abstain=True,
                    question="Which film has the director died earlier, Love In The Ring or Maa?")
    assert t["answer_completion"]["status"] == "ABSTAIN" and t["answer_state"] == "ABSTAIN" and t["final_answer"] is None, t
    assert not any(c["kind"] == "shorten_answer" for c in t["calls"]), t["calls"]   # the refusal is never shortened into "A"
    t, llm = single(["To determine which film's director died earlier, we need their lifespans.", "Well, it is hard to say for sure today.",
                     "A"], line="separate", abstain=True, question="Which film has the director died earlier, Love In The Ring or Maa?")
    assert t["answer_completion"]["status"] == "COMPLETION_FAILED" and t["answer_state"] == "UNPARSEABLE", t   # not a refusal: as before
    t, llm = single([refusal, "Maa (1959 film)"], line="separate", abstain=True, question="Which film has the director died earlier, Love In The Ring or Maa?")
    assert t["answer_state"] == "ABSTAIN" and t["final_answer"] is None and len(llm.prompts) == 1, t   # refusal in the reasoning: no C1 call
    # ERAG: a fresh call without the reasoning; ANSWER / ABSTAIN / unparseable
    t, llm = single(["Both villages are in Iran but in different provinces.", " ANSWER: yes"], line="separate", mode="reset", abstain=True,
                    question="Are A and B located in the same country?")
    assert t["final_answer"] == "yes" and t["answer_completion"]["status"] == "OK" and "different provinces" not in llm.prompts[1], llm.prompts[1]
    assert llm.prompts[1].endswith("Reply:") and llm.prompts[1].startswith("Answer the question using only the evidence"), llm.prompts[1][:60]
    t, llm = single(["The evidence is incomplete here.", " ABSTAIN: the evidence does not determine the answer"], line="separate",
                    mode="reset", abstain=True)
    assert t["answer_state"] == "ABSTAIN" and t["final_answer"] is None, t
    t, llm = single(["Amiga World was first, it seems.", " I think the answer is Amiga World."], line="separate", mode="reset", abstain=True)
    assert t["answer_completion"]["status"] == "COMPLETION_FAILED" and t["final_answer"], t   # unparseable: candidate kept
    # answer-first: the answer line is the answer; a not-found reply is an abstention
    t, llm = single([" Amiga World"], line="first", completion=True, abstain=True)
    assert t["final_answer"] == "Amiga World" and len(llm.prompts) == 1 and t["answer_state"] == "ANSWER", t
    t, llm = single([" Not provided in the evidence"], line="first", completion=True, abstain=True)
    assert t["answer_state"] == "ABSTAIN" and t["final_answer"] is None, t
    t, llm = single([refusal, " ANSWER: Love In The Ring"], line="separate", mode="reset", abstain=True,
                    question="Which film has the director died earlier, Love In The Ring or Maa?")
    assert len(llm.prompts) == 2 and t["final_answer"] == "Love In The Ring", t   # under ERAG the fresh read decides
    t, llm = single([refusal, " The films are old."], line="separate", mode="reset", abstain=True,
                    question="Which film has the director died earlier, Love In The Ring or Maa?")
    assert t["answer_state"] == "ABSTAIN" and t["final_answer"] is None, t   # unparseable reply: the refusal in the candidate is kept
    print("expert review switches ok")


def trace(s_ans, m_ans, traceable=True, type_valid=True, s_pass=True, m_pass=True, pick="provenance", arbiter=None):
    return {"verifier": {"single_labels": {"entailment": 0.0}, "multi_labels": {"entailment": 0.0}}, "answer_rules": {SINGLE: {"passed": s_pass}, MULTI: {"passed": m_pass}},
            SINGLE: {"final_answer": s_ans, "totals": {"llm_calls": 1}},
            MULTI: {"final_answer": m_ans, "untraceable": not traceable, "totals": {"llm_calls": 4},
                    "answer_checks": {"fact_traceable": traceable, "answer_type_valid": type_valid}},
            "arbiter": arbiter, "fallback": "facts3", "agreement_pick": pick}


def c2():
    o = outcome_v6(trace("Amiga World", "amiga world"), 1.0)
    assert (o["chosen"], o["reason"]) == (MULTI, "agreement_exact") and o["agreement"]["agreement_kind"] == "exact", o
    o = outcome_v6(trace("Hawaii", "Hawaii", traceable=False), 1.0)
    assert (o["chosen"], o["reason"]) == (SINGLE, "agreement_exact_unproven") and o["agreement"]["provenance_ok"] is False, o
    o = outcome_v6(trace("Based on the evidence, Amiga World was first", "Amiga World"), 1.0)
    assert (o["chosen"], o["reason"]) == (MULTI, "agreement_containment"), o
    o = outcome_v6(trace("Washington", "Washington, D.C.", traceable=False), 1.0)   # no provenance: disagreement path
    assert o["reason"] in ("traceable_or_default", "arbiter") and o["chosen"] == SINGLE, o
    arb = {"mapped": MULTI, "totals": {"llm_calls": 3}}
    o = outcome_v6(trace("Washington", "Washington, D.C.", traceable=False, arbiter=arb), 1.0)
    assert (o["chosen"], o["reason"]) == (MULTI, "arbiter"), o
    o = outcome_v6(trace("Washington", "Washington, D.C.", traceable=False, s_pass=False), 1.0)
    assert (o["chosen"], o["reason"]) == (MULTI, "only_one_passes"), o
    o = outcome_v6(trace("Based on the evidence, Amiga World was first", "Amiga World", pick="single"), 1.0)
    assert (o["chosen"], o["reason"]) == (SINGLE, "agreement") and o["agreement"] is None, o   # v8 default unchanged
    t = trace(None, "Edwin L. Marin", s_pass=False, m_pass=False); t[SINGLE]["answer_state"] = "ABSTAIN"
    o = outcome_v6(t, 1.0)
    assert (o["chosen"], o["reason"], o["answer"]) == (MULTI, "single_abstained", "Edwin L. Marin") and not o["abstain"], o
    t = trace(None, None, s_pass=False, m_pass=False); t[SINGLE]["answer_state"] = "ABSTAIN"; t[MULTI]["unverified_answer"] = "Ann Morriss"
    o = outcome_v6(t, 1.0)
    assert (o["reason"], o["answer"]) == ("single_abstained", "Ann Morriss"), o   # Self-Ask's withheld candidate
    t["mode"] = "safe"; o = outcome_v6(t, 1.0)
    assert o["abstain"], o   # the safe mode abstains on this route
    t = trace(None, "x", s_pass=False, m_pass=False)   # v8: no abstention state -> unchanged
    assert outcome_v6(t, 1.0)["reason"] == "none_passes"
    print("C2 ok")


if __name__ == "__main__":
    c1(); separate_line(); expert_review(); c2()
