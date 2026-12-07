"""Amendment 6 switch tests (docs/protocol/post_lock_plan.md), with a scripted fake LLM, retriever and NLI: no Ollama, no dataset question.
    PYTHONPATH=src .venv/bin/python -W ignore tests/test_amendment6_switches.py
Pre-stop traceability block off (max_missing_refusals = 0): an untraceable FINALIZE is not refused, and is still marked untraceable.
No fact verifier (fact_status = false): no status, no fact NLI, no re-retrieval, no labels in the Facts line, the answer is kept.
Defaults (v9): the untraceable FINALIZE is refused once; facts get statuses.
"""
from types import SimpleNamespace

from engine.hosts.self_ask import SelfAskHost

QUESTION = "Where did the author of Quincas Borba die?"


class FakeLLM:
    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def generate(self, prompt, stop, num_predict=None):
        self.prompts.append(prompt)
        text = self.replies.pop(0)
        return {"text": text, "prompt_tokens": len(prompt.split()), "completion_tokens": len(text.split()), "wall_ms": 1.0,
                "prefill_ms": 0.5, "generation_ms": 0.5, "done_reason": "stop"}


class FakeRetriever:
    def __init__(self):
        self.queries = []

    def search(self, qid, query, top_k):
        self.queries.append(query)
        return {"results": [{"title": "Machado de Assis", "text": "Machado de Assis wrote Quincas Borba and died in Rio de Janeiro.",
                             "sentence_id": "s1", "paragraph_index": 0, "sentence_index": 0}], "ms": 0.0}


class FakeNLI:
    def __init__(self, entail):
        self.entail, self.calls = entail, []

    def score(self, premises, hypothesis):
        self.calls.append(hypothesis)
        return [{"entailment": self.entail, "contradiction": 0.0, "neutral": 1 - self.entail} for _ in premises], 1.0


HOP1 = ("Machado de Assis\nFact: author(Quincas Borba) = Machado de Assis\nDecision: CONTINUE\n"
        "Follow up: Where did Machado de Assis die?")
HOP2 = ("Rio de Janeiro\nFact: death_place(Machado de Assis) = Rio de Janeiro\nDecision: FINALIZE\n"
        "Derivation: the author died in Rio de Janeiro.\nSo the final answer is: Rio de Janeiro")
# Premature stop after hop 1: the answer is not the object of the terminal fact (untraceable).
HOP1_EARLY = ("Machado de Assis\nFact: author(Quincas Borba) = Machado de Assis\nDecision: FINALIZE\n"
              "Derivation: he is the author.\nSo the final answer is: Brazil")


def host(replies, entail=0.9, **switches):
    h = {"max_rounds": 6, "top_k": 5, "prompt_version": "v8a", "target_mode": "verbatim", "final_checks": True,
         "max_missing_refusals": 1, "verifier": "v8", "state_num_predict": 400, "state_memory": True, "support_threshold": 0.5,
         "max_finalize_overrides": 1, "unsupported_final": "abstain", "unknown_policy": "verify", "answer_extraction": "v7"}
    h.update(switches)
    llm, ret, nli = FakeLLM(replies), FakeRetriever(), FakeNLI(entail)
    sa = SelfAskHost({"retrieval": {"title_prefix": True}, "embedding": {"title_template": "{title}: {text}"}}, {"host": h}, llm, ret, nli, "(examples)")
    return sa, llm, ret, nli


def run(sa):
    return sa.answer(SimpleNamespace(question_id="q1", question=QUESTION))


def traceability():
    sa, llm, _, _ = host([" Who wrote Quincas Borba?", HOP1_EARLY, " Where did Machado de Assis die?", HOP2])
    t = run(sa)
    assert t.get("missing_refusals") == 1 and t["final_answer"] == "Rio de Janeiro", t   # v9: refused once, then the chain goes on
    sa, llm, _, _ = host([" Who wrote Quincas Borba?", HOP1_EARLY], max_missing_refusals=0)
    t = run(sa)
    assert not t.get("missing_refusals") and len(llm.prompts) == 2, t   # block off: the premature answer is not refused
    assert t["untraceable"] is True and t["answer_checks"]["fact_traceable"] is False, t   # still recorded for the cascade
    print("traceability block off ok")


def no_verifier():
    sa, llm, ret, nli = host([" Who wrote Quincas Borba?", HOP1, HOP2], entail=0.9)
    t = run(sa)
    assert [h["status"] for h in t["hops"]] == ["supported", "supported"] and "[supported]" in llm.prompts[-1], t   # v9
    sa, llm, ret, nli = host([" Who wrote Quincas Borba?", HOP1, HOP2], entail=0.0, fact_status=False, show_fact_status=False,
                             prompt_version="v8n")
    t = run(sa)
    assert [h["status"] for h in t["hops"]] == ["not_checked", "not_checked"], t
    assert all("parse_status" not in h and "status_nli" not in h for h in t["hops"]), t   # no fact NLI (v8 verifier skipped)
    assert len(nli.calls) == 2, nli.calls   # only score_hop's sentence scoring, one per hop, as in v9
    assert "verifications" not in t and len(ret.queries) == 2, (t.get("verifications"), ret.queries)   # no re-retrieval
    assert "[" not in llm.prompts[-1].split("Facts:")[-1].split("\n")[0], llm.prompts[-1][-200:]   # no labels
    assert t["final_answer"] == "Rio de Janeiro" and t["stop_reason"] != "insufficient_evidence", t
    sa, *_ = host([" Who wrote Quincas Borba?", HOP1, HOP2], entail=0.0)   # v9 with no entailment: re-retrieval tried
    t = run(sa)
    assert t.get("verifications"), t
    for bad in ({"fact_status": False}, {"fact_status": False, "show_fact_status": False, "unknown_policy": "refuse"}):
        try:
            host([], **bad)
            raise AssertionError(f"accepted {bad}")
        except ValueError:
            pass
    print("no fact verifier ok")


if __name__ == "__main__":
    traceability()
    no_verifier()
