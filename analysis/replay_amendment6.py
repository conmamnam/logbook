"""Amendment 6 ablations replayed offline from the saved test-sample traces (docs/protocol/post_lock_plan.md; descriptive, no model
call). The real Self-Ask host and cascade are run with the ablation configuration, but the LLM, the retriever and the NLI model are
replaced by players that return what the saved trace recorded for the same input:
  - LLM: the completion recorded for a call with the same prompt (sha256 of the prompt);
  - retriever: the results recorded for the same follow-up; a re-retrieval for verification gets the best entailment recorded
    for it in the trace, or none when the original run never made it;
  - NLI: the scores recorded for the same hypothesis.
At temperature 0 an ablated run is identical to the saved run up to the first step where the ablation acts, so when every input
the ablated run needs was recorded, the replayed answer is the answer the ablated run would give (up to GPU nondeterminism). When
an input was never recorded (a new prompt, a new arbiter call over different evidence), the question is UNDETERMINED: it is
counted with the saved answer in the point estimate and bounded both ways (all right / all wrong).
  Traceability block off: engine_v9_notrace_open_hybrid[_qwen] replayed over the locked Logbook traces.
  No fact verifier: engine_v9_noverifier_open_hybrid[_qwen] replayed over the hidden-status traces (same prompt v8n, no labels).
Identity checks first: the locked configuration over its own traces (and hidden status over its own) must give every saved answer.
Run: PYTHONPATH=src .venv/bin/python -W ignore analysis/replay_amendment6.py  ->  results/replay_amendment6.json
"""
import copy
import json
import random
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from score_benchmark500 import load, c, D  # noqa: E402
from engine import config  # noqa: E402
from engine.eval.run import prompt_path  # noqa: E402
from engine.hosts import answer_rules_v6  # noqa: E402
from engine.hosts.controller import MULTI, SINGLE, all_results, agreement_kind, check_side_v6, outcome, provenance_ok  # noqa: E402
from engine.hosts.self_ask import SelfAskHost, sha256_text  # noqa: E402
from engine.ingest.dataset import DatasetSplit  # noqa: E402

R = config.ROOT
PL = R / "outputs/postlock"
VERIFY_MARK = "__replay_verification__"


class Diverged(Exception):
    pass


class PlayLLM:
    def __init__(self, calls):
        self.by_sha = {}
        for call in calls:
            self.by_sha.setdefault(call["prompt_sha256"], call)

    def generate(self, prompt, stop, num_predict=None):
        call = self.by_sha.get(sha256_text(prompt))
        if call is None:
            raise Diverged("llm")
        return {k: call[k] for k in ("prompt_tokens", "completion_tokens", "wall_ms", "prefill_ms", "generation_ms", "done_reason")} \
            | {"text": call["completion"]}


class PlayRetriever:
    def __init__(self, multi):
        self.hops = {}
        for h in multi.get("hops", []):
            self.hops.setdefault(h["follow_up"], h["retrieval"])
        self.verify = {v["query"]: v["best_entailment"] for v in multi.get("verifications", []) if "query" in v}
        self.new_verifications = 0

    def search(self, qid, query, top_k):
        if query in self.hops:
            return copy.deepcopy(self.hops[query])
        if query not in self.verify:
            self.new_verifications += 1
        return {"results": [{"title": VERIFY_MARK, "text": query, "sentence_id": None, "paragraph_index": 0, "sentence_index": 0}],
                "ms": 0.0}


class PlayNLI:
    def __init__(self, multi, retriever):
        self.by_hyp, self.retriever = {}, retriever
        for h in multi.get("hops", []):
            for hyp, scores in ((h.get("hypothesis"), h.get("nli")), (h.get("status_hypothesis"), h.get("status_nli"))):
                if hyp is not None and scores is not None:
                    self.by_hyp.setdefault(hyp, []).append(scores)   # in hop order: a repeated fact has its own premises

    def score(self, premises, hypothesis):
        if any(VERIFY_MARK in p for p in premises):
            query = next(p for p in premises if VERIFY_MARK in p)
            best = next((b for q, b in self.retriever.verify.items() if q in query), 0.0)
            return [{"entailment": best, "contradiction": 0.0, "neutral": 1 - best}], 0.0
        if not self.by_hyp.get(hypothesis):
            raise Diverged("nli")
        return self.by_hyp[hypothesis].pop(0), 0.0


def multi_host(exp_name, ds, multi):
    exp = config.load_experiment(exp_name)
    cfg = config.load(ds)
    host_cfg = {"host": {**exp["host"]["multi"], "answer_extraction": exp["host"].get("answer_extraction", "v6")}}
    fewshot = prompt_path(ds, host_cfg["host"].get("prompt_version", exp["host"].get("fewshot_version"))).read_text(encoding="utf-8")
    ret = PlayRetriever(multi)
    return SelfAskHost(cfg, host_cfg, PlayLLM(multi["calls"]), ret, PlayNLI(multi, ret), fewshot), cfg, ret


def replay(t, exp_name, ds):
    """(new controller trace, status) with status 'same', 'changed' or 'undetermined:<where>'."""
    if t.get("multi") is None:
        return t, "same"
    host, cfg, ret = multi_host(exp_name, ds, t["multi"])
    q = type("Q", (), {"question_id": t["question_id"], "question": t["question"]})()
    try:
        m = host.answer(q)
    except Diverged as e:
        return t, f"undetermined:{e}"
    t2 = copy.deepcopy(t)
    t2["multi"] = m
    kind = t["answer_rules"]["kind"]
    t2["answer_rules"][MULTI] = check_side_v6(cfg, t["question"], kind, m)
    s_ans, m_ans = t["single"]["final_answer"], m["final_answer"]
    both = t2["answer_rules"][SINGLE]["passed"] and t2["answer_rules"][MULTI]["passed"]
    unresolved = t.get("agreement_pick") == "provenance" and agreement_kind(s_ans, m_ans) == "containment" and not provenance_ok(m)
    needs_arbiter = both and (not answer_rules_v6.agree(s_ans, m_ans) or unresolved)
    if needs_arbiter:
        same_evidence = t.get("arbiter") is not None and all_results(m) == all_results(t["multi"])
        if not same_evidence:
            return t, "undetermined:arbiter"
        t2["arbiter"] = copy.deepcopy(t["arbiter"])
        from engine.hosts.arbiter import mapped
        t2["arbiter"]["mapped"] = mapped(t["arbiter"]["answer"], s_ans, m_ans)
    else:
        t2["arbiter"] = None
    res = outcome(t2, t2["tau"])
    t2["final_answer"] = None if res["abstain"] else res["answer"]
    t2["final_source"] = res["chosen"]
    t2["_llm_calls"], t2["_new_verifications"] = res["llm_calls"], ret.new_verifications
    same = (t2["final_answer"] == t["final_answer"]) and (m["final_answer"] == t["multi"]["final_answer"])
    return t2, "same" if same else "changed"


def prompt_tokens(t):
    n = sum(x["prompt_tokens"] for x in t["single"]["calls"])
    if t.get("multi") is not None:
        n += sum(x["prompt_tokens"] for x in t["multi"]["calls"])
    if t.get("arbiter") is not None:
        n += sum(x["prompt_tokens"] for x in t["arbiter"]["calls"])
    return n


def boot(a, b, n_boot=10_000, seed=42):
    rng = random.Random(seed); n = len(a); d = [x - y for x, y in zip(a, b)]
    stats = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return 100 * sum(d) / n, 100 * stats[int(0.025 * n_boot)], 100 * stats[int(0.975 * n_boot) - 1]


def mcnemar(a, b):
    bb = sum(1 for x, y in zip(a, b) if x and not y); ww = sum(1 for x, y in zip(a, b) if y and not x); n = bb + ww
    if n == 0:
        return bb, ww, 1.0
    k = min(bb, ww)
    return bb, ww, min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


CELLS = [("llama", "musique", ""), ("llama", "2wiki", ""), ("qwen", "musique", "_qwen"), ("qwen", "2wiki", "_qwen")]


def main():
    out = {"note": "written by analysis/replay_amendment6.py; offline replay, descriptive, post-lock; do not edit by hand",
           "identity": {}, "ablations": {}}
    for model, ds, suf in CELLS:
        keys = {k.question_id: k for k in DatasetSplit(ds, "dev").answer_keys()}
        gold = c.gold_answers(ds, "dev"); scorer = c.make_scorer(ds)
        em = lambda a, q: int(scorer(a or "", gold[keys[q].original_id])["em"])  # noqa: E731
        lb = load(D / f"engine_v9_open_hybrid{suf}_benchmark500/{ds}/trace.jsonl")
        ns = load(PL / f"engine_v9_nostatus_open_hybrid{suf}_benchmark500/{ds}/trace.jsonl")
        ids = sorted(lb); assert len(ids) == 500 and sorted(ns) == ids
        cell = f"{model}_{ds}"
        # identity checks
        for name, T, exp in (("logbook", lb, f"engine_v9_open_hybrid{suf}"), ("hidden_status", ns, f"engine_v9_nostatus_open_hybrid{suf}")):
            st = [replay(T[q], exp, ds)[1] for q in ids]
            out["identity"][f"{cell}_{name}"] = {s: st.count(s) for s in sorted(set(st))}
            print(cell, name, "identity:", out["identity"][f"{cell}_{name}"], flush=True)
        for abl, T, exp in (("traceability_off", lb, f"engine_v9_notrace_open_hybrid{suf}"),
                            ("no_verifier", ns, f"engine_v9_noverifier_open_hybrid{suf}")):
            rows = {q: replay(T[q], exp, ds) for q in ids}
            st = [rows[q][1] for q in ids]
            und = [q for q in ids if st[ids.index(q)].startswith("undetermined")]
            res = {"status": {s: st.count(s) for s in sorted(set(st))}}
            for part in ("full", "chain"):
                get = (lambda t: t["final_answer"]) if part == "full" else (lambda t: (t.get("multi") or {}).get("final_answer"))
                base = [em(get(lb[q]), q) for q in ids]
                new = [em(get(rows[q][0]), q) for q in ids]   # undetermined -> the saved answer of the replayed base trace
                d, lo, hi = boot(new, base); b, w, p = mcnemar(new, base)
                best = [1 if q in und else x for q, x in zip(ids, new)]; worst = [0 if q in und else x for q, x in zip(ids, new)]
                res[part] = {"em_logbook": 100 * sum(base) / 500, "em_ablation": 100 * sum(new) / 500, "delta": d, "ci": [lo, hi],
                             "b_w": [b, w], "p_mcnemar": p, "delta_if_undetermined_all_right": 100 * (sum(best) - sum(base)) / 500,
                             "delta_if_undetermined_all_wrong": 100 * (sum(worst) - sum(base)) / 500}
            det = [q for q in ids if q not in und]
            res["prompt_tokens_mean_determined"] = {"logbook": sum(prompt_tokens(lb[q]) for q in det) / len(det),
                                                    "ablation": sum(prompt_tokens(rows[q][0]) for q in det) / len(det)}
            if abl == "no_verifier":
                hs = [em(ns[q]["final_answer"], q) for q in ids]; new = [em(rows[q][0]["final_answer"], q) for q in ids]
                d, lo, hi = boot(new, hs); res["full_vs_hidden_status"] = {"delta": d, "ci": [lo, hi]}
            out["ablations"].setdefault(abl, {})[cell] = res
            print(cell, abl, json.dumps(res), flush=True)
    for abl, cells in out["ablations"].items():   # Holm over the four settings, full system
        ps = sorted((v["full"]["p_mcnemar"], k) for k, v in cells.items()); m = len(ps); run = 0.0
        for i, (p, k) in enumerate(ps):
            run = max(run, min(1.0, (m - i) * p)); cells[k]["full"]["p_holm"] = run
        ps = sorted((v["chain"]["p_mcnemar"], k) for k, v in cells.items()); run = 0.0
        for i, (p, k) in enumerate(ps):
            run = max(run, min(1.0, (m - i) * p)); cells[k]["chain"]["p_holm"] = run
    json.dump(out, open(R / "results/replay_amendment6.json", "w"), indent=1)


if __name__ == "__main__":
    main()
