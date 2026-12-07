"""Amendment 5 (docs/protocol/post_lock_plan.md, owner 04/12/2026, written before the runs): Logbook with IRCoT's retriever.
Post-lock, descriptive. Logbook-BM25 (engine_v9_open_bm25[_qwen], outputs/postlock) against Logbook-hybrid (the locked v9 run)
and IRCoT on benchmark500, same scoring as score_benchmark500.py (official EM/F1 with aliases, paired 95% bootstrap with 10,000
resamples and seed 42, exact McNemar, Holm over the four cells reported). Also: the chain answer alone (multi branch), cost, and
gold-page coverage at title level (recall and all-gold share of the pages any reader of the system was shown; IRCoT from its
chains files, the title lists that are not pid___ lists).
Pre-fixed reading (amendment 5): if Logbook-BM25 lies within Logbook-hybrid's interval and is not below IRCoT, the retriever does
not explain the result; if it falls to IRCoT's level, the advantage comes from retrieval.
Run: PYTHONPATH=src .venv/bin/python -W ignore analysis/score_bm25_retriever.py   ->  results/bm25_retriever_scores.json
"""
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from score_benchmark500 import paired, holm, load, cost, c, D  # noqa: E402
from engine import config  # noqa: E402
from engine.ingest.dataset import DatasetSplit  # noqa: E402

R = config.ROOT
PL = R / "outputs/postlock"
NAME = {"musique": "musique", "2wiki": "2wikimultihopqa"}

gold_titles = {}
for line in open(R / "datasets/musique/musique_ans_v1.0_dev.jsonl"):
    d = json.loads(line); gold_titles[d["id"]] = {p["title"] for p in d["paragraphs"] if p["is_supporting"]}
for d in json.load(open(R / "datasets/2wiki/dev.json")):
    gold_titles[d["_id"]] = {t for t, _ in d["supporting_facts"]}


def ircot_titles(path):
    out, cur = {}, None
    for line in open(path):
        s = line.rstrip("\n")
        if s in gold_titles:
            cur = s; out[cur] = set(); continue
        if cur and s.startswith("A: ["):
            try:
                L = json.loads(s[3:])
            except Exception:
                continue
            if L and not str(L[0]).startswith("pid___"):
                out[cur] |= set(L)
    return out


def engine_titles(T, oid, parts=("single", "multi")):
    return {oid[q]: {r["title"] for p in parts for h in (T[q].get(p) or {}).get("hops", []) for r in h["retrieval"]["results"]}
            for q in T}


def coverage(S, ids):
    rec = [len(gold_titles[q] & S[q]) / len(gold_titles[q]) for q in ids]
    return {"recall": 100 * statistics.mean(rec), "all_gold": 100 * statistics.mean(x == 1 for x in rec),
            "pages": statistics.mean(len(S[q]) for q in ids), "n": len(ids)}


def main():
    out = {"note": "written by analysis/score_bm25_retriever.py; do not edit by hand (amendment 5, post-lock, descriptive)",
           "cells": {}}
    for model, suf in (("llama", ""), ("qwen", "_qwen")):
        cut = json.load(open(D / f"ircot_benchmark500_{model}/ircot_cut_benchmark500.json"))
        for ds in ("musique", "2wiki"):
            pb = PL / f"engine_v9_open_bm25{suf}_benchmark500/{ds}/trace.jsonl"
            ph = D / f"engine_v9_open_hybrid{suf}_benchmark500/{ds}/trace.jsonl"
            if not pb.exists() or sum(1 for _ in open(pb)) < 500:
                print(f"{model} {ds}: not finished"); continue
            B, H = load(pb), load(ph); ids = sorted(H)
            assert len(ids) == 500 and sorted(B) == ids, "incomplete run"
            errors = sum(1 for q in ids if B[q].get("error"))
            keys = {k.question_id: k for k in DatasetSplit(ds, "dev").answer_keys()}
            gold = c.gold_answers(ds, "dev"); score = c.make_scorer(ds)
            oid = {q: keys[q].original_id for q in ids}; ir = cut[ds]
            s = lambda a, q: score(a or "", gold[oid[q]])  # noqa: E731
            em = lambda f: [s(f(q), q)["em"] for q in ids]  # noqa: E731
            f1 = lambda f: 100 * sum(s(f(q), q)["f1"] for q in ids) / len(ids)  # noqa: E731
            full = lambda T: (lambda q: T[q]["final_answer"])  # noqa: E731
            chain = lambda T: (lambda q: (T[q].get("multi") or {}).get("final_answer"))  # noqa: E731
            irc = lambda q: ir[oid[q]]  # noqa: E731
            eb, eh, ebc, ehc, ei = em(full(B)), em(full(H)), em(chain(B)), em(chain(H)), em(irc)
            calls = [json.loads(x) for x in open(D / f"runs_vm/benchmark500_{model}/llm_calls_ircot_{model}_{ds}.jsonl")]
            n = len(ids)
            ir_cost = {"prompt_tokens_mean": sum(x["prompt_tokens"] for x in calls) / n, "llm_calls_mean": len(calls) / n,
                       "llm_s": sum(x["total_duration_ns"] for x in calls) / 1e9 / n}
            I = ircot_titles(D / f"ircot_benchmark500_{model}/ircot_qa_{model}_{NAME[ds]}_p1_chains.txt")
            o_ids = [oid[q] for q in ids if oid[q] in I]
            cov = {"ircot": coverage(I, o_ids), "logbook_bm25": coverage(engine_titles(B, oid), o_ids),
                   "logbook_hybrid": coverage(engine_titles(H, oid), o_ids),
                   "chain_bm25": coverage(engine_titles(B, oid, ("multi",)), o_ids),
                   "chain_hybrid": coverage(engine_titles(H, oid, ("multi",)), o_ids)}
            out["cells"][f"{model}_{ds}"] = {
                "n": n, "errors_bm25": errors,
                "em": {"bm25": 100 * sum(eb) / n, "hybrid": 100 * sum(eh) / n, "ircot": 100 * sum(ei) / n,
                       "bm25_chain": 100 * sum(ebc) / n, "hybrid_chain": 100 * sum(ehc) / n},
                "f1": {"bm25": f1(full(B)), "hybrid": f1(full(H)), "ircot": f1(irc),
                       "bm25_chain": f1(chain(B)), "hybrid_chain": f1(chain(H))},
                "bm25_minus_hybrid": paired(eb, eh), "bm25_minus_hybrid_chain": paired(ebc, ehc),
                "bm25_minus_ircot": paired(eb, ei), "hybrid_minus_ircot": paired(eh, ei),
                "bm25_chain_minus_ircot": paired(ebc, ei),
                "cost": {"bm25": cost(B, ids), "hybrid": cost(H, ids), "ircot": ir_cost},
                "coverage": cov}
    for test in ("bm25_minus_hybrid", "bm25_minus_ircot", "hybrid_minus_ircot"):
        ps = {k: x[test]["mcnemar_p"] for k, x in out["cells"].items()}
        if len(ps) == 4:
            for k, adj in holm(ps).items():
                out["cells"][k][test]["holm_p"] = adj
    json.dump(out, open(R / "results/bm25_retriever_scores.json", "w"), indent=1, ensure_ascii=False)
    fmt = lambda p: f"{p['diff']:+.1f} [{p['lo']:+.1f}, {p['hi']:+.1f}] {p['better']}/{p['worse']} p={p['mcnemar_p']:.3g} Holm={p.get('holm_p', float('nan')):.3g}"  # noqa: E731,E501
    for k, x in out["cells"].items():
        e, f, cs, cv = x["em"], x["f1"], x["cost"], x["coverage"]
        print(f"=== {k} (errors {x['errors_bm25']}): EM BM25 {e['bm25']:.1f} | hybrid {e['hybrid']:.1f} | IRCoT {e['ircot']:.1f} || "
              f"chain BM25 {e['bm25_chain']:.1f} | chain hybrid {e['hybrid_chain']:.1f}")
        print(f"  F1 BM25 {f['bm25']:.1f} | hybrid {f['hybrid']:.1f} | IRCoT {f['ircot']:.1f} | chain BM25 {f['bm25_chain']:.1f} | chain hybrid {f['hybrid_chain']:.1f}")
        print(f"  BM25 - IRCoT    {fmt(x['bm25_minus_ircot'])}   (main contrast: same retriever as IRCoT)")
        print(f"  chain BM25 - IRCoT {fmt(x['bm25_chain_minus_ircot'])}")
        print(f"  hybrid - IRCoT  {fmt(x['hybrid_minus_ircot'])}   (Table 1, for reference)")
        print(f"  BM25 - hybrid   {fmt(x['bm25_minus_hybrid'])}   (secondary: what the retriever adds)")
        print(f"  tokens BM25 {cs['bm25']['prompt_tokens_mean']:,.0f} | hybrid {cs['hybrid']['prompt_tokens_mean']:,.0f} | IRCoT "
              f"{cs['ircot']['prompt_tokens_mean']:,.0f}; calls {cs['bm25']['llm_calls_mean']:.2f}/{cs['hybrid']['llm_calls_mean']:.2f}/"
              f"{cs['ircot']['llm_calls_mean']:.2f}; LLM s {cs['bm25']['llm_s']:.1f}/{cs['hybrid']['llm_s']:.1f}/{cs['ircot']['llm_s']:.1f}")
        print("  coverage " + " | ".join(f"{nm} {v['recall']:.1f}/{v['all_gold']:.1f} ({v['pages']:.1f})" for nm, v in cv.items()))


if __name__ == "__main__":
    main()
