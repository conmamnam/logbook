"""Score the post-lock baselines and ablations on the v9 test sample (docs/protocol/post_lock_plan.md), 30/11/2026.

    PYTHONPATH=src .venv/bin/python -W ignore analysis/score_postlock.py

Same gold and scorer as the locked score_benchmark500.py (whose functions are imported, not changed): official EM / F1 on the dev
split with aliases (and demonyms for 2Wiki); plus a secondary format-tolerant accuracy (a normalized gold answer is contained in the
normalized prediction). Each system is compared with v9 of the same cell (paired bootstrap 95% CI, exact McNemar), descriptively:
these runs are not part of the registered hypotheses, so no Holm family is claimed. Only finished runs (500 questions) are scored.

Engine-based systems are read from outputs/postlock/<run>_benchmark500/<dataset>/trace.jsonl:
  no-retrieval: the trace's final answer; cost = all calls.
  fixed-k, plain Self-Ask (v6 run), gate / hidden-status ablations: the Self-Ask branch's own answer ("multi"), cost = its calls
  only; for the ablations the full cascade is reported too.
Output: results/postlock_scores.json and a printed table.
"""
import json
import re
import string
import sys

from engine import config
from engine.ingest.dataset import DatasetSplit

sys.path.insert(0, str(config.ROOT / "analysis"))
import score_benchmark500 as sb  # noqa: E402  (locked; only its functions are used)

P = config.ROOT / "outputs/postlock"
B9 = config.ROOT / "outputs/main"
LLMS = {"llama": "", "qwen": "_qwen", "qwen14": "_qwen14"}

# (label, run prefix, which answer, cascade too?)
ENGINE = [
    ("no-retrieval", "noret", "final", False),
    ("fixed-k=2", "fixed_k2_open_hybrid", "multi", False),
    ("fixed-k=4", "fixed_k4_open_hybrid", "multi", False),
    ("plain Self-Ask (same retriever)", "engine_v6_open_hybrid", "multi", True),
    ("Logbook with gate", "engine_v9_gate_open_hybrid", "multi", True),
    ("Logbook, status hidden", "engine_v9_nostatus_open_hybrid", "multi", True),
]


# Baseline adapters (official code, IRCoT's BM25 index): predictions keyed by the dataset's original question id.
# Read from outputs/postlock/<name>_<llm>/<dataset>/ (copied from ~/runs_vm/postlock on the VM). Cost = all logged LLM calls
# (TASR: calls up to its stop round, from replay_tasr.py's costs.jsonl).
ADAPTERS = [("Iter-RetGen", "iterretgen"), ("FLARE", "flare"), ("TASR", "tasr"), ("Search-R1", "searchr1")]
ANS = re.compile(r"answer is:?\s*(.+?)\s*\.?\s*$", re.I | re.S)


def adapter_preds(d):
    """{original id: prediction} from an adapter's output folder, or None if it has none yet."""
    files = sorted(d.glob("chunk_*.jsonl")) or [d / "predictions.jsonl"]   # FLARE: chunk_00.jsonl … chunk_19.jsonl
    if not all(f.exists() for f in files):
        return None
    out = {}
    for f in files:
        for x in open(f):
            r = json.loads(x)
            qid = r.get("id") or r.get("qid")
            if "pred" in r:
                out[qid] = r["pred"]
            else:  # FLARE writes its generation; its own evaluation takes the text after "the answer is"
                m = ANS.search((r.get("output") or "").strip().split("\n\n")[0])
                out[qid] = m.group(1) if m else ""
    return out


def adapter_cost(d, n):
    if (d / "costs.jsonl").exists():
        rows = [json.loads(x) for x in open(d / "costs.jsonl")]
        return {"prompt_tokens_mean": sum(r["prompt_tokens"] for r in rows) / n, "llm_calls_mean": sum(r["calls"] for r in rows) / n}
    calls = [json.loads(x) for x in open(d / "llm_calls.jsonl")] if (d / "llm_calls.jsonl").exists() else []
    return {"prompt_tokens_mean": sum(c.get("prompt_tokens") or 0 for c in calls) / n, "llm_calls_mean": len(calls) / n,
            "llm_s": sum(c.get("seconds") or 0 for c in calls) / n}


def norm(s):
    s = (s or "").lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def run_path(prefix, suf, ds):
    if prefix == "noret":
        if suf not in ("", "_qwen"):   # no-retrieval was run for the two 7-8B LLMs only (not for the 14B scale check)
            return P / "missing"
        name = "noret" + ("_qwen" if suf == "_qwen" else "")
    else:
        name = prefix + suf
    return P / f"{name}_benchmark500/{ds}/trace.jsonl"


def branch_cost(T, ids, branch):
    n = len(ids)
    calls = [cl for q in ids for cl in ((T[q].get(branch) or {}).get("calls", []) if branch else T[q].get("calls", []))]
    return {"prompt_tokens_mean": sum(cl["prompt_tokens"] for cl in calls) / n, "llm_calls_mean": len(calls) / n,
            "llm_s": sum(cl["prefill_ms"] + cl["generation_ms"] for cl in calls) / 1000 / n}


def main():
    out = {"note": "written by analysis/score_postlock.py; post-lock, not part of the registered hypotheses", "cells": {}}
    for model, suf in LLMS.items():
        for ds in ("musique", "2wiki"):
            p9 = B9 / f"engine_v9_open_hybrid{suf}_benchmark500/{ds}/trace.jsonl"
            if not p9.exists():
                p9 = P / f"engine_v9_open_hybrid{suf}_benchmark500/{ds}/trace.jsonl"
            if not p9.exists():
                continue
            V9 = sb.load(p9); ids = sorted(V9)
            if len(ids) != 500:
                continue
            keys = {k.question_id: k for k in DatasetSplit(ds, "dev").answer_keys()}
            gold = sb.c.gold_answers(ds, "dev"); score = sb.c.make_scorer(ds)
            oid = {q: keys[q].original_id for q in ids}
            s = lambda a, q: score(a or "", gold[oid[q]])  # noqa: E731
            acc = lambda a, q: float(any(norm(g) and norm(g) in norm(a) for g in gold[oid[q]]))  # noqa: E731
            v9 = [s(V9[q]["final_answer"], q)["em"] for q in ids]
            cell = {"v9": {"em": sum(v9) / 500, "acc": sum(acc(V9[q]["final_answer"], q) for q in ids) / 500,
                           **sb.cost(V9, ids)}, "systems": {}}
            for label, prefix, which, cascade in ENGINE:
                p = run_path(prefix, suf, ds)
                if not p.exists():
                    continue
                T = sb.load(p)
                if sorted(T) != ids:
                    cell["systems"][label] = {"status": f"unfinished ({len(T)}/500)"}; continue
                get = (lambda q: T[q]["final_answer"]) if which == "final" else (lambda q: (T[q].get("multi") or {}).get("final_answer"))
                em = [s(get(q), q)["em"] for q in ids]
                r = {"em": sum(em) / 500, "f1": sum(s(get(q), q)["f1"] for q in ids) / 500,
                     "acc": sum(acc(get(q), q) for q in ids) / 500, "vs_v9": sb.paired(em, v9),
                     "cost": branch_cost(T, ids, None if which == "final" else "multi")}
                if cascade:
                    emc = [s(T[q]["final_answer"], q)["em"] for q in ids]
                    r["cascade"] = {"em": sum(emc) / 500, "vs_v9": sb.paired(emc, v9), "cost": sb.cost(T, ids)}
                cell["systems"][label] = r
            for label, name in ADAPTERS:
                d = P / f"{name}_{model}/{ds}"
                if not d.exists():
                    continue
                pr = adapter_preds(d)
                if pr is None or not all(oid[q] in pr for q in ids):
                    cell["systems"][label] = {"status": f"unfinished ({len(pr or {})}/500)"}; continue
                em = [s(pr[oid[q]], q)["em"] for q in ids]
                cell["systems"][label] = {"em": sum(em) / 500, "f1": sum(s(pr[oid[q]], q)["f1"] for q in ids) / 500,
                                          "acc": sum(acc(pr[oid[q]], q) for q in ids) / 500, "vs_v9": sb.paired(em, v9),
                                          "cost": adapter_cost(d, 500)}
                xp = d / "extracted/predictions_extracted.jsonl"  # amendment 4: answer extraction, both numbers reported
                if xp.exists():
                    X = {json.loads(x)["id"]: json.loads(x) for x in open(xp)}
                    if all(oid[q] in X for q in ids):
                        emx = [s(X[oid[q]]["pred"], q)["em"] for q in ids]
                        xc = [json.loads(x) for x in open(d / "extracted/extract_calls.jsonl")]
                        c = dict(cell["systems"][label]["cost"])
                        c["prompt_tokens_mean"] += sum(x["prompt_tokens"] for x in xc) / 500
                        c["llm_calls_mean"] += len(xc) / 500
                        cell["systems"][label]["extracted"] = {
                            "em": sum(emx) / 500, "f1": sum(s(X[oid[q]]["pred"], q)["f1"] for q in ids) / 500,
                            "acc": sum(acc(X[oid[q]]["pred"], q) for q in ids) / 500, "n_extracted": sum(X[oid[q]]["extracted"] for q in ids),
                            "n_calls": len(xc), "vs_v9": sb.paired(emx, v9), "cost": c}
            out["cells"][f"{model}_{ds}"] = cell
    json.dump(out, open(config.ROOT / "results/postlock_scores.json", "w"), indent=1, ensure_ascii=False)
    for k, cell in out["cells"].items():
        v = cell["v9"]
        print(f"=== {k}: v9 EM {v['em']:.3f} acc {v['acc']:.3f} tokens {v['prompt_tokens_mean']:,.0f} calls {v['llm_calls_mean']:.1f}")
        for label, r in cell["systems"].items():
            if "status" in r:
                print(f"  {label}: {r['status']}"); continue
            d = r["vs_v9"]
            line = (f"  {label}: EM {r['em']:.3f} F1 {r['f1']:.3f} acc {r['acc']:.3f} | tokens {r['cost']['prompt_tokens_mean']:,.0f} "
                    f"calls {r['cost']['llm_calls_mean']:.1f} | v9 - it {-d['diff']:+.1f} [{-d['hi']:+.1f}, {-d['lo']:+.1f}] p {d['mcnemar_p']:.3g}")
            if "cascade" in r:
                line += f" | cascade EM {r['cascade']['em']:.3f}"
            print(line)
            if "extracted" in r:
                e = r["extracted"]; d = e["vs_v9"]
                print(f"    + extraction: EM {e['em']:.3f} F1 {e['f1']:.3f} acc {e['acc']:.3f} | {e['n_extracted']} replaced / "
                      f"{e['n_calls']} calls | tokens {e['cost']['prompt_tokens_mean']:,.0f} | v9 - it {-d['diff']:+.1f} "
                      f"[{-d['hi']:+.1f}, {-d['lo']:+.1f}] p {d['mcnemar_p']:.3g}")


if __name__ == "__main__":
    main()
