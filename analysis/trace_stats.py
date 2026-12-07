"""Helpers shared by the analysis scripts: trace reading, the paired bootstrap with exact McNemar, the decision label of the
evaluation plan, Self-Ask behaviour counts from a trace, and the format-tolerant cover match."""
import collections
import json
import random
import re
import string
import sys
from math import comb

from engine import config
from engine.hosts.self_ask import parse_state
from engine.ingest.dataset import DatasetSplit

sys.path.insert(0, str(config.ROOT / "baselines/shared/scoring"))
import compare_ircot as c  # noqa: E402,F401  (official gold answers and scorers)

jl = lambda p: [json.loads(x) for x in open(p)] if p.exists() else []  # noqa: E731


def paired(a, b, rounds=10000):
    """Paired bootstrap 95% interval (seed 42) of mean(a - b), in points, and the exact McNemar p-value."""
    n = len(a); d = [x - y for x, y in zip(a, b)]; rng = random.Random(42)
    boots = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(rounds))
    better, worse = sum(x > 0 for x in d), sum(x < 0 for x in d); k, m = min(better, worse), better + worse
    p = min(1.0, 2 * sum(comb(m, i) for i in range(k + 1)) / 2 ** m) if m else 1.0
    lo, hi = boots[int(0.025 * rounds) - 1] * 100, boots[int(0.975 * rounds) - 1] * 100
    return {"diff": sum(d) / n * 100, "lo": lo, "hi": hi, "better": better, "worse": worse, "p": p}


def label(t):
    return "better" if t["lo"] > 0 else "worse" if t["hi"] < 0 else "comparable" if t["lo"] >= -5 and t["hi"] <= 5 else "inconclusive"


def p90(xs):
    xs = sorted(xs); return xs[int(0.9 * (len(xs) - 1))]


def behaviour(T, ids, em_of):
    """Self-Ask (state mode) behaviour over the questions ids; em_of(answer, qid) -> 0/1."""
    M = [T[q]["multi"] for q in ids if T[q].get("multi")]
    hops = [h for m in M for h in m["hops"]]
    answered = [m for m in M if m["final_answer"] is not None]
    st = collections.Counter(h.get("status") for h in hops)
    ver = [v for m in M for v in m.get("verifications", [])]
    refused = [m for m in M if any(h.get("missing_refusal") for h in m["hops"])]
    init_right = drift = 0
    for q in ids:
        m = T[q].get("multi")
        first = next((h for h in (m or {}).get("hops", []) if h.get("decision") == "FINALIZE"), None)
        if first is None:
            continue
        p_ = parse_state(m["calls"][first["call_index"]]["completion"])
        if em_of(p_["final_answer"] or first["intermediate_answer"], q):
            init_right += 1; drift += em_of(m["final_answer"], q) == 0
    checks = [m["answer_checks"] for m in answered if m.get("answer_checks")]
    return {
        "questions": len(M), "hops_mean": len(hops) / max(len(M), 1),
        "missing_refused_questions": len(refused),
        "missing_refused_then_traceable": sum(m["final_answer"] is not None and not m.get("untraceable") for m in refused),
        "missing_refused_then_withheld": sum(m["final_answer"] is None for m in refused),
        "conflict_refusals": sum(m.get("overrides", 0) > 0 for m in M),
        "withheld": sum(m.get("stop_reason") == "insufficient_evidence" for m in M),
        "no_answer": len(M) - len(answered),
        "untraceable_answers": sum(bool(m.get("untraceable")) for m in answered),
        "unverified_answers": sum(bool(m.get("unverified")) for m in answered),
        "answered": len(answered),
        "derivation_unchecked_answers": sum(ch["answer_class"] == "derivation_unchecked" for ch in checks),
        "fact_status": dict(st), "facts": len(hops),
        "malformed_facts": sum(h.get("parse_status") == "MALFORMED" for h in hops),
        "verifications": len([v for v in ver if "skipped" not in v]),
        "verified": sum(v.get("best_entailment", 0) >= 0.5 for v in ver),
        "first_finalize_right": init_right, "drift": drift, "virdr": drift / max(init_right, 1),
        "stop_reasons": dict(collections.Counter(m.get("stop_reason") for m in M)),
    }


def norm(s):
    s = (s or "").lower(); s = "".join(ch for ch in s if ch not in string.punctuation); s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def cover(p, golds):
    """Format-tolerant match: a normalised gold answer occurs inside the normalised prediction."""
    return int(any(norm(g) and f" {norm(g)} " in f" {norm(p)} " for g in golds))


def gold_fn(ds):
    """Gold answers of the tuning split (used only for tuning samples)."""
    keys = {k.question_id: k for k in DatasetSplit(ds, "tuning").answer_keys()}
    off = c.gold_answers("musique", "train") if ds == "musique" else {}
    return lambda q: off.get(keys[q].original_id) or list(keys[q].answers)
