"""Collect the final answers of every system in the paper's main table (benchmark500), check that the official EM reproduces
the table, and write the blinded judging items. Run from the repository root (needs outputs/ from the outputs archive):
    PYTHONPATH=src .venv/bin/python -W ignore analysis/semantic_judge/collect.py
Outputs (in this folder): answers.jsonl (system answers with EM, NOT shown to the judge), items.jsonl (blinded: item id, question,
gold answers, one answer text; no system, LLM or dataset-run names; shuffled), key.jsonl (item id -> answers it covers)."""
import hashlib, json, random, re, sys
from pathlib import Path
from engine import config
from engine.ingest.dataset import DatasetSplit

ROOT = config.ROOT; HERE = Path(__file__).parent
sys.path.insert(0, str(ROOT / "baselines/shared/scoring"))
import compare_ircot as c  # noqa: E402  shared gold answers and official scorers

B9, P = ROOT / "outputs/main", ROOT / "outputs/postlock"
ANS = re.compile(r"answer is:?\s*(.+?)\s*\.?\s*$", re.I | re.S)
TABLE = {  # paper Table 1, EM x 100: (llm, dataset) -> system -> EM
    ("llama", "musique"): {"No retrieval": 7.4, "TASR": 7.8, "Iter-RetGen": 27.6, "FLARE": 31.8, "Self-Ask": 27.4, "IRCoT": 29.8, "Logbook": 31.2},
    ("llama", "2wiki"): {"No retrieval": 28.6, "TASR": 30.6, "Iter-RetGen": 60.8, "FLARE": 63.6, "Self-Ask": 57.0, "IRCoT": 68.2, "Logbook": 68.4},
    ("qwen", "musique"): {"No retrieval": 3.8, "TASR": 8.0, "Iter-RetGen": 17.4, "FLARE": 18.0, "Search-R1": 28.4, "Self-Ask": 14.6, "IRCoT": 19.2, "Logbook": 32.4},
    ("qwen", "2wiki"): {"No retrieval": 25.2, "TASR": 33.0, "Iter-RetGen": 43.2, "FLARE": 50.4, "Search-R1": 59.6, "Self-Ask": 40.2, "IRCoT": 59.6, "Logbook": 62.0},
}


def trace(path):
    return {json.loads(x)["question_id"]: json.loads(x) for x in open(path)}


def adapter(d, extracted):
    if extracted:
        return {json.loads(x)["id"]: json.loads(x)["pred"] for x in open(d / "extracted/predictions_extracted.jsonl")}
    out = {}
    for f in sorted(d.glob("chunk_*.jsonl")) or [d / "predictions.jsonl"]:
        for x in open(f):
            r = json.loads(x); q = r.get("id") or r.get("qid")
            if "pred" in r:
                out[q] = r["pred"]
            else:
                m = ANS.search((r.get("output") or "").strip().split("\n\n")[0]); out[q] = m.group(1) if m else ""
    return out


rows = []
for (llm, ds), table in TABLE.items():
    suf = "" if llm == "llama" else "_qwen"
    V9 = trace(B9 / f"engine_v9_open_hybrid{suf}_benchmark500/{ds}/trace.jsonl"); ids = sorted(V9); assert len(ids) == 500
    keys = {k.question_id: k for k in DatasetSplit(ds, "dev").answer_keys()}
    oid = {q: keys[q].original_id for q in ids}
    qtext = {x.question_id: x.question for x in DatasetSplit(ds, "dev").questions()}
    gold = c.gold_answers(ds, "dev"); score = c.make_scorer(ds)
    noret = trace(P / f"noret{suf}_benchmark500/{ds}/trace.jsonl")
    sa = trace(P / f"engine_v6_open_hybrid{suf}_benchmark500/{ds}/trace.jsonl")
    ircot = json.load(open(B9 / f"ircot_benchmark500_{llm}/ircot_cut_benchmark500.json"))[ds]
    preds = {
        "No retrieval": {q: noret[q]["final_answer"] for q in ids},
        "TASR": {q: adapter(P / f"tasr_{llm}/{ds}", False)[oid[q]] for q in ids},
        "Iter-RetGen": {q: adapter(P / f"iterretgen_{llm}/{ds}", True)[oid[q]] for q in ids},
        "FLARE": {q: adapter(P / f"flare_{llm}/{ds}", True)[oid[q]] for q in ids},
        "Self-Ask": {q: (sa[q].get("multi") or {}).get("final_answer") for q in ids},
        "IRCoT": {q: ircot[oid[q]] for q in ids},
        "Logbook": {q: V9[q]["final_answer"] for q in ids},
    }
    if llm == "qwen":
        preds["Search-R1"] = {q: adapter(P / f"searchr1_{llm}/{ds}", False)[oid[q]] for q in ids}
    for system, want in table.items():
        em = [score(preds[system][q] or "", gold[oid[q]])["em"] for q in ids]
        got = round(100 * sum(em) / 500, 1)
        assert abs(got - want) < 0.05, (llm, ds, system, got, want)
        for q, e in zip(ids, em):
            rows.append(dict(llm=llm, dataset=ds, system=system, qid=q, original_id=oid[q], question=qtext[q],
                             gold=gold[oid[q]], answer=preds[system][q] or "", em=int(e)))
    print(llm, ds, "all table EM reproduced")

with open(HERE / "answers.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")

# Blinded items: one per (dataset, question, exact answer text) among answers that are not EM-correct and not empty.
groups = {}
for i, r in enumerate(rows):
    if r["em"] or not r["answer"].strip():
        continue
    k = (r["dataset"], r["qid"], r["answer"].strip())
    groups.setdefault(k, []).append(i)
keys_ = sorted(groups); random.Random(20261218).shuffle(keys_)
with open(HERE / "items.jsonl", "w") as f, open(HERE / "key.jsonl", "w") as g:
    for n, k in enumerate(keys_):
        ds, q, a = k; r = rows[groups[k][0]]
        item = f"J{n:05d}"
        f.write(json.dumps(dict(item=item, question=r["question"], gold=r["gold"], answer=a), ensure_ascii=False) + "\n")
        g.write(json.dumps(dict(item=item, rows=groups[k]), ensure_ascii=False) + "\n")
print("answers", len(rows), "| EM-correct", sum(r["em"] for r in rows), "| empty", sum(not r["answer"].strip() for r in rows),
      "| items to judge", len(keys_))
