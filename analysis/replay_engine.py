"""Replay every engine run of the outputs archive through the code of this repository: no GPU, no model, no index.

A run's trace records, for every question, what the code cannot recompute without the models and the indexes: the completion of
every LLM call (with the sha256 of its prompt), the results of every retrieval query and the NLI scores. The replay builds the
engine from configs/ exactly as engine.eval.run does, but with three stand-ins that serve those recorded values:
  LLM        looked up by the sha256 of the prompt the code builds now: a prompt that differs by one byte is not found;
  retriever  looked up by the query text the code builds now;
  NLI model  looked up by the hypothesis the code builds now (and, for the chain check, the premise of the claims).
Everything else (prompts, parsing, fact statuses, verifier labels, routing, the selection step, answer extraction) is computed
again, and the new trace must equal the recorded one key by key, timings excluded. Not covered: the retrieval and NLI models
themselves, and the NLI premises (only their number is checked).

Per run it also checks that this repository's configuration files load to the settings recorded in the run's manifest
(experiment, LLM options, NLI, retrieval), that the sample file has the recorded sha256, and that the few-shot prompts the code
reads have the recorded sha256.

    PYTHONPATH=src python analysis/replay_engine.py [run folder ...]      -> results/replay_engine.json
"""
import copy
import hashlib
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

from engine import config
from engine.eval import run as R
from engine.hosts import verifier as V

ROOT = config.ROOT
TIMING = re.compile(r"(^|_)ms$")


class Mismatch(Exception):
    pass


def walk(o, fn):
    if isinstance(o, dict):
        fn(o)
        for v in o.values():
            walk(v, fn)
    elif isinstance(o, list):
        for v in o:
            walk(v, fn)


class Tape:
    """The recorded LLM calls, retrievals and NLI scores of one question, served in the order they were recorded."""

    def __init__(self, rec):
        self.calls, self.retrievals, self.nli, self.pairs, self.claims = {}, {}, {}, {}, {}
        texts = {}

        def collect(d):
            if "prompt_sha256" in d and "completion" in d:
                self.calls.setdefault(d["prompt_sha256"], []).append(d)
            if "query" in d and "method" in d and isinstance(d.get("results"), list):
                self.retrievals.setdefault(d["query"], []).append(d)
                for r in d["results"]:
                    texts.setdefault(r.get("sentence_id"), r)
        walk(rec, collect)
        multi = rec.get("multi") or (rec if "hops" in rec and "single" not in rec else None)
        hops = []
        for part in ("single", "multi"):
            if isinstance(rec.get(part), dict):
                hops += rec[part].get("hops", [])
        if "single" not in rec and "hops" in rec:
            hops += rec["hops"]
        by_index = {hop.get("index"): hop for hop in (multi or {}).get("hops", [])} if isinstance(multi, dict) else {}
        for hop in hops:
            shown = [r.get("text", "").strip() for r in (hop.get("retrieval") or {}).get("results", [])]
            if hop.get("hypothesis") is not None and "nli" in hop:
                self.nli.setdefault((hop["hypothesis"], len(hop["nli"])), []).append((hop["nli"], shown))
            if hop.get("status_hypothesis") is not None and "status_nli" in hop:
                self.nli.setdefault((hop["status_hypothesis"], len(hop["status_nli"])), []).append((hop["status_nli"], shown))
        # A targeted verification records its query, the ids of its results and the best entailment only.
        for v in (multi or {}).get("verifications", []) if isinstance(multi, dict) else []:
            if "query" not in v:
                continue
            results = [dict(texts.get(i) or {"sentence_id": i, "title": "", "text": ""}) for i in v["results"]]
            self.retrievals.setdefault(v["query"], []).append({"query": v["query"], "results": results})
            hop = by_index.get(v["hop"], {})
            h = hop.get("status_hypothesis") if hop.get("status_hypothesis") is not None else hop.get("hypothesis")
            scores = [{"entailment": 0.0, "neutral": 0.0, "contradiction": 0.0} for _ in results]
            if scores:
                scores[0]["entailment"] = v["best_entailment"]
            shown = [texts[i]["text"].strip() if i in texts else None for i in v["results"]]
            self.nli.setdefault((h, len(results)), []).append((scores, shown))
        verifier = rec.get("verifier") or {}
        question = rec.get("question", "")
        for part, key in (("single", "single_labels"), ("multi", "multi_labels")):
            if verifier.get(key) is not None and isinstance(rec.get(part), dict):
                self.nli.setdefault((question + " " + str(rec[part].get("final_answer")), 1), []).append(([verifier[key]], None))
        for k, v in rec.items():
            if isinstance(v, dict) and v.get("labels") is not None and "answer" in v and k not in ("single", "multi"):
                self.nli.setdefault((question + " " + str(v["answer"]), 1), []).append(([v["labels"]], None))
        chain = rec.get("chain")
        if isinstance(chain, dict):
            for check in chain.get("hops", []):
                if check.get("labels") is not None:
                    self.pairs.setdefault(check["hypothesis"], []).append(check["labels"])
            if chain.get("claims"):
                self.claims.setdefault(chain["claims"], []).append(chain["claims_labels"])


class ReplayLLM:
    tape = None

    def generate(self, prompt, stop, num_predict=None):
        sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        queue = self.tape.calls.get(sha)
        if not queue:
            raise Mismatch(f"LLM prompt not in the trace (sha256 {sha[:16]})")
        c = queue.pop(0)
        return {"text": c["completion"], "done_reason": c.get("done_reason"), "prompt_tokens": c.get("prompt_tokens", 0),
                "completion_tokens": c.get("completion_tokens", 0), "prefill_ms": c.get("prefill_ms", 0.0),
                "generation_ms": c.get("generation_ms", 0.0), "wall_ms": c.get("wall_ms", 0.0)}


class ReplayRetriever:
    tape = None

    def search(self, question_id, query, top_k):
        queue = self.tape.retrievals.get(query)
        if not queue:
            raise Mismatch("retrieval query not in the trace")
        return copy.deepcopy(queue.pop(0))


class ReplayNli:
    tape = None

    def score(self, premises, hypothesis):
        # Several recorded calls can share a hypothesis (a fact checked again after a targeted retrieval): the call is matched to
        # the first one whose evidence sentences are, in order, inside the premises the code builds now.
        queue = self.tape.nli.get((hypothesis, len(premises)), [])
        for i, (scores, shown) in enumerate(queue):
            if shown is None or all(s is None or s in p for s, p in zip(shown, premises)):
                queue.pop(i)
                return copy.deepcopy(scores), 0.0
        raise Mismatch("NLI call (hypothesis and evidence) not in the trace")

    def score_pairs(self, pairs):
        out = []
        for premise, hypothesis in pairs:
            queue = self.tape.claims.get(premise) or self.tape.pairs.get(hypothesis)
            if not queue:
                raise Mismatch("chain NLI pair not in the trace")
            out.append(copy.deepcopy(queue.pop(0)))
        return out, 0.0


LLM, RETRIEVER, NLI = ReplayLLM(), ReplayRetriever(), ReplayNli()
R.OpenCorpusRetriever = lambda *a, **k: RETRIEVER
R.Retriever = lambda *a, **k: RETRIEVER
R.RerankerCache.wrap = lambda self, retriever, experiment: retriever
R.NliModel = V.NliModel = lambda *a, **k: NLI


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if not TIMING.search(k)}
    if isinstance(o, list):
        return [strip(v) for v in o]
    return o


def first_difference(a, b, path=""):
    if type(a) is not type(b):
        return path or "/"
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                return f"{path}/{k}"
            d = first_difference(a[k], b[k], f"{path}/{k}")
            if d:
                return d
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}[len]"
        for i, (x, y) in enumerate(zip(a, b)):
            d = first_difference(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    return None if a == b else path or "/"


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def settings_check(manifest, cfg, experiment, dataset, host):
    """Differences between the run's manifest and this repository's configuration (empty when they agree)."""
    diff = []
    if manifest["experiment"] != experiment:
        diff.append("experiment")
    if manifest["llm"]["options"] != cfg["llm"]:
        keys = sorted(k for k in set(manifest["llm"]["options"]) | set(cfg["llm"])
                      if manifest["llm"]["options"].get(k) != cfg["llm"].get(k))
        diff.append(f"llm.options {keys}")
    if manifest["llm"]["seed"] != cfg["project"]["seed"]:
        diff.append("llm.seed")
    if manifest["nli"] != cfg["nli"]:
        diff.append("nli")
    if manifest["retrieval"] != R.retrieval_manifest(cfg, experiment):
        diff.append("retrieval")
    if manifest["data"]["collection"] != cfg["dataset"]["collection"]:
        diff.append("data.collection")
    sample = R.sample_path(dataset, manifest["data"]["sample"])
    if manifest["data"]["sample_sha256"] != sha256_file(sample):
        diff.append("sample sha256")
    recorded, now = manifest["prompt"], host.prompt_info
    pairs = [(recorded, now)] if "sha256" in recorded else [(recorded[k], now[k]) for k in recorded]
    for r, n in pairs:
        if r["sha256"] != n["sha256"]:
            diff.append(f"prompt {r['file']}")
    return diff


def replay(run):
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    name, dataset = manifest["run"]["experiment"], manifest["run"]["dataset"]
    cfg = config.apply_experiment_llm(config.load(dataset), config.load_experiment(name))
    experiment = config.load_experiment(name)
    out_dir = ROOT / "runs" / "replay" / f"{name}_{manifest['data']['sample']}" / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    host = R.build_host(cfg, experiment, dataset, LLM, out_dir)
    result = {"experiment": name, "dataset": dataset, "settings_differences": settings_check(manifest, cfg, experiment, dataset, host),
              "questions": 0, "identical": 0, "mismatches": []}
    for line in open(run / "trace.jsonl", encoding="utf-8"):
        if not line.strip():
            continue
        rec = json.loads(line)
        result["questions"] += 1
        LLM.tape = RETRIEVER.tape = NLI.tape = Tape(rec)
        try:
            new = host.answer(SimpleNamespace(question_id=rec["question_id"], question=rec["question"]))
            where = first_difference(strip(json.loads(json.dumps(new))), strip({k: v for k, v in rec.items() if k != "wall_ms"}))
        except Mismatch as error:
            where = f"stopped: {error}"
        if where is None:
            result["identical"] += 1
        else:
            result["mismatches"].append({"question_id": rec["question_id"], "first_difference": where})
    return result


def runs_in(paths):
    for p in paths:
        for manifest in sorted(Path(p).rglob("manifest.json")):
            yield manifest.parent


def main():
    args = sys.argv[1:] or [ROOT / "outputs/main", ROOT / "outputs/postlock"]
    results = []
    for run in runs_in(args):
        r = replay(run)
        results.append(r)
        status = "identical" if r["identical"] == r["questions"] and not r["settings_differences"] else "DIFFERS"
        print(f"{r['experiment']:42s} {r['dataset']:8s} {r['identical']:4d}/{r['questions']:4d} questions identical; "
              f"settings {r['settings_differences'] or 'as recorded'}  {status}", flush=True)
        for m in r["mismatches"][:3]:
            print(f"    {m['question_id']}: {m['first_difference']}")
    total = sum(r["questions"] for r in results)
    same = sum(r["identical"] for r in results)
    summary = {"runs": len(results), "questions": total, "identical": same,
               "runs_with_settings_differences": [f"{r['experiment']}/{r['dataset']}" for r in results if r["settings_differences"]],
               "per_run": results}
    if len(sys.argv) == 1:
        (ROOT / "results").mkdir(exist_ok=True)
        (ROOT / "results/replay_engine.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{same}/{total} questions identical over {len(results)} runs")


if __name__ == "__main__":
    main()
