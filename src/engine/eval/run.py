"""Run one experiment on one dataset: each question of the sample goes through the host, results are written to the trace.

    uv run python -m engine.eval.run --experiment engine --split dev --sample dev1000c --dataset hotpotqa
    uv run python -m engine.eval.run --experiment engine --split dev --sample dev1000c --dataset hotpotqa --limit 5   # a few questions

The experiment (configs/experiments/<experiment>.toml) defines the engine; the split and the sample (configs/samples/
<dataset>_<sample>.txt) define the questions. Result folder: runs/<experiment>_<sample>/<dataset>/
- manifest.json: configuration and versions of the run (written when the run starts).
- trace.jsonl: one line per question, written as soon as it is done. Re-running the same command resumes from the unfinished questions.

The trace contains nothing from the gold labels; labels are used only in the evaluation step (engine.eval.export).
"""

import argparse
import datetime
import importlib.metadata
import json
import platform
import subprocess
import time

from engine import config
from engine.device import device_info
from engine.eval.samples import read_sample, sample_path
from engine.hosts.chain_verifier import ChainVerifier
from engine.hosts.arbiter import Arbiter
from engine.hosts.controller import RouteSelectHost
from engine.hosts.direct import DirectHost
from engine.hosts.nli import NliModel
from engine.hosts.self_ask import SelfAskHost, sha256_text
from engine.hosts.verifier import AnswerVerifier
from engine.ingest.dataset import DatasetSplit, file_sha256
from engine.llm.ollama import Ollama, check_digest
from engine.retrieval.open_retriever import RRF_K, OpenCorpusRetriever

# Retrieval methods over an open corpus (engine.retrieval.open_retriever).
OPEN_METHODS = {"e5_open": "none", "hybrid_open": "rrf", "bm25_open": "bm25"}  # method -> fusion of the retriever
from engine.retrieval.reranker import RerankedRetriever, Reranker
from engine.retrieval.retriever import Retriever

LIBRARIES = ["torch", "transformers", "sentence-transformers", "fastembed", "qdrant-client", "numpy"]
MAX_ERRORS_IN_A_ROW = 3
# The two operating points of the engine, chosen on the tuning set (economical escalates less often; accurate always escalates).
OPERATING_POINTS = {"economical": 0.99, "accurate": 1.0}


def run_dir(experiment_name: str, dataset: str):
    return config.ROOT / "runs" / experiment_name / dataset


def run_split(out_dir) -> str:
    """The split a run was made on, read from its manifest."""
    return json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))["data"]["split"]


def prompt_path(dataset: str, version: str = "v4"):
    if version == "v8n":  # post-lock ablation (30/11/2026): v8a with the evidence-status labels removed from the instruction and examples
        return config.ROOT / "configs" / "prompts" / f"self_ask_v8n_{dataset}.txt"
    if version == "v8b":  # engine v8-GAT A2: v8a plus one demonstration of the engine's Missing refusal
        return config.ROOT / "configs" / "prompts" / f"self_ask_v8b_{dataset}.txt"
    if version == "v8a":  # engine v8-GAT A1: v7s prompts with the engine-written verbatim Target and Answer type
        return config.ROOT / "configs" / "prompts" / f"self_ask_v8a_{dataset}.txt"
    if version == "v7s":  # engine v7 state mode: Target, per-hop Fact and Decision, Derivation
        return config.ROOT / "configs" / "prompts" / f"self_ask_v7s_{dataset}.txt"
    if version == "v7m":  # engine v7b: the v7 prompt with a "Memory:" line after each intermediate answer
        return config.ROOT / "configs" / "prompts" / f"self_ask_v7m_{dataset}.txt"
    if version == "v7":   # engine v7: the v5 prompt with a "Reasoning:" line before each final answer
        return config.ROOT / "configs" / "prompts" / f"self_ask_v7_{dataset}.txt"
    if version == "v5":
        return config.ROOT / "configs" / "prompts" / f"self_ask_v5_{dataset}.txt"
    return config.ROOT / "configs" / "prompts" / f"self_ask_{dataset}.txt"


def git_state() -> dict:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=config.ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=config.ROOT, capture_output=True, text=True)
    return {"commit": commit.stdout.strip(), "dirty": status.stdout.strip() != ""}


def library_versions() -> dict:
    versions = {"python": platform.python_version()}
    for name in LIBRARIES:
        versions[name] = importlib.metadata.version(name)
    return versions


def make_manifest(cfg, experiment, name, dataset, split, sample, llm_info, prompt_info) -> dict:
    return {
        "run": {
            "experiment": name,
            "dataset": dataset,
            "started_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            "git": git_state(),
        },
        "data": {
            "split": split.split,
            "source_sha256": split.sha256,
            "sample": sample,
            "sample_sha256": file_sha256(sample_path(dataset, sample)),
            "collection": cfg["dataset"]["collection"],
        },
        "experiment": experiment,
        "llm": {
            "model": llm_info["model"],
            "digest": llm_info["digest"],
            "ollama_version": llm_info["ollama_version"],
            "options": cfg["llm"],
            "seed": cfg["project"]["seed"],
        },
        "prompt": prompt_info,
        "nli": cfg["nli"],
        "retrieval": retrieval_manifest(cfg, experiment),
        "environment": {
            "uv_lock_sha256": file_sha256(config.ROOT / "uv.lock"),
            "libraries": library_versions(),
            "machine": platform.machine(),
            "system": platform.platform(),
            "compute": device_info(),
        },
    }


def host_sections(experiment: dict) -> list[dict]:
    """The host settings that hold top_k: [host] itself, or [host.single] and [host.multi] for the controller."""
    host = experiment["host"]
    sections = []
    for key in ["single", "multi"]:
        if key in host:
            sections.append(host[key])
    if len(sections) == 0:
        sections.append(host)
    return sections


def uses_rerank(experiment: dict) -> bool:
    for section in host_sections(experiment):
        if section.get("rerank_candidates", 0) > 0:
            return True
    return False


def retrieval_manifest(cfg: dict, experiment: dict) -> dict:
    retrieval = {"method": experiment["retrieval"]["method"], "embedding": cfg["embedding"], "sparse": cfg["sparse"]}
    if experiment["retrieval"]["method"] in OPEN_METHODS:
        retrieval["paragraphs"] = experiment["retrieval"]["paragraphs"]
        retrieval["open_corpus"] = cfg["open_corpus"]
        if experiment["retrieval"]["method"] == "hybrid_open":
            retrieval["fusion"] = {"name": "rrf", "k": RRF_K, "depth": experiment["retrieval"]["fusion_depth"]}
    # Only a run with a reranker records it, so the manifests of earlier runs (v3) stay comparable and resumable.
    if uses_rerank(experiment):
        retrieval["rerank"] = cfg["rerank"]
    return retrieval


class RerankerCache:
    """Load the cross-encoder at most once per run, and only for a host that asks for it."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.model = None

    def wrap(self, retriever, host_experiment: dict):
        candidates = host_experiment["host"].get("rerank_candidates", 0)
        if retriever is None or candidates <= 0:
            return retriever
        if self.model is None:
            self.model = Reranker(self.cfg)
        return RerankedRetriever(retriever, self.model, candidates)


# These parts of the manifest must be identical between the first run and any resumed run; otherwise they may not share a trace.
MUST_MATCH = ["data", "experiment", "llm", "prompt", "nli", "retrieval"]


def check_resume(old: dict, new: dict) -> None:
    for section in MUST_MATCH:
        if old[section] != new[section]:
            raise SystemExit(f"the old manifest differs from the current configuration in section [{section}]; cannot resume into the same folder")


def done_question_ids(trace_path) -> set:
    done = set()
    if not trace_path.exists():
        return done
    with open(trace_path, encoding="utf-8") as f:
        for line in f:
            if line.strip() != "":
                done.add(json.loads(line)["question_id"])
    return done


def frozen_fewshot(experiment: dict, dataset: str):
    """The frozen single-step few-shot prompt of [host] fewshot_file ("{dataset}" is replaced), checked against
    fewshot_sha256[dataset] (open-corpus runs reuse the prompt engine v4 wrote in its dev runs)."""
    path = experiment["host"].get("fewshot_file")
    if not path:
        return None
    path = path.format(dataset=dataset)
    text = (config.ROOT / path).read_text(encoding="utf-8")
    if sha256_text(text) != experiment["host"]["fewshot_sha256"][dataset]:
        raise SystemExit(f"{path} does not match fewshot_sha256")
    return text


def make_direct(cfg, experiment, dataset, llm, retriever, out_dir, fewshot_retriever=None, version="v4"):
    """A host answering directly; the few-shot prompt is built at start-up (with real retrieval for the examples), so it is written to the result folder.

    dataset is the dataset of the few-shot examples. fewshot_retriever (if given) is a retriever over the collection holding the pool
    of those examples, used when the questions being measured live in another collection (MuSiQue-Full uses the MuSiQue few-shot)."""
    if fewshot_retriever is None:
        fewshot_retriever = retriever
    host = DirectHost(cfg, experiment, dataset, llm, fewshot_retriever, frozen_fewshot(experiment, dataset), version)
    host.retriever = retriever
    path = out_dir / "prompt_fewshot.txt"
    path.write_text(host.fewshot, encoding="utf-8")
    host.prompt_info = {"file": str(path.relative_to(config.ROOT)), "sha256": sha256_text(host.fewshot)}
    return host


def make_self_ask(cfg, experiment, dataset, llm, retriever, version="v4"):
    if retriever is None:
        raise SystemExit("host self_ask needs retrieval")
    path = prompt_path(dataset, version)
    if not path.exists():
        raise SystemExit(f"no few-shot prompt yet: {path.relative_to(config.ROOT)}")
    fewshot = path.read_text(encoding="utf-8")
    host = SelfAskHost(cfg, experiment, llm, retriever, NliModel(cfg, cfg["nli"]["max_length"]), fewshot)
    host.prompt_info = {"file": str(path.relative_to(config.ROOT)), "sha256": file_sha256(path)}
    return host


def make_route_select(cfg, experiment, dataset, llm, retriever, out_dir):
    """The controller: [host.single] for single-step, [host.multi] for Self-Ask."""
    if retriever is None:
        raise SystemExit("host route_select needs retrieval")
    operating_point = experiment["host"]["operating_point"]
    tau = experiment["host"]["tau"]
    if OPERATING_POINTS.get(operating_point) != tau:
        raise SystemExit(f"operating point {operating_point} with τ = {tau} is not one of {OPERATING_POINTS}")
    extraction = experiment["host"].get("answer_extraction", "v6")   # engine v7: first-sentence answer extraction
    single_experiment = {"host": {**experiment["host"]["single"], "answer_extraction": extraction}}
    multi_experiment = {"host": {**experiment["host"]["multi"], "answer_extraction": extraction}}
    # Few-shot of another dataset ([dataset] fewshot_dataset), e.g. MuSiQue-Full uses exactly the MuSiQue prompt.
    fewshot_dataset = cfg["dataset"].get("fewshot_dataset", dataset)
    fewshot_retriever = retriever   # the few-shot examples are always built with the plain retriever
    if fewshot_dataset != dataset:
        fewshot_retriever = Retriever(config.load(fewshot_dataset), experiment["retrieval"]["method"])
    rerankers = RerankerCache(cfg)
    single_retriever = rerankers.wrap(retriever, single_experiment)
    multi_retriever = rerankers.wrap(retriever, multi_experiment)
    # Engine v5 (configs/plan_engine_v5_prompts.json): its own prompts, single-step examples built with the run's single-step
    # retrieval (change F), and the comparison-by-code exception of change G.
    version = experiment["host"].get("fewshot_version", "v4")
    if version == "v5" and fewshot_dataset == dataset:
        fewshot_retriever = single_retriever
    single = make_direct(cfg, single_experiment, fewshot_dataset, llm, single_retriever, out_dir, fewshot_retriever, version)
    multi = make_self_ask(cfg, multi_experiment, fewshot_dataset, llm, multi_retriever,
                          multi_experiment["host"].get("prompt_version", version))
    verifier = AnswerVerifier(cfg)
    decision = experiment["host"].get("decision", "v3")
    chain = None
    if decision in ("chain", "v6"):
        chain = ChainVerifier(cfg, verifier.nli)   # the same NLI model and length (512 tokens) as the answer verifier
    arbiter = None
    if decision == "v6":
        arbiter = Arbiter(cfg, llm)   # engine v6: the same LLM as the two branches
    host = RouteSelectHost(single, multi, verifier, operating_point, tau, experiment["host"]["answer_rules"], cfg,
                           decision, chain, experiment["host"].get("compare_rule", "nli"), experiment["host"].get("reader", False),
                           arbiter, experiment["host"].get("mode", "standard"), experiment["host"].get("fallback", "chain"),
                           experiment["host"].get("agreement_pick", "single"))
    host.prompt_info = {"single": single.prompt_info, "multi": multi.prompt_info}
    return host


def build_host(cfg, experiment, dataset, llm, out_dir):
    """Build the host named in [host] name; fill host.prompt_info (prompt file and hash) for the manifest."""
    retriever = None
    if experiment["retrieval"]["method"] in OPEN_METHODS:
        retriever = OpenCorpusRetriever(cfg, dataset, experiment["retrieval"]["paragraphs"],
                                        fusion=OPEN_METHODS[experiment["retrieval"]["method"]],
                                        fusion_depth=experiment["retrieval"].get("fusion_depth", 100))
    elif experiment["retrieval"]["method"] != "none":
        retriever = Retriever(cfg, experiment["retrieval"]["method"])

    name = experiment["host"]["name"]
    if name == "direct":
        # The few-shot examples are built with the plain retriever; only the measured questions are reranked.
        host_retriever = RerankerCache(cfg).wrap(retriever, experiment)
        # [host] fewshot_version (default v4, as before): v5 gives the cascade's single-step format, for single-step-only tests.
        return make_direct(cfg, experiment, dataset, llm, host_retriever, out_dir, retriever, experiment["host"].get("fewshot_version", "v4"))
    if name == "self_ask":
        return make_self_ask(cfg, experiment, dataset, llm, RerankerCache(cfg).wrap(retriever, experiment))
    if name == "route_select":
        return make_route_select(cfg, experiment, dataset, llm, retriever, out_dir)
    raise SystemExit(f"host not supported: {name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--split", required=True, help="tuning or dev")
    parser.add_argument("--sample", required=True, help="sample name, e.g. dev1000c")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--limit", type=int, default=0, help="run only the first n questions of the sample (0 = the whole sample)")
    args = parser.parse_args()

    cfg = config.load(args.dataset)
    experiment = config.load_experiment(args.experiment)
    cfg = config.apply_experiment_llm(cfg, experiment)

    llm = Ollama(cfg)
    llm_info = llm.model_info()
    check_digest(cfg, llm_info)

    split = DatasetSplit(args.dataset, args.split)
    wanted = set(read_sample(args.dataset, args.sample))
    questions = []
    for question in split.questions():
        if question.question_id in wanted:
            questions.append(question)
    if len(questions) != len(wanted):
        raise SystemExit(f"the sample has {len(wanted)} questions but only {len(questions)} were found in split {split.split}")
    if args.limit > 0:
        questions = questions[:args.limit]

    out_dir = run_dir(f"{args.experiment}_{args.sample}", args.dataset)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    trace_path = out_dir / "trace.jsonl"
    host = build_host(cfg, experiment, args.dataset, llm, out_dir)
    manifest = make_manifest(cfg, experiment, args.experiment, args.dataset, split, args.sample, llm_info, host.prompt_info)
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        check_resume(old, manifest)
    else:
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    done = done_question_ids(trace_path)
    remaining = []
    for question in questions:
        if question.question_id not in done:
            remaining.append(question)
    print(f"{args.experiment}_{args.sample}/{args.dataset}: {len(questions)} questions, {len(questions) - len(remaining)} done, {len(remaining)} left")

    started = time.perf_counter()
    errors_in_a_row = 0
    with open(trace_path, "a", encoding="utf-8") as out:
        for number, question in enumerate(remaining, start=1):
            question_started = time.perf_counter()
            try:
                trace = host.answer(question)
                errors_in_a_row = 0
            except Exception as error:
                errors_in_a_row += 1
                if errors_in_a_row >= MAX_ERRORS_IN_A_ROW:
                    raise SystemExit(f"{MAX_ERRORS_IN_A_ROW} errors in a row, stopping the run: {error!r}")
                print(f"error at {question.question_id}: {error!r}", flush=True)
                continue
            trace["wall_ms"] = (time.perf_counter() - question_started) * 1000
            out.write(json.dumps(trace, ensure_ascii=False) + "\n")
            out.flush()

            if number % 10 == 0 or number == len(remaining):
                elapsed = time.perf_counter() - started
                # flush: when output goes to a log file, the progress line still appears at once.
                print(f"  {number}/{len(remaining)} questions | mean {elapsed / number:.1f} seconds/question", flush=True)


if __name__ == "__main__":
    main()
