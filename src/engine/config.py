import os
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Sections that may only be declared in configs/shared.toml (shared research parameters).
SHARED_SECTIONS = ("project", "ingest", "qdrant", "embedding", "sparse", "llm", "nli", "rerank")


def read_toml(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    return tomllib.loads(text)


def load(dataset: str) -> dict:
    """Merge the shared configuration with the configuration of one dataset."""
    shared = read_toml(ROOT / "configs" / "shared.toml")
    dataset_cfg = read_toml(ROOT / "configs" / "datasets" / f"{dataset}.toml")

    # A dataset file only describes the shape of the data; it may not override research parameters.
    for section in SHARED_SECTIONS:
        if section in dataset_cfg:
            raise ValueError(f"configs/datasets/{dataset}.toml may not override the shared section [{section}]")

    cfg = {}
    for key in shared:
        cfg[key] = shared[key]
    for key in dataset_cfg:
        cfg[key] = dataset_cfg[key]

    # Allow the Qdrant address to be changed through an environment variable without editing the config file.
    if "QDRANT_URL" in os.environ:
        cfg["qdrant"]["url"] = os.environ["QDRANT_URL"]
    if os.environ.get("ENGINE_NUM_CTX"):
        # Infrastructure, not a research parameter: the LLM context window reserved by Ollama (memory). Every call is checked
        # against it (engine.llm.ollama), so a smaller window can never truncate a prompt silently.
        cfg["llm"]["num_ctx"] = int(os.environ["ENGINE_NUM_CTX"])
    if "OLLAMA_HOST" in os.environ:
        cfg["llm"]["url"] = os.environ["OLLAMA_HOST"]
    return cfg


def load_experiment(name: str) -> dict:
    """Configuration of one experiment: sample, retrieval and host (configs/experiments/<name>.toml)."""
    return read_toml(ROOT / "configs" / "experiments" / f"{name}.toml")


# Keys of [llm] that an experiment may change (RQ3: run the same engine with another LLM).
EXPERIMENT_LLM_KEYS = ("model", "model_digest")


def apply_experiment_llm(cfg: dict, experiment: dict) -> dict:
    """If the experiment has an [llm] section, replace the pinned model and digest; every other decoding parameter stays as in shared.toml."""
    if "llm" not in experiment:
        return cfg
    for key in experiment["llm"]:
        if key not in EXPERIMENT_LLM_KEYS:
            raise ValueError(f"[llm] of an experiment may only change {EXPERIMENT_LLM_KEYS}, not {key}")
    if "model" not in experiment["llm"] or "model_digest" not in experiment["llm"]:
        raise ValueError("[llm] of an experiment must give both model and model_digest")
    llm = {}
    for key in cfg["llm"]:
        llm[key] = cfg["llm"][key]
    llm["model"] = experiment["llm"]["model"]
    llm["model_digest"] = experiment["llm"]["model_digest"]
    cfg["llm"] = llm
    return cfg
