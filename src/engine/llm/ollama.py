"""Call the LLM through Ollama (HTTP).

Raw mode is used: the prompt is sent verbatim, without a chat template, because Self-Ask is a few-shot continuation prompt.
Temperature 0 and a fixed seed, so the same prompt gives the same output.
"""

import json
import sys
import os
import time
import urllib.request

from engine import config

THREADS_ENV = "ENGINE_LLM_THREADS"


def base_url(url: str) -> str:
    """OLLAMA_HOST may lack "http://" (e.g. "127.0.0.1:11434")."""
    if url.startswith("http://") or url.startswith("https://"):
        return url.rstrip("/")
    return "http://" + url.rstrip("/")


def release_gpu_cache() -> None:
    """Return the PyTorch MPS allocator's cached (unused) blocks before an LLM call, so that the engine's models and Ollama do
    not compete for memory (infrastructure only: weights stay loaded, results are unchanged)."""
    torch = sys.modules.get("torch")
    if torch is not None and torch.backends.mps.is_available():
        torch.mps.empty_cache()


class Ollama:
    def __init__(self, cfg: dict):
        self.url = base_url(cfg["llm"]["url"])
        self.model = cfg["llm"]["model"]
        self.options = {
            "temperature": cfg["llm"]["temperature"],
            "seed": cfg["project"]["seed"],
            "num_ctx": cfg["llm"]["num_ctx"],
            "num_predict": cfg["llm"]["num_predict"],
        }
        # Ollama's CPU thread count (an infrastructure matter, not a research parameter): set only when the machine reports more cores
        # than the real CPUs allotted (e.g. a container on the rented machine); otherwise Ollama chooses itself as before.
        threads = os.environ.get(THREADS_ENV, "").strip()
        if threads != "":
            self.options["num_thread"] = int(threads)

    def request(self, path: str, body: dict | None = None) -> dict:
        if body is None:
            req = urllib.request.Request(self.url + path)
        else:
            data = json.dumps(body).encode("utf-8")
            req = urllib.request.Request(self.url + path, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as response:
            return json.load(response)

    def generate(self, prompt: str, stop: list[str], num_predict: int | None = None) -> dict:
        """Continue the prompt until a string in stop is met (the stop string is not included in the result)."""
        options = {}
        for key in self.options:
            options[key] = self.options[key]
        options["stop"] = stop
        if num_predict is not None:
            options["num_predict"] = num_predict

        body = {"model": self.model, "prompt": prompt, "raw": True, "stream": False, "options": options}
        release_gpu_cache()
        started = time.perf_counter()
        response = self.request("/api/generate", body)
        wall_ms = (time.perf_counter() - started) * 1000
        used = response.get("prompt_eval_count", 0) + response.get("eval_count", 0)
        if used >= options["num_ctx"]:
            # Ollama truncates a prompt that does not fit (it drops the start, i.e. the few-shot examples): never accept that.
            raise RuntimeError(f"LLM call used {used} tokens, the whole context window ({options['num_ctx']}): prompt truncated")

        return {
            "text": response.get("response", ""),
            # "stop": a stop string or a natural end; "length": the token budget ran out.
            "done_reason": response.get("done_reason"),
            "prompt_tokens": response.get("prompt_eval_count", 0),
            "completion_tokens": response.get("eval_count", 0),
            "prefill_ms": response.get("prompt_eval_duration", 0) / 1e6,
            "generation_ms": response.get("eval_duration", 0) / 1e6,
            "wall_ms": wall_ms,
        }

    def model_info(self) -> dict:
        """The model digest and the Ollama version, for the manifest."""
        version = self.request("/api/version").get("version")
        digest = None
        for model in self.request("/api/tags").get("models", []):
            if model.get("name") == self.model or model.get("model") == self.model:
                digest = model.get("digest")
        if digest is None:
            raise RuntimeError(f"Ollama does not have the model {self.model}")
        return {"model": self.model, "digest": digest, "ollama_version": version}


def check_digest(cfg: dict, info: dict) -> None:
    """Refuse to run if the digest differs from the value pinned in the configuration (the model was silently updated)."""
    pinned = cfg["llm"]["model_digest"]
    if pinned != "" and pinned != info["digest"]:
        raise SystemExit(f"the digest of {info['model']} is {info['digest']}, not the pinned value {pinned}")


if __name__ == "__main__":
    # Quick connection check: uv run python -m engine.llm.ollama
    llm = Ollama(config.load("hotpotqa"))
    print(llm.model_info())
