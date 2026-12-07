"""Iter-RetGen (Shao et al., Findings of EMNLP 2023), reimplemented from the paper (no official code was released).

    env/bin/python -I run_iterretgen.py --dataset musique|2wiki --questions <jsonl id,question,answers> --out <dir>

As in the paper: T = 2 iterations (the paper: "two iterations giving the most performance gains"); each iteration retrieves the
top-5 paragraphs with the question concatenated with the previous iteration's whole generation (iteration 1: the question
alone), prepends them to the question and generates with 3-shot chain-of-thought prompting, using the paper's own
demonstrations (Table 16 for 2WikiMultiHopQA, Table 20 for MuSiQue, copied verbatim into prompts/); the answer is read after
"So the answer is". This project's choices (listed in README.md): Llama-3.1-8B-Instruct q8_0 by raw completion through Ollama
(temperature 0, seed 42, at most 256 new tokens, stop at a blank line), as text-davinci-003 was a completion model; IRCoT's BM25
(Elasticsearch, title_paragraph_text) over IRCoT's corpus instead of the paper's Contriever over a Wikipedia dump; paragraphs
written "Wikipedia Title: <title>\n<text>"; the demonstrations' {Knowledge} filled with the top-5 paragraphs retrieved for each
demonstration question in the same way (the paper shows the placeholder only).
"""
import argparse
import os
import json
import re
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
CORPUS = {"musique": "musique", "2wiki": "2wikimultihopqa"}
MODEL = os.environ.get("BASELINE_LLM", "llama3.1:8b-instruct-q8_0")  # 30/11: BASELINE_LLM selects the LLM (Llama default, or qwen2.5:7b-instruct-q8_0)
T, TOPK, MAX_NEW = 2, 5, 256


def retrieve(query, corpus):
    body = {"retrieval_method": "retrieve_from_elasticsearch", "query_text": query, "max_hits_count": TOPK,
            "document_type": "title_paragraph_text", "corpus_name": corpus}
    hits = requests.post("http://localhost:8000/retrieve/", json=body, timeout=120).json()["retrieval"]
    return [(h["title"], h["paragraph_text"]) for h in hits]


def knowledge(paras):
    return "\n\n".join(f"Wikipedia Title: {t}\n{x}" for t, x in paras)


def generate(prompt):
    body = {"model": MODEL, "prompt": prompt, "raw": True, "stream": False,
            "options": {"temperature": 0, "seed": 42, "num_predict": MAX_NEW, "num_ctx": 16384, "stop": ["\n\n"]}}
    t = time.time()
    r = requests.post("http://localhost:11434/api/generate", json=body, timeout=900).json()
    return r["response"], {"prompt_tokens": r.get("prompt_eval_count", 0), "completion_tokens": r.get("eval_count", 0),
                           "seconds": time.time() - t, "done_reason": r.get("done_reason")}


def parse_demos(path):
    """Blocks separated by blank lines: 'Question: ...', "Let's think step by step.", reasoning, 'So the answer is ...'."""
    demos = []
    for block in Path(path).read_text().strip().split("\n\n\n"):
        lines = [x for x in block.strip().splitlines() if x.strip() and x.strip() != "{Knowledge}"]
        q = lines[0][len("Question: "):]
        demos.append((q, "\n".join(lines[1:])))
    return demos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(CORPUS))
    ap.add_argument("--questions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    corpus = CORPUS[a.dataset]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pred_path, call_path = out / "predictions.jsonl", out / "llm_calls.jsonl"
    done = {json.loads(x)["id"] for x in open(pred_path)} if pred_path.exists() else set()
    demos = parse_demos(HERE / f"prompts/{a.dataset}.txt")
    demo_text = "".join(f"{knowledge(retrieve(q, corpus))}\nQuestion: {q}\n{cot}\n\n\n" for q, cot in demos)
    rows = [json.loads(x) for x in open(a.questions)]
    if a.limit:
        rows = rows[:a.limit]
    for r in rows:
        if r["id"] in done:
            continue
        q, gen, calls, t0 = r["question"], "", [], time.time()
        for it in range(T):
            paras = retrieve(q if it == 0 else f"{q} {gen}", corpus)
            prompt = f"{demo_text}{knowledge(paras)}\nQuestion: {q}\nLet's think step by step.\n"
            gen, info = generate(prompt)
            calls.append({"qid": r["id"], "iteration": it + 1, **info})
        m = re.search(r"So the answer is:?\s*(.*)", gen)
        pred = (m.group(1) if m else gen.strip().splitlines()[-1] if gen.strip() else "").strip().rstrip(".")
        with open(pred_path, "a") as f:
            f.write(json.dumps({"id": r["id"], "pred": pred, "generation": gen, "seconds": time.time() - t0}) + "\n")
        with open(call_path, "a") as f:
            for c in calls:
                f.write(json.dumps(c) + "\n")
        print(r["id"], repr(pred)[:80], flush=True)


if __name__ == "__main__":
    main()
