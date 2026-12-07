"""Search-R1 (Jin et al., COLM 2025) on the project's questions, following the official infer.py
(github.com/PeterGriffinJin/Search-R1, Apache-2.0) with the published checkpoint
PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-ppo (Qwen2.5-7B base, PPO, trained on NQ + HotpotQA).

Kept from infer.py: the prompt template (verbatim), the chat template with add_generation_prompt, the <search> / <information>
/ <answer> protocol, the search-result format "Doc i(Title: t) text", top-3 documents, stopping at "</search>" or an EOS token,
at most 1024 new tokens per step, bfloat16.
Changes (recorded in README.md):
1. Greedy decoding (do_sample=False) instead of temperature 0.7, for one reproducible run per question, as every other system.
2. The search tool is IRCoT's Elasticsearch BM25 over the dataset's paragraphs (retriever server, port 8000, top-3
   title_paragraph_text) instead of E5 over Wikipedia 2018: the same corpus as every other system.
3. At most 8 searches per question (infer.py has no cap); after the 8th, the model is asked for its answer by appending
   "<answer>". The answer is the text inside the last <answer>...</answer>; none if there is no answer tag.
4. Each generation step is logged (prompt tokens = the full context fed to the model at that step, new tokens, seconds).
"""
import argparse
import json
import re
import time
from pathlib import Path

import requests
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

MODEL_DIR_DEFAULT = "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-ppo"
TOPK, MAX_NEW, MAX_SEARCHES = 3, 1024, 8
CORPUS = {"musique": "musique", "2wiki": "2wikimultihopqa"}
EOS = [151645, 151643]
TARGETS = ["</search>", " </search>", "</search>\n", " </search>\n", "</search>\n\n", " </search>\n\n"]
PROMPT = ("Answer the given question. You must conduct reasoning inside <think> and </think> first every time you get new "
          "information. After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query "
          "</search> and it will return the top searched results between <information> and </information>. You can search as "
          "many times as your want. If you find no further external knowledge needed, you can directly provide the answer inside "
          "<answer> and </answer>, without detailed illustrations. For example, <answer> Beijing </answer>. Question: {question}\n")


class StopOnSequence(StoppingCriteria):
    def __init__(self, tokenizer):
        self.ids = [tokenizer.encode(t, add_special_tokens=False) for t in TARGETS]

    def __call__(self, input_ids, scores, **kwargs):
        seq = input_ids[0].tolist()
        return any(len(seq) >= len(t) and seq[-len(t):] == t for t in self.ids)


def search(query, corpus):
    body = {"retrieval_method": "retrieve_from_elasticsearch", "query_text": query, "max_hits_count": TOPK,
            "document_type": "title_paragraph_text", "corpus_name": corpus}
    hits = requests.post("http://localhost:8000/retrieve/", json=body, timeout=120).json()["retrieval"]
    return "".join(f"Doc {i + 1}(Title: {h['title']}) {h['paragraph_text']}\n" for i, h in enumerate(hits))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=sorted(CORPUS))
    p.add_argument("--questions", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default=MODEL_DIR_DEFAULT, help="local folder or Hugging Face id of the checkpoint")
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pred_path, call_path = out / "predictions.jsonl", out / "llm_calls.jsonl"
    done = {json.loads(l)["id"] for l in open(pred_path)} if pred_path.exists() else set()

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="auto")
    stop = StoppingCriteriaList([StopOnSequence(tok)])

    for line in open(a.questions, encoding="utf-8"):
        r = json.loads(line)
        if r["id"] in done:
            continue
        q = r["question"].strip()
        if q[-1] != "?":
            q += "?"
        prompt = tok.apply_chat_template([{"role": "user", "content": PROMPT.format(question=q)}], add_generation_prompt=True,
                                         tokenize=False)
        calls, searches, t0 = [], 0, time.time()
        while True:
            ids = tok(prompt, return_tensors="pt").to(model.device)
            t = time.time()
            with torch.no_grad():
                gen = model.generate(**ids, max_new_tokens=MAX_NEW, stopping_criteria=stop, do_sample=False,
                                     pad_token_id=tok.eos_token_id)
            new = gen[0][ids["input_ids"].shape[1]:]
            text = tok.decode(new, skip_special_tokens=True)
            calls.append({"id": r["id"], "prompt_tokens": int(ids["input_ids"].shape[1]), "completion_tokens": int(len(new)),
                          "seconds": time.time() - t})
            prompt += text
            if len(new) and int(new[-1]) in EOS:
                break
            m = re.findall(r"<search>(.*?)</search>", text, re.DOTALL)
            if not m:
                break   # neither a search nor EOS: the 1024-token budget ran out
            if searches >= MAX_SEARCHES:
                prompt += "\n\n<answer>"
                continue
            searches += 1
            prompt += f"\n\n<information>{search(m[-1].strip(), CORPUS[a.dataset])}</information>\n\n"
            if len(calls) > MAX_SEARCHES + 2:
                break
        answers = re.findall(r"<answer>(.*?)</answer>", prompt.split("<|im_start|>assistant", 1)[-1], re.DOTALL)
        pred = answers[-1].strip() if answers else ""
        with open(pred_path, "a") as f:
            f.write(json.dumps({"id": r["id"], "pred": pred, "searches": searches, "trace": prompt.split("<|im_start|>assistant", 1)[-1],
                                "seconds": time.time() - t0}) + "\n")
        with open(call_path, "a") as f:
            for c in calls:
                f.write(json.dumps(c) + "\n")


if __name__ == "__main__":
    main()
