"""Run FLARE's official code (../upstream, unedited) on fresh500 or tuning questions with the project's LLM and corpus.

    ../env/bin/python -I run_flare.py --dataset musique|2wiki --questions <jsonl id,question,answers> --out <file.jsonl>

Kept from upstream: src.openai_api.main with configs/2wikihop_flare_config.json (FLARE_direct: look-ahead 64 tokens, theta 0.8,
masking beta 0.4, top-2 documents, sentence boundaries), 8-shot chain-of-thought prompts, max_generation_len 256,
temperature 0, the GPT-2 tokenizer for query truncation, final stop symbol '\n\n', the model name text-davinci-003 (so that
FLARE takes its completion-model path).
This project's changes, made here at run time (listed in ../README.md):
1. openai.api_base -> the local completions server (completions_server.py), which answers with Llama-3.1-8B-Instruct q8_0
   through Ollama's raw endpoint and returns OpenAI-style token logprobs;
2. retriever: FLARE's BM25 class (beir over a DPR-Wikipedia Elasticsearch index) replaced by IRCoT's BM25 over IRCoT's corpus
   (Elasticsearch through IRCoT's retriever server, title_paragraph_text); as in FLARE, the query is first truncated on the
   left to max_query_length GPT-2 tokens and only the paragraph text is returned (FLARE's index returns its 'txt' field);
   beir modules are stubbed since nothing of beir is used;
3. MuSiQue: FLARE has no MuSiQue setting; a MuSiQue dataset class is added with the first 8 chain-of-thought demonstrations of
   IRCoT's MuSiQue prompt (prompts/musique/no_context_cot_qa_codex.txt), the source FLARE's 2WikiMultihopQA demonstrations come
   from; 2Wiki keeps FLARE's own class and demonstrations;
4. questions are written to a beir-style queries.jsonl from the project's question file; no shuffling or subsampling
   (max_num_examples 0), batch size 1, one key.
"""
import argparse
import json
import re
import sys
import types
from pathlib import Path

import numpy as np
import requests

HERE = Path(__file__).resolve().parent
UP = HERE.parent / "upstream"
sys.path.insert(0, str(UP))
CORPUS = {"musique": "musique", "2wiki": "2wikimultihopqa"}

# beir is imported by src.retriever but not used once BM25 is replaced
for name in ["beir", "beir.datasets", "beir.datasets.data_loader", "beir.retrieval", "beir.retrieval.evaluation",
             "beir.retrieval.search", "beir.retrieval.search.lexical", "beir.retrieval.search.lexical.elastic_search"]:
    mod = types.ModuleType(name)
    for attr in ("GenericDataLoader", "EvaluateRetrieval", "BM25Search", "ElasticSearch"):
        setattr(mod, attr, type(attr, (), {}))
    sys.modules[name] = mod

import openai  # noqa: E402
import src.openai_api as oa  # noqa: E402
from src.datasets import WikiMultiHopQA  # noqa: E402


class IRCoTBM25:
    def __init__(self, tokenizer=None, index_name=None, engine=None, **kwargs):
        self.tokenizer = tokenizer
        self.max_ret_topk = 1000
        self.corpus = CURRENT_CORPUS

    def retrieve(self, queries, filter_ids=None, topk=1, max_query_length=None):
        if max_query_length:  # as FLARE: left truncation to max_query_length GPT-2 tokens
            ps, ts = self.tokenizer.padding_side, self.tokenizer.truncation_side
            self.tokenizer.padding_side = self.tokenizer.truncation_side = "left"
            ids = self.tokenizer(queries, truncation=True, padding=True, max_length=max_query_length,
                                 add_special_tokens=False, return_tensors="pt")["input_ids"]
            self.tokenizer.padding_side, self.tokenizer.truncation_side = ps, ts
            queries = self.tokenizer.batch_decode(ids, skip_special_tokens=True)
        docids, docs = [], []
        for q in queries:
            body = {"retrieval_method": "retrieve_from_elasticsearch", "query_text": q, "max_hits_count": topk,
                    "document_type": "title_paragraph_text", "corpus_name": self.corpus}
            hits = requests.post("http://localhost:8000/retrieve/", json=body, timeout=120).json()["retrieval"][:topk]
            ids_ = [h.get("id") or f"{h['title']}#{i}" for i, h in enumerate(hits)]
            txt = [h["paragraph_text"] for h in hits]
            while len(ids_) < topk:
                ids_.append(f"dummy{len(ids_)}"); txt.append("")
            docids.extend(ids_); docs.extend(txt)
        return np.array(docids).reshape(len(queries), topk), np.array(docs).reshape(len(queries), topk)


def musique_class():
    text = (HERE.parents[1] / "ircot/upstream/prompts/musique/no_context_cot_qa_codex.txt").read_text()
    ex = []
    for block in re.split(r"\n\s*\n(?=# METADATA)", text.strip()):
        qid = json.loads(re.search(r"# METADATA: (\{.*\})", block).group(1))["qid"]
        q = re.search(r"^Q: (.*)$", block, re.M).group(1).strip()
        a = re.search(r"^A: (.*)$", block, re.M).group(1).strip()
        m = re.match(r"(.*?)\s*So the answer is:?\s*(.*?)\.?$", a)
        ex.append({"id": qid, "question": q, "cot": m.group(1).strip(), "answer": m.group(2).strip(), "type": "musique"})
    cls = type("MuSiQue", (WikiMultiHopQA,), {"cot_examplars": ex[:8], "cot_ret_examplars": ex[:8]})
    return cls


CURRENT_CORPUS = None


def main():
    global CURRENT_CORPUS
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(CORPUS))
    ap.add_argument("--questions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=8020)
    a = ap.parse_args()
    CURRENT_CORPUS = CORPUS[a.dataset]
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    beir_dir = out.parent / f"beir_{a.dataset}"; beir_dir.mkdir(exist_ok=True)
    with open(beir_dir / "queries.jsonl", "w") as f:
        for x in open(a.questions):
            r = json.loads(x)
            f.write(json.dumps({"_id": r["id"], "text": r["question"],
                                "metadata": {"answer": (r.get("answers") or [""])[0], "answer_id": None, "ctxs": []}}) + "\n")
    (beir_dir / "id_aliases.json").write_text("")
    openai.api_base = f"http://localhost:{a.port}/v1"
    import src.datasets as sd
    import src.retriever as sr
    sr.BM25 = IRCoTBM25  # run_module re-imports src.openai_api, which takes BM25 and WikiMultiHopQA from these modules
    if a.dataset == "musique":
        sd.WikiMultiHopQA = musique_class()
    sys.argv = ["openai_api", "--model", "text-davinci-003", "--dataset", "2wikihop", "--input", str(beir_dir),
                "--config_file", str(UP / "configs/2wikihop_flare_config.json"), "--fewshot", "8",
                "--search_engine", "elasticsearch", "--index_name", "ircot", "--max_num_examples", "0",
                "--max_generation_len", "256", "--temperature", "0", "--batch_size", "1", "--output", str(out),
                "--num_shards", "1", "--shard_id", "0", "--openai_keys", "local"]
    import runpy
    runpy.run_module("src.openai_api", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
