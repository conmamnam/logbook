"""TASR (Kieback et al., arXiv 2606.13814) with its official code (upstream/, unedited, commit 007d3c3) and the project's LLM and corpus.

    env/bin/python -I run_tasr.py --dataset musique|2wiki --questions <jsonl id,question,answers> --out <dir> [--limit N]

Kept from upstream: the agent (AgentState: one BM25 ranking of the question, one new paragraph per round, paragraphs deduplicated
by title, evidence accumulated), ANSWER_PROMPT, parse_answer_confidence, call_with_logprobs (chat API, role user, temperature 0,
max_tokens 128, top-5 logprobs), extract_margins (margin at the first token after 'Answer:'), 5 rounds per question, the
per-round row schema of run_instrumented_wiki.py. The stopping rule and the calibrator are applied afterwards by replay_tasr.py
(upstream's offline replay design).

This project's choices: the OpenAI-compatible endpoint is Ollama (Llama-3.1-8B-Instruct q8_0); the retriever is IRCoT's BM25
(Elasticsearch, title_paragraph_text, top-50) over IRCoT's corpus instead of Pyserini over the HotpotQA abstracts (same
{title, text, score} shape); questions come from the project's jsonl files; every call is logged with Ollama's token counts and
attributed to its question.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.update(LLM_BASE_URL="http://localhost:11434/v1", LLM_MODEL=os.environ.get("BASELINE_LLM", "llama3.1:8b-instruct-q8_0"), LLM_API_KEY="ollama",
                  LLM_NO_THINKING_KWARG="1")

CORPUS = {"musique": "musique", "2wiki": "2wikimultihopqa"}
CALLS = []
CURRENT = {"qid": None}


class IRCoTBM25:
    """IRCoT's Elasticsearch BM25 behind its retriever server (port 8000), in the shape of upstream's PyseriniBM25."""

    def __init__(self, corpus, k=50):
        self.corpus, self.k = corpus, k

    def retrieve(self, query):
        import requests
        body = {"retrieval_method": "retrieve_from_elasticsearch", "query_text": query, "max_hits_count": self.k,
                "document_type": "title_paragraph_text", "corpus_name": self.corpus}
        hits = requests.post("http://localhost:8000/retrieve/", json=body, timeout=120).json()["retrieval"]
        return [{"title": h["title"], "text": h["paragraph_text"], "score": float(h.get("score", 0.0))} for h in hits]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(CORPUS))
    ap.add_argument("--questions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True); qpath = Path(a.questions).resolve()
    os.chdir(out)  # upstream writes its caches (data/llm_cache, data/lp_cache) relative to the working directory
    sys.path.insert(0, str(HERE / "upstream/src"))
    import pandas as pd
    import llm_client
    from agent import AgentState, ANSWER_PROMPT, format_evidence, parse_answer_confidence
    from eval_wrapper import exact_match_score, f1_score
    from retrieval import tokenize
    import run_instrumented_with_logprobs as rilp
    from run_instrumented_with_logprobs import MAX_ROUNDS, call_with_logprobs, jaccard
    # a fresh logprob cache per process: a cached call is free and would go unlogged (a rerun repeats the calls instead)
    rilp.LP_CACHE_DIR = out / f"lp_cache_{os.getpid()}"; rilp.LP_CACHE_DIR.mkdir(exist_ok=True)

    create = llm_client.client.chat.completions.create

    def logged_create(*args, **kwargs):
        t = time.time()
        res = create(*args, seed=42, **kwargs)
        u = res.usage
        CALLS.append({"qid": CURRENT["qid"], "prompt_tokens": u.prompt_tokens if u else None,
                      "completion_tokens": u.completion_tokens if u else None, "seconds": time.time() - t})
        return res

    llm_client.client.chat.completions.create = logged_create

    def score_alt(pred, alts):  # upstream's _score_alt (run_instrumented_wiki.py, which imports Pyserini at load)
        em = f1 = 0.0
        for g in alts:
            em = max(em, float(exact_match_score(pred, g)))
            f1 = max(f1, float(f1_score(pred, g)[0]))
        return em, f1

    rows_path, call_path = out / "signal_log_lp.parquet", out / "llm_calls.jsonl"
    rows = pd.read_parquet(rows_path).to_dict("records") if rows_path.exists() else []
    done = {r["qid"] for r in rows}
    items = [json.loads(x) for x in open(qpath)]
    if a.limit:
        items = items[:a.limit]
    retriever = IRCoTBM25(CORPUS[a.dataset])
    pending = []
    for n, item in enumerate(items):
        qid = item["id"]
        if qid in done:
            continue
        CURRENT["qid"] = qid; n0 = len(CALLS)
        state = AgentState(question=item["question"], paragraphs=[], retriever=retriever)
        top = state.ranked[0]["score"] if state.ranked else 0.0
        rank2 = state.ranked[1]["score"] if len(state.ranked) > 1 else 0.0
        prior = set(); new_rows = []
        for _ in range(MAX_ROUNDS):
            added = state.search(n=1)
            new_tokens = set()
            for p in added:
                new_tokens.update(tokenize(p["title"] + " " + p["text"]))
            overlap = jaccard(new_tokens, prior)
            prompt = ANSWER_PROMPT.format(question=state.question, evidence_text=format_evidence(state.evidence))
            text, margins = call_with_logprobs(prompt)
            answer, conf = parse_answer_confidence(text)
            state.round_num += 1; state.answers.append(answer); state.confidences.append(conf)
            em, f1 = score_alt(answer, item["answers"])
            new_rows.append({"qid": qid, "question_type": qid.split("__")[0] if "__" in qid else "", "round": state.round_num,
                             "top_bm25_score": top, "rank2_bm25_score": rank2, "gap_1_2": top - rank2, "jaccard_overlap": overlap,
                             "llm_confidence": conf, "current_answer": answer, "current_em": em, "current_f1": f1,
                             "first_token_margin": margins["first_token_margin"], "answer_token_margin": margins["answer_token_margin"],
                             "first_token_str": margins["first_token_str"], "answer_token_str": margins["answer_token_str"],
                             "n_tokens": margins["n_tokens"], "raw_text": text,
                             "evidence_titles": json.dumps([p["title"] for p in state.evidence])})
            prior.update(new_tokens)
        rows += new_rows; pending += CALLS[n0:]
        if (n + 1) % 5 == 0 or n + 1 == len(items):  # rows and their calls are saved together, so a resume never double-counts
            pd.DataFrame(rows).to_parquet(rows_path, index=False)
            with open(out / "questions_done.jsonl", "w") as f:  # for the runner's progress count
                f.writelines(json.dumps({"id": q}) + "\n" for q in dict.fromkeys(r["qid"] for r in rows))
            with open(call_path, "a") as f:
                for c in pending:
                    f.write(json.dumps(c) + "\n")
            pending = []
            print(f"{n + 1}/{len(items)} questions, {len(rows)} rows", flush=True)
    pd.DataFrame(rows).to_parquet(rows_path, index=False)


if __name__ == "__main__":
    main()
