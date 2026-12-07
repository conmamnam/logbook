"""Answer extraction for the baselines (docs/protocol/post_lock_plan.md, amendment 4), 30/11/2026.

    python3 -I extract_answers.py --model qwen2.5:7b-instruct-q8_0 --questions <benchmark500 jsonl> \
        --pred <adapter predictions.jsonl or a folder of FLARE chunk_*.jsonl> --out <dir>

Runs after a baseline has finished, on its saved output; the baseline itself is not rerun or changed. The same rule for every
baseline, the same idea as Logbook's answer completion (one short call, at most ten words):
  trigger: the system's answer marker ("answer is" in its generation) is missing, or its answer is empty or longer than ten words;
  call:    the baseline's own LLM, chat template, temperature 0, seed 42, at most 40 new tokens, the fixed PROMPT below;
  keep:    the first line, cut at the first sentence end, if it is non-empty, at most ten words and not "unknown"; otherwise the
           system's own answer is kept unchanged.
Gold answers are never read. Writes <out>/predictions_extracted.jsonl (id, pred, native, extracted) and <out>/extract_calls.jsonl.
Standard library only.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import urllib.request

PROMPT = ("Read the reasoning below and write only the final answer to the question, as a short phrase (an entity, a date, a "
          "number, or yes/no), with no explanation. If the reasoning gives no answer, write: unknown.\n\n"
          "Question: {question}\nReasoning: {text}\nFinal answer:")
MAX_WORDS = 10
MARKER = re.compile(r"answer is", re.I)
ANS = re.compile(r"answer is:?\s*(.+?)\s*\.?\s*$", re.I | re.S)   # same as score_postlock.py


def load_preds(path):
    files = sorted(glob.glob(os.path.join(path, "chunk_*.jsonl"))) if os.path.isdir(path) else [path]
    out = {}
    for f in files:
        for x in open(f):
            r = json.loads(x)
            qid = r.get("id") or r.get("qid")
            text = r.get("generation") or r.get("output") or r.get("trace") or r.get("pred") or ""
            if "pred" in r:
                pred = r["pred"]
            else:  # FLARE writes only its generation; its own answer is the text after "answer is" in the first paragraph, exactly
                #     as analysis/score_postlock.py (adapter_preds) and FLARE's own evaluation read it
                m = ANS.search(text.strip().split("\n\n")[0])
                pred = m.group(1) if m else ""
            out[qid] = {"pred": pred, "text": text}
    return out


def needs(p):
    return not MARKER.search(p["text"]) or not p["pred"].strip() or len(p["pred"].split()) > MAX_WORDS


def call(model, prompt, port):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False,
            "options": {"temperature": 0, "seed": 42, "num_predict": 40}}
    req = urllib.request.Request(f"http://localhost:{port}/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=600))
    return r["message"]["content"], r.get("prompt_eval_count", 0), r.get("eval_count", 0), r.get("total_duration", 0) / 1e9


def clean(s):
    s = (s.strip().splitlines() or [""])[0].strip()
    s = re.sub(r"^(final answer|answer)\s*:\s*", "", s, flags=re.I)
    s = re.split(r"(?<=[^A-Z0-9])\.\s", s + " ")[0].strip().rstrip(".").strip()
    if not s or s.lower() == "unknown" or len(s.split()) > MAX_WORDS:
        return None
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=11434)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    qs = {json.loads(x)["id"]: json.loads(x)["question"] for x in open(a.questions)}
    preds = load_preds(a.pred)
    print("prompt sha256", hashlib.sha256(PROMPT.encode()).hexdigest()[:16], "| questions", len(qs), "| predictions", len(preds))
    with open(os.path.join(a.out, "predictions_extracted.jsonl"), "w") as fp, \
            open(os.path.join(a.out, "extract_calls.jsonl"), "w") as fc:
        n = 0
        for qid in qs:
            p = preds.get(qid, {"pred": "", "text": ""})
            out, done = p["pred"], False
            if needs(p):
                text, pt, ct, sec = call(a.model, PROMPT.format(question=qs[qid], text=p["text"][-2000:]), a.port)
                fc.write(json.dumps({"id": qid, "raw": text, "prompt_tokens": pt, "completion_tokens": ct, "seconds": sec}) + "\n")
                c = clean(text)
                if c is not None:
                    out, done = c, True
                n += 1
            fp.write(json.dumps({"id": qid, "pred": out, "native": p["pred"], "extracted": done}) + "\n")
    print("calls", n)


if __name__ == "__main__":
    main()
