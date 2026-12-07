"""OpenAI legacy /v1/completions endpoint (as text-davinci-003 served it to FLARE) on top of Ollama's raw /api/generate.

    ../env/bin/python -I completions_server.py --port 8020 --log <calls.jsonl>

Why: FLARE's official code calls openai.Completion.create with logprobs=0 and reads choices[i].logprobs.{tokens,
token_logprobs, text_offset}; Ollama's OpenAI-compatible completions endpoint applies the chat template and returns no
logprobs, while /api/generate in raw mode returns per-token logprobs. This server maps one to the other:
- every prompt of the request becomes one raw /api/generate call to llama3.1:8b-instruct-q8_0 (the pinned digest), whatever
  model name FLARE sends; temperature as requested (FLARE: 0), seed 42, num_predict = max_tokens, stop as requested,
  num_ctx 16,384, logprobs on;
- tokens are the decoded token bytes, token_logprobs the logprobs, text_offset = len(prompt) + characters before the token
  (OpenAI's convention without echo); finish_reason 'length' when Ollama stops on num_predict, else 'stop';
- echo, logit_bias and frequency_penalty are not used by FLARE's 2Wiki configuration: echo is refused, a non-empty logit_bias
  or a non-zero frequency_penalty is refused, so that nothing is silently ignored;
- each call is logged (prompt tail for attribution to a question, Ollama's token counts, seconds, finish reason).
"""
import argparse
import os
import json
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

OLLAMA = "http://localhost:11434/api/generate"
MODEL = os.environ.get("BASELINE_LLM", "llama3.1:8b-instruct-q8_0")  # 30/11: BASELINE_LLM selects the LLM (Llama default, or qwen2.5:7b-instruct-q8_0)
LOG = None


def generate(prompt, req):
    stop = req.get("stop")
    if isinstance(stop, str):
        stop = [stop]
    options = {"temperature": req.get("temperature", 0), "seed": 42, "num_ctx": 16384,
               "num_predict": req.get("max_tokens", 16)}
    if "top_p" in req and req["top_p"] is not None:
        options["top_p"] = req["top_p"]
    if stop:
        options["stop"] = stop
    body = json.dumps({"model": MODEL, "prompt": prompt, "raw": True, "stream": False, "logprobs": True,
                       "options": options}).encode()
    t = time.time()
    with urllib.request.urlopen(urllib.request.Request(OLLAMA, data=body, headers={"Content-Type": "application/json"}),
                                timeout=900) as r:
        res = json.load(r)
    tokens, lps, offs, pos = [], [], [], len(prompt)
    for item in res.get("logprobs") or []:
        tok = bytes(item["bytes"]).decode("utf-8", errors="replace") if item.get("bytes") is not None else item["token"]
        tokens.append(tok); lps.append(item["logprob"]); offs.append(pos); pos += len(tok)
    text = res.get("response", "")
    finish = "length" if res.get("done_reason") == "length" else "stop"
    with open(LOG, "a") as f:
        f.write(json.dumps({"prompt_tail": prompt[-300:], "prompt_tokens": res.get("prompt_eval_count", 0),
                            "completion_tokens": res.get("eval_count", 0), "seconds": time.time() - t,
                            "finish_reason": finish, "tokens_match_text": "".join(tokens) == text}) + "\n")
    return {"text": text, "index": 0, "finish_reason": finish,
            "logprobs": {"tokens": tokens, "token_logprobs": lps, "text_offset": offs, "top_logprobs": None}}, res


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if not self.path.endswith("/completions"):
            return self.send_error(404)
        if req.get("echo") or req.get("logit_bias") or req.get("frequency_penalty"):
            return self.send_error(400, "echo, logit_bias and frequency_penalty are not supported")
        prompts = req["prompt"] if isinstance(req["prompt"], list) else [req["prompt"]]
        choices, pt, ct = [], 0, 0
        for i, p in enumerate(prompts):
            c, res = generate(p, req)
            c["index"] = i; choices.append(c)
            pt += res.get("prompt_eval_count", 0); ct += res.get("eval_count", 0)
        out = json.dumps({"id": "cmpl-local", "object": "text_completion", "created": int(time.time()),
                          "model": req.get("model", MODEL), "choices": choices,
                          "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8020)
    ap.add_argument("--log", required=True)
    a = ap.parse_args()
    LOG = a.log
    HTTPServer(("127.0.0.1", a.port), Handler).serve_forever()
