"""IRCoT's LLM server interface (GET /generate), answered by Llama-3.1-8B-Instruct through Ollama.

Upstream IRCoT (commaqa/models/llm_client_generator.py, gen_model "llm_api") sends
    GET {LLM_SERVER_HOST}:{LLM_SERVER_PORT}/generate?prompt=...&max_length=...&do_sample=...&temperature=...&num_return_sequences=...
and expects JSON {"model_name": <name>, "generated_texts": [<text>, ...]}; it checks the name against its config, removes a
leading copy of the prompt and cuts each text at the first "\n". This server keeps that interface and asks Ollama for a raw
completion (no chat template, like the Codex completions IRCoT was written for) with the engine's model and settings:
temperature 0, seed 42, num_ctx 16384, num_predict = max_length, stop at "\n" (the same cut IRCoT applies to the text; the
Codex configs also stop at "\n"). Only greedy decoding with one sequence is supported; anything else is refused.

Sentence stop (OFF by default, opt-in with --sentence-stop; REJECTED, kept only to reproduce the check that rejected it). Codex ended its line, and so its
completion, right after the sentence "So the answer is: X."; Llama keeps writing on the same line ("Note: ..."), so the "\n"
stop never fires, every call runs to max_length, and the reader's answer regex (".* answer is:? (.*)\\.?", which takes the rest
of the line) captures the extra text. With the sentence stop, the completion is streamed and cut at the end of the sentence
that contains "answer is", sentences being split by IRCoT's own splitter (spaCy en_core_web_sm, as in
commaqa/inference/ircot.py, which keeps only the first sentence of every step). Decoding is greedy, so the text before the cut
is the same as without the stop: the first sentence that IRCoT keeps in its retrieval loop is unchanged, and the reader's
completion ends where Codex's did. FlashRAG (Jin et al., WWW 2025) also stops IRCoT's generations at the end of a sentence when
running it with Llama3-8B-Instruct (stop=[".", "\n"]); spaCy is used here instead of "." so that "St. Louis" or "U.S." are not
cut. This needs spaCy 3.4.1 and en_core_web_sm 3.4.1 (IRCoT's versions); see ../env/README.md.
Check on 21 tuning questions (check_sentence_stop.py, 07/11/2026): with IRCoT's reader prompts Llama ended every line itself
(21/21 completions stopped at "\n" after 24-81 tokens), while the sentence stop cut 4/21 completions right after
"So the answer is:", before the answer (spaCy, run on the partial text, took the next word for a new sentence). The
faithful setting (upstream's "\n" stop only) is therefore the one used; calls that reach max_length are counted from the log.

Run (standard library only, any Python 3.8+):
    OLLAMA_HOST=http://127.0.0.1:11434 IRCOT_SERVED_NAME=Llama-3.1-8B-Instruct \
        python llm_server.py --port 8010 --log ../runs/llm_calls.jsonl

Every call is appended to the log: time, prompt and completion tokens, Ollama's timings, the model digest, and the last
question line of the prompt, so that LLM calls and seconds can be counted per question afterwards.
"""

import argparse
import hashlib
import json
import os
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

OLLAMA = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
if not OLLAMA.startswith("http"):
    OLLAMA = "http://" + OLLAMA
MODEL = os.environ.get("IRCOT_OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0")
DIGEST = os.environ.get("IRCOT_OLLAMA_DIGEST", "b158ded76fa05be6bce8a682099ce5df8c5571340a04cf63a2923464679db576")
SERVED_NAME = os.environ.get("IRCOT_SERVED_NAME", "Llama-3.1-8B-Instruct")
NUM_CTX = int(os.environ.get("IRCOT_NUM_CTX", "16384"))
LOG_PATH = None
SENTENCE_STOP = False
NLP = None


def post(path: str, body: dict) -> dict:
    request = urllib.request.Request(OLLAMA + path, data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.loads(response.read().decode("utf-8"))


def check_model() -> str:
    """The model must be present in Ollama with the engine's digest."""
    with urllib.request.urlopen(OLLAMA + "/api/tags", timeout=30) as response:
        models = json.loads(response.read().decode("utf-8"))["models"]
    for model in models:
        if model["name"] == MODEL:
            if DIGEST and model["digest"] != DIGEST:
                raise SystemExit(f"{MODEL} has digest {model['digest']}, expected {DIGEST}")
            return model["digest"]
    raise SystemExit(f"{MODEL} is not in Ollama at {OLLAMA}")


def last_question_line(prompt: str) -> str:
    for line in reversed(prompt.splitlines()):
        if line.startswith("Q:"):
            return line[:300]
    return ""


def answer_sentence_end(text: str):
    """End offset of the sentence containing "answer is" once a further sentence has begun, else None."""
    if "answer is" not in text:
        return None
    sentences = list(NLP(text).sents)
    for index, sentence in enumerate(sentences):
        if "answer is" in sentence.text:
            later = "".join(s.text for s in sentences[index + 1:]).strip()
            return sentence.end_char if later else None
    return None


def stream_generate(body: dict) -> tuple:
    """Stream a completion and cut it at the end of the answer sentence. Returns (text, how it ended, chunks, final)."""
    body = dict(body, stream=True)
    request = urllib.request.Request(OLLAMA + "/api/generate", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    text, chunks = "", 0
    with urllib.request.urlopen(request, timeout=600) as response:
        for line in response:
            part = json.loads(line.decode("utf-8"))
            text += part.get("response", "")
            chunks += 1
            if part.get("done"):
                return text, part.get("done_reason", "stop"), chunks, part
            end = answer_sentence_end(text)
            if end is not None:
                return text[:end].rstrip(), "answer_sentence", chunks, {}
    return text, "closed", chunks, {}


def generate(params: dict) -> dict:
    prompt = params["prompt"]
    if params.get("do_sample", "False") not in ("False", "false", "0", ""):
        raise ValueError("only greedy decoding is supported")
    if int(params.get("num_return_sequences", "1")) != 1:
        raise ValueError("only one returned sequence is supported")
    max_length = int(params.get("max_length", "100"))
    started = time.time()
    body = {"model": MODEL, "prompt": prompt, "raw": True,
            "options": {"temperature": 0, "seed": 42, "num_ctx": NUM_CTX, "num_predict": max_length, "stop": ["\n"]}}
    if SENTENCE_STOP:
        text, ended, chunks, result = stream_generate(body)
    else:
        result = post("/api/generate", dict(body, stream=False))
        text, ended, chunks = result["response"], result.get("done_reason"), result.get("eval_count")
    seconds = time.time() - started
    if result.get("prompt_eval_count", 0) >= NUM_CTX:
        raise ValueError(f"prompt of {result.get('prompt_eval_count')} tokens fills the context ({NUM_CTX}): truncated")
    if LOG_PATH:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "seconds": seconds, "model": MODEL, "digest": DIGEST,
                "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(), "question": last_question_line(prompt),
                "demonstrations": prompt.count("\n\n\n"),  # upstream's demonstration delimiter (fit_prompt_into_given_limit)
                "prompt_tokens": result.get("prompt_eval_count"), "completion_tokens": result.get("eval_count"),
                "total_duration_ns": result.get("total_duration"), "ended": ended, "completion_chunks": chunks,
                "sentence_stop": SENTENCE_STOP,
            }, ensure_ascii=False) + "\n")
    return {"model_name": SERVED_NAME, "generated_texts": [text]}


class Handler(BaseHTTPRequestHandler):
    # IRCoT sends the whole prompt in the query string of a GET request; with eight thousand tokens of demonstrations the
    # request line is far longer than the 64 KB the standard library accepts, so the limit is raised to 8 MB.
    MAX_REQUEST_LINE = 8 * 1024 * 1024

    def handle_one_request(self):
        """http.server's handle_one_request with a larger request-line limit (otherwise identical)."""
        try:
            self.raw_requestline = self.rfile.readline(self.MAX_REQUEST_LINE + 1)
            if len(self.raw_requestline) > self.MAX_REQUEST_LINE:
                self.requestline = ""
                self.request_version = ""
                self.command = ""
                self.send_error(414)
                return
            if not self.raw_requestline:
                self.close_connection = True
                return
            if not self.parse_request():
                return
            method = getattr(self, "do_" + self.command, None)
            if method is None:
                self.send_error(501, "Unsupported method (%r)" % self.command)
                return
            method()
            self.wfile.flush()
        except TimeoutError:
            self.close_connection = True

    def do_GET(self):
        url = urlparse(self.path)
        if url.path != "/generate":
            self.send_error(404)
            return
        params = {key: values[0] for key, values in parse_qs(url.query, keep_blank_values=True).items()}
        try:
            body = json.dumps(generate(params)).encode("utf-8")
            self.send_response(200)
        except Exception as exception:  # IRCoT raises on any non-200 answer
            body = json.dumps({"error": str(exception)}).encode("utf-8")
            self.send_response(500)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def main():
    global LOG_PATH
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--log", default="")
    parser.add_argument("--sentence-stop", action="store_true", help="rejected cut at the answer sentence (for the check only)")
    args = parser.parse_args()
    LOG_PATH = args.log or None
    global SENTENCE_STOP, NLP
    SENTENCE_STOP = args.sentence_stop
    if SENTENCE_STOP:
        import spacy
        NLP = spacy.load("en_core_web_sm")
        print(f"sentence stop on: spaCy {spacy.__version__}, en_core_web_sm {NLP.meta['version']}")
    digest = check_model()
    print(f"IRCoT /generate on port {args.port}: {MODEL} ({digest[:12]}) at {OLLAMA}, served as {SERVED_NAME}")
    ThreadingHTTPServer(("0.0.0.0", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
