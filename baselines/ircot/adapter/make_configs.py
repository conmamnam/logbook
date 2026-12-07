"""Llama base configs for IRCoT: copies of upstream's Codex configs where only the generator changes.

    python make_configs.py --upstream ../upstream --out ../configs [--tokenizer unsloth/Meta-Llama-3.1-8B-Instruct]

For every system (ircot_qa, oner_qa, nor_qa) and dataset (hotpotqa, 2wikimultihopqa, musique), base_configs/
{system}_codex_{dataset}.jsonnet is read and every generator block
    "gen_model": "gpt3", "engine": "code-davinci-002", "retry_after_n_seconds": 50,
is replaced by
    "gen_model": "llm_api", "model_name": <tokenizer id>, "model_tokens_limit": 8000, "max_length": 300,
(8000 and 300 are the Codex values: GPT3Generator's model_tokens_limit for code-davinci and its default max_tokens). Nothing
else changes: same chain-of-thought reading, same Codex prompts, same end states and answer extraction. The output is
{system}_llama_{dataset}.jsonnet. The tokenizer id is what upstream uses to fit prompts into 8000 tokens (AutoTokenizer); the
LLM server must serve the part after "/" as its model name, because upstream checks it.
"""

import argparse
import re
from pathlib import Path

SYSTEMS = ["ircot_qa", "oner_qa", "nor_qa"]
DATASETS = ["hotpotqa", "2wikimultihopqa", "musique"]
BLOCK = re.compile(r'(?P<indent>[ \t]*)"gen_model": "gpt3",\n[ \t]*"engine": "code-davinci-002",\n[ \t]*"retry_after_n_seconds": 50,\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", default="../upstream")
    parser.add_argument("--out", default="../configs")
    parser.add_argument("--tokenizer", default="unsloth/Meta-Llama-3.1-8B-Instruct")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for system in SYSTEMS:
        for dataset in DATASETS:
            source = Path(args.upstream) / "base_configs" / f"{system}_codex_{dataset}.jsonnet"
            text = source.read_text(encoding="utf-8")
            count = len(BLOCK.findall(text))
            if count == 0 or "code-davinci" in BLOCK.sub("", text):
                raise SystemExit(f"{source}: unexpected generator blocks")

            def replace(match):
                i = match.group("indent")
                return (f'{i}"gen_model": "llm_api",\n{i}"model_name": "{args.tokenizer}",\n'
                        f'{i}"model_tokens_limit": 8000,\n{i}"max_length": 300,\n')

            target = out / f"{system}_llama_{dataset}.jsonnet"
            target.write_text(BLOCK.sub(replace, text), encoding="utf-8")
            print(f"{target.name}: {count} generator block(s) replaced")
    print(f"served model name for llm_server.py: IRCOT_SERVED_NAME={args.tokenizer.split('/')[-1]}")


if __name__ == "__main__":
    main()
