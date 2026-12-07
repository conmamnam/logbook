"""Compare the converted tokenizer (make_tokenizer.py) with the original Llama 3.1 tokenizer.json on IRCoT texts.

Run with a current tokenizers library (it reads both files; the converted file has no ignore_merges, as tokenizers 0.13 sees it):
    uv run --no-project --python 3.12 --with tokenizers==0.22.1 python check_tokenizer.py

Texts: every prompt file of upstream's prompts/ (the demonstrations IRCoT fits into 8000 tokens) and 5,000 paragraphs of the
MuSiQue corpus (title + text, the retrieved paragraphs that fill the prompts). Reports how many texts tokenize identically and
the total token counts with each file.
"""

import json
import random
from pathlib import Path

from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
ORIGINAL = (Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct/snapshots"
            / "a2856192dd7c25b842431f39c179a6c2c2f627d1/tokenizer.json")
CONVERTED = HERE.parent / "tokenizer/Meta-Llama-3.1-8B-Instruct/tokenizer.json"


def main():
    original, converted = Tokenizer.from_file(str(ORIGINAL)), Tokenizer.from_file(str(CONVERTED))
    texts = [("prompt", p.name, p.read_text(encoding="utf-8")) for p in sorted((HERE.parent / "upstream/prompts").rglob("*.txt"))]
    paragraphs = []
    with open(HERE.parent / "work/raw_data/musique/musique_ans_v1.0_train.jsonl", encoding="utf-8") as f:
        for line in f:
            for p in json.loads(line)["paragraphs"]:
                paragraphs.append(p["title"] + "\n" + p["paragraph_text"])
    for i, text in enumerate(random.Random(42).sample(paragraphs, 5000)):
        texts.append(("paragraph", str(i), text))
    result = {"prompt": [0, 0, 0, 0], "paragraph": [0, 0, 0, 0]}  # texts, identical, tokens original, tokens converted
    differences = []
    for kind, name, text in texts:
        a = original.encode(text, add_special_tokens=False).ids
        b = converted.encode(text, add_special_tokens=False).ids
        r = result[kind]
        r[0] += 1; r[1] += a == b; r[2] += len(a); r[3] += len(b)
        if a != b and len(differences) < 10:
            differences.append({"kind": kind, "name": name, "original": len(a), "converted": len(b)})
    report = {k: {"texts": v[0], "identical": v[1], "tokens_original": v[2], "tokens_converted": v[3]} for k, v in result.items()}
    report["first_differences"] = differences
    print(json.dumps(report, indent=2))
    (HERE.parent / "runs/check_tokenizer.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
