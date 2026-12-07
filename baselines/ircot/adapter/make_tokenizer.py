"""Llama 3.1 tokenizer in the file format that IRCoT's pinned libraries can read (for prompt fitting only).

    python make_tokenizer.py [--snapshot DIR] [--out ../tokenizer/Meta-Llama-3.1-8B-Instruct]

Why: upstream fits every prompt into model_tokens_limit with AutoTokenizer.from_pretrained(<config model_name>)
(commaqa/inference/prompt_reader.py). IRCoT's environment pins transformers at commit 8637316 (4.26.0.dev0), which requires
tokenizers < 0.14; tokenizers 0.13.3 cannot read Llama 3.1's tokenizer.json ("data did not match any variant of untagged enum
ModelWrapper"), because that file uses the newer serialization: BPE merges written as pairs (["a", "b"]) instead of strings
("a b"), and an "ignore_merges" field. This script writes a copy with the merges written as strings and "ignore_merges"
removed; vocabulary, pre-tokenizer, special tokens and everything else are copied unchanged.

"ignore_merges" (true for Llama 3) makes the tokenizer emit a pre-tokenized word directly when the whole word is in the
vocabulary. tokenizers 0.13.3 does not know the field and always applies the merges, which can in principle split such a word
differently. check_tokenizer.py compares both tokenizers on the IRCoT prompts and on corpus paragraphs; the result is recorded
in ../README.md. The tokenizer is only used to count tokens when deciding whether to drop demonstrations; the LLM itself
(Ollama) tokenizes with its own tokenizer.

Source: the Hugging Face snapshot of unsloth/Meta-Llama-3.1-8B-Instruct (ungated copy of the Llama 3.1 tokenizer) at revision
a2856192dd7c25b842431f39c179a6c2c2f627d1.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

REVISION = "a2856192dd7c25b842431f39c179a6c2c2f627d1"
DEFAULT_SNAPSHOT = (Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct/snapshots" / REVISION)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", default=str(DEFAULT_SNAPSHOT))
    parser.add_argument("--out", default="../tokenizer/Meta-Llama-3.1-8B-Instruct")
    args = parser.parse_args()
    snapshot, out = Path(args.snapshot), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    source = snapshot / "tokenizer.json"
    data = json.loads(source.read_text(encoding="utf-8"))
    model = data["model"]
    assert model["type"] == "BPE"
    merges = model["merges"]
    if merges and isinstance(merges[0], list):
        assert all(len(m) == 2 and " " not in m[0] and " " not in m[1] for m in merges), "a merge part contains a space"
        model["merges"] = [" ".join(m) for m in merges]
    ignore_merges = model.pop("ignore_merges", None)
    (out / "tokenizer.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    for name in ("tokenizer_config.json", "special_tokens_map.json"):
        shutil.copyfile(snapshot / name, out / name)
    meta = {
        "source": "unsloth/Meta-Llama-3.1-8B-Instruct", "revision": REVISION,
        "source_tokenizer_json_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "changes": ["merges written as 'a b' strings instead of ['a', 'b'] pairs",
                    f"model.ignore_merges removed (was {ignore_merges})"],
        "merges": len(merges), "vocab": len(model["vocab"]),
    }
    (out / "conversion.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
