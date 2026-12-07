"""Answer cut for IRCoT/OneR with Llama (primary row of phase 2; the uncut upstream answer is the secondary row).

Upstream's reader takes everything after "answer is:" up to the end of the line. Codex ended the line right after the answer;
Llama often keeps writing on the same line ("Wayne County. However, ...", "24 April 1934. (Note: ..."), and that text becomes
part of the answer. The cut keeps the first sentence of the extracted answer, found with the same spaCy model IRCoT uses to
split its reasoning into sentences (en_core_web_sm 3.4.1), then removes a final full stop as upstream's remove_last_fullstop
does. Literal \\uXXXX escapes left by upstream are first decoded (decode_escapes). No cut is made when the dropped part starts with a digit (an abbreviation before a number,
such as "Vol. 2"), and none when the first sentence does not end with ".", "!" or "?" (a name such
as "Tigranes I"). It is applied after extraction only, never to the generation, so the reasoning loop and the extraction are unchanged.

    ../env/.venv/bin/python first_sentence.py <predictions.json> <out.json>     (or import cut)
"""
import json
import re
import sys

import spacy

NLP = spacy.load("en_core_web_sm")


def decode_escapes(text: str) -> str:
    """Upstream stores the reader's output as a JSON-dumped string and extracts the answer from it, so non-ASCII letters reach
    the answer as literal escapes ("Iv\\u00e1n Duque"; the same appears in IRCoT's released Codex predictions). They are turned
    back into the letters the LLM wrote (surrogate pairs included) before the cut, so that spaCy does not split at the
    backslash and the answer can match a gold answer written with the same letters."""
    text = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m.group(1), 16)), text)
    return text.encode("utf-16", "surrogatepass").decode("utf-16")


def cut(answer: str) -> str:
    text = decode_escapes(str(answer)).strip()
    if text == "":
        return text
    sents = list(NLP(text).sents)
    first = sents[0].text.strip() if sents else text
    rest = text[sents[0].end_char:].strip() if sents else ""
    # No cut when the dropped part starts with a digit: spaCy then split an abbreviation before a number ("Vol. 2"),
    # not the answer from text written after it (rule added 11/11/2026 before any sweep answer was scored).
    if rest[:1].isdigit():
        first = text
    # No cut when the first sentence does not end with sentence punctuation (optionally followed by a closing quote or
    # bracket): spaCy then split inside a name ("Tigranes I" -> "Tigranes"), not at a sentence end (rule added 12/11/2026).
    if not re.search(r"[.!?][\"')\]]*$", first):
        first = text
    if first.endswith("."):
        first = first[:-1]
    return first.strip()


if __name__ == "__main__":
    source, out = sys.argv[1], sys.argv[2]
    predictions = json.load(open(source))
    json.dump({q: cut(a) for q, a in predictions.items()}, open(out, "w"), ensure_ascii=False, indent=1)
