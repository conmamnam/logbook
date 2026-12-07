"""Engine v8-GAT phase-1 hop verifier (configs/v8_design.md, 2.2): parse status of an atomic fact, its deterministic
verbalisation, and the context-window premise. No LLM call, no data-fitted rule.

Parse status (before any NLI):
  WELL_FORMED  relation(subject[, argument, ...]) = object, the relation made of letters, digits and underscores, subject and
               object non-empty, the object not yes / no / none / unknown / not found;
  MALFORMED    anything else: no hypothesis is built (NLI not run, conflict detection skipped).
Verbaliser (WELL_FORMED only): keep the predicate, the argument order and the direction; add nothing; copy entity strings
verbatim:  relation(subject) = object -> "The <relation words> of <subject> is <object>."
           relation(subject, a2, ...) = object -> "The <relation words> of <subject> (a2, ...) is <object>."
Premise: page title + previous + evidence sentence + next sentence, inside the same paragraph only.
Same parser and verbaliser as the offline phase-1 study (runs/v8_dev/phase1_offline.py), with the relation restricted to
letters, digits and underscores as the design states.
"""
import re

FACT = re.compile(r"^\s*([A-Za-z][A-Za-z0-9_]*)\s*\((.*)\)\s*=\s*(.+?)\s*$")
EMPTY_OBJECTS = ("yes", "no", "none", "unknown", "not found", "?")


def split_args(text: str) -> list:
    args, depth, cur = [], 0, ""
    for ch in text:
        if ch == "(":
            depth += 1
        if ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            args.append(cur.strip()); cur = ""
        else:
            cur += ch
    return [a for a in args + [cur.strip()] if a]


def parse_fact(fact: str):
    """{"relation", "subject", "extras", "object"} for a WELL_FORMED fact, None for a MALFORMED one."""
    m = FACT.match(fact or "")
    if not m:
        return None
    rel, inner, obj = m.group(1), m.group(2), m.group(3).rstrip(".").strip()
    args = split_args(inner)
    if not args or not obj or obj.lower() in EMPTY_OBJECTS:
        return None
    return {"relation": rel.replace("_", " ").strip(), "subject": args[0], "extras": args[1:], "object": obj}


def verbalise(parsed: dict) -> str:
    extra = f" ({', '.join(parsed['extras'])})" if parsed["extras"] else ""
    return f"The {parsed['relation']} of {parsed['subject']}{extra} is {parsed['object']}."


def context_premise(result: dict, sentences) -> str:
    """Title + previous + sentence + next sentence of the same paragraph; the sentence alone when the paragraph is unknown."""
    i = result.get("sentence_index")
    if sentences and isinstance(i, int) and 0 <= i < len(sentences):
        window = sentences[max(0, i - 1): i + 2]
    else:
        window = [result["text"]]
    return f"{result['title']}. " + " ".join(s.strip() for s in window)
