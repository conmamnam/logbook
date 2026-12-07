"""Engine v6's code rules (configs/plan_engine_v6.json, v6_code_rules and engine_v6_registered): an answer must have the form
its question asks for, read from the question's syntax only; no noun lists, no comparison by code.

1. Type: YES_NO (the question starts with an auxiliary and offers no two options), CHOICE ("…, A or B": after the first comma
   that leaves exactly two options), NUMBER ("how many" / "how much"), DATE ("when" first, or what year / which year / what
   date / in what year), otherwise OTHER.
2. Form: YES_NO needs yes/no; CHOICE needs one of the two options; other types must not be yes/no, DATE needs a date and NUMBER
   a number.
3. Not in the question (except YES_NO and CHOICE): an answer that only repeats words of the question fails.
4. Grounded (except YES_NO and CHOICE): the answer appears in the branch's evidence (answer_rules.grounded).
"""
from engine.hosts import answer_rules as rules

YES_NO, CHOICE, NUMBER, DATE, OTHER = "YES_NO", "CHOICE", "NUMBER", "DATE", "OTHER"
DATE_PHRASES = ["what year", "which year", "what date", "in what year"]
UNGROUNDED = (YES_NO, CHOICE)


def options(question: str) -> list[str]:
    """Two options '…, A or B': after the first comma that leaves exactly two options."""
    text = question.strip().rstrip("?").strip()
    for position, char in enumerate(text):
        if char == ",":
            parts = [p.strip() for p in text[position + 1:].split(" or ")]
            if len(parts) == 2 and all(parts):
                return parts
    return []


def answer_type(question: str) -> str:
    words = rules.question_words(rules.words_of(question))
    if not words:
        return OTHER
    text = " " + " ".join(words) + " "
    two = len(options(question)) == 2
    if words[0] in rules.AUXILIARIES:
        return CHOICE if two else YES_NO
    if two:
        return CHOICE
    if " how many " in text or " how much " in text:
        return NUMBER
    if words[0] == "when" or any(f" {p} " in text for p in DATE_PHRASES):
        return DATE
    return OTHER


def in_question(answer, question: str) -> bool:
    a = rules.normalized(answer or "")
    return a != "" and f" {a} " in f" {rules.normalized(question)} "


def form_ok(answer, kind: str, question: str) -> bool:
    if answer is None or rules.normalized(answer) == "":
        return False
    if kind == YES_NO:
        return rules.is_yes_no(answer)
    if rules.is_yes_no(answer):
        return False
    if kind == CHOICE:
        target = rules.normalized(answer)
        return any(o and (o in target or target in o) for o in (rules.normalized(x) for x in options(question)))
    if in_question(answer, question):
        return False
    if kind == DATE:
        return rules.has_date(answer)
    if kind == NUMBER:
        return rules.has_number(answer)
    return True


def check(answer, kind: str, question: str, texts: list[str]) -> dict:
    """The rules for one branch's answer over that branch's evidence texts."""
    form = form_ok(answer, kind, question)
    grounded = rules.grounded(answer, texts)
    passed = form and (kind in UNGROUNDED or grounded)
    return {"type_ok": form, "grounded": grounded, "passed": passed}


def agree(a, b) -> bool:
    """The two branches agree: equal normalised answers, or one contained in the other (whole words)."""
    na, nb = rules.normalized(a or ""), rules.normalized(b or "")
    return na != "" and nb != "" and (na == nb or f" {na} " in f" {nb} " or f" {nb} " in f" {na} ")
