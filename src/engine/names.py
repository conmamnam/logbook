"""Compare names and answers word by word, without gold labels or a table of equivalent names.

Used by the answer-processing layer (engine.hosts.answer_rules, e.g. whether an answer appears in the evidence) and by the
error labelling of RQ4 (engine.eval.labels, which adds a table of equivalent names).
"""

import re
import string
import unicodedata

ARTICLES = {"a", "an", "the"}

# Numbers written as words and ordinals → digits, used when comparing answers ("six" and "6", "seventh" and "7th").
NUMBER_WORDS = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty",
]
ORDINAL_WORDS = [
    "zeroth", "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
    "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth", "seventeenth", "eighteenth",
    "nineteenth", "twentieth",
]


def normalize_tokens(text: str) -> list[str]:
    """Normalise as the official evaluator does (lower case, no punctuation or articles), plus strip accents ("León" → "leon")."""
    text = unicodedata.normalize("NFKD", text).lower()
    kept = []
    for character in text:
        if unicodedata.combining(character):
            continue
        if character in string.punctuation:
            kept.append(" ")
        else:
            kept.append(character)
    tokens = []
    for token in "".join(kept).split():
        if token not in ARTICLES:
            tokens.append(token)
    return tokens


def drop_note(name: str) -> str:
    """Drop the trailing note in parentheses, e.g. "Big Stone Gap (film)" → "Big Stone Gap"."""
    return re.sub(r"\s*\([^)]*\)\s*$", "", name).strip()


def contains_sequence(tokens: list[str], part: list[str]) -> bool:
    """part appears contiguously in tokens."""
    if len(part) == 0 or len(part) > len(tokens):
        return False
    for start in range(len(tokens) - len(part) + 1):
        if tokens[start:start + len(part)] == part:
            return True
    return False


def all_in(part: list[str], whole: list[str]) -> bool:
    for token in part:
        if token not in whole:
            return False
    return True


def same_tokens(a: str, b: str) -> bool:
    """Two names are the same entity: equal after normalisation, or every word of the shorter name occurs in the longer one
    (not necessarily adjacent, e.g. "Nathan Juran" and "Nathan H. Juran")."""
    tokens_a = normalize_tokens(drop_note(a))
    tokens_b = normalize_tokens(drop_note(b))
    if len(tokens_a) == 0 or len(tokens_b) == 0:
        return False
    shorter = tokens_a
    longer = tokens_b
    if len(tokens_a) > len(tokens_b):
        shorter = tokens_b
        longer = tokens_a
    for token in shorter:
        if token not in longer:
            return False
    return True


def clean_text(text: str) -> str:
    """Prepare text for answer matching: drop thousands separators in numbers ("1,700,000" → "1700000") and turn every
    Unicode punctuation mark (curly quotes, long dashes…) into a space, because normalize_tokens only knows ASCII punctuation."""
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    kept = []
    for character in text:
        if unicodedata.category(character).startswith("P"):
            kept.append(" ")
        else:
            kept.append(character)
    return "".join(kept)


def canonical_token(token: str) -> str:
    """Base form of a word when comparing answers: numbers written as words and ordinals → digits ("seventh", "7th" → "7");
    drop the final "s" of words longer than three characters ("miles" → "mile")."""
    if token in NUMBER_WORDS:
        return str(NUMBER_WORDS.index(token))
    if token in ORDINAL_WORDS:
        return str(ORDINAL_WORDS.index(token))
    match = re.fullmatch(r"(\d+)(st|nd|rd|th)", token)
    if match:
        return match.group(1)
    if len(token) > 3 and token.endswith("s"):
        return token[:-1]
    return token


def answer_tokens_of(text: str) -> list[str]:
    tokens = []
    for token in normalize_tokens(clean_text(text)):
        tokens.append(canonical_token(token))
    return tokens


def contains_answer(text: str, answer: str) -> bool:
    """Every word of the answer occurs in the text (in any order), compared by base form."""
    answer_tokens = answer_tokens_of(answer)
    if len(answer_tokens) == 0:
        return False
    return all_in(answer_tokens, answer_tokens_of(text))
