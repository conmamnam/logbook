"""The answer-processing layer of the engine: rules applied to an answer after the LLM has written it, without calling the LLM.

- answer_type: the answer type the question expects, guessed by rules from the question word and head noun
  (e.g. "Which founder of …" expects a PERSON).
- type_ok: whether an answer has that type (for "Which founder …?" the answer "Yes" has the wrong type).
- grounded: whether the answer appears in the evidence of the branch that produced it (every word present).
- compare_answer: for a comparison question ("Who was born first, A or B?"), the answer computed by code from the values
  Self-Ask found at each hop (dates, nationalities) instead of the LLM's own comparison.

The functions read only the question, the answer and the hops, so the controller (engine.hosts.controller) uses them live
and the scorer recomputes nothing: every result is recorded in the trace.
"""

import re
import string

from engine.names import contains_answer

YES_NO = "YES_NO"
CHOICE = "CHOICE"
DATE = "DATE"
NUMBER = "NUMBER"
PERSON = "PERSON"
PLACE = "PLACE"
OTHER = "OTHER"

AUXILIARIES = {"is", "are", "was", "were", "do", "does", "did", "can", "could", "has", "have", "had", "will",
               "would", "should"}
PERSON_NOUNS = {"person", "man", "woman", "people", "actor", "actress", "singer", "founder", "president", "director",
                "author", "writer", "player", "artist", "musician", "composer", "politician", "king", "queen",
                "son", "daughter", "father", "mother", "wife", "husband", "brother", "sister", "grandfather",
                "grandmother", "producer", "poet", "novelist", "painter", "leader", "coach", "member", "performer",
                "drummer", "guitarist", "vocalist", "rapper", "comedian", "journalist", "scientist", "architect",
                "designer", "manager", "owner", "emperor", "prince", "princess", "duke", "chancellor", "minister",
                "senator", "governor", "mayor", "general", "officer", "spouse", "child", "grandson", "granddaughter"}
PLACE_NOUNS = {"city", "country", "state", "town", "county", "place", "region", "province", "capital", "village",
               "island", "continent", "nation", "district", "location", "municipality"}
NUMBER_STARTS = ["how many", "how much", "how long", "how old", "how far", "how tall", "how high", "how close",
                 "how big", "how large"]
DATE_PHRASES = ["what year", "which year", "what date", "in what year", "what decade", "which decade", "what month"]
NUMBER_WORDS = {"one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
                "hundred", "thousand", "million", "billion", "half", "dozen"}
MONTHS = {"january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december"}
WH_WORDS = {"which", "what", "who", "whom", "whose", "where", "when", "how", "why"}


def words_of(text: str) -> list[str]:
    cleaned = ""
    for ch in text.lower():
        if ch in string.punctuation:
            cleaned += " "
        else:
            cleaned += ch
    return cleaned.split()


def normalized(text: str) -> str:
    return " ".join(words_of(text))


def is_yes_no(answer: str) -> bool:
    return normalized(answer) in ("yes", "no")


def choice_options(question: str) -> list[str]:
    """The options of a question "…, A or B?": the part after the last comma, split on " or "; empty when unsure."""
    text = question.strip().rstrip("?").strip()
    if "," not in text:
        return []
    tail = text[text.rindex(",") + 1:].strip()
    if " or " not in tail:
        return []
    options = []
    for part in tail.split(" or "):
        part = part.strip()
        if part != "":
            options.append(part)
    if len(options) < 2:
        return []
    return options


def question_words(words: list[str]) -> list[str]:
    """The part of the question starting at the first question word; a question starting with an auxiliary verb is kept whole.
    E.g. "…has been diagnosed by which founder of…" starts at "which"."""
    if len(words) == 0 or words[0] in AUXILIARIES or words[0] in WH_WORDS:
        return words
    for position, word in enumerate(words):
        if word in WH_WORDS:
            return words[position:]
    return words


def head_nouns(words: list[str]) -> list[str]:
    """A few words right after the question word ("which founder of…", "which country capital")."""
    if len(words) == 0:
        return []
    return words[1:5]


def answer_type(question: str) -> str:
    words = question_words(words_of(question))
    if len(words) == 0:
        return OTHER
    text = " ".join(words)
    first = words[0]
    has_or = " or " in " " + text + " "
    if first in AUXILIARIES:
        if has_or and len(choice_options(question)) >= 2:
            return CHOICE
        return YES_NO
    if has_or and first in WH_WORDS and len(choice_options(question)) >= 2:
        return CHOICE
    for start in NUMBER_STARTS:
        if text.startswith(start):
            return NUMBER
    if first == "when":
        return DATE
    for phrase in DATE_PHRASES:
        if phrase in text:
            return DATE
    if first in ("who", "whom"):
        return PERSON
    if first == "where":
        return PLACE
    if first in ("which", "what"):
        for word in head_nouns(words):
            if word in PERSON_NOUNS:
                return PERSON
            if word in PLACE_NOUNS:
                return PLACE
    return OTHER


def has_digit(word: str) -> bool:
    for ch in word:
        if ch.isdigit():
            return True
    return False


def has_number(answer: str) -> bool:
    for word in words_of(answer):
        if has_digit(word):
            return True
        if word in NUMBER_WORDS:
            return True
    return False


def has_date(answer: str) -> bool:
    for word in words_of(answer):
        if has_digit(word):
            return True
        if word in MONTHS:
            return True
    return False


def only_number_or_date(answer: str) -> bool:
    """The answer consists only of numbers, months or number words (e.g. "1996", "March 1887")."""
    words = words_of(answer)
    if len(words) == 0:
        return False
    for word in words:
        if has_digit(word):
            continue
        if word in MONTHS or word in NUMBER_WORDS:
            continue
        return False
    return True


def type_ok(answer, kind: str, question: str) -> bool:
    if answer is None or normalized(answer) == "":
        return False
    if kind == YES_NO:
        return is_yes_no(answer)
    if is_yes_no(answer):
        return False
    if kind == DATE:
        return has_date(answer)
    if kind == NUMBER:
        return has_number(answer)
    if kind in (PERSON, PLACE):
        return not only_number_or_date(answer)
    if kind == CHOICE:
        options = choice_options(question)
        target = normalized(answer)
        for option in options:
            one = normalized(option)
            if one != "" and (one in target or target in one):
                return True
        return False
    return True


def grounded(answer, texts: list[str]) -> bool:
    """Every word of the answer appears in at least one evidence sentence (contains_answer, compared by base form)."""
    if answer is None or normalized(answer) == "":
        return False
    for text in texts:
        if contains_answer(text, answer):
            return True
    return False


# ------------------------------------------------------------------ comparison questions answered by code

EARLIER_WORDS = ["older", "born first", "born earlier", "first", "earlier", "died first", "died earlier",
                 "came out first", "released first", "founded first", "established first", "formed first"]
LATER_WORDS = ["younger", "born later", "later", "died later", "more recent", "most recently", "came out later",
               "released later", "founded later", "established later", "formed later"]
SAME_WORDS = ["same nationality", "same country", "from the same", "share the same", "both from"]


def comparison_kind(question: str):
    """"earlier" (choose the smaller date), "later", "same" (yes/no questions about the same nationality or country), or None."""
    text = " " + normalized(question) + " "
    for phrase in SAME_WORDS:
        if " " + phrase + " " in text:
            return "same"
    for phrase in LATER_WORDS:
        if " " + phrase + " " in text:
            return "later"
    for phrase in EARLIER_WORDS:
        if " " + phrase + " " in text:
            return "earlier"
    return None


def date_key(answer):
    """(year, month, day) from a date answer; a missing month or day is 0; None when there is no year."""
    if answer is None:
        return None
    years = re.findall(r"\b(1[0-9]{3}|20[0-9]{2})\b", answer)
    if len(years) == 0:
        return None
    month = 0
    words = words_of(answer)
    month_names = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
                   "october", "november", "december"]
    for position, name in enumerate(month_names, start=1):
        if name in words:
            month = position
    day = 0
    for word in words:
        if word.isdigit() and 1 <= int(word) <= 31 and len(word) <= 2:
            day = int(word)
            break
    return (int(years[0]), month, day)


NAME_PREFIXES = ["the band ", "the artist ", "the film ", "the movie ", "the singer ", "the actor ", "the actress ",
                 "the song ", "the book "]


def core_name(name: str) -> str:
    """The name without its part in parentheses and descriptive prefix: "Politics (1931 Film)" becomes "politics", "the band Kings of Leon" becomes
    "kings of leon"."""
    text = re.sub(r"\([^)]*\)", " ", name)
    text = normalized(text)
    for prefix in NAME_PREFIXES:
        if text.startswith(prefix.strip() + " "):
            text = text[len(prefix.strip()) + 1:]
    return text


def mentions(text: str, name: str) -> bool:
    target = core_name(name)
    if target == "":
        return False
    return " " + target + " " in " " + normalized(text) + " "


def entity_value(hops: list[dict], entity: str, want_date: bool):
    """The value tied to an entity: a hop whose follow-up mentions the entity and whose answer has the right form; if that hop's answer is a
    name (e.g. a director), go one more step to the hop mentioning that name. None if not found."""
    names = [entity]
    for _ in range(2):
        for hop in hops:
            answer = hop.get("intermediate_answer")
            if answer is None:
                continue
            answer = answer.strip().rstrip(".")
            matched = False
            for name in names:
                if mentions(hop["follow_up"], name):
                    matched = True
            if not matched:
                continue
            if want_date and date_key(answer) is not None:
                return answer
            if is_yes_no(answer) or only_number_or_date(answer):
                continue
            if not want_date and comparison_value_hop(hop):
                return answer
            if answer not in names:
                names.append(answer)
    return None


def entity_value_hops(hops: list[dict], entity: str, want_date: bool) -> list:
    """The hops entity_value relies on (their "index" fields), in the same search order: the hop giving the value and any hop
    giving a name on the way (e.g. the director). Empty when entity_value finds nothing."""
    names = [entity]
    used = []
    for _ in range(2):
        for hop in hops:
            answer = hop.get("intermediate_answer")
            if answer is None:
                continue
            answer = answer.strip().rstrip(".")
            matched = False
            for name in names:
                if mentions(hop["follow_up"], name):
                    matched = True
            if not matched:
                continue
            if want_date and date_key(answer) is not None:
                return used + [hop["index"]]
            if is_yes_no(answer) or only_number_or_date(answer):
                continue
            if not want_date and comparison_value_hop(hop):
                return used + [hop["index"]]
            if answer not in names:
                names.append(answer)
                used.append(hop["index"])
    return []


def compare_input_hops(question: str, kind: str, hops: list[dict]):
    """Engine v5, change G: the hops whose answers the comparison by code compares (with the hops giving the names on the way);
    None when compare_answer does not apply."""
    if compare_answer(question, kind, hops) is None:
        return None
    how = comparison_kind(question)
    if kind == CHOICE and how in ("earlier", "later"):
        entities = choice_options(question)
        want_date = True
    else:
        entities = both_entities(question)
        want_date = False
    used = []
    for entity in entities:
        for index in entity_value_hops(hops, entity, want_date):
            if index not in used:
                used.append(index)
    return used


def comparison_value_hop(hop: dict) -> bool:
    """A hop asking for a nationality or country (to tell it apart from hops asking for a director, author…)."""
    text = normalized(hop["follow_up"])
    for word in ["nationality", "country", "citizen", "where", "from"]:
        if word in text.split():
            return True
    return False


def both_entities(question: str) -> list[str]:
    """The two entities of a question "Are both A and B …" or "Do both films A and B …"."""
    text = question.strip().rstrip("?")
    lowered = text.lower()
    if " both " not in lowered:
        return []
    start = lowered.index(" both ") + len(" both ")
    rest = text[start:]
    for prefix in ["films ", "movies ", "film ", "people ", "songs ", "bands ", "books "]:
        if rest.lower().startswith(prefix):
            rest = rest[len(prefix):]
    if " and " not in rest:
        return []
    first, second = rest.split(" and ", 1)
    for cut in [" from ", " have ", " has ", " share ", " located ", " of the same", " the same", " born ",
                " directed ", " released ", " in the same", " american", " british"]:
        position = second.lower().find(cut)
        if position > 0:
            second = second[:position]
    first = first.strip()
    second = second.strip()
    if first == "" or second == "":
        return []
    return [first, second]


def nationality_words(value: str) -> set:
    words = set()
    for word in words_of(value.replace("-", " ")):
        if len(word) > 2:
            words.add(word)
    return words


def compare_answer(question: str, kind: str, hops: list[dict]):
    """The answer of a comparison question computed by code from the hops; None if it does not apply (the LLM answer is kept)."""
    how = comparison_kind(question)
    if how is None:
        return None
    if kind == CHOICE and how in ("earlier", "later"):
        options = choice_options(question)
        if len(options) != 2:
            return None
        keys = []
        for option in options:
            value = entity_value(hops, option, True)
            if value is None:
                return None
            keys.append(date_key(value))
        if keys[0] == keys[1]:
            return None
        older_first = keys[0] < keys[1]
        pick_first = older_first
        if how == "later":
            pick_first = not older_first
        if pick_first:
            return options[0]
        return options[1]
    if kind == YES_NO and how == "same":
        entities = both_entities(question)
        if len(entities) != 2:
            return None
        values = []
        for entity in entities:
            value = entity_value(hops, entity, False)
            if value is None:
                return None
            values.append(nationality_words(value))
        if len(values[0] & values[1]) > 0:
            return "yes"
        return "no"
    return None
