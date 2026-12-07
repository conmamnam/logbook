"""Answer-form control: keep every final answer short, whatever the LLM.

Exact match needs a short answer, and so does the verifier: a long sentence that repeats the evidence is almost always
"supported", whether it answers the question or not. Some LLMs (e.g. Qwen2.5-7B-Instruct in raw mode) write their final
answer as a full sentence. Two fixed steps, the same for every LLM and every strategy:
1. an answer longer than MAX_WORDS words is cut at its first sentence end ("Albert. Ray Romano's middle name is ..." →
   "Albert");
2. if it is still longer than MAX_WORDS words, the LLM is called once more with SHORTEN_PROMPT and its first line becomes
   the answer. The call is recorded in the trace and counted in the LLM calls.
Chosen on the tuning set (check sample, 100 questions per dataset) between two prompt wordings by Self-Ask EM with Qwen.
With Llama-3.1-8B-Instruct the call is needed for about 0.5% of answers.

Engine v7 ([host] answer_extraction = "v7"), before those two steps and for every answer whatever its length: the answer is
cut at an inline copy of a prompt marker ("Question:", "Follow up:", ...: the LLM starting a new few-shot block on the same
line) and then reduced to its first sentence (pysbd, so "St. Louis" or "U.S. Army" stay whole) when what follows is a sentence
of at least MIN_REST_WORDS words. The few-shot answers are a
short phrase, so anything after the first sentence is commentary. v6 (the default) is unchanged.
"""

import re

import pysbd

MAX_WORDS = 10
SHORTEN_PROMPT = ("Question: {question}\nAnswer: {answer}\n"
                  "The same answer in as few words as possible (only the name, date, number or yes/no):")


PROMPT_MARKERS = ("Question:", "Follow up:", "Evidence:", "Intermediate answer:", "Are follow up questions needed here:",
                  "So the final answer is:")
MIN_REST_WORDS = 3
_SEGMENTER = None


def first_answer_sentence(answer):
    """v7: the answer before any inline prompt marker, then its first sentence; the input when nothing is left."""
    global _SEGMENTER
    if not answer:
        return answer
    head = answer
    for marker in PROMPT_MARKERS:
        position = head.find(marker)
        if position > 0:
            head = head[:position]
    head = head.strip()
    if head == "":
        return answer
    if _SEGMENTER is None:
        _SEGMENTER = pysbd.Segmenter(language="en", clean=False)
    sentences = [x.strip() for x in _SEGMENTER.segment(head) if x.strip()]
    if not sentences:
        return head
    # A rest of fewer than MIN_REST_WORDS words is part of the answer, not a sentence of commentary: "Mambo No. Sex" is one
    # title that the segmenter splits after the abbreviation "No.".
    rest = " ".join(sentences[1:])
    return sentences[0] if len(rest.split()) >= MIN_REST_WORDS else head


def cut_at_sentence_end(answer):
    """The part before the first sentence end, for an answer longer than MAX_WORDS words."""
    if answer is None or len(answer.split()) <= MAX_WORDS:
        return answer
    match = re.search(r"\.\s", answer + " ")
    if match is None:
        return answer
    head = answer[:match.start()].strip()
    if head == "":
        return answer
    return head


def control(llm, question: str, answer, trace: dict, record_call, extraction: str = "v6"):
    """The final answer after answer-form control; trace["answer_form"] records what was done.

    record_call(prompt, result, kind) appends an LLM call to the trace in the host's own format. extraction "v7" adds the
    first-sentence step before the v6 steps."""
    trace["answer_form"] = {"raw_answer": answer, "step": "none"}
    if extraction == "v7":
        first = first_answer_sentence(answer)
        trace["answer_form"]["extraction"] = "v7"
        if first != answer:
            trace["answer_form"]["first_sentence"] = first
            trace["answer_form"]["step"] = "first_sentence"
            answer = first
    elif extraction != "v6":
        raise ValueError(f"unknown answer_extraction {extraction}")
    if answer is None or len(answer.split()) <= MAX_WORDS:
        return answer
    shorter = cut_at_sentence_end(answer)
    trace["answer_form"]["step"] = "cut"
    if len(shorter.split()) <= MAX_WORDS:
        return shorter
    prompt = SHORTEN_PROMPT.format(question=question, answer=shorter)
    result = llm.generate(prompt, ["\n"])
    record_call(prompt, result, "shorten_answer")
    trace["answer_form"]["step"] = "shortened"
    short = result["text"].strip().split("\n")[0].strip()
    if short == "":
        return shorter
    if extraction == "v7":
        # Engine v8 fix (25/11/2026): the shortening call can itself ramble on one line ("Indonesia. #### Answer explanation:
        # ... The final answer is Indonesia. The final answer is ..."); its first sentence is kept, as for every v7 answer.
        first = first_answer_sentence(short)
        if first != short:
            trace["answer_form"]["shortened_first_sentence"] = True
        return first
    return short
