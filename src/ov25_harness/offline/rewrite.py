"""Keep the original question and its response contract intact during native video QA."""

import re
import unicodedata

VIDEO_TASKS = {"qa", "summary", "attribute", "count", "compare", "exists", "ocr"}

REFERENCE_GUIDANCE = """
For ordinary offline visual QA leave instruction empty. Send a self-contained question verbatim,
including comparisons. Do not paraphrase it or generate viewing advice.
Only for an unresolved reference whose antecedent is explicit in the supplied context, return
reference_edit={"mention":"exact referring span in the current question","referent":"exact noun or event phrase from context","question":"complete question stem with that span replaced"}.
Replace only the referring span. Keep all other words, punctuation, negations, time relations and
format instructions verbatim. Do not guess, use answer choices, or supply the answer. If no edit is
needed set reference_edit to null. For ambiguous references use clarify.
Example with prior focus "the parked bicycle" and a new question "Where is it?":
"reference_edit":{"mention":"it","referent":"the parked bicycle","question":"Where is the parked bicycle?"}.
Apply this in the language of the question. For coordinate_array also put the
standalone visual task, without the caller's serialization format, in array_contract.question.
"""


def reference_question(original, edit, sources):
    """Accept exactly a grounded substitution in the stem. Preserve caller options byte-for-byte."""
    if not isinstance(edit, dict):
        return original
    stem, labels = choice_parts(original)
    mention, ref, question = (edit.get(k) for k in ("mention", "referent", "question"))
    if not all(isinstance(x, str) and x.strip() for x in (mention, ref, question)):
        return original
    referring = r"\b(?:it|its|he|him|his|she|her|they|them|their|this|that|these|those|former|latter|one|there|then|next)\b|\u5b83|\u4ed6|\u5979|\u8fd9|\u90a3|\u524d\u8005|\u540e\u8005|\u4e0a\u8ff0|\u521a\u624d|\u524d\u9762|\u968f\u540e|\u63a5\u4e0b\u6765"
    if not re.search(referring, mention, re.I):
        return original
    if stem.count(mention) != 1 or len(ref) > 150 or "\n" in ref:
        return original
    before, _, after = stem.partition(mention)
    if not any(ref.casefold() in s.casefold() for s in (*sources, before)):
        return original
    if question != before + ref + after or question == stem:
        return original
    return original.replace(stem, question, 1) if labels else question


# Recognize labeled alternatives at line starts or inline after whitespace.
OPTION = re.compile(r"(?:^|(?<=\s))[\uff08(]?([A-H\uff21-\uff28])[\uff09).\u3001\uff0e:\uff1a]\s*", re.M)
HAN = re.compile(r"[\u3400-\u9fff]")


def choice_parts(text):
    matches = list(OPTION.finditer(text))
    if len(matches) < 2 or matches[0][1] not in ("A", "\uff21") or matches[1][1] not in ("B", "\uff22"):
        return text, ()
    return text[: matches[0].start()].strip(), tuple(unicodedata.normalize("NFKC", m[1]) for m in matches)


def seconds_range(text):
    # Only consume a single, self-contained numeric interval with second units.
    # Other numeric scopes remain with the planner. On outage we fail closed.
    stem, _ = choice_parts(text)
    number = r"(\d+(?:\.\d+)?)"
    unit = r"(?:seconds?\b|secs?\b|s\b|\u79d2\u949f?)"
    join = r"\s*(?:to\b|through\b|and\b|[-–—~]|[\u81f3\u5230\u548c]\s*\u7b2c?)\s*"
    patterns = (
        rf"\b(?:seconds?|secs?)\s+{number}{join}{number}(?!\d|[.:]\d)",
        rf"(?<![\d.:]){number}\s*(?:{unit})?{join}{number}\s*{unit}",
    )
    spans = [m for pattern in patterns for m in re.finditer(pattern, stem, re.I)]
    if len(spans) == 1:
        m = spans[0]
        prefix = stem[: m.start()].strip()
        # Bind a viewing restriction, not the duration or timestamp of an answer.
        scope_prefix = r"(?:only (?:inspect|watch|view|use|consider|look at)|between|from|during|\u53ea\u770b|\u4ec5\u770b|\u4ec5\u67e5\u770b|\u53ea\u67e5\u770b|\u4ece|\u5728)(?:\s+(?:the|video|clip|segment|interval|between|from))*[\uff1a:\s\u7b2c]*$"
        if (prefix and not re.search(scope_prefix, prefix, re.I)) or re.search(
            r"minutes?|hours?|\u5206\u949f|\u5c0f\u65f6", stem, re.I
        ):
            return None
        return float(m[1]), float(m[2])
    return None


def check_answer(question, result):
    if result.status != "ok":
        return True
    _, labels = choice_parts(question)
    answer = result.text.strip()
    if labels and re.search(
        r"(?:letter|\u5b57\u6bcd)\s*(?:only|\u5373\u53ef)|(?:only|\u53ea)[^\n.\u3002]{0,24}(?:letter|\u5b57\u6bcd)|reply with (?:one|a single) letter",
        question,
        re.I,
    ):
        return answer.upper() in labels
    integer_format = (
        r"(?:return|reply|answer|output|give|respond)(?:\s+with)?\s+(?:only\s+)?"
        r"(?:a\s+|one\s+)?(?:single\s+)?(?:integer|digit|whole number)\b|"
        r"(?:\u53ea|\u4ec5)(?:\u9700)?(?:\u5199|\u8fd4\u56de|\u8f93\u51fa|\u56de\u7b54)(?:\u4e00\u4e2a|\u5355\u4e2a)?(?:\u6574\u6570|\u6570\u5b57)"
    )
    if re.search(integer_format, question, re.I):
        if not re.fullmatch(r"[+-]?[0-9]+", answer):
            return False
        if result.task == "offline_count_v1":
            if answer.startswith("-") or len(answer) > 12:
                return False
            result.fields["count"] = int(answer)
    return True


def prepare(question, instruction, history):
    cue = instruction.strip()
    if not cue or len(cue) > 420 or "\n" in cue:
        return question, False
    stem, labels = choice_parts(question)
    parts = OPTION.split(question)[2::2] if labels else ()
    if cue.casefold().strip(" .?\uff1f\u3002") == stem.casefold().strip(" .?\uff1f\u3002"):
        return question, False
    if labels and bool(HAN.search(stem)) != bool(HAN.search(cue)):
        return question, False
    context = "\n".join([stem, *(value for turn in history for value in turn)])
    if set(re.findall(r"\d+(?:[.:]\d+)*", cue)) - set(re.findall(r"\d+(?:[.:]\d+)*", context)):
        return question, False
    for tail in parts:
        option = tail.strip().splitlines()
        if option and option[0].casefold() in cue.casefold():
            return question, False
    label = "\u89c2\u5bdf\u8981\u6c42" if re.search(r"[\u3400-\u9fff]", stem) else "Viewing instruction"
    return f"{label}: {cue}\n\n{question}", True
