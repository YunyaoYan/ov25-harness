"""Remove only the user's negative output-format instruction before visual inference."""

import asyncio
import json
import re
import time

import httpx

from .core import rewrite

FORMAT = r"(?:JSON(?:[- ]?LD)?|XML|YAML|Markdown|\u8868\u683c|\u5217\u8868|tables?|lists?)"
PLAIN = re.compile(
    r"(?:\u81ea\u7136\u8bed\u8a00|\u7eaf\u6587\u672c|\u666e\u901a\u6587\u5b57|[\u7528\u4ee5]\u6587\u5b57(?:\u76f4\u63a5)?(?:\u63cf\u8ff0|\u56de\u7b54|\u8bf4\u660e)|plain text|in (?:plain |ordinary )?words|natural language|in prose)",
    re.I,
)
# Recognize output-only spans. DeepSeek decides whether the span actually
# instructs the viewer (it could instead be quoted text or a scene detail).
NEGATIVE = re.compile(
    rf"(?:(?:\u8bf7)?(?:\u4e0d\u8981|\u4e0d\u7528|\u65e0\u9700|\u65e0\u987b|\u907f\u514d|\u522b|\u7981\u6b62|\u4e0d\u9700\u8981|\u4e0d\u5fc5|\u4e0d)(?:\u518d)?(?:\u7528|\u4ee5)?(?:\u4f7f\u7528|\u91c7\u7528|\u8f93\u51fa|\u8fd4\u56de|\u751f\u6210|\u7ed9\u6211|\u7ed9\u51fa|\u5199\u6210|\u8f6c\u6362\u6210|\u63d0\u4f9b)?\s*"
    rf"(?:\u4ee5|\u6210|\u4e3a)?\s*{FORMAT}(?:\s*(?:\u7684)?(?:\u683c\u5f0f|\u5f62\u5f0f|\u5bf9\u8c61|\u6570\u7ec4))?(?:\u6765)?(?:\u8fdb\u884c)?(?:\u56de\u7b54|\u4f5c\u7b54|\u8f93\u51fa|\u8fd4\u56de|\u5448\u73b0)?"
    rf"|\b(?:please\s+)?(?:do not|don't|don’t|never|avoid|without|no|not)\s+"
    rf"(?:(?:use|using|return|returning|output|outputting|respond|responding|answer|answering|format|formatting)\s+)?"
    rf"(?:(?:the (?:answer|response)\s+)?(?:as|in)\s+)?(?:an?\s+)?{FORMAT}\b(?:\s+(?:format|objects?|arrays?))?)",
    re.I,
)
EDGE = " \t\n\r,;:\uff0c\uff1b\uff1a\u3002.!\uff01"
GUIDANCE = """Choose any candidate phrases that tell the viewer to omit an output format.
Return {"remove":[indices],"explicit_prose":true or false}. A selected deletion by itself
disables automatic output templates. explicit_prose independently indicates that the user asks
for prose (e.g. in one sentence). Example: "\u8bf7\u4e0d\u7528 JSON\uff0c\u6bcf\u4e24\u79d2\u63cf\u8ff0\u4e00\u6b21" with candidate
"\u8bf7\u4e0d\u7528 JSON" -> {"remove":[0],"explicit_prose":false}. "Does the sign say 'no JSON'?"
-> {"remove":[],"explicit_prose":false}. Preserve literal text to identify, choices, language,
time intervals, input format, conditional instructions and all positive output requirements.
Never supply an answer."""


def without_spans(question, selected):
    for match in reversed(selected):
        a, b = match.span()
        # Remove an adjacent separator only at a clause boundary. Do not strip
        # punctuation inside a remaining instruction or change answer choices.
        if not question[:a].strip(EDGE) or question[:a].rstrip()[-1:] in ",;:\uff0c\uff1b\uff1a\u3002.!\uff01":
            while b < len(question) and question[b] in EDGE:
                b += 1
        elif not question[b:].strip(EDGE):
            while a and question[a - 1] in " ,;\uff0c\uff1b":
                a -= 1
            b = len(question)
        question = question[:a] + question[b:]
    return question.strip()


async def clean(plugin, client, request):
    question = request.question
    stem, _ = rewrite.choice_parts(question)
    matches = list(NEGATIVE.finditer(stem))
    if not matches and not PLAIN.search(stem):
        return None
    # choice_parts strips outer whitespace; map all offsets to the original.
    matches = [m for m in NEGATIVE.finditer(question, question.index(stem), question.index(stem) + len(stem))]
    if plugin.key is not None:
        payload = dict(
            model=plugin.planner_model,
            temperature=0,
            max_tokens=150,
            thinking={"type": "disabled"},
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": GUIDANCE},
                {
                    "role": "user",
                    "content": json.dumps(
                        dict(question=question, candidates=[m[0] for m in matches]), ensure_ascii=False
                    ),
                },
            ],
        )
        try:
            async with asyncio.timeout(min(4, max(0, (request.deadline - time.monotonic()) * 0.3))):
                raw = await plugin.ask_planner(client, payload)
            data = json.loads(raw)
            ids = data["remove"]
            if (
                isinstance(ids, list)
                and all(type(i) is int and 0 <= i < len(matches) for i in ids)
                and type(data["explicit_prose"]) is bool
            ):
                if not ids and not (data["explicit_prose"] and PLAIN.search(stem)):
                    return None
                cleaned = without_spans(question, [matches[i] for i in sorted(set(ids))])
                return (cleaned, "deepseek") if cleaned.strip(EDGE) else None
        except (httpx.HTTPError, TimeoutError, ValueError, KeyError, TypeError, IndexError):
            pass
    # On planner outage handle an unambiguous standalone directive, e.g.
    # "No JSON, describe ...". Ambiguous or quoted occurrences keep normal routing.
    if len(matches) == 1 and len(re.findall(FORMAT, question, re.I)) == 1:
        (m,) = matches
        prefix, suffix = question[: m.start()].strip(), question[m.end() :].strip()
        if (
            not prefix
            and suffix[:1] in EDGE
            and suffix
            or not suffix.strip(EDGE)
            and prefix[-1:] in ",;\uff0c\uff1b\u3002.!\uff01"
            and prefix
        ):
            cleaned = without_spans(question, [m])
            if cleaned.strip(EDGE):
                return cleaned, "format_clause"
    return None
