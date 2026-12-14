"""Conservative evidence that a point request explicitly enumerates its target instances."""

import re

from .language import ZH

EN_CUE = (
    "Point once inside each distinct matching instance. Multiple visible parts of the same "
    "instance count as one. Check for missed instances and duplicate points before answering."
)
ZH_CUE = ZH["enumerate_points"]

INTERIOR_CUE = "Place the point well inside the visible part of each target, away from its edges, gaps and background."
DIRECTION_CUE = (
    "Infer the direction in which the subject is traveling. Point to a visible spot "
    "just ahead of it along that path, in the surrounding scene outside the subject itself."
)
MOTION_TARGET = re.compile(
    r"\s*(?:please\s+)?(?:point (?:to|at)|click on)\s+"
    r"(?:(?:the\s+)?direction in which\b.+\b(?:moving|traveling|travelling|going|driving|walking)"
    r"|(?:the\s+)?[^.?!]+?['’]s direction of (?:movement|travel|motion))\s*[.?!]?\s*",
    re.I,
)
RELATIVE_DIRECTION = re.compile(r"\b(?:concerning|relative to|according to)\b", re.I)


def requests_motion_direction(question):
    return bool(MOTION_TARGET.fullmatch(question) and not RELATIVE_DIRECTION.search(question))


EN_ACTION = re.compile(r"^(?:(?:could|can|would) you\s+)?(?:please\s+)?(?:point (?:to|at)|click(?: on)?)\s+", re.I)
# A quantified possessor or label is not necessarily the object to point at.
EN_POSSESSOR = re.compile(r"(?:\w's|\w’s|s['’])(?=\s|$)", re.I)
EN_HEAD_END = re.compile(
    r"\b(?:with|beside|near|behind|above|below|that|which|who|where|wearing|holding|chasing)\b", re.I
)
EN_DETERMINER = re.compile(
    r"^(?:all|each|every(?: single)?)\s+(?!other(?:s)?\b|at\b|but\b|day\s+long\b|the\s+way\b)(?:(?:of\s+)?the\s+)?(?=[\w\"'])",
    re.I,
)
ZH_ACTION = re.compile(ZH["point_command"])
# Include the final quantifier in the target span: it scopes over the object immediately before the point verb.
ZH_BA = re.compile(ZH["point_object"])
SCENE = re.compile(ZH["scene"])
ZH_DETERMINER = re.compile(ZH["determiner"])
# If the quantified noun is followed by a relational complement, it may be the landmark.
ZH_LANDMARK = re.compile(ZH["landmark"])
ZH_MODIFIER = re.compile(ZH["modifier"])
HAN = re.compile(r"[\u3400-\u9fff]")


def target_is_enumerated(target):
    phrase = target.strip().rstrip(".\u3002!?\uff01\uff1f").strip()
    if not HAN.search(phrase):
        head = EN_HEAD_END.split(phrase, maxsplit=1)[0]
        return bool(EN_DETERMINER.match(phrase) and not EN_POSSESSOR.search(head))
    phrase = SCENE.sub("", phrase, count=1)
    if phrase.endswith("\u90fd") and len(phrase) > 1:
        return True
    # A scene/landmark may precede a separately quantified head ("each cup on the table").
    _, sep, head = phrase.rpartition("\u7684")
    if sep and ZH_DETERMINER.match(head):
        phrase = head
    determiner = ZH_DETERMINER.match(phrase)
    if not determiner:
        return False
    nominal = phrase[determiner.end() :]
    if not nominal or ZH_LANDMARK.search(nominal):
        return False
    modifier, sep, head = nominal.rpartition("\u7684")
    return not sep or bool(head and ZH_MODIFIER.fullmatch(modifier))


def observation(question):
    stem = question.strip().rstrip(".\u3002!?\uff01\uff1f").strip()
    # Formatting instructions or a second sentence cannot introduce a target quantifier.
    stem = re.split(r"[\u3002\uff01\uff1f!?;\uff1b\n]|\.\s+", stem, maxsplit=1)[0].strip()
    ba = ZH_BA.fullmatch(stem)
    if ba:
        target = ba["target"]
    else:
        action = EN_ACTION.match(stem) or ZH_ACTION.match(stem)
        if not action:
            return ""
        target = stem[action.end() :]
    if not target_is_enumerated(target):
        return ""
    return ZH_CUE if HAN.search(stem[:1]) else EN_CUE
