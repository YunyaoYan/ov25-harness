"""Rewrite English point requests that use an existing image mark as a spatial reference."""

import re

ACTION = re.compile(r"^(?:please\s+)?(?:point (?:to|at)|click on)\s+", re.I)
MARK = re.compile(
    r"\b(?:the\s+)?(?:existing|previous|current|designated|marked|given|reference) "
    r"(?:point|dot|marker)\b(?: (?:in|on) the image)?",
    re.I,
)
RELATION = re.compile(
    r"\b(?:of|from|above|below|beneath|under|over|beside|behind|near|nearest|closest|closer|next to|opposed to|"
    r"indicated by|relative to|around|toward|towards|moving)\b",
    re.I,
)
MARK_ACTION = re.compile(r"^\s+(?:indicates?|directs?|is (?:on|directed)|refers?)\b", re.I)
EXCLUSION = re.compile(
    r"\b(?:ignore|disregard|without|imaginary|hypothetical|suppose|assuming|if|labelled|labeled|"
    r"reads?|spells?|named|called|in time|point of view|in the video timeline)\b",
    re.I,
)

MARK_AS_TARGET = re.compile(r"(?:(?:the|a|an) +)?(?:nearest|closest|next|furthest|farthest)", re.I)


def observation(question):
    action = ACTION.match(question)
    if not action:
        return question
    target = question[action.end() :]
    marks = list(MARK.finditer(target))
    if len(marks) != 1 or EXCLUSION.search(target):
        return question
    mark = marks[0]
    before, after = target[: mark.start()], target[mark.end() :]
    if not before.strip() or MARK_AS_TARGET.fullmatch(before.strip()):
        return question
    if not (RELATION.search(before) or MARK_ACTION.match(after)):
        return question
    return (
        "Use the point already marked in the image as the reference.\nLocate " + before + "the reference point" + after
    )
