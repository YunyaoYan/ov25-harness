"""Recognize explicit, self-contained visual requests; keep the answer contract in code."""

from dataclasses import dataclass
import re

from . import point_enumeration, rewrite
from .grounding_format import ArrayContract, requested_scale
from .language import ZH

# The named group is kept verbatim, including relational and identifying details.
RULES = (
    ("point", r"(?:please\s+)?(?:point (?:to|at)|click(?: on)?)\s+(?P<target>.+)"),
    (
        "point",
        r"(?:\u8bf7)?(?:\u70b9\u9009|\u70b9\u51fb|\u7528\u4e00\u4e2a\u70b9\u6807\u51fa|\u7528\u70b9\u6807\u51fa)(?P<target>.+)",
    ),
    ("box", r"(?:please\s+)?(?:draw (?:a |the )?bounding box (?:around|for)|draw a box around|box)\s+(?P<target>.+)"),
    ("box", ZH["box_command"]),
    ("box", ZH["box_object"]),
    (
        "box",
        r"(?:\u8bf7)?\u628a(?P<target>.+?)\u7684(?:\u5916\u63a5\u6846|\u8fb9\u754c\u6846|\u5305\u56f4\u6846)\u6807\u51fa\u6765?",
    ),
    ("compare", r"(?:please\s+)?compare\s+(?P<target>.+)"),
    ("compare", r"(?:\u8bf7)?(?:\u6bd4\u8f83|\u5bf9\u6bd4)(?P<target>.+)"),
    ("count", r"(?:please\s+)?how many\s+(?P<target>.+)"),
    ("count", r"(?:\u8bf7)?(?:\u6570\u4e00\u4e0b|\u6570\u4e00\u6570|\u6570\u6570)(?P<target>.+)"),
    (
        "count",
        r"(?:\u753b\u9762|\u89c6\u9891|\u56fe)?(?:\u91cc|\u4e2d)?(?:\u4e00\u5171)?\u6709(?:\u591a\u5c11\u4e2a|\u51e0\u4e2a)(?P<target>.+)",
    ),
    ("attribute", r"what colou?r (?:is|are) (?P<target>.+)"),
    ("attribute", r"(?P<target>.+?)(?:\u662f)?\u4ec0\u4e48\u989c\u8272"),
    ("ocr", r"(?:please\s+)?(?:transcribe|read out)\s+(?P<target>.+)"),
    ("ocr", r"(?:\u8bf7)?(?:\u6284\u5f55|\u9010\u5b57\u8bfb\u51fa|\u9010\u5b57\u8f6c\u5f55)(?P<target>.+)"),
    ("summary", r"(?:please\s+)?(?:summarize|summarise)\s+(?P<target>.+)"),
    ("summary", r"(?:\u8bf7)?(?:\u603b\u7ed3|\u6982\u62ec)(?P<target>.+)"),
    ("time", r"(?:during |for )?which (?:time )?interval (?:does |is )?(?P<target>.+)"),
    ("time", r"\u4ece\u51e0\u79d2\u5230\u51e0\u79d2(?P<target>.+)"),
)
# Numeric examples stay out of rewritten questions. The runtime supplies the actual schema.
STYLE = {
    "time": "Give the start and end of the requested event in seconds, relative to the recording.",
    "point": 'PixMo R035: Where is "five"? Answer by pointing.',
    "box": 'Locate Anything R001: Output the bounding box of "A63".',
    "ocr": "OCR R082: Transcribe all legible text in this image.",
    "count": "S1-01: How many groups of bars are there?",
    "summary": "S3-11: Can you summarize the overarching objective of the activities depicted?",
    "attribute": "Ask directly for the visible attribute of the specified subject.",
}


def binary_question(q):
    return bool(
        re.match(r"^(?:is|are|do|does|did|has|have|was|were|can)\b", q, re.I)
        or re.search(r"\u6709\u6ca1\u6709|\u662f\u5426|\u6709\u65e0|\u5417|\u7591\u4f3c", q)
    )


CONFLICT = re.compile(
    r"[\[\]{}<>\n;\uff1b\uff1f?\u3002]|\.\s+(?=[A-Za-z])|\b(?:return|output|answer|format|xml|json|words only|in words|pixels?|coordinates?|instead|and then|also)\b|\u8f93\u51fa|\u8fd4\u56de|\u53ea\u56de\u7b54|\u7528\u6587\u5b57|\u7528\u65b9\u4f4d\u8bcd|\u7528\u4e2d\u6587|\u50cf\u7d20|\u5750\u6807|\u7136\u540e|\u5e76\u4e14|\u5e76[\u8bf4\u660e\u7ed9\u6807\u6846]|\u4e0d\u8981",
    re.I,
)
TEMPORAL = re.compile(r"\b(?:before|after|while|when)\b|\u4e4b\u524d|\u4e4b\u540e", re.I)
# Quantifiers inside a relative clause describe the target, not how many points to return.
DESCRIPTOR = re.compile(r"\b(?:which|that|who|whose|when|while|before|after|between|with)\b", re.I)
EXTRA_ACTION = re.compile(
    r"\band\s+(?:then\s+)?(?:count|describe|explain|list|return|read|name|point|draw)\b|\u5e76(?:\u6570|\u63cf\u8ff0|\u89e3\u91ca|\u5217\u51fa|\u6307\u51fa|\u8fd4\u56de|\u7ed9\u51fa)",
    re.I,
)
MULTI = re.compile(
    r"\b(?:all|each|every|both|multiple|and|two|three)\b|\u6240\u6709|\u6bcf[\u4e2a\u4e00]|\u5168\u90e8|\u5206\u522b|\u548c|\u4ee5\u53ca|\u4e24[\u4e2a\u8f86\u53ea]",
    re.I,
)


@dataclass(frozen=True)
class Match:
    task: str
    target: str
    output: str
    question: str
    contract: ArrayContract | None = None


ARRAY = re.compile(
    r"(?:[.\u3002!?\uff1f\uff01,\uff0c]\s*|\n+)(?:return|output|\u8fd4\u56de|\u8f93\u51fa)\s*(?:only\s+)?"
    r"(?P<layout>\[\s*(?:x\s*,\s*y|left\s*,\s*top\s*,\s*right\s*,\s*bottom)\s*\])"
    r"\s*(?:(?:as a JSON array |in |in normalized |normalized to )*0\s*(?:[-–—~\uff5e\u81f3\u5230]|to)\s*(?:1000|1)(?: units| coordinates)?|"
    r"[\uff0c,]?\s*(?:\u5f52\u4e00\u5316\u5230|\u5f52\u4e00\u5316\u4e3a)\s*0\s*(?:[-–—~\uff5e\u81f3\u5230]|to)\s*(?:1000|1))\s*$",
    re.I,
)
MANY = re.compile(r"^(?:all|each|every|both|multiple)\b|(?:\u6240\u6709|\u6bcf\u4e2a|\u6bcf\u8f86|\u5168\u90e8)", re.I)

# Look only at the noun phrase being pointed at. A plural landmark in a
# qualifier (e.g. "the handle of the drawers") does not request more points.
POINT_QUALIFIER = re.compile(
    r"\b(?:of|on|in|at|to|from|by|near|next|beside|behind|under|above|below|"
    r"inside|outside|among|between|with|without|against|towards?|onto|into|across|along|through|wearing|holding|closest|nearest|"
    r"used|located|shown|standing|sitting|that|which|who|whose|where|wherever|while|when|before|after)\b",
    re.I,
)
POINT_QUANTITY = re.compile(
    r"\b(?:all|each|every|both|multiple|many|several|these|those|two|three|four|five|"
    r"six|seven|eight|nine|ten|eleven|twelve|dozen)\b",
    re.I,
)
ZH_POINT_QUANTITY = re.compile(
    r"\u6240\u6709|\u5168\u90e8|\u5404\u4e2a|\u6bcf(?:\u4e00)?[\u4e2a\u8f86\u53ea\u5904\u5f20\u76cf\u628a\u4ef6\u9897\u53f0\u4f4d\u6761\u652f\u5757]|\u8fd9\u4e9b|\u90a3\u4e9b|\u591a\u4e2a|\u82e5\u5e72|"
    r"(?:[\u4e24\u4e8c\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341\u767e\u5343]+|[2-9]|[1-9]\d+)[\u4e2a\u8f86\u53ea\u5904\u5f20\u76cf\u628a\u4ef6\u9897\u53f0\u4f4d\u6761\u652f\u5757]"
)

# The complement of "where" denotes a location. An unmarked relative
# clause also modifies its antecedent: "the pedals they press".
POINT_SUBJECT = re.compile(
    r"\s+(?:i|you|he|she|we|they|someone|somebody|anyone|anybody|everyone|everybody)\s+"
    r"|\s+(?:the|a|an|my|your|his|her|our|their)\s+[a-z]+\s+(?=[a-z]+\b)"
)
IRREGULAR_PLURALS = {"people", "children", "men", "women", "feet", "teeth", "mice", "geese"}
# A bare subject can introduce a relative clause without "that". A modal
# marks its predicate unambiguously; an irregular plural can also precede
# a past-tense verb. Keep the antecedent's number in either case.
POINT_BARE_SUBJECT = re.compile(
    r"\s+(?P<subject>[a-z]+)\s+(?P<verb>can|could|may|might|must|shall|should|will|would|[a-z]+ed)\b"
)


def english_point_head(target):
    phrase = target.lower().strip(" .!?\"'")
    if re.match(r"^where(?:ver)?\b", phrase):
        return "where"
    # A movement instruction is a path, not a noun plus a relative subject.
    # A single destination remains single even when the landmark is plural.
    if re.match(
        r"^(?:moving|going|proceeding|travelling|traveling)\s+(?:up|down|left|right|forward|backward|upward|downward)s?\b",
        phrase,
    ):
        return "destination"
    for clause in POINT_BARE_SUBJECT.finditer(phrase):
        prefix = phrase[: clause.start()]
        # "the children used ..." still refers to the children themselves.
        if prefix in {"a", "an", "the"}:
            continue
        if not clause["verb"].endswith("ed") or clause["subject"] in IRREGULAR_PLURALS:
            phrase = prefix
            break
    # A second determiner can introduce a subject only after a nominal
    # antecedent. Avoid treating the object of an initial verb as a subject.
    if not re.match(r"^[a-z]+ing\b", phrase):
        phrase = POINT_SUBJECT.split(phrase, maxsplit=1)[0]
    head = POINT_QUALIFIER.split(phrase, maxsplit=1)[0].strip()
    # In "bikes leaning against ...", the participle starts a modifier.
    if head != phrase and re.search(r"\s+[a-z]+ing$", head):
        head = head.rsplit(None, 1)[0]
    return head


def plural_point_target(target):
    if re.search(r"[\u3400-\u9fff]", target):
        # In Chinese the head follows the possessive particle; an earlier number may count a landmark.
        noun = target.rsplit("\u7684", 1)[-1]
        return bool(
            ZH_POINT_QUANTITY.search(noun)
            or re.match(r"(?:\u6240\u6709|\u5168\u90e8|\u8fd9\u4e9b|\u90a3\u4e9b)", target)
        )
    # "one of the cups" stays singular; "both of the cups" stays plural.
    phrase = english_point_head(target)
    words = re.findall(r"[a-z]+|\d+", phrase)
    if not words:
        return False
    if POINT_QUANTITY.search(phrase) or re.match(r"^(?:the )?(?:[2-9]|[1-9]\d+)\s", phrase):
        return True
    if words[0] in ("one", "a", "an", "this", "that"):
        return False
    noun = words[-1]
    return noun in IRREGULAR_PLURALS or noun.endswith("s") and not noun.endswith(("ss", "us", "is"))


COURTESY = re.compile(r"^(?:(?:could|can|would) you (?:please )?|\u8bf7(?:\u4f60)?\u5e2e\u6211)", re.I)


def point_number(target):
    if point_enumeration.target_is_enumerated(target):
        return "many"
    if re.search(r"[\u3400-\u9fff]", target):
        head = target.rsplit("\u7684", 1)[-1]
        if ZH_POINT_QUANTITY.search(head):
            return "many"
        if re.search(r"\u548c|\u4e0e|\u53ca|\u6216|\u3001", head):
            return None
        return "one"
    target = target.lower()
    if re.match(r"^where(?:ver)?\b", target):
        return None if re.search(r"\b(?:and|or)\s+where(?:ver)?\b", target) else "one"
    if re.match(r"^(?:one|any one) of\b", target):
        return "one"
    if re.match(r"^(?:all|each|every|both|several|multiple)\b", target):
        return "many"
    if re.match(r"^(?:what|whatever|whoever|which)\b", target):
        return None
    head = english_point_head(target)
    # A coordinated noun phrase can name two targets, or one alternative.
    # Conjunctions inside a known modifier do not change the head's number.
    if re.search(r"\band (?:the|an?|this|that)\b", target):
        if re.fullmatch(r"(?:the |an? |this |that )?[\w-]+ and (?:the|an?|this|that) [\w-]+", target):
            return "many"
        return None
    if re.search(r"\b(?:and|or|either)\b", head):
        return None
    return "many" if plural_point_target(target) else "one"


def point_request(question):
    stem = COURTESY.sub("", question.strip().rstrip(".\u3002?!\uff1f\uff01")).strip()
    layout = ARRAY.search(stem)
    if layout:
        stem = stem[: layout.start()].strip()
    # Comparisons and movement descriptions can contain "instead of" and "and then".
    # Keep custom output requests and genuinely compound tasks with the shared planner.
    check = re.sub(r"\binstead of\b|\band then(?=\s+(?:up|down|left|right|forward|backward)\b)", " ", stem, flags=re.I)
    if CONFLICT.search(check) or EXTRA_ACTION.search(stem):
        return None
    patterns = RULES[:2]
    if point_enumeration.observation(stem):
        # Only newly recognized exhaustive Chinese commands get an extra point route.
        patterns = (
            *patterns,
            ("point", point_enumeration.ZH_BA.pattern),
            ("point", point_enumeration.ZH_ACTION.pattern + r"(?P<target>.+)"),
        )
    for task, pattern in patterns:
        match = re.fullmatch(pattern, stem, re.I)
        if not match:
            continue
        target = match["target"]
        if layout:
            if re.sub(r"\s+", "", layout["layout"]).lower() != "[x,y]":
                return None
            contract = ArrayContract(stem, "xy", False, "[]", requested_scale(layout[0]))
            return Match(task, target, "normalized", stem, contract)
        number = "one" if re.match(r"^(?:\u8bf7)?\u7528\u4e00\u4e2a\u70b9\u6807\u51fa", stem) else point_number(target)
        output = {"one": "normalized", "many": "normalized_many", None: "undecided"}[number]
        return Match(task, target, output, question)
    return None


def joint_box_targets(target):
    """A conjunction can join two objects, two modifiers or two landmarks."""
    if re.search(ZH["box_targets"], target):
        return not re.search(ZH["landmark"], target) and not re.search(r"\u76f8\u95f4|\u4e4b\u95f4", target)
    return bool(
        re.search(r"\band\s+(?:the|an?|this|that)\s+", target, re.I)
        and not DESCRIPTOR.search(target)
        and not point_enumeration.EN_HEAD_END.search(target)
    )


def match(question):
    point = point_request(question)
    if point is not None:
        return point if point.output != "undecided" else None
    stem = question.strip().rstrip(".\u3002?!\uff1f\uff01").strip()
    contract = ARRAY.search(stem)
    if contract:
        stem = stem[: contract.start()].strip()
    if CONFLICT.search(stem):
        return None
    # Courtesy prefixes do not change the requested capability.
    stem = re.sub(r"^(?:(?:could|can|would) you (?:please )?|\u8bf7(?:\u4f60)?\u5e2e\u6211)", "", stem, flags=re.I)
    for task, pattern in RULES[2:]:
        m = re.fullmatch(pattern, stem, re.I)
        if m:
            target = m["target"].strip()
            if not target:
                return None
            if TEMPORAL.search(stem):
                return None
            output = {"box": "labeled_one", "time": "seconds"}.get(task, "plain")
            if task == "box":
                if EXTRA_ACTION.search(target):
                    return None
                if MANY.search(target) or joint_box_targets(target):
                    output = "labeled_many"
                elif MULTI.search(target):
                    return None
            if contract:
                expected = "point" if re.sub(r"\s+", "", contract["layout"]).lower() == "[x,y]" else "box"
                if expected != task or output in ("labeled_many", "normalized_many"):
                    return None
                output = "normalized"
            array = None
            if contract:
                array = ArrayContract(
                    stem, "xy" if task == "point" else "xyxy", False, "[]", requested_scale(contract[0])
                )
            return Match(task, target, output, stem if contract else question, array)
    return None


def valid_question(value, original, target, task):
    return (
        isinstance(value, str)
        and 0 < len(value) <= max(180, len(original) * 2)
        and target.casefold() in value.casefold()
        and bool(rewrite.HAN.search(original)) == bool(rewrite.HAN.search(value))
        and re.findall(r"\d+", value) == re.findall(r"\d+", original)
        and not CONFLICT.search(value.strip().rstrip(".\u3002?!\uff1f\uff01"))
        and (task == "point" or not TEMPORAL.search(value))
        and (task != "point" or not EXTRA_ACTION.search(value))
    )
