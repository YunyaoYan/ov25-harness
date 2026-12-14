"""The labeled XYXY / point JSON family used in Locate Anything VQA."""

from dataclasses import dataclass
from decimal import Decimal
import json
import re

BOX_INTEGER_SCALE = (
    "Use integer coordinates: x = round(1000 * horizontal_pixel / image_width), "
    "y = round(1000 * vertical_pixel / image_height)."
)


def labeled_prompt(task, output):
    if task == "box":
        example = '{"bbox_2d":[125,250,625,750],"label":"example"}'
        if output == "labeled_many":
            form = f"Return one entry per matching target as a JSON list, for example [{example}]."
            absent = "If absent, return []."
        else:
            form = f"Return the target as JSON, for example {example}."
            absent = 'If absent, return {"bbox_2d":null}.'
        return (
            f"{BOX_INTEGER_SCALE} {form} Order: [left,top,right,bottom], origin top left. "
            f"Use the observed coordinates and target name. {absent}"
        )
    key, order = "point_2d", "[x,y]"
    form = '{"' + key + '":' + order + ',"label":"target name"}'
    if output == "labeled_many":
        absence = "Use an empty list if the requested target is absent."
        answer = f"Return a JSON list, one entry per visible match: [{form}]."
    else:
        absence = f"If the target is absent, set {key} to null and omit label."
        answer = f"Return the matching target as {form}."
    return f"{absence} {answer} Coordinates are integers normalized to 0-1000, origin top left."


def training_prompt(task, many, question):
    # Locate Anything json_bbox2d user turns include a concrete serialization example.
    key = "bbox_2d" if task == "box" else "point_2d"
    example = {key: [147, 243, 454, 438] if task == "box" else [147, 243], "label": "example"}
    form = json.dumps([example] if many else example, ensure_ascii=False)
    missing = (
        "\u5339\u914d\u5217\u8868\u53ef\u4e3a\u7a7a"
        if many
        else "\u6ca1\u6709\u5339\u914d\u65f6\u5750\u6807\u5b57\u6bb5\u53ef\u4e3a null"
    )
    if re.search(r"[\u3400-\u9fff]", question):
        order = "\u5de6\u3001\u4e0a\u3001\u53f3\u3001\u4e0b" if task == "box" else "x\u3001y"
        count = "\u6bcf\u4e2a\u5339\u914d\u76ee\u6807\u5404\u4e00\u9879\u3002" if many else ""
        return (
            f"{missing}\u3002\u8bf7\u6309 {form} \u8fd9\u6837\u7684\u683c\u5f0f\u8f93\u51fa\u3002\u5750\u6807\u987a\u5e8f\u4e3a{order}\uff0c\u4ee5\u5de6\u4e0a\u89d2\u4e3a\u539f\u70b9\uff0c"
            f"\u6309\u56fe\u50cf\u5bbd\u9ad8\u5f52\u4e00\u5316\u5230 0-1000\uff0c\u53d6\u6574\u6570\u3002{count}\u586b\u5199\u56fe\u4e2d\u76ee\u6807\u7684\u5b9e\u9645\u5750\u6807\u53ca\u540d\u79f0\u3002"
        )
    order = "left, top, right, bottom" if task == "box" else "x, y"
    count = " Include one entry per match." if many else ""
    missing = "The list may be empty." if many else "The coordinate field may be null for an absent target."
    return (
        f"{missing} Use the format {form}, ordered {order}, integer coordinates from 0 to 1000 "
        f"normalized by image width and height from the top left.{count} Fill in the observed target position and name."
    )


# The visual prompt always requests a 0–1000 frame of reference. Infer one
# scale per response; endpoints alone carry no information about a unit change.
def canonical_vectors(vectors, task):
    for v in vectors:
        if (
            not isinstance(v, list)
            or len(v) != (4 if task == "box" else 2)
            or not all(type(n) in (float, int) and 0 <= n <= 1000 for n in v)
        ):
            raise ValueError("invalid normalized coordinates")
        if task == "box" and (v[0] >= v[2] or v[1] >= v[3]):
            raise ValueError("box must have positive area")
    fractional = any(any(0 < n < 1 for n in v) and max(v) <= 1 for v in vectors)
    if fractional and any(max(v) > 1 for v in vectors):
        raise ValueError("inconsistent coordinate scales across detections")
    if fractional:

        def to_thousand(n):
            result = Decimal(str(n)) * 1000
            return int(result) if result == result.to_integral_value() else float(result)

        return [[to_thousand(n) for n in v] for v in vectors]
    return vectors


SCALE_RANGE = re.compile(r"(?<![\d.])0\s*(?:[-–—~\uff5e\u81f3\u5230,\uff0c]|to|\.\.)\s*(1000|1)(?![\d.]|\.\d)", re.I)


def requested_scale(question):
    scales = {int(m[1]) for m in SCALE_RANGE.finditer(question.rstrip(".\u3002"))}
    return scales.pop() if len(scales) == 1 else None


def point_items(text):
    """Read any number of points, allowing OV's comma-separated pairs."""
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        if exc.msg != "Extra data" or not text.lstrip().startswith("["):
            raise
        value = json.loads("[" + text + "]")
    if isinstance(value, dict):
        return [value]
    if not isinstance(value, list):
        raise ValueError("expected a list of points")
    if value and type(value[0]) in (int, float):
        return [value]
    return value


def read_labeled(text, task, output, *, array_only=False):
    many = output in ("labeled_many", "normalized_many")
    value = point_items(text) if many and task == "point" and array_only else json.loads(text)
    key = "bbox_2d" if task == "box" else "point_2d"
    if not many and value == {key: None}:
        return value, {"grounding_matches": []}
    if many and not isinstance(value, list):
        raise ValueError("expected an array of matches")
    matches = value if many else [value]
    if array_only and not many and value in (None, []):
        return value, {"grounding_matches": []}
    entries = []
    for match in matches:
        if array_only and isinstance(match, list):
            match = {key: match}
        if not isinstance(match, dict):
            raise ValueError("invalid detection")
        label = match.get("label")
        if not array_only and (not isinstance(label, str) or not label.strip()):
            raise ValueError("missing target label")
        entries.append({key: match.get(key)})
        if isinstance(label, str) and label.strip():
            entries[-1]["label"] = label
    vectors = canonical_vectors([entry[key] for entry in entries], task)
    if not array_only:
        vectors = [[round(n) for n in v] for v in vectors]
        if task == "box" and any(x1 == x2 or y1 == y2 for x1, y1, x2, y2 in vectors):
            raise ValueError("box collapsed after rounding")
    for entry, vector in zip(entries, vectors, strict=True):
        entry[key] = vector
    matches = entries
    fields = {"grounding_matches": matches}
    if not many:
        fields[task + "_1000"] = matches[0][key]
    return (matches if many else matches[0]), fields


@dataclass(frozen=True)
class ArrayContract:
    question: str
    order: str
    many: bool
    empty: str
    scale: int = 1000

    @classmethod
    def from_plan(cls, data, task, original=""):
        if not isinstance(data, dict):
            raise ValueError("missing grounding contract")
        question, order = data.get("question"), data.get("order")
        many, empty = data.get("many"), data.get("empty", "[]")
        orders = ("xy",) if task == "point" else ("xyxy", "yxyx", "xywh", "cxcywh")
        if (
            not isinstance(question, str)
            or not question.strip()
            or order not in orders
            or type(many) is not bool
            or empty not in ("[]", "null")
        ):
            raise ValueError("invalid grounding contract")
        scale = requested_scale(original) or data.get("scale", 1000)
        if type(scale) is not int or scale not in (1, 1000):
            raise ValueError("unsupported coordinate scale")
        return cls(question.strip(), order, many, empty, scale)

    def expected(self, matches):
        if not matches:
            return json.loads(self.empty)
        vectors = []
        for match in matches:
            if self.order == "xy":
                vector = match["point_2d"]
            else:
                x, y, right, bottom = match["bbox_2d"]
                w, h = right - x, bottom - y
                layouts = {
                    "xyxy": [x, y, right, bottom],
                    "yxyx": [y, x, bottom, right],
                    "xywh": [x, y, w, h],
                    "cxcywh": [x + w / 2, y + h / 2, w, h],
                }
                vector = layouts[self.order]
            if self.scale == 1:
                vector = [float(Decimal(str(n)) / 1000) for n in vector]
            vectors.append(vector)
        return vectors if self.many else vectors[0]


def same_array(value, expected):
    if isinstance(expected, list):
        return (
            isinstance(value, list)
            and len(value) == len(expected)
            and all(same_array(v, e) for v, e in zip(value, expected, strict=True))
        )
    if expected is None:
        return value is None
    return type(value) in (float, int) and value == expected
