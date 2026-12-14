"""Check which point requests receive the two default visual instructions."""

from types import SimpleNamespace
import unittest

from ov25_harness.offline import point_enumeration
from ov25_harness.offline.core import Plan, visual_prompt


class DefaultPointPrompts(unittest.TestCase):
    def prompt(self, text, output, task="point"):
        return visual_prompt(SimpleNamespace(question=text), Plan("vision", task=task, output=output), ())

    def test_movement_direction_and_object_are_distinct(self):
        positive = "Point to the direction in which the cyclist is moving."
        cue = point_enumeration.DIRECTION_CUE
        self.assertEqual(
            self.prompt(positive, "normalized").splitlines(),
            [positive, cue, "Return [x,y] as a JSON array in 0-1000 units."],
        )
        for other in ("Point to the cyclist who is moving.", "Point to the direction relative to the cyclist."):
            self.assertNotIn(cue, self.prompt(other, "normalized"))

    def test_explicit_enumeration_preserves_format_and_order(self):
        q = "Point to each red cup."
        self.assertEqual(
            self.prompt(q, "normalized_many").splitlines(),
            [
                q,
                point_enumeration.EN_CUE,
                point_enumeration.INTERIOR_CUE,
                "Return [[x1,y1],[x2,y2],...] in 0-1000 units.",
            ],
        )
        for other in ("Point to the people facing each other.", "Point to the cup near each plate."):
            self.assertNotIn(point_enumeration.INTERIOR_CUE, self.prompt(other, "normalized_many"))
        self.assertNotIn(point_enumeration.INTERIOR_CUE, self.prompt(q, "normalized", task="box"))
