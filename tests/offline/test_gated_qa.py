import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from ov25_harness.offline import meta_rules, native, reference_point
from ov25_harness.offline.gated import antecedents
from tests.offline.helpers import Models, frame, gated_video_qa, request, visual


class GatedTests(IsolatedAsyncioTestCase):
    async def test_uploaded_still_reaches_ov_with_grounding_prompt(self):
        for task, question, answer, image_bytes in (
            ("point", "Point to the car closest to the designated point in the image.", "[67,683]", frame(0)["png"]),
            (
                "box",
                "\u628a\u6a59\u8272\u5706\u5f62\u7684\u5916\u63a5\u6846\u6807\u51fa\u6765\u3002",
                '{"bbox_2d":[500,150,600,250],"label":"\u6a59\u8272\u5706\u5f62"}',
                b"\xff\xd8\xffjpeg",
            ),
        ):
            with self.subTest(task=task):
                model = Models({"task": "qa", "output": "plain"}, answer=answer)
                plugin = gated_video_qa()
                plugin.key = "test"
                plugin.client_factory = model.subject.client_factory
                still = dict(frame(0), png=image_bytes)
                result = await plugin.run(
                    request(
                        question=question, recording=None, current_frame=None, frames=(still,), asked_at=0, dialogue=()
                    )
                )
                self.assertEqual(result.status, "ok")
                self.assertEqual(result.fields["source_frame_indices"], [0])
                self.assertEqual([planner for planner, _ in model.requests], [False])
                content = model.requests[0][1]["messages"][-1]["content"]
                self.assertEqual([part["type"] for part in content], ["image_url", "text"])
                self.assertEqual(base64.b64decode(content[0]["image_url"]["url"].split(",")[1]), image_bytes)
                if task == "point":
                    expected = (
                        "Use the point already marked in the image as the reference.\n"
                        "Locate the car closest to the reference point."
                    )
                    self.assertEqual(content[1]["text"], expected + "\nReturn [x,y] as a JSON array in 0-1000 units.")
                else:
                    self.assertIn(question, content[1]["text"])
                    self.assertIn("round(1000 * horizontal_pixel / image_width)", content[1]["text"])
                self.assertEqual(result.fields["task_source"], "rule")
                self.assertEqual(result.fields["question_rewrite"], "reference_point" if task == "point" else "direct")

    def test_reference_point_requires_an_existing_mark_used_as_a_reference(self):
        for q in (
            "Point to the dot.",
            "Point to the existing point.",
            "Point to the nearest marked point.",
            "Point to the cyclist behind the car.",
            "Point to the car at the current point in time.",
            "Point to the car closest to the existing point if one is visible.",
            "Point to the object between the previous point and the current point.",
        ):
            with self.subTest(question=q):
                self.assertEqual(reference_point.observation(q), q)

    async def test_reference_point_rewrite_off(self):
        q = "Point to the car closest to the marked point."
        model = Models({}, answer="[20,40]")
        plugin = gated_video_qa()
        plugin.options = plugin.options.model_copy(update={"reference_points": False})
        plugin.client_factory = model.subject.client_factory
        result = await plugin.run(
            request(question=q, recording=None, current_frame=None, frames=(frame(0),), asked_at=0, dialogue=())
        )
        self.assertEqual(result.status, "ok")
        self.assertEqual(len(model.requests), 1)
        self.assertEqual(
            model.requests[0][1]["messages"][-1]["content"][-1]["text"],
            q + "\nReturn [x,y] as a JSON array in 0-1000 units.",
        )
        self.assertEqual(result.fields["question_rewrite"], "direct")

    def test_explicit_contracts_and_ambiguous_questions(self):
        cases = [
            ("Point to the car. Return [x,y] in 0–1000 units.", "normalized"),
            ("\u6846\u51fa\u6240\u6709\u676f\u5b50\u3002", "labeled_many"),
            ("Box both cups.", "labeled_many"),
            ("Point to the car. Return XML.", None),
            ("\u7535\u52a8\u8f66\u5728\u54ea\u91cc\uff1f", None),
            ("Box the car and then count the people.", None),
            ("Which interval is the red cross visible?", "seconds"),
        ]
        for question, output in cases:
            with self.subTest(question=question):
                rule = meta_rules.match(question)
                self.assertEqual(rule.output if rule else None, output)

    def test_point_descriptors_keep_target_and_coordinate_contract(self):
        for question, target in [
            ("Point to the lever used when the lift stops.", "the lever used when the lift stops"),
            ("Click the handle that fits between two rails.", "the handle that fits between two rails"),
            ("Point at the switch that flashes while the motor runs.", "the switch that flashes while the motor runs"),
            (
                "\u70b9\u9009\u505c\u8f66\u4e4b\u540e\u4eae\u8d77\u7684\u706f\u3002",
                "\u505c\u8f66\u4e4b\u540e\u4eae\u8d77\u7684\u706f",
            ),
        ]:
            with self.subTest(question=question):
                rule = meta_rules.match(question)
                self.assertEqual((rule.task, rule.output, rule.target), ("point", "normalized", target))
                self.assertTrue(meta_rules.valid_question(question, question, target, rule.task))
                self.assertFalse(meta_rules.valid_question("Point to the lever.", question, target, rule.task))
        self.assertEqual(meta_rules.match("Click all handles when the light flashes.").output, "normalized_many")
        self.assertIsNone(meta_rules.match("Point to the lever and describe its color."))
        self.assertIsNone(meta_rules.match("Summarize the changes after the gate closes."))

    def test_point_number_belongs_to_the_antecedent(self):
        for target, output in [
            ("where the paths intersect", "normalized"),
            ("where the river and the canal meet", "normalized"),
            ("the places where the path turns", "normalized_many"),
            ("the badge children carried", "normalized"),
            ("the badges children carried", "normalized_many"),
            ("the lever the workers press", "normalized"),
            ("the levers they press", "normalized_many"),
            ("the pedal riders must push", "normalized"),
            ("the children wearing hats", "normalized_many"),
            ("the cart rolling towards the markers", "normalized"),
            ("going forward until reaching the posts", "normalized"),
            ("the trucks heading towards the bridge", "normalized_many"),
            ("the switches used by the operator", "normalized_many"),
        ]:
            with self.subTest(target=target):
                q = "Point to " + target + "."
                rule = meta_rules.match(q)
                self.assertEqual((rule.output, rule.target), (output, target))
        self.assertIsNone(meta_rules.match("Point to where it starts and where it stops."))

    async def test_point_cardinality_end_to_end(self):
        cases = [
            (
                "Point to the buttons on the panel.",
                "[10,20], [30,40], [50,60], [70,80]",
                [[10, 20], [30, 40], [50, 60], [70, 80]],
            ),
            ("Click the front handles of the cabinet.", "[[10,20],[30,40]]", [[10, 20], [30, 40]]),
            ("Click all switches.", "[10,20]", [[10, 20]]),
            ("\u70b9\u51fb\u6240\u6709\u6309\u94ae\u3002", "[]", []),
            (
                "\u70b9\u51fb\u4e09\u76cf\u706f\u3002",
                "[[0.1,0.2],[0.3,0.4],[0.5,0.6]]",
                [[100, 200], [300, 400], [500, 600]],
            ),
            ("Point to the lever between the buttons.", "[11,22]", [11, 22]),
            ("Point to one of the buttons.", "[11,22]", [11, 22]),
            ("Point to the lever.", "[10,20], [30,40]", None),
            ("Point to the buttons.", "[10,20], [30,1001], [50,60]", None),
            ("Point to the buttons.", "[10,20], [30,40] unfinished", None),
        ]
        for question, raw, expected in cases:
            with self.subTest(question=question, raw=raw):
                model = Models({}, answer=raw)
                plugin = gated_video_qa()
                plugin.key, plugin.client_factory = "test", model.subject.client_factory
                result = await plugin.run(
                    request(
                        question=question,
                        recording=None,
                        current_frame=None,
                        frames=(frame(0),),
                        asked_at=0,
                        dialogue=(),
                    )
                )
                self.assertEqual([is_ds for is_ds, _ in model.requests], [False])
                body = model.requests[0][1]
                prompt = body["messages"][-1]["content"][-1]["text"]
                many = result.fields["output_contract"] == "normalized_many"
                self.assertIn("Return [[x1,y1],[x2,y2],...]" if many else "Return [x,y]", prompt)
                if expected is None:
                    self.assertEqual(result.status, "invalid_visual_format")
                    self.assertNotIn("points_1000", result.fields)
                else:
                    self.assertEqual(result.status, "ok")
                    self.assertEqual(json.loads(result.text), expected)
                    self.assertEqual(result.fields["points_1000" if many else "point_1000"], expected)

    async def test_natural_location_uses_semantic_planner(self):
        model = Models(visual("qa"), answer="\u53f3\u4e0b\u65b9")
        plugin = gated_video_qa()
        plugin.key = "test"
        plugin.client_factory = model.subject.client_factory
        result = await plugin.run(
            request(
                question="\u8f66\u5728\u56fe\u4e2d\u4ec0\u4e48\u4f4d\u7f6e\uff1f",
                recording=None,
                frames=(frame(0),),
                asked_at=0,
                dialogue=(),
            )
        )
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.text, "\u53f3\u4e0b\u65b9")
        self.assertIn("Task guidance", model.requests[0][1]["messages"][0]["content"])

    def test_clear_and_opaque_references(self):
        self.assertFalse(antecedents("After the cyclist stops, what color is the next bus?", [])[1])
        h = [("Which square should we discuss?", "The blue square on the right.")]
        self.assertEqual(antecedents("What color was it?", h)[1], ["the right square"])
        self.assertFalse(antecedents("Where is it?", h)[1])
        self.assertFalse(antecedents("What color was it?\n1. Blue\n2. Red", h)[1])
        self.assertFalse(antecedents("What color was it?", [("Why?", "Blue.")])[1])
        self.assertEqual(
            antecedents("What happened immediately after that?", [("Focus on the rider stopping.", "OK")]),
            ("time", ["the rider stopping"]),
        )

    def test_options_and_prescriptive_clues_fail_closed(self):
        from ov25_harness.offline.gated import antecedents

        history = [("Focus on the man celebrating.", "OK")]
        self.assertFalse(antecedents("What happened after that? 1) sit 2) run", history)[1])
        self.assertFalse(
            antecedents("What happened after that?\nA. A man is celebrating loudly\nB. She is seated", history)[1]
        )
        self.assertFalse(
            antecedents("What happened after that?", [("Focus on the correct answer being green.", "OK")])[1]
        )

    async def test_direct_and_resolved_share_frame_budget(self):
        q = "What color was it?\nA. green\nB. yellow\nAnswer with the option letter only."
        for history, calls, used in [((), 1, False), ((("Which square?", "The left square."),), 2, True)]:
            model = Models(
                {
                    "index": 0,
                    "reference_edit": dict(
                        mention="it", referent="the left square", question="What color was the left square?"
                    ),
                },
                answer="A",
            )
            plugin = gated_video_qa()
            plugin.key = "test"
            plugin.client_factory = model.subject.client_factory
            with TemporaryDirectory() as tmp, patch.object(native, "frame_token_bound", AsyncMock(return_value=880)):
                r = request(question=q, dialogue=history, asked_at=100)
                r.recording.path = Path(tmp) / "test.mp4"
                r.recording.path.write_bytes(b"v")
                result = await plugin.run(r)
            self.assertEqual(result.status, "ok")
            self.assertEqual(len(model.requests), calls)
            self.assertEqual(result.fields["prompt_rewritten"], used)
            # In a 12,288-token context, reserving 1,024 for the answer leaves room for 12 x 880.
            self.assertEqual(model.requests[-1][1]["max_tokens"], 1024)
            self.assertEqual(result.fields["video_frame_budget"], 12)
            if used:
                planner = json.loads(model.requests[0][1]["messages"][-1]["content"])
                self.assertEqual(planner["question"], "What color was it?")
                self.assertNotIn("green", str(planner))
            actual = model.requests[-1][1]["messages"][-1]["content"][-1]["text"]
            self.assertEqual(actual, q.replace("was it?", "was the left square?") if used else q)

    async def test_implicit_scope_cannot_expand(self):
        model = Models({"index": None})
        plugin = gated_video_qa()
        plugin.key = "test"
        plugin.client_factory = model.subject.client_factory
        result = await plugin.run(
            request(question="Only watch the interval I specified earlier. What is visible?", dialogue=())
        )
        self.assertEqual(result.status, "clarification")
        self.assertEqual(model.requests, [])

    async def test_provenance_without_answer_or_options(self):
        model = Models(
            {
                "index": 0,
                "reference_edit": dict(
                    mention="that", referent="the cyclist stopping", question="What happens after the cyclist stopping?"
                ),
            }
        )
        plugin = gated_video_qa()
        plugin.key = "test"
        hist = (("Focus on the cyclist stopping.", "a green bus"),)
        async with model.subject.client_factory() as c:
            cue = await plugin.resolve(c, "What happens after that?", "time", ["the cyclist stopping"], hist)
        data = json.loads(model.requests[0][1]["messages"][-1]["content"])
        self.assertIn("explicit focus", data["origins"][0])
        self.assertNotIn("green", str(data))
        self.assertEqual(cue, "What happens after the cyclist stopping?")

    async def test_disallow_free_text_from_resolver(self):
        model = Models({"index": 0, "answer": "blue"})
        plugin = gated_video_qa()
        plugin.key = "test"
        async with model.subject.client_factory() as client:
            self.assertEqual(await plugin.resolve(client, "What color was it?", "subject", ["the right square"]), "")

    async def test_planned_still_sends_only_one_complete_question(self):
        history = (("\u8bf7\u5173\u6ce8\u505c\u5728\u8def\u4e0a\u7684\u6c7d\u8f66\u3002", "\u597d\u7684\u3002"),)
        for q, edit, expected in [
            (
                "\u5b83\u662f\u4ec0\u4e48\u989c\u8272\uff1f",
                dict(
                    mention="\u5b83",
                    referent="\u505c\u5728\u8def\u4e0a\u7684\u6c7d\u8f66",
                    question="\u505c\u5728\u8def\u4e0a\u7684\u6c7d\u8f66\u662f\u4ec0\u4e48\u989c\u8272\uff1f",
                ),
                "\u505c\u5728\u8def\u4e0a\u7684\u6c7d\u8f66\u662f\u4ec0\u4e48\u989c\u8272\uff1f",
            ),
            (
                "\u56fe\u4e2d\u7684\u4eba\u7a7f\u4ec0\u4e48\uff1f",
                None,
                "\u56fe\u4e2d\u7684\u4eba\u7a7f\u4ec0\u4e48\uff1f",
            ),
            (
                "\u5b83\u662f\u4ec0\u4e48\u989c\u8272\uff1f",
                dict(
                    mention="\u5b83",
                    referent="\u84dd\u8272\u8f7f\u8f66",
                    question="\u84dd\u8272\u8f7f\u8f66\u662f\u4ec0\u4e48\u989c\u8272\uff1f",
                ),
                "\u5b83\u662f\u4ec0\u4e48\u989c\u8272\uff1f",
            ),
        ]:
            m = Models(dict(visual("attribute"), instruction="Observe and compare.", reference_edit=edit))
            plugin = gated_video_qa()
            plugin.key, plugin.client_factory = "test", m.subject.client_factory
            result = await plugin.run(
                request(
                    question=q, dialogue=history, frames=(frame(0),), recording=None, current_frame=None, asked_at=0
                )
            )
            self.assertEqual(result.status, "ok")
            messages = m.requests[-1][1]["messages"]
            self.assertEqual(messages[-1]["content"][-1]["text"], expected)
            if q != expected:
                self.assertEqual(len(messages), 1)
