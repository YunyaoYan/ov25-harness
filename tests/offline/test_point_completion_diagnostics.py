"""Keep incomplete multi-point replies unscored and expose their actual finish reason."""

from types import SimpleNamespace
from unittest import TestCase

import httpx

from ov25_harness.offline.core import Plan, visual_response


class PointCompletionDiagnosticsTests(TestCase):
    def test_incomplete_list_preserves_server_exit_reason(self):
        for finish, tokens, text, status, error in (
            ("length", 1024, "[[10,20],", "invalid_visual_format", "output_token_limit"),
            ("stop", 12, "[[10,20],", "invalid_visual_format", "invalid_json"),
            ("stop", 16, "[10,20], [300,250]", "ok", None),
            ("stop", 2, "[]", "ok", None),
        ):
            with self.subTest(finish=finish, text=text):
                response = httpx.Response(
                    200,
                    request=httpx.Request("POST", "http://ov.test"),
                    json={
                        "choices": [{"finish_reason": finish, "message": {"content": text}}],
                        "usage": {"completion_tokens": tokens},
                    },
                )
                result = visual_response(
                    SimpleNamespace(question="Point to the targets."),
                    Plan("vision", task="point", output="normalized_many"),
                    response,
                    [],
                )
                self.assertEqual(result.status, status)
                self.assertEqual(result.fields.get("visual_format_error"), error)
                self.assertEqual(result.fields["ov_finish_reason"], finish)
                self.assertEqual(result.fields["ov_completion_tokens"], tokens)
