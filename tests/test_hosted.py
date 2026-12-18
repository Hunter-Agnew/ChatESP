"""Exercise the installed SDK against an in-memory HTTP transport."""

import importlib.util
import json
import unittest

from chatesp.models import hosted


@unittest.skipUnless(importlib.util.find_spec("openai"), "hosted extra required")
class Hosted(unittest.TestCase):
    def test_request(self):
        import httpx
        from openai import OpenAI

        def respond(request):
            self.assertEqual(request.url.path, "/v1/responses")
            self.assertEqual(
                json.loads(request.content),
                {
                    "model": "example",
                    "input": "Question",
                    "store": False,
                    "max_output_tokens": 350,
                },
            )
            return httpx.Response(
                200,
                json={
                    "id": "resp_example",
                    "object": "response",
                    "created_at": 0,
                    "model": "example",
                    "status": "completed",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_example",
                            "role": "assistant",
                            "status": "completed",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": "Answer",
                                    "annotations": [],
                                }
                            ],
                        }
                    ],
                },
            )

        with OpenAI(
            api_key="placeholder",
            base_url="https://example.invalid/v1",
            http_client=httpx.Client(transport=httpx.MockTransport(respond)),
        ) as client:
            self.assertEqual(hosted("Question", "example", client), "Answer")
