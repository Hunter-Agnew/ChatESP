import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from chatesp import data, models
from chatesp.__main__ import DEMO
from chatesp.retrieval import Index


class Core(unittest.TestCase):
    def setUp(self):
        _, self.rows = data.load(DEMO)

    def test_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad"
            for sample in (
                "[]",
                "null",
                "[{}]",
                '[{"instruction":"q","input":"","output":" "}]',
            ):
                path.write_text(sample)
                with self.assertRaises(ValueError):
                    data.load(path)

    def test_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            import json

            path = Path(tmp) / "data"
            path.write_text(json.dumps(self.rows * 2))
            self.assertEqual(data.load(path), (16, self.rows))

    def test_split(self):
        rows = self.rows + [
            dict(r, instruction=r["instruction"].upper(), output="alternate")
            for r in self.rows
        ]
        a, b = data.split(rows)
        self.assertTrue(a and b)
        self.assertFalse(set(map(data.group, a)) & set(map(data.group, b)))
        self.assertEqual(a + b, data.split(rows)[0] + data.split(rows)[1])
        self.assertCountEqual(b, data.split(rows[::-1])[1])

    def test_single_group(self):
        with self.assertRaises(ValueError):
            data.split(self.rows[:1])

    def test_retrieval(self):
        index = Index(self.rows)
        self.assertIsNone(index.find("xyzzy"))
        for term, i in [
            ("NoC", 0),
            ("accelerator speedup", 1),
            ("dma", 3),
            ("backpressure", 5),
        ]:
            self.assertEqual(index.find(term), self.rows[i])

    def test_answer_mask(self):
        tok = Mock()
        tok.apply_chat_template.side_effect = [[1, 2], [1, 2, 3, 4]] * 2
        self.assertEqual(models.encode(tok, self.rows[0])["labels"], [-100, -100, 3, 4])
        self.assertIsNone(models.encode(tok, self.rows[0], 3))

    def test_prefix_guard(self):
        tok = Mock()
        tok.apply_chat_template.side_effect = [[1, 2], [1, 3, 4]]
        with self.assertRaises(ValueError):
            models.encode(tok, self.rows[0])

    def test_hosted_contract(self):
        client = Mock()
        client.responses.create.return_value.output_text = "result"
        self.assertEqual(models.hosted("q", "m", client), "result")
        client.responses.create.assert_called_once_with(
            model="m", input="q", store=False, max_output_tokens=350
        )

    def test_token_overlap(self):
        from chatesp.retrieval import evaluate, overlap

        self.assertEqual(overlap("DMA dma", "dma transfer"), 0.5)
        self.assertEqual(evaluate([self.rows[0]], [self.rows[3]])["retrieved"], 0)

    def test_demo_benchmark(self):
        from chatesp.benchmark import benchmark

        result = benchmark(DEMO)
        self.assertEqual(result["total"], 14)
        self.assertGreaterEqual(result["passed"], 13)
        for case in result["checks"]:
            if case["expected"] is None:
                self.assertIsNone(case["actual"])
