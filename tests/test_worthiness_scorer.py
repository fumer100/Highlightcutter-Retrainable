import json
import sys
import types
import unittest
from unittest import mock

from app.scoring import worthiness_scorer as ws


class ChunkByBudgetTest(unittest.TestCase):
    def test_batches_are_limited_by_item_count_and_by_text_size(self):
        small = [{"t": "x"} for _ in range(25)]
        self.assertEqual([len(c) for _, c in ws._chunk_by_budget(small, 10)], [10, 10, 5])

        big = [{"t": "x" * 2000} for _ in range(7)]
        chunks = list(ws._chunk_by_budget(big, 10, max_chars=6000))
        self.assertEqual([len(c) for _, c in chunks], [2, 2, 2, 1])
        self.assertEqual([offset for offset, _ in chunks], [0, 2, 4, 6])

    def test_oversized_single_item_still_forms_its_own_batch(self):
        items = [{"t": "x" * 9000}, {"t": "y"}]
        self.assertEqual([len(c) for _, c in ws._chunk_by_budget(items, 10, max_chars=6000)], [1, 1])


class MissingResultRetryTest(unittest.TestCase):
    def test_entries_missing_from_a_batch_are_asked_again_individually(self):
        class FakeClient:
            def __init__(self, *a, **k):
                self.chat = types.SimpleNamespace(completions=self)

            def create(self, messages, **kwargs):
                windows = json.loads(messages[1]["content"])["windows"]
                results = [] if len(windows) > 1 else [
                    {"index": 0, "score": 77, "humor_score": 1, "interest_score": 2, "title": "T", "reason": "r"}]
                content = json.dumps({"results": results})
                message = types.SimpleNamespace(content=content)
                return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])

        payloads = [{"transcript": "a"}, {"transcript": "b"}, {"transcript": "c"}]
        with mock.patch.dict(sys.modules, {"openai": types.SimpleNamespace(OpenAI=FakeClient)}), \
                mock.patch.object(ws, "_ollama_reachable", return_value=True):
            results = ws.score_windows(payloads, "m", fallback_score=0.0)

        self.assertEqual([r["score"] for r in results], [77, 77, 77])
        self.assertTrue(all("missing" not in r for r in results))


if __name__ == "__main__":
    unittest.main()
