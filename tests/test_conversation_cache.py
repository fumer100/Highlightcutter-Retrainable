import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from app.scoring import conversation_segmenter as cs
from app.scoring.transcriber import TranscriptSegment


def _cfg(**overrides):
    values = dict(llm_provider="ollama", llm_model="m", ollama_base_url="http://x", llm_batch_size=10,
                  ignore_audio=True, conversation_interest_threshold=60.0)
    values.update(overrides)
    return SimpleNamespace(**values)


def _blocks():
    segs = [TranscriptSegment(0, 3, "eins"), TranscriptSegment(3.2, 6, "zwei")]
    return [{"start": 0, "end": 6, "segments": segs, "speech_sec": 5.8}]


class ConversationCacheTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        patcher = mock.patch.object(cs, "_CACHE_DIR", Path(self.tmp.name) / "cache")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.video = Path(self.tmp.name) / "v.mkv"
        self.video.write_bytes(b"video")

    def _score(self, results, cfg=None, blocks=None):
        calls = []

        def fake(payloads, **kwargs):
            calls.append(len(payloads))
            return [dict(r) for r in results]

        with mock.patch.object(cs, "score_windows", side_effect=fake):
            scored, _rows = cs.score_conversation_blocks(blocks or _blocks(), None, None, cfg or _cfg(),
                                                         video_path=str(self.video))
        return scored, calls

    def test_second_run_uses_cache_and_threshold_is_applied_fresh(self):
        result = {"score": 70, "humor_score": 1, "interest_score": 2, "reason": "r", "title": "T"}
        scored, calls = self._score([result])
        self.assertEqual((calls, scored[0]["suggested"]), ([1], True))

        scored, calls = self._score([result], cfg=_cfg(conversation_interest_threshold=80.0))
        self.assertEqual((calls, scored[0]["suggested"], scored[0]["title"]), ([], False, "T"))

    def test_fallback_results_are_not_cached(self):
        failed = {"score": 0, "humor_score": 0, "interest_score": 0, "reason": "x", "fallback": True}
        self._score([failed])
        _scored, calls = self._score([failed])
        self.assertEqual(calls, [1])

    def test_changed_model_or_transcript_invalidates_cache(self):
        result = {"score": 70, "humor_score": 1, "interest_score": 2, "reason": "r", "title": "T"}
        self._score([result])
        self.assertEqual(self._score([result], cfg=_cfg(llm_model="other"))[1], [1])

        changed = _blocks()
        changed[0]["segments"][0].text = "anderer Text"
        self.assertEqual(self._score([result], blocks=changed)[1], [1])


class SavedSelectionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        patcher = mock.patch.object(cs, "_CACHE_DIR", Path(self.tmp.name) / "cache")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.video = Path(self.tmp.name) / "v.mkv"
        self.video.write_bytes(b"video")

    def test_selection_roundtrip_and_invalidation_by_changed_blocks(self):
        blocks = _blocks()
        self.assertIsNone(cs.load_saved_selection(str(self.video), blocks))

        cs.save_selection(str(self.video), blocks, {0: [1]})
        saved = cs.load_saved_selection(str(self.video), blocks)
        self.assertEqual(saved["selection"], {0: [1]})
        self.assertTrue(saved["saved_at"])

        blocks[0]["segments"][1].text = "neuer Text"
        self.assertIsNone(cs.load_saved_selection(str(self.video), blocks))

    def test_review_items_expose_saved_selection_and_threshold(self):
        blocks = [{**_blocks()[0], "title": "T", "score": 70, "humor_score": 1, "interest_score": 2,
                   "reason": "r", "suggested": True}]
        items = cs.build_review_items(blocks, "v.mkv", saved={"saved_at": "20.12.2026 18:00", "selection": {0: [1]}},
                                      threshold=60.0)
        self.assertEqual(items["saved"], {"saved_at": "20.12.2026 18:00", "selection": {"0": [1]}})
        self.assertEqual(items["threshold"], 60.0)


if __name__ == "__main__":
    unittest.main()
