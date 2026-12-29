import unittest
from types import SimpleNamespace

import numpy as np

from app.scoring.conversation_segmenter import build_conversation_blocks, shape_block_spans
from app.scoring.transcriber import TranscriptSegment


def _cfg(**overrides):
    values = dict(
        conversation_topic_gap_sec=6.0,
        conversation_max_block_sec=90.0,
        conversation_min_speech_sec=4.0,
        conversation_cut_gap_sec=1.0,
        conversation_pad_sec=0.25,
        conversation_loud_gap_percentile=90.0,
        conversation_loud_gap_ratio=0.3,
        ignore_audio=True,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _seg(start, end):
    return TranscriptSegment(start, end, "text")


class BuildBlocksTest(unittest.TestCase):
    def test_long_pause_starts_new_block_and_short_blocks_are_dropped(self):
        transcript = [_seg(0, 3), _seg(3.5, 6), _seg(20, 21), _seg(40, 45)]
        blocks = build_conversation_blocks(transcript, _cfg())
        self.assertEqual([(b["start"], b["end"]) for b in blocks], [(0, 6), (40, 45)])

    def test_long_block_is_split_at_largest_internal_pause(self):
        transcript = [_seg(0, 20), _seg(21, 40), _seg(42.5, 60), _seg(61, 80), _seg(81, 100)]
        blocks = build_conversation_blocks(transcript, _cfg(conversation_max_block_sec=60.0))
        self.assertEqual([(b["start"], b["end"]) for b in blocks], [(0, 40), (42.5, 100)])


class ShapeSpansTest(unittest.TestCase):
    def _block(self, segments):
        return {"start": segments[0].start, "end": segments[-1].end, "segments": segments}

    def test_silent_gap_is_cut_but_short_pause_is_kept(self):
        block = self._block([_seg(0, 3), _seg(3.4, 6), _seg(10, 14)])
        spans = shape_block_spans(block, None, None, set(), _cfg(), 100.0)
        self.assertEqual(spans, [(0.0, 6.25), (9.75, 14.25)])

    def test_pause_between_words_inside_one_segment_is_cut(self):
        seg = TranscriptSegment(0, 10, "text", [(0, 2), (2.1, 4), (6, 8), (8.1, 10)])
        block = self._block([seg])
        spans = shape_block_spans(block, None, None, set(), _cfg(conversation_pad_sec=0.12), 100.0)
        self.assertEqual(spans, [(0.0, 4.12), (5.88, 10.12)])

    def test_gap_with_yolo_event_is_kept(self):
        block = self._block([_seg(0, 3), _seg(10, 14)])
        spans = shape_block_spans(block, None, None, {6.0}, _cfg(), 100.0)
        self.assertEqual(spans, [(0.0, 14.25)])

    def test_loud_gap_without_speech_is_kept(self):
        times = np.arange(0, 20, 0.05)
        rms = np.full(len(times), 0.01)
        rms[(times >= 4) & (times <= 9)] = 1.0  # Lachen ohne Text
        block = self._block([_seg(0, 3), _seg(10, 14)])
        spans = shape_block_spans(block, rms, times, set(), _cfg(ignore_audio=False), 100.0)
        self.assertEqual(spans, [(0.0, 14.25)])


class ConversationLogTest(unittest.TestCase):
    def test_log_lists_range_title_and_score(self):
        from app.scoring.conversation_segmenter import format_conversation_log

        text = format_conversation_log([
            {"start": 210, "end": 270, "title": "Untergang BF6: KI macht alles kaputt", "score": 72,
             "humor_score": 10, "interest_score": 80, "reason": "Diskussion", "kept": True},
            {"start": 3700, "end": 3760, "title": "Smalltalk", "score": 15,
             "humor_score": 0, "interest_score": 5, "reason": "Fuellstoff", "kept": False},
        ])
        self.assertIn("03:30 - 04:30  |  Untergang BF6: KI macht alles kaputt  |  Score 72  [BEHALTEN]", text)
        self.assertIn("1:01:40 - 1:02:40  |  Smalltalk  |  Score 15  [verworfen]", text)


class SelectionTest(unittest.TestCase):
    def _blocks(self):
        segs = [_seg(0, 3), _seg(3.2, 6), _seg(6.2, 9), _seg(9.2, 12)]
        base = {"start": 0, "end": 12, "segments": segs, "title": "T", "score": 70, "humor_score": 1,
                "interest_score": 2, "reason": "r"}
        return [{**base, "suggested": True}, {**base, "suggested": False}]

    def _rows(self):
        return [{"kept": False}, {"kept": False}]

    def test_without_dialog_the_suggestion_is_used(self):
        from app.scoring.conversation_segmenter import apply_selection

        rows = self._rows()
        result = apply_selection(self._blocks(), None, rows)
        self.assertEqual([b["selected"] for b in result], [[0, 1, 2, 3]])
        self.assertEqual([r["kept"] for r in rows], [True, False])

    def test_user_selection_overrides_suggestion(self):
        from app.scoring.conversation_segmenter import apply_selection

        rows = self._rows()
        result = apply_selection(self._blocks(), {0: [], 1: [2, 1, 99]}, rows)
        self.assertEqual([b["selected"] for b in result], [[1, 2]])
        self.assertEqual([(r["kept"], r["sentences_selected"]) for r in rows], [(False, 0), (True, 2)])

    def test_deselected_sentence_stays_out_even_with_yolo_event_in_its_gap(self):
        from app.scoring.conversation_segmenter import shape_selected_spans

        block = {**self._blocks()[0], "selected": [0, 2, 3]}
        spans = shape_selected_spans(block, None, None, {4.0, 7.0}, _cfg(conversation_pad_sec=0.0), 100.0)
        self.assertEqual(spans, [(0.0, 3.0), (6.2, 12.0)])

    def test_review_items_are_json_ready(self):
        import json
        from app.scoring.conversation_segmenter import build_review_items

        items = build_review_items(self._blocks(), "v.mkv")
        json.dumps(items)
        self.assertEqual(items["topics"][0]["sentences"][1],
                         {"id": 1, "start": 3.2, "end": 6.0, "text": "text", "events": []})
        self.assertFalse(items["has_events"])


    def test_review_items_carry_yolo_events_and_coverage(self):
        from app.scoring.conversation_segmenter import build_review_items, group_events

        events = group_events({1.0: {"kill"}, 1.3: {"kill"}, 4.0: {"kill", "hit"}, 10.0: {"hit"}}, 0.5)
        self.assertEqual(events, [(1.0, "kill"), (4.0, "hit"), (4.0, "kill"), (10.0, "hit")])

        items = build_review_items(self._blocks(), "v.mkv", events, [{"start": 3.5, "end": 4.5}])
        sentences = items["topics"][0]["sentences"]
        self.assertEqual(sentences[0]["events"], [{"t": 1.0, "c": "kill", "covered": False}])
        self.assertEqual([(e["c"], e["covered"]) for e in sentences[1]["events"]], [("hit", True), ("kill", True)])
        self.assertTrue(items["has_events"])


class MergeRecordsTest(unittest.TestCase):
    def test_same_kind_keeps_jump_cut_but_action_absorbs_adjacent_talk(self):
        from app.cutter.highlight_cutter_pointbased import merge_segment_records

        def rec(seg, kind):
            return {"seg": seg, "origin": kind, "score_info": None, "kinds": {kind}, "conv_info": None}

        merged = merge_segment_records(
            [rec((0, 5), "conversation"), rec((5.5, 9), "conversation"),
             rec((9.5, 12), "action"), rec((12.5, 15), "conversation")],
            merge_gap_sec=1.0,
        )
        self.assertEqual([r["seg"] for r in merged], [(0, 5), (5.5, 15)])
        self.assertEqual(merged[1]["kinds"], {"conversation", "action"})


if __name__ == "__main__":
    unittest.main()
