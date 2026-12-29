import os
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import app.webui.server as server
from app.cutter import highlight_cutter_pointbased as cutter
from app.export.fcpxml_exporter import build_fcpxml_combined
from app.scoring import conversation_segmenter as cs
from app.scoring.transcriber import TranscriptSegment


class TopicMarkerTest(unittest.TestCase):
    def test_topic_title_becomes_marker_and_quotes_are_escaped(self):
        clips = [
            {"start": 1.0, "end": 5.0, "label": 'Clip 001 - "Zitat" & Co', "topic_marker": 'Thema "A" <b>'},
            {"start": 8.0, "end": 9.0, "label": "Clip 002"},
        ]
        xml = build_fcpxml_combined(
            sources=[{"video_path": "v.mp4", "clips": clips, "source_duration_sec": 60.0, "top_marker_indices": set()}],
            fps_num=25, fps_den=1, width=1920, height=1080, project_name="p")
        import xml.etree.ElementTree as ET
        root = ET.fromstring(xml.split("\n", 2)[2])  # DOCTYPE-Zeile entfernen
        clip_nodes = root.findall(".//asset-clip")
        self.assertEqual(clip_nodes[0].get("name"), 'Clip 001 - "Zitat" & Co')
        self.assertEqual([m.get("value") for m in clip_nodes[0].findall("marker")], ['Thema "A" <b>'])
        self.assertEqual(clip_nodes[1].findall("marker"), [])


class EstimateTest(unittest.TestCase):
    def test_estimate_uses_jump_cuts_over_selected_sentences_only(self):
        segs = [TranscriptSegment(0, 3, "a"), TranscriptSegment(8, 11, "b"), TranscriptSegment(20, 23, "c")]
        block = {"start": 0, "end": 23, "segments": segs}
        cfg = SimpleNamespace(ignore_audio=True, conversation_cut_gap_sec=1.0, conversation_pad_sec=0.0)
        result = cs.estimate_selection([block], {0: [0, 1]}, None, None, set(), cfg, 100.0)
        self.assertEqual(result, {"seconds": 6.0, "clips": 2})
        self.assertEqual(cs.estimate_selection([block], {0: []}, None, None, set(), cfg, 100.0),
                         {"seconds": 0.0, "clips": 0})


class LogRouterTest(unittest.TestCase):
    def test_overlapping_captures_do_not_mix_their_logs(self):
        import io
        import sys
        outer = io.StringIO()
        original = sys.stdout
        sys.stdout = outer
        try:
            buffers = {name: io.StringIO() for name in ("a", "b")}
            ready = threading.Barrier(2)

            def work(name):
                cutter._begin_log_capture(buffers[name])
                try:
                    ready.wait(5)
                    print(f"zeile-{name}")
                    time.sleep(0.05)
                finally:
                    cutter._end_log_capture()

            threads = [threading.Thread(target=work, args=(n,)) for n in buffers]
            [t.start() for t in threads]
            [t.join() for t in threads]
            restored = sys.stdout
        finally:
            sys.stdout = original
        self.assertEqual(buffers["a"].getvalue(), "zeile-a\n")
        self.assertEqual(buffers["b"].getvalue(), "zeile-b\n")
        self.assertIs(restored, outer)  # nach der letzten Erfassung ist das urspruengliche stdout wieder gesetzt
        self.assertIn("zeile-a", outer.getvalue())


class PipelinedResultsTest(unittest.TestCase):
    def setUp(self):
        self.core = server.Core()
        self.events = []
        self.core._push = lambda event, data=None: self.events.append((event, data))

    def test_next_analysis_starts_while_previous_waits_in_dialog_and_dialogs_stay_ordered(self):
        started, dialog_order = [], []
        dialog_gate = threading.Event()

        def analyze(i, video, release, cancel):
            started.append(i)
            review = self.core._conversation_review_for(cancel, i, 3, release)

            def answer_in_thread():
                # simuliert den Browser: antwortet erst, wenn der Dialog des Videos offen ist
                for _ in range(200):
                    slot = self.core._conv_review
                    if slot and slot["items"]["position"]["index"] == i + 1:
                        dialog_order.append(i)
                        if i == 0:
                            dialog_gate.wait(5)
                        self.core.submit_conversation_review({"0": [0]})
                        return
                    time.sleep(0.02)

            threading.Thread(target=answer_in_thread, daemon=True).start()
            selection = review({"video": video, "topics": []}, {})
            return (video, selection)

        cancel = threading.Event()
        results = []
        gen = self.core._pipelined_results(["a", "b", "c"], analyze, cancel)

        def consume():
            for idx, outcome in gen:
                results.append((idx, outcome))

        consumer = threading.Thread(target=consume, daemon=True)
        consumer.start()
        deadline = time.time() + 5
        # Video 2 und 3 laufen an, waehrend Dialog 1 noch offen ist
        while (len(started) < 3 or not dialog_order) and time.time() < deadline:
            time.sleep(0.02)
        try:
            self.assertEqual(started, [0, 1, 2])
            self.assertEqual(dialog_order, [0])
        finally:
            dialog_gate.set()
        consumer.join(10)

        self.assertEqual(dialog_order, [0, 1, 2])
        self.assertEqual([r[0] for r in results], [0, 1, 2])

    def test_error_in_first_video_is_raised_and_stops_the_rest(self):
        started = []

        def analyze(i, video, release, cancel):
            started.append(i)
            if i == 0:
                raise ValueError("kaputt")
            return i

        with self.assertRaises(ValueError):
            list(self.core._pipelined_results(["a", "b", "c"], analyze, threading.Event()))
        time.sleep(0.2)
        self.assertEqual(started, [0])


class ReexportTest(unittest.TestCase):
    def test_reexport_reuses_last_export_parameters_and_forces_the_dialog(self):
        core = server.Core()
        self.assertFalse(core.reexport_last()["ok"])  # noch kein Export mit Gespraechsmodus

        with tempfile.TemporaryDirectory() as tmp:
            video = os.path.join(tmp, "v.mkv")
            Path(video).write_bytes(b"x")
            core.last_export = {"videos": [video], "stems": ["timeline - v"], "event_classes": ["Kill"],
                                "combine": False, "game": core.current_game}
            calls = []
            with mock.patch.object(core, "_require_model", return_value=None), \
                    mock.patch.object(core, "_fcpxml_worker", side_effect=lambda *a: calls.append(a)):
                self.assertTrue(core.reexport_last()["ok"])
                time.sleep(0.2)

            videos, _cancel, stems, event_classes, combine, force_review = calls[0]
            self.assertEqual((videos, stems, event_classes, combine, force_review),
                             ([video], ["timeline - v"], ["Kill"], False, True))
            self.assertTrue(core.get_state()["canReexport"])

            core.cancel_event = None
            core.last_export["game"] = "anderes Spiel"
            self.assertIn("anderes Spiel", core.reexport_last()["error"])


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg nicht installiert")
class AudioSnippetTest(unittest.TestCase):
    def test_snippet_mixes_all_tracks_is_cached_and_only_served_while_a_review_is_open(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = os.path.join(tmp, "two.mkv")
            subprocess.run(["ffmpeg", "-hide_banner", "-v", "error", "-y", "-f", "lavfi", "-i", "color=size=64x64:rate=5:duration=4",
                            "-f", "lavfi", "-i", "sine=frequency=300:duration=4", "-f", "lavfi", "-i", "sine=frequency=900:duration=4",
                            "-map", "0:v", "-map", "1:a", "-map", "2:a", video], check=True)
            core = server.Core()
            with mock.patch.object(server, "SNIPPET_DIR", Path(tmp) / "snips"):
                self.assertIsNone(core.conversation_audio_snippet(0, 2))  # kein Dialog offen -> kein Zugriff

                core._conv_review = {"tools": {"video_path": video}, "items": {}, "event": threading.Event(), "result": None}
                path = core.conversation_audio_snippet(0.5, 2.5)
                self.assertTrue(path.is_file() and path.stat().st_size > 10000)
                mtime = path.stat().st_mtime_ns
                self.assertEqual(core.conversation_audio_snippet(0.5, 2.5), path)
                self.assertEqual(path.stat().st_mtime_ns, mtime)  # aus dem Cache

                core._conv_review = {"tools": {"video_path": os.path.join(tmp, "fremd.mkv")}, "items": {},
                                     "event": threading.Event(), "result": None}
                self.assertIsNone(core.conversation_audio_snippet(0, 1))


if __name__ == "__main__":
    unittest.main()
