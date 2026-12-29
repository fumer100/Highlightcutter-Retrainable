import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from app.export.fcpxml_exporter import build_fcpxml
from app.learning.features import compute_clip_features
from app.learning.feedback import FeedbackError, import_edited_timeline, load_latest_edits, pick_run
from app.learning.matcher import match_edit_to_run
from app.learning.resolve_import import FcpxmlImportError, parse_edited_timeline, parse_time
from app.learning.run_record import build_run_record, load_run_records, save_run_record


def _source(video_path, spans, duration=200.0):
    return {
        "video_path": str(video_path),
        "clips": [{"start": s, "end": e, "label": f"Clip {i + 1:03d}"} for i, (s, e) in enumerate(spans)],
        "analysis": {"intro_metadata": [{"features": {"event_classes": ["kill"]}, "score": 1.0} for _ in spans]},
        "fps_num": 30, "fps_den": 1, "source_duration_sec": duration,
    }


def _run(video_path, spans, game="Test Game", name="timeline - a", now=None):
    return build_run_record(game, name, "x.fcpxml", [_source(video_path, spans)],
                            now=now or datetime(2026, 1, 1, 12, 0, 0))


def _edited_xml(assets, body):
    """assets: [(id, path, start_seconds)], body: Spine-Inhalt."""
    resources = "".join(
        f'<asset id="{i}" name="{Path(p).name}" src="{Path(p).resolve().as_uri()}" start="{start}s" duration="500s"/>'
        for i, p, start in assets)
    return ('<?xml version="1.0" encoding="UTF-8"?><!DOCTYPE fcpxml><fcpxml version="1.9">'
            f'<resources>{resources}</resources><library><event name="e"><project name="fertig">'
            f'<sequence><spine>{body}</spine></sequence></project></event></library></fcpxml>')


def _ac(ref, start, dur, offset=0, name="c", extra=""):
    return (f'<asset-clip ref="{ref}" name="{name}" offset="{offset}s" start="{start}s" duration="{dur}s">'
            f'{extra}</asset-clip>')


class FeaturesTest(unittest.TestCase):
    def test_features_use_tail_events_speech_and_gaps(self):
        times = np.arange(0, 60, 0.5)
        rms = np.where((times >= 20) & (times < 24), 1.0, 0.1)
        transcript = [SimpleNamespace(start=20.0, end=23.0)]
        detections = {10.0: {"kill"}, 11.0: {"kill", "assist"}, 21.0: {"kill"}}
        feats = compute_clip_features([(9.0, 20.0), (30.0, 40.0)], 60.0, detections, rms, times, transcript)

        first = feats[0]
        self.assertEqual(first["event_classes"], ["assist", "kill"])
        self.assertEqual(first["event_count"], 2)
        self.assertEqual(first["tail_event_classes"], ["kill"])
        self.assertAlmostEqual(first["tail_speech_sec"], 3.0)
        self.assertGreater(first["tail_loud_ratio"], 0.5)
        self.assertIsNone(first["gap_prev_sec"])
        self.assertEqual(first["gap_next_sec"], 10.0)
        self.assertEqual(feats[1]["gap_prev_sec"], 10.0)

    def test_missing_sources_are_none_not_zero(self):
        times = np.arange(0, 20, 0.5)
        feats = compute_clip_features([(2.0, 5.0)], 20.0, {}, np.zeros(len(times)), times, [])
        self.assertIsNone(feats[0]["tail_speech_sec"])
        self.assertIsNone(feats[0]["tail_loud_ratio"])


class ParseTimelineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.video = Path(self.tmp.name) / "a.mp4"
        self.video.write_bytes(b"")

    def _parse(self, xml):
        path = Path(self.tmp.name) / "edit.fcpxml"
        path.write_text(xml, encoding="utf-8")
        return parse_edited_timeline(str(path))

    def test_parse_time(self):
        self.assertEqual(float(parse_time("300/30s")), 10.0)
        self.assertEqual(float(parse_time("2.5s")), 2.5)
        self.assertEqual(parse_time(None), 0)

    def test_reads_own_export(self):
        xml = build_fcpxml(str(self.video), [{"start": 10.0, "end": 14.5, "label": "Clip 001"}],
                           30, 1, 1920, 1080, 100.0, "t", set())
        parsed = self._parse(xml)
        clip = parsed["clips"][0]
        self.assertAlmostEqual(clip["src_start"], 10.0, places=2)
        self.assertAlmostEqual(clip["src_end"], 14.5, places=2)
        self.assertEqual(Path(clip["path"]).resolve(), self.video.resolve())

    def test_resolve_style_clip_with_timecode_offset(self):
        body = ('<clip name="x" offset="0s" start="3610s" duration="5s">'
                '<video ref="r2" offset="3610s" start="3610s" duration="5s"/>'
                '<audio ref="r2" lane="-1" offset="3610s" start="3610s" duration="5s"/></clip>')
        parsed = self._parse(_edited_xml([("r2", self.video, 3600)], body))
        self.assertEqual(len(parsed["clips"]), 1)
        self.assertAlmostEqual(parsed["clips"][0]["src_start"], 10.0)
        self.assertAlmostEqual(parsed["clips"][0]["src_end"], 15.0)

    def test_retimed_and_connected_clips_are_not_used(self):
        retimed = _ac("r2", 5, 4, extra='<timeMap><timept time="0s" value="0s"/></timeMap>')
        connected = '<asset-clip ref="r2" lane="1" offset="0s" start="0s" duration="3s"/>'
        parsed = self._parse(_edited_xml([("r2", self.video, 0)], retimed + connected + _ac("r2", 20, 2, offset=4)))
        self.assertEqual([round(c["src_start"]) for c in parsed["clips"]], [20])
        self.assertEqual(parsed["retimed"], 1)

    def test_invalid_file_raises(self):
        with self.assertRaises(FcpxmlImportError):
            self._parse("<nope")


class MatcherTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.video = Path(self.tmp.name) / "a.mp4"
        self.video.write_bytes(b"")
        self.spans = [(10, 15), (30, 35), (50, 55), (70, 80), (100, 105), (106, 110)]
        self.run = _run(self.video, self.spans)

    def _edit(self, ranges):
        path = Path(self.tmp.name) / "edit.fcpxml"
        body = "".join(_ac("r2", s, e - s, offset=i * 10) for i, (s, e) in enumerate(ranges))
        path.write_text(_edited_xml([("r2", self.video, 0)], body), encoding="utf-8")
        return parse_edited_timeline(str(path))

    def test_each_status_is_detected(self):
        edit = self._edit([
            (10, 15),          # unveraendert
            (30, 39),          # Ende +4
            (70, 72), (76, 80),  # gesplittet, 4 s entfernt
            (99, 111),         # Clip 5 und 6 verbunden
            (150, 156),        # ergaenzt
        ])
        report = match_edit_to_run(self.run, edit)
        by_nr = {c["clip_nr"]: c for c in report["clips"]}

        self.assertEqual(by_nr[1]["status"], "kept")
        self.assertEqual(by_nr[2]["status"], "adjusted")
        self.assertAlmostEqual(by_nr[2]["end_delta"], 4.0)
        self.assertAlmostEqual(by_nr[2]["start_delta"], 0.0)
        self.assertEqual(by_nr[3]["status"], "deleted")
        self.assertEqual(by_nr[4]["status"], "split")
        self.assertEqual(by_nr[4]["gaps_removed"], [[72.0, 76.0]])
        self.assertEqual((by_nr[5]["status"], by_nr[6]["status"]), ("merged", "merged"))
        self.assertAlmostEqual(by_nr[5]["start_delta"], -1.0)
        self.assertIsNone(by_nr[5]["end_delta"])
        self.assertAlmostEqual(by_nr[6]["end_delta"], 1.0)
        self.assertEqual(by_nr[5]["merged_with"], [by_nr[6]["id"]])
        self.assertEqual([(a["start"], a["end"]) for a in report["added"]], [(150.0, 156.0)])
        self.assertEqual(report["summary"]["deleted"], 1)

    def test_frame_rounding_counts_as_unchanged(self):
        report = match_edit_to_run(self.run, self._edit([(10.03, 14.97)]))
        self.assertEqual(report["clips"][0]["status"], "kept")

    def test_blade_cut_without_removal_stays_one_clip(self):
        report = match_edit_to_run(self.run, self._edit([(10, 12), (12, 15)]))
        self.assertEqual(report["clips"][0]["status"], "kept")

    def test_video_missing_in_edit_is_not_counted_as_deleted(self):
        other = Path(self.tmp.name) / "b.mp4"
        other.write_bytes(b"")
        run = build_run_record("Test Game", "t", "x.fcpxml",
                               [_source(self.video, [(10, 15)]), _source(other, [(10, 15), (30, 35)])],
                               now=datetime(2026, 1, 1))
        report = match_edit_to_run(run, self._edit([(10, 15)]))
        self.assertEqual(report["videos_not_in_edit"], ["b.mp4"])
        self.assertEqual(report["summary"]["exported_clips"], 1)
        self.assertEqual(report["summary"]["deleted"], 0)

    def test_extra_content_like_intro_meme_and_generator_does_not_affect_matching(self):
        intro = Path(self.tmp.name) / "intro.mp4"
        meme = Path(self.tmp.name) / "meme.mp4"
        intro.write_bytes(b"")
        meme.write_bytes(b"")
        path = Path(self.tmp.name) / "edit.fcpxml"
        body = (_ac("r3", 0, 8, name="Intro")
                + _ac("r2", 10, 5, offset=8) + _ac("r4", 0, 3, offset=13, name="Meme")
                + '<video ref="r9" name="Farbflaeche" offset="16s" duration="2s"/>'
                + _ac("r2", 30, 5, offset=18))
        xml = _edited_xml([("r2", self.video, 0), ("r3", intro, 0), ("r4", meme, 0)], body)
        path.write_text(xml.replace("</resources>", '<effect id="r9" name="Solid Color"/></resources>'),
                        encoding="utf-8")
        report = match_edit_to_run(self.run, parse_edited_timeline(str(path)))

        statuses = {c["clip_nr"]: c["status"] for c in report["clips"]}
        self.assertEqual((statuses[1], statuses[2], statuses[3]), ("kept", "kept", "deleted"))
        self.assertEqual(report["added"], [])
        self.assertEqual(report["skipped"]["foreign"], 2)
        self.assertEqual(report["skipped"]["generators"], 1)
        self.assertEqual(report["skipped"]["unsupported"], [])

    def test_same_filename_matches_after_video_was_moved(self):
        moved = Path(self.tmp.name) / "sub"
        moved.mkdir()
        (moved / "a.mp4").write_bytes(b"")
        path = Path(self.tmp.name) / "edit.fcpxml"
        path.write_text(_edited_xml([("r2", moved / "a.mp4", 0)], _ac("r2", 10, 5)), encoding="utf-8")
        report = match_edit_to_run(self.run, parse_edited_timeline(str(path)))
        self.assertEqual(report["clips"][0]["status"], "kept")


class FeedbackImportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "feedback"
        self.video = Path(self.tmp.name) / "a.mp4"
        self.video.write_bytes(b"")
        self.edit_path = Path(self.tmp.name) / "edit.fcpxml"
        self.edit_path.write_text(
            _edited_xml([("r2", self.video, 0)], _ac("r2", 10, 6)), encoding="utf-8")

    def _save(self, spans, now, video=None):
        run = _run(video or self.video, spans, now=now)
        save_run_record(run, self.root)
        return run

    def test_run_snapshot_roundtrip_has_stable_ids_and_features(self):
        run = self._save([(10, 15), (30, 35)], datetime(2026, 1, 1, 10))
        loaded = load_run_records("Test Game", self.root)
        self.assertEqual(len(loaded), 1)
        clip = loaded[0]["videos"][0]["clips"][1]
        self.assertEqual(clip["id"], f"{run['run_id']}:v0:c002")
        self.assertEqual(clip["features"], {"event_classes": ["kill"]})
        self.assertEqual(loaded[0]["cutter_mode"], "static")

    def test_best_overlapping_run_is_chosen(self):
        self._save([(100, 105)], datetime(2026, 1, 1, 10))
        good = self._save([(10, 15)], datetime(2026, 1, 1, 9))
        report = import_edited_timeline("Test Game", str(self.edit_path), root=self.root)
        self.assertEqual(report["run_id"], good["run_id"])
        self.assertEqual(report["clips"][0]["status"], "adjusted")
        self.assertTrue(Path(report["saved_to"]).is_file())

    def test_explicit_run_id_overrides_automatic_choice(self):
        self._save([(10, 15)], datetime(2026, 1, 1, 9))
        other = self._save([(100, 105)], datetime(2026, 1, 1, 10))
        runs = load_run_records("Test Game", self.root)
        run, _ = pick_run(runs, parse_edited_timeline(str(self.edit_path)), other["run_id"])
        self.assertEqual(run["run_id"], other["run_id"])

    def test_no_matching_run_gives_clear_error(self):
        other = Path(self.tmp.name) / "other.mp4"
        other.write_bytes(b"")
        self._save([(10, 15)], datetime(2026, 1, 1, 9), video=other)
        with self.assertRaises(FeedbackError):
            import_edited_timeline("Test Game", str(self.edit_path), root=self.root)

    def test_no_runs_at_all_gives_clear_error(self):
        with self.assertRaises(FeedbackError):
            import_edited_timeline("Test Game", str(self.edit_path), root=self.root)

    def test_latest_import_per_run_wins(self):
        self._save([(10, 15)], datetime(2026, 1, 1, 9))
        import_edited_timeline("Test Game", str(self.edit_path), root=self.root, now=datetime(2026, 1, 2, 9))
        self.edit_path.write_text(_edited_xml([("r2", self.video, 0)], _ac("r2", 10, 5)), encoding="utf-8")
        import_edited_timeline("Test Game", str(self.edit_path), root=self.root, now=datetime(2026, 1, 3, 9))
        latest = load_latest_edits("Test Game", self.root)
        self.assertEqual(len(latest), 1)
        self.assertEqual(latest[0]["clips"][0]["status"], "kept")


if __name__ == "__main__":
    unittest.main()
