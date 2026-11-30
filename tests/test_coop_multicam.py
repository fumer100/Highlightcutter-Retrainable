import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

from config.games import GAMES, Game

from app.cutter import coop_multicam as cm
from app.cutter.coop_sync import PerspectiveSyncSpec
from app.cutter.highlight_cutter_pointbased import Config


def _register_game(name: str, **overrides) -> None:
    defaults = dict(
        name=name, model_path="m", dataset_path="d", review_queue_path="r",
        classes=["Kill", "Hitmarker", "Round Start", "Death Screen"],
        coop_sync_class="Round Start", coop_death_screen_class="Death Screen",
        coop_event_weights={"Kill": 100.0, "Hitmarker": 20.0},
    )
    defaults.update(overrides)
    GAMES[name] = Game(**defaults)


class RelevantYoloClassesTest(unittest.TestCase):

    def test_union_of_sync_death_screen_and_ranking_classes(self):
        _register_game("CoopRelevantClasses")
        game = GAMES["CoopRelevantClasses"]
        perspectives = [PerspectiveSyncSpec(video_path="a.mp4")]
        classes = cm._relevant_yolo_classes(game, perspectives)
        self.assertEqual(classes, sorted(["Kill", "Hitmarker", "Round Start", "Death Screen"]))

    def test_sync_class_excluded_if_no_perspective_uses_yolo_mode(self):
        _register_game("CoopRelevantClasses2")
        game = GAMES["CoopRelevantClasses2"]
        perspectives = [PerspectiveSyncSpec(video_path="a.mp4", sync_mode="manual_timecode",
                                             manual_timecode_sec=0.0)]
        classes = cm._relevant_yolo_classes(game, perspectives)
        self.assertNotIn("Round Start", classes)
        self.assertIn("Death Screen", classes)


class AnalyzeCoopMatchValidationTest(unittest.TestCase):

    def setUp(self):
        _register_game("CoopValidation")

    def test_rejects_single_perspective(self):
        with self.assertRaises(ValueError):
            cm.analyze_coop_match(
                [PerspectiveSyncSpec(video_path="a.mp4")], Config(), "CoopValidation"
            )

    def test_rejects_unknown_game(self):
        perspectives = [PerspectiveSyncSpec(video_path="a.mp4"), PerspectiveSyncSpec(video_path="b.mp4")]
        with self.assertRaises(ValueError):
            cm.analyze_coop_match(perspectives, Config(), "NoSuchGame")

    def test_rejects_invalid_anchor_index(self):
        perspectives = [PerspectiveSyncSpec(video_path="a.mp4"), PerspectiveSyncSpec(video_path="b.mp4")]
        with self.assertRaises(ValueError):
            cm.analyze_coop_match(perspectives, Config(), "CoopValidation", anchor_index=5)


class AnalyzeCoopMatchEndToEndTest(unittest.TestCase):
    """End-to-End-Verdrahtung mit gemockten preload_yolo_detections/get_video_duration -
    keine echten Videos/YOLO-Modelle noetig, aber reale Sync-/Director-/Export-Logik."""

    def setUp(self):
        _register_game("CoopEndToEnd", coop_death_screen_class=None,
                        coop_event_weights={"Kill": 100.0})

        # p2 ist (lokal) 2s "spaeter dran" als der Anker (Sync-Zeitpunkt bei
        # lokal 2.0s statt 0.0s) -> offset = +2.0.
        self.fake_detections = {
            "anchor.mp4": {0.0: {"Round Start"}},
            "p2.mp4": {2.0: {"Round Start"}, 7.0: {"Kill"}},
        }
        self.fake_durations = {"anchor.mp4": 10.0, "p2.mp4": 8.0}

        def fake_preload(video_path, cfg, progress_callback=None, cancel_event=None):
            if progress_callback is not None:
                progress_callback("x", 100.0)
            return self.fake_detections[video_path]

        def fake_duration(video_path):
            return self.fake_durations[video_path]

        self._patches = [
            patch.object(cm, "preload_yolo_detections", fake_preload),
            patch.object(cm, "get_video_duration", fake_duration),
        ]
        for p in self._patches:
            p.start()
            self.addCleanup(p.stop)

    def _run(self, **cfg_overrides):
        perspectives = [PerspectiveSyncSpec(video_path="anchor.mp4"), PerspectiveSyncSpec(video_path="p2.mp4")]
        cfg = Config(coop_bin_size_sec=1.0, coop_switch_penalty=1.0, **cfg_overrides)
        return cm.analyze_coop_match(perspectives, cfg, "CoopEndToEnd")

    def test_offset_computed_from_sync_class_detections(self):
        result = self._run()
        self.assertEqual(result["offsets"]["anchor.mp4"], 0.0)
        self.assertAlmostEqual(result["offsets"]["p2.mp4"], 2.0)

    def test_global_timeline_spans_anchor_duration(self):
        result = self._run()
        self.assertEqual(result["bin_times"][0], 0.0)
        self.assertEqual(result["bin_times"][-1], 10.0)

    def test_action_burst_on_p2_produces_segment_with_correct_local_time(self):
        result = self._run()
        p2_segments = [s for s in result["segments"] if s["perspective"] == "p2.mp4"]
        self.assertEqual(len(p2_segments), 1)
        seg = p2_segments[0]
        # Kill bei p2-lokal 7.0 = global 5.0. Regelwerk v2: Match beginnt auf dem
        # Anker (R6), p2 kommt mit 2s Vorlauf (R2/R5) ab global 3.0 ins Bild und
        # bleibt bis zum Ende seiner Aufnahme (global 6.0, letzter Bin [6, 7)).
        # Lokale Zeit von p2 = global + offset(2.0), gekappt auf die Videolaenge 8.0.
        self.assertAlmostEqual(seg["global_start"], 3.0)
        self.assertAlmostEqual(seg["global_end"], 7.0)
        self.assertAlmostEqual(seg["local_start"], 5.0)
        self.assertAlmostEqual(seg["local_end"], 8.0)

    def test_match_starts_on_anchor(self):
        result = self._run()
        self.assertEqual(result["segments"][0]["perspective"], "anchor.mp4")
        self.assertAlmostEqual(result["segments"][0]["global_start"], 0.0)

    def test_segments_are_clamped_to_each_perspectives_own_video_duration(self):
        result = self._run()
        for seg in result["segments"]:
            duration = self.fake_durations[seg["perspective"]]
            self.assertLessEqual(seg["local_end"], duration)
            self.assertGreaterEqual(seg["local_start"], 0.0)
        # p2 (Dauer 8.0s) wuerde ohne Kappung bis lokal 9.0s reichen (letzter
        # Bin + Bin-Breite) - muss auf die tatsaechliche Videolaenge gekappt sein.
        p2_seg = next(s for s in result["segments"] if s["perspective"] == "p2.mp4")
        self.assertEqual(p2_seg["local_end"], 8.0)

    def test_p2_becomes_unavailable_after_its_recording_ends(self):
        result = self._run()
        # Nach Ende von p2's Aufnahme (global 6.0, siehe availability) muss
        # wieder auf den Anker geschnitten werden.
        last = result["segments"][-1]
        self.assertEqual(last["perspective"], "anchor.mp4")
        self.assertGreaterEqual(last["global_start"], 6.0)
        p2_seg = next(s for s in result["segments"] if s["perspective"] == "p2.mp4")
        self.assertLessEqual(p2_seg["global_end"], last["global_start"])


class AudioCorrelationSyncIntegrationTest(unittest.TestCase):
    """Verdrahtung von sync_mode='audio_correlation' durch analyze_coop_match()
    bis zum fertigen Offset - compute_audio_correlation_offset wird gemockt
    (keine echten Audiodateien noetig, das Modul selbst ist in
    test_coop_audio_sync.py separat getestet)."""

    def setUp(self):
        _register_game("CoopAudioCorrelation", coop_sync_class=None, coop_death_screen_class=None,
                        coop_event_weights={"Kill": 100.0})

        fake_detections = {"anchor.mp4": {}, "p2.mp4": {5.0: {"Kill"}}}
        fake_durations = {"anchor.mp4": 10.0, "p2.mp4": 10.0}

        def fake_preload(video_path, cfg, progress_callback=None, cancel_event=None):
            return fake_detections[video_path]

        def fake_duration(video_path):
            return fake_durations[video_path]

        for target, fake in [("preload_yolo_detections", fake_preload), ("get_video_duration", fake_duration)]:
            p = patch.object(cm, target, fake)
            p.start()
            self.addCleanup(p.stop)

    def test_analyze_coop_match_uses_audio_correlation_offset(self):
        def fake_audio_offset(anchor_path, other_path, **kwargs):
            self.assertEqual(anchor_path, "anchor.mp4")
            self.assertEqual(other_path, "p2.mp4")
            return {"offset": 3.5, "confidence": 0.95, "window_used_sec": 15.0}

        perspectives = [
            PerspectiveSyncSpec(video_path="anchor.mp4", sync_mode="manual_timecode", manual_timecode_sec=0.0),
            PerspectiveSyncSpec(video_path="p2.mp4", sync_mode="audio_correlation"),
        ]
        cfg = Config(coop_bin_size_sec=1.0)

        with patch.object(cm, "compute_audio_correlation_offset", fake_audio_offset):
            result = cm.analyze_coop_match(perspectives, cfg, "CoopAudioCorrelation")

        self.assertEqual(result["offsets"]["anchor.mp4"], 0.0)
        self.assertEqual(result["offsets"]["p2.mp4"], 3.5)


class ExportCoopMulticamFcpxmlTest(unittest.TestCase):
    """Verdrahtung analyze_coop_match() -> build_fcpxml_multicam() ->
    Datei schreiben, komplett gemockt (preload_yolo_detections,
    get_video_duration, get_video_fps, get_video_resolution)."""

    def setUp(self):
        _register_game("CoopFcpxmlExport", coop_death_screen_class=None,
                        coop_event_weights={"Kill": 100.0})

        fake_detections = {
            "anchor.mp4": {0.0: {"Round Start"}},
            "p2.mp4": {2.0: {"Round Start"}, 7.0: {"Kill"}},
        }
        fake_durations = {"anchor.mp4": 10.0, "p2.mp4": 9.0}

        def fake_preload(video_path, cfg, progress_callback=None, cancel_event=None):
            return fake_detections[video_path]

        def fake_duration(video_path):
            return fake_durations[video_path]

        def fake_fps(video_path):
            return (30, 1)

        def fake_resolution(video_path):
            return (1920, 1080)

        for target, fake in [
            ("preload_yolo_detections", fake_preload),
            ("get_video_duration", fake_duration),
            ("get_video_fps", fake_fps),
            ("get_video_resolution", fake_resolution),
        ]:
            p = patch.object(cm, target, fake)
            p.start()
            self.addCleanup(p.stop)

        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)

    def test_writes_valid_multicam_fcpxml_with_three_lanes(self):
        perspectives = [PerspectiveSyncSpec(video_path="anchor.mp4"), PerspectiveSyncSpec(video_path="p2.mp4")]
        cfg = Config(coop_bin_size_sec=1.0, coop_switch_penalty=1.0)
        output_path = str(Path(self._tmpdir.name) / "match.fcpxml")

        result = cm.export_coop_multicam_fcpxml(
            perspectives, cfg, "CoopFcpxmlExport", output_path,
            labels={"anchor.mp4": "Spieler 1", "p2.mp4": "Spieler 2"},
        )

        self.assertTrue(Path(output_path).is_file())
        self.assertEqual(result["output_path"], output_path)
        self.assertGreater(result["segment_count"], 0)

        root = ET.fromstring(Path(output_path).read_text(encoding="utf-8"))
        lanes = {clip.get("lane") for clip in root.iter("asset-clip")}
        self.assertEqual(lanes, {"1", "2", "3"})  # 2 Perspektiven-Spuren + 1 Auto-Schnitt-Spur
        clip_names = {clip.get("name") for clip in root.iter("asset-clip") if clip.get("lane") in ("1", "2")}
        self.assertEqual(clip_names, {"Spieler 1", "Spieler 2"})

        # Entscheidungs-Log liegt als Sidecar-Datei neben der FCPXML.
        decision_log_path = Path(result["decision_log_path"])
        self.assertEqual(decision_log_path, Path(output_path).with_name("match_decision_log.txt"))
        self.assertTrue(decision_log_path.is_file())
        log_text = decision_log_path.read_text(encoding="utf-8")
        self.assertIn("Entscheidungs-Log", log_text)
        self.assertIn("Spieler 1", log_text)
        self.assertIn("Spieler 2", log_text)
        self.assertIn("Kill (Gewicht 100", log_text)  # Ausloeser des Kill-Events auf p2

    def test_decision_log_and_result_contain_cut_metrics_and_switch_reasons(self):
        # R7 Kennzahlen + Wechselgruende (R5 Pflicht-Ereignis) im Log und im Rueckgabewert.
        perspectives = [PerspectiveSyncSpec(video_path="anchor.mp4"), PerspectiveSyncSpec(video_path="p2.mp4")]
        output_path = str(Path(self._tmpdir.name) / "metrics.fcpxml")

        result = cm.export_coop_multicam_fcpxml(perspectives, Config(coop_bin_size_sec=1.0),
                                                "CoopFcpxmlExport", output_path)

        metrics = result["metrics"]
        self.assertEqual(metrics["segment_count"], result["segment_count"])
        self.assertEqual(metrics["must_show_event_count"], 1)
        log_text = Path(result["decision_log_path"]).read_text(encoding="utf-8")
        self.assertIn("Kennzahlen (R7)", log_text)
        self.assertIn("pro Minute", log_text)
        self.assertIn("Wechselgrund: Match-Beginn", log_text)
        self.assertIn("Wechselgrund: Pflicht-Ereignis (R5)", log_text)
        self.assertIn("Pflicht-Ereignis (R5): Kill (Gewicht 100)", log_text)
        self.assertIn("Hoch bewertet ab Gewicht 7", log_text)

    def test_high_event_threshold_controls_must_show(self):
        # WebUI-Regler: Schwelle ueber dem Kill-Gewicht -> kein Pflicht-Ereignis mehr.
        perspectives = [PerspectiveSyncSpec(video_path="anchor.mp4"), PerspectiveSyncSpec(video_path="p2.mp4")]
        output_path = str(Path(self._tmpdir.name) / "threshold.fcpxml")

        result = cm.export_coop_multicam_fcpxml(
            perspectives, Config(coop_bin_size_sec=1.0, coop_high_event_threshold=200.0),
            "CoopFcpxmlExport", output_path)

        self.assertEqual(result["metrics"]["must_show_event_count"], 0)
        log_text = Path(result["decision_log_path"]).read_text(encoding="utf-8")
        self.assertIn("Hoch bewertet ab Gewicht 200", log_text)
        self.assertNotIn("Wechselgrund: Pflicht-Ereignis", log_text)

    def test_debug_segment_titles_disabled_by_default(self):
        perspectives = [PerspectiveSyncSpec(video_path="anchor.mp4"), PerspectiveSyncSpec(video_path="p2.mp4")]
        cfg = Config(coop_bin_size_sec=1.0, coop_switch_penalty=1.0)
        output_path = str(Path(self._tmpdir.name) / "nodebug.fcpxml")

        cm.export_coop_multicam_fcpxml(perspectives, cfg, "CoopFcpxmlExport", output_path)

        root = ET.fromstring(Path(output_path).read_text(encoding="utf-8"))
        self.assertEqual(list(root.iter("title")), [])

    def test_debug_segment_titles_enabled_via_config(self):
        perspectives = [PerspectiveSyncSpec(video_path="anchor.mp4"), PerspectiveSyncSpec(video_path="p2.mp4")]
        cfg = Config(coop_bin_size_sec=1.0, coop_switch_penalty=1.0,
                     coop_debug_segment_titles=True)
        output_path = str(Path(self._tmpdir.name) / "withdebug.fcpxml")

        result = cm.export_coop_multicam_fcpxml(perspectives, cfg, "CoopFcpxmlExport", output_path)

        root = ET.fromstring(Path(output_path).read_text(encoding="utf-8"))
        titles = list(root.iter("title"))
        self.assertEqual(len(titles), result["segment_count"])
        # Die KURZE Beschriftung ("name") bleibt fuer die Timeline-Spur
        # lesbar, der eigentliche TEXT-Inhalt zeigt den vollen
        # Entscheidungs-Log-Eintrag (Ausloeser/Peak-Score/Alternative/
        # Ausnahmefaelle) - siehe build_debug_title_texts().
        self.assertTrue(titles[0].get("name").startswith("Segment #001"))
        text_content = titles[0].find("./text/text-style").text
        self.assertIn("Segment #001", text_content)
        self.assertIn("Peak-Score dieser Perspektive im Segment", text_content)
        self.assertTrue(text_content.startswith("Segment #001"))

    def test_debug_title_text_matches_decision_log_entry(self):
        perspectives = [PerspectiveSyncSpec(video_path="anchor.mp4"), PerspectiveSyncSpec(video_path="p2.mp4")]
        cfg = Config(coop_bin_size_sec=1.0, coop_switch_penalty=1.0,
                     coop_debug_segment_titles=True)
        output_path = str(Path(self._tmpdir.name) / "withdebug2.fcpxml")

        result = cm.export_coop_multicam_fcpxml(
            perspectives, cfg, "CoopFcpxmlExport", output_path,
            labels={"anchor.mp4": "Spieler 1", "p2.mp4": "Spieler 2"},
        )

        root = ET.fromstring(Path(output_path).read_text(encoding="utf-8"))
        titles = list(root.iter("title"))
        log_text = Path(result["decision_log_path"]).read_text(encoding="utf-8")
        for title in titles:
            text_content = title.find("./text/text-style").text
            # Jede Zeile des Video-Overlays muss auch wortwoertlich in der
            # _decision_log.txt vorkommen - beide werden aus denselben
            # explain_segments()-Daten gebaut (_segment_explanation_lines).
            for line in text_content.split("\n"):
                self.assertIn(line, log_text)

    def test_decision_log_explains_death_screen_and_idle_exceptions(self):
        _register_game("CoopFcpxmlExportDeathScreen", coop_death_screen_class="Death Screen",
                        coop_event_weights={"Kill": 100.0})
        fake_detections = {
            "anchor.mp4": {0.0: {"Round Start"}},
            "p2.mp4": {2.0: {"Round Start"}, 7.0: {"Kill"}, 15.0: {"Death Screen"}, 16.0: {"Death Screen"}},
        }
        fake_durations = {"anchor.mp4": 25.0, "p2.mp4": 23.0}
        with patch.object(cm, "preload_yolo_detections",
                          lambda video_path, cfg, progress_callback=None, cancel_event=None:
                          fake_detections[video_path]), \
             patch.object(cm, "get_video_duration", lambda video_path: fake_durations[video_path]):
            perspectives = [PerspectiveSyncSpec(video_path="anchor.mp4"), PerspectiveSyncSpec(video_path="p2.mp4")]
            cfg = Config(coop_bin_size_sec=1.0, coop_switch_penalty=1.0)
            output_path = str(Path(self._tmpdir.name) / "match2.fcpxml")
            result = cm.export_coop_multicam_fcpxml(
                perspectives, cfg, "CoopFcpxmlExportDeathScreen", output_path,
                labels={"anchor.mp4": "Spieler 1", "p2.mp4": "Spieler 2"},
            )

        log_text = Path(result["decision_log_path"]).read_text(encoding="utf-8")
        self.assertIn("AUSNAHME: Leerlauf - Anker-Default", log_text)
        self.assertIn("Spieler 2 war in diesem Zeitraum durch Death-Screen abgewertet/gesperrt", log_text)


if __name__ == "__main__":
    unittest.main()
