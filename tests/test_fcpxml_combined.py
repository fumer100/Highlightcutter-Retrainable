import unittest
import xml.etree.ElementTree as ET

from app.export.combine import find_format_mismatch, merge_reports
from app.export.fcpxml_exporter import build_fcpxml, build_fcpxml_combined
from app.export.naming import build_combined_stem


def _source(path, clips, duration=100.0, top=()):
    return {"video_path": path, "clips": clips, "source_duration_sec": duration, "top_marker_indices": set(top)}


def _clip(start, end, label="Clip"):
    return {"start": start, "end": end, "label": label}


class BuildFcpxmlCombinedTest(unittest.TestCase):
    """fps=30/1; Rationale werden gekuerzt (60 Frames == '2/1s')."""

    def _build(self, sources):
        xml_text = build_fcpxml_combined(sources, 30, 1, 1920, 1080, "Test")
        return ET.fromstring(xml_text)

    def test_clips_run_gapless_across_videos_with_own_assets(self):
        root = self._build([
            _source("a.mp4", [_clip(10, 12, "A1"), _clip(20, 21, "A2")]),
            _source("b.mp4", [_clip(5, 8, "B1")], top=[0]),
        ])
        assets = root.findall("./resources/asset")
        self.assertEqual([a.get("id") for a in assets], ["r2", "r3"])

        clips = root.findall(".//spine/asset-clip")
        self.assertEqual([c.get("name") for c in clips], ["A1", "A2", "B1"])
        self.assertEqual([c.get("ref") for c in clips], ["r2", "r2", "r3"])
        self.assertEqual([c.get("offset") for c in clips], ["0/1s", "2/1s", "3/1s"])
        self.assertEqual(root.find(".//sequence").get("duration"), "6/1s")

    def test_marker_only_on_top_clips_of_their_own_video(self):
        root = self._build([
            _source("a.mp4", [_clip(0, 2, "A1")], top=[0]),
            _source("b.mp4", [_clip(0, 2, "B1"), _clip(5, 7, "B2")], top=[1]),
        ])
        with_marker = [c.get("name") for c in root.iter("asset-clip") if c.find("marker") is not None]
        self.assertEqual(with_marker, ["A1", "B2"])

    def test_single_source_matches_build_fcpxml(self):
        clips = [_clip(1, 3), _clip(10, 12)]
        single = build_fcpxml("a.mp4", clips, 30, 1, 1920, 1080, 100.0, "Test", {0})
        combined = build_fcpxml_combined([_source("a.mp4", clips, top=[0])], 30, 1, 1920, 1080, "Test")
        self.assertEqual(single, combined)


class FormatMismatchTest(unittest.TestCase):
    def _info(self, path, fps=(30, 1), size=(1920, 1080)):
        return {"path": path, "fps_num": fps[0], "fps_den": fps[1], "width": size[0], "height": size[1]}

    def test_equal_formats_are_ok(self):
        self.assertIsNone(find_format_mismatch([self._info("a.mp4"), self._info("b.mp4", fps=(60, 2))]))

    def test_names_deviating_video(self):
        message = find_format_mismatch([self._info("a.mp4"), self._info("b.mp4", fps=(60, 1)),
                                        self._info("c.mp4", size=(1280, 720))])
        self.assertIn("b.mp4", message)
        self.assertIn("c.mp4", message)


class MergeReportsTest(unittest.TestCase):
    def test_numbers_continue_and_final_times_are_shifted(self):
        def source(name, rows):
            # rows: (nr, source_start, source_end, final_start, final_end)
            return {"video_path": name, "analysis": {
                "log_text": f"log {name}",
                "timeline_rows": [(nr, s, e, e - s) for nr, s, e, _, _ in rows],
                "final_timeline_rows": [(nr, fs, fe, fe - fs, "Grund") for nr, _, _, fs, fe in rows],
            }}

        merged = merge_reports([
            source("a.mp4", [(1, 10, 20, 0, 10), (2, 30, 35, 10, 15)]),
            source("b.mp4", [(1, 5, 9, 0, 4)]),
        ])
        self.assertEqual([r[0] for r in merged["timeline_rows"]], [1, 2, 3])
        self.assertEqual([r[0] for r in merged["final_timeline_rows"]], [1, 2, 3])
        self.assertEqual(merged["final_timeline_rows"][2][1:3], (15, 19))
        self.assertIn("Quelle: b.mp4", merged["final_timeline_rows"][2][4])
        self.assertIn("log a.mp4", merged["log_text"])

    def test_metadata_is_renumbered_and_tagged_with_source(self):
        meta = {"clip_nr": 1, "start_in_output": 0.0, "end_in_output": 4.0}
        a = {"video_path": "a.mp4", "analysis": {"log_text": "", "timeline_rows": [(1, 0, 4, 4)],
             "final_timeline_rows": [(1, 0, 4, 4, "r")], "intro_metadata": [dict(meta)]}}
        b = {"video_path": "b.mp4", "analysis": {"log_text": "", "timeline_rows": [(1, 0, 4, 4)],
             "final_timeline_rows": [(1, 0, 4, 4, "r")], "intro_metadata": [dict(meta)]}}
        merged = merge_reports([a, b])["intro_metadata"]
        self.assertEqual([(m["clip_nr"], m["start_in_output"], m["source_video"]) for m in merged],
                         [(1, 0.0, "a.mp4"), (2, 4.0, "b.mp4")])


class CombinedStemTest(unittest.TestCase):
    def test_default_and_custom_name(self):
        self.assertEqual(build_combined_stem(["C:/x/Match 1.mp4", "C:/x/Match 2.mp4"], "", "timeline - "),
                         "timeline - Match 1 + 1 weitere")
        self.assertEqual(build_combined_stem(["a.mp4", "b.mp4"], "Mein: Cut", "timeline - "),
                         "timeline - Mein_ Cut")


if __name__ == "__main__":
    unittest.main()
