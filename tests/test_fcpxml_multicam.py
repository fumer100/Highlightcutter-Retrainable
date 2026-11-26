import unittest
import xml.etree.ElementTree as ET

from app.export.fcpxml_exporter import build_fcpxml_multicam


def _parse(xml_text: str) -> ET.Element:
    return ET.fromstring(xml_text)


def _asset_clips_by_lane(root: ET.Element) -> dict:
    by_lane = {}
    for clip in root.iter("asset-clip"):
        by_lane.setdefault(clip.get("lane"), []).append(clip)
    return by_lane


class BuildFcpxmlMulticamTest(unittest.TestCase):
    """fps=30/1 -> 1 Frame = 1/30s, damit sich Frame-Zahlen im Test einfach
    nachrechnen lassen (z.B. 2.0s == 60 Frames == '60/30s')."""

    def setUp(self):
        self.perspectives = [
            {"video_path": "anchor.mp4", "label": "Anchor", "offset": 0.0, "duration": 10.0},
            {"video_path": "p2.mp4", "label": "P2", "offset": 2.0, "duration": 9.0},
        ]
        # Director-Segmente: 0-4s Anker, 4-10s p2 (lokal 6-12s auf p2, aber
        # wegen Kappung in analyze_coop_match realistisch <= p2-Dauer).
        self.segments = [
            {"perspective": "anchor.mp4", "global_start": 0.0, "global_end": 4.0, "local_start": 0.0},
            {"perspective": "p2.mp4", "global_start": 4.0, "global_end": 10.0, "local_start": 6.0},
        ]

    def _build(self):
        xml_text = build_fcpxml_multicam(
            perspectives=self.perspectives, segments=self.segments, global_duration_sec=10.0,
            fps_num=30, fps_den=1, width=1920, height=1080, project_name="Test Match",
        )
        return xml_text, _parse(xml_text)

    def test_one_asset_resource_per_perspective(self):
        _, root = self._build()
        assets = root.findall("./resources/asset")
        self.assertEqual(len(assets), 2)
        names = {a.get("name") for a in assets}
        self.assertEqual(names, {"anchor.mp4", "p2.mp4"})

    def test_lower_tracks_get_one_lane_each_in_perspective_order(self):
        _, root = self._build()
        by_lane = _asset_clips_by_lane(root)
        self.assertEqual(len(by_lane["1"]), 1)  # anchor.mp4
        self.assertEqual(len(by_lane["2"]), 1)  # p2.mp4
        self.assertEqual(by_lane["1"][0].get("name"), "Anchor")
        self.assertEqual(by_lane["2"][0].get("name"), "P2")

    def test_anchor_lower_track_spans_full_visible_timeline(self):
        _, root = self._build()
        anchor_clip = _asset_clips_by_lane(root)["1"][0]
        self.assertEqual(anchor_clip.get("offset"), "0/1s")
        self.assertEqual(anchor_clip.get("start"), "0/1s")
        self.assertEqual(anchor_clip.get("duration"), "10/1s")  # 10.0s * 30fps -> reduziert zu 10/1

    def test_p2_lower_track_is_clipped_to_visible_range_with_correct_source_in_point(self):
        _, root = self._build()
        p2_clip = _asset_clips_by_lane(root)["2"][0]
        # p2 ist 2s "spaeter dran" (offset=2.0): global 0 -> lokal 2.0s.
        self.assertEqual(p2_clip.get("offset"), "0/1s")
        self.assertEqual(p2_clip.get("start"), "2/1s")
        # p2 ist nur bis global 7.0s verfuegbar (Dauer 9.0 - Offset 2.0), nicht bis 10.0s.
        self.assertEqual(p2_clip.get("duration"), "7/1s")

    def test_top_lane_is_director_cut_gapless_and_matches_global_duration(self):
        _, root = self._build()
        top_clips = _asset_clips_by_lane(root)["3"]
        self.assertEqual(len(top_clips), 2)

        seg1, seg2 = top_clips
        self.assertEqual(seg1.get("offset"), "0/1s")
        self.assertEqual(seg1.get("start"), "0/1s")
        self.assertEqual(seg1.get("duration"), "4/1s")

        self.assertEqual(seg2.get("offset"), "4/1s")  # schliesst nahtlos an seg1 an
        self.assertEqual(seg2.get("start"), "6/1s")  # local_start=6.0s
        self.assertEqual(seg2.get("duration"), "6/1s")

        total_frames = int(seg1.get("duration").split("/")[0]) + int(seg2.get("duration").split("/")[0])
        self.assertEqual(total_frames, 10)  # == global_duration_sec, keine Luecke/Ueberlappung

    def test_perspective_without_any_overlap_is_skipped_in_lower_tracks(self):
        perspectives = self.perspectives + [
            {"video_path": "late.mp4", "label": "Late", "offset": -100.0, "duration": 5.0},
        ]
        xml_text = build_fcpxml_multicam(
            perspectives=perspectives, segments=self.segments, global_duration_sec=10.0,
            fps_num=30, fps_den=1, width=1920, height=1080, project_name="Test Match",
        )
        root = _parse(xml_text)
        clip_names = {c.get("name") for c in root.iter("asset-clip")}
        self.assertNotIn("Late", clip_names)

    def test_sequence_duration_matches_global_duration(self):
        _, root = self._build()
        sequence = root.find("./library/event/project/sequence")
        self.assertEqual(sequence.get("duration"), "10/1s")

    def test_label_defaults_to_filename_stem_when_not_provided(self):
        perspectives = [
            {"video_path": "anchor.mp4", "label": None, "offset": 0.0, "duration": 10.0},
            {"video_path": "p2.mp4", "label": None, "offset": 2.0, "duration": 9.0},
        ]
        xml_text = build_fcpxml_multicam(
            perspectives=perspectives, segments=self.segments, global_duration_sec=10.0,
            fps_num=30, fps_den=1, width=1920, height=1080, project_name="Test Match",
        )
        root = _parse(xml_text)
        by_lane = _asset_clips_by_lane(root)
        self.assertEqual(by_lane["1"][0].get("name"), "anchor")
        self.assertEqual(by_lane["2"][0].get("name"), "p2")


if __name__ == "__main__":
    unittest.main()
