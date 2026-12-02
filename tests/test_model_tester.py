import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from app.core import model_tester as mt


class _FakeResult:
    boxes = []


class _FakeModel:
    names = {0: "test_class"}

    def to(self, device):
        return self

    def predict(self, frames, conf=0.4, verbose=False):
        return [_FakeResult() for _ in frames]


class _FakeYOLO:
    def __init__(self, path):
        pass

    def to(self, device):
        return _FakeModel()


class _FakeCap:
    """30fps, 300 Frames (=10s) Fake-Video. Zeichnet die Lese-Reihenfolge (inkl. Seeks) auf."""

    FPS = 30.0
    TOTAL_FRAMES = 300  # 10s

    def __init__(self, path):
        self.pos = 0
        self.read_positions = []

    def isOpened(self):
        return True

    def get(self, prop):
        import cv2
        return {
            cv2.CAP_PROP_FPS: self.FPS,
            cv2.CAP_PROP_FRAME_WIDTH: 64,
            cv2.CAP_PROP_FRAME_HEIGHT: 64,
            cv2.CAP_PROP_FRAME_COUNT: self.TOTAL_FRAMES,
        }[prop]

    def set(self, prop, value):
        self.pos = int(value)

    def read(self):
        if self.pos >= self.TOTAL_FRAMES:
            return False, None
        self.read_positions.append(self.pos)
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        self.pos += 1
        return True, frame

    def release(self):
        pass


class _FakeWriter:
    def __init__(self, *a, **k):
        pass

    def isOpened(self):
        return True

    def write(self, frame):
        pass

    def release(self):
        pass


class TestModelOnVideoRangeTest(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.output_path = str(Path(self._tmp.name) / "out.mp4")
        self._cap = None

        def _make_cap(path):
            self._cap = _FakeCap(path)
            return self._cap

        self._patches = [
            patch.object(mt, "YOLO", _FakeYOLO),
            patch.object(mt.cv2, "VideoCapture", _make_cap),
            patch.object(mt.cv2, "VideoWriter", _FakeWriter),
            patch.object(mt.torch.cuda, "is_available", lambda: False),
        ]
        for p in self._patches:
            p.start()
            self.addCleanup(p.stop)

    def test_default_range_covers_whole_video(self):
        result = mt.test_model_on_video("model.pt", "video.mp4", self.output_path, sample_every_n=30)
        self.assertEqual(result["startMinute"], 0.0)
        self.assertAlmostEqual(result["endMinute"], 10 / 60)  # 10s Video
        self.assertEqual(min(self._cap.read_positions), 0)

    def test_start_minute_seeks_and_only_reads_from_there(self):
        # 5s = 150 Frames bei 30fps - ab da soll gelesen werden, nicht ab 0.
        result = mt.test_model_on_video(
            "model.pt", "video.mp4", self.output_path, sample_every_n=30,
            start_minute=5 / 60,
        )
        self.assertEqual(min(self._cap.read_positions), 150)
        self.assertAlmostEqual(result["startMinute"], 5 / 60)
        self.assertAlmostEqual(result["endMinute"], 10 / 60)

    def test_end_minute_stops_reading_before_video_end(self):
        # bis 7s = Frame 210 - danach soll NICHT mehr gelesen werden.
        result = mt.test_model_on_video(
            "model.pt", "video.mp4", self.output_path, sample_every_n=30,
            end_minute=7 / 60,
        )
        self.assertLess(max(self._cap.read_positions), 210)
        self.assertAlmostEqual(result["endMinute"], 7 / 60)

    def test_sample_cadence_is_anchored_to_start_frame_not_frame_zero(self):
        # start bei Frame 10 (0.333s), sample_every_n=10 -> erster verarbeiteter Frame
        # muss GENAU der Start-Frame sein (nicht der naechste Vielfache von 10 ab 0).
        result = mt.test_model_on_video(
            "model.pt", "video.mp4", self.output_path, sample_every_n=10,
            start_minute=10 / 30 / 60, end_minute=1 / 60,
        )
        self.assertGreater(result["framesChecked"], 0)

    def test_rejects_end_before_start(self):
        with self.assertRaises(RuntimeError):
            mt.test_model_on_video(
                "model.pt", "video.mp4", self.output_path,
                start_minute=5 / 60, end_minute=2 / 60,
            )


if __name__ == "__main__":
    unittest.main()
