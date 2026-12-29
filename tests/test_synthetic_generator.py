import random
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import yaml

from app.synthetic.assets import crop_assets_from_dataset, load_assets, trim_transparent
from app.synthetic.generator import SyntheticConfig, compose_image, generate_dataset

CLASSES = ["Kill", "Revive", "Death"]


def _asset(w=60, h=20, color=(0, 0, 255), transparent_margin=0):
    img = np.zeros((h + 2 * transparent_margin, w + 2 * transparent_margin, 4), dtype=np.uint8)
    img[transparent_margin:transparent_margin + h, transparent_margin:transparent_margin + w, :3] = color
    img[transparent_margin:transparent_margin + h, transparent_margin:transparent_margin + w, 3] = 255
    return img


def _write_png(path: Path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    encoded.tofile(str(path))


def _write_jpg(path: Path, shape=(144, 256, 3), value=90):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full(shape, value, dtype=np.uint8))


class AssetsTest(unittest.TestCase):
    def test_trim_transparent_removes_empty_border(self):
        trimmed = trim_transparent(_asset(30, 10, transparent_margin=7))
        self.assertEqual(trimmed.shape[:2], (10, 30))

    def test_fully_transparent_asset_is_rejected(self):
        self.assertIsNone(trim_transparent(np.zeros((8, 8, 4), dtype=np.uint8)))

    def test_load_assets_reads_alpha_and_plain_rgb_pngs(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_png(Path(tmp) / "Kill" / "a.png", _asset(40, 12, transparent_margin=5))
            _write_png(Path(tmp) / "Kill" / "b.png", np.full((10, 20, 3), 200, dtype=np.uint8))
            assets = load_assets(tmp, CLASSES)

        self.assertEqual(list(assets), ["Kill"])  # Klassen ohne Ordner fehlen
        self.assertEqual([a.shape for a in assets["Kill"]], [(12, 40, 4), (10, 20, 4)])

    def test_crop_assets_from_dataset_uses_label_boxes(self):
        with tempfile.TemporaryDirectory() as tmp:
            images, labels = Path(tmp) / "images", Path(tmp) / "labels"
            _write_jpg(images / "a.jpg", shape=(200, 400, 3))
            labels.mkdir()
            (labels / "a.txt").write_text("1 0.5 0.5 0.25 0.2\n")
            saved = crop_assets_from_dataset(images, labels, CLASSES, Path(tmp) / "out", per_class=2)
            crop = load_assets(Path(tmp) / "out", CLASSES)["Revive"][0]

        self.assertEqual(saved, {"Kill": 0, "Revive": 1, "Death": 0})
        self.assertEqual(crop.shape[:2], (40, 100))


class ComposeTest(unittest.TestCase):
    cfg = SyntheticConfig(width=320, height=180, asset_reference_width=320, scale_range=(1.0, 1.0),
                          alpha_range=(1.0, 1.0), brightness_range=(1.0, 1.0), blur_prob=0.0, feather_px=0)

    def test_labels_match_where_the_asset_was_pasted(self):
        background = np.zeros((180, 320, 3), dtype=np.uint8)
        image, labels = compose_image(background, [("Revive", _asset(60, 20))], CLASSES, random.Random(1), self.cfg)

        class_id, cx, cy, w, h = labels[0].split()
        self.assertEqual(class_id, "1")
        x0, x1 = int((float(cx) - float(w) / 2) * 320 + 0.5), int((float(cx) + float(w) / 2) * 320 + 0.5)
        y0, y1 = int((float(cy) - float(h) / 2) * 180 + 0.5), int((float(cy) + float(h) / 2) * 180 + 0.5)
        self.assertEqual((x1 - x0, y1 - y0), (60, 20))
        self.assertTrue((image[y0:y1, x0:x1, 2] == 255).all())  # Rotanteil nur in der Box
        self.assertEqual(int(image[..., 2].astype(int).sum()), 255 * 60 * 20)

    def test_objects_never_overlap_and_stay_inside_the_frame(self):
        background = np.zeros((180, 320, 3), dtype=np.uint8)
        placements = [("Kill", _asset(80, 40)), ("Revive", _asset(80, 40)), ("Death", _asset(80, 40))]
        for seed in range(30):
            _, labels = compose_image(background, placements, CLASSES, random.Random(seed), self.cfg)
            boxes = []
            for line in labels:
                _, cx, cy, w, h = (float(v) for v in line.split())
                self.assertGreaterEqual(cx - w / 2, -1e-6)
                self.assertLessEqual(cx + w / 2, 1 + 1e-6)
                self.assertGreaterEqual(cy - h / 2, -1e-6)
                self.assertLessEqual(cy + h / 2, 1 + 1e-6)
                boxes.append((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
            for i, a in enumerate(boxes):
                for b in boxes[i + 1:]:
                    self.assertTrue(a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])

    def test_asset_wider_than_frame_is_shrunk_to_fit(self):
        background = np.zeros((180, 320, 3), dtype=np.uint8)
        _, labels = compose_image(background, [("Death", _asset(900, 30))], CLASSES, random.Random(0), self.cfg)
        self.assertAlmostEqual(float(labels[0].split()[3]), 1.0, places=3)


class GenerateDatasetTest(unittest.TestCase):
    def _setup(self, tmp):
        for i in range(3):
            _write_jpg(Path(tmp) / "bg" / f"{i}.jpg", value=40 * i)
        return load_assets(self._assets_dir(tmp), CLASSES), sorted((Path(tmp) / "bg").glob("*.jpg"))

    def _assets_dir(self, tmp):
        for name in CLASSES:
            _write_png(Path(tmp) / "assets" / name / "1.png", _asset(50, 16))
        return Path(tmp) / "assets"

    def test_writes_dataset_with_negatives_and_balanced_classes(self):
        cfg = SyntheticConfig(width=320, height=180, asset_reference_width=320)
        with tempfile.TemporaryDirectory() as tmp:
            assets, backgrounds = self._setup(tmp)
            stats = generate_dataset(assets, backgrounds, CLASSES, Path(tmp) / "out", count=120, cfg=cfg, seed=3)
            out = Path(tmp) / "out"
            n_images = len(list((out / "images").rglob("*.jpg")))
            n_labels = len(list((out / "labels").rglob("*.txt")))
            data = yaml.safe_load((out / "dataset.yaml").read_text(encoding="utf-8"))
            empty = sum(1 for f in (out / "labels").rglob("*.txt") if not f.read_text().strip())

        self.assertEqual((n_images, n_labels), (120, 120))
        self.assertEqual(data["names"], {0: "Kill", 1: "Revive", 2: "Death"})
        self.assertEqual(empty, stats["negatives"])
        self.assertGreater(stats["negatives"], 20)  # ~35 % Negativbilder
        counts = list(stats["objects_per_class"].values())
        self.assertLessEqual(max(counts) - min(counts), 8)  # Klassen gleichmaessig

    def test_is_reproducible_with_same_seed(self):
        cfg = SyntheticConfig(width=320, height=180, asset_reference_width=320)
        with tempfile.TemporaryDirectory() as tmp:
            assets, backgrounds = self._setup(tmp)
            a = generate_dataset(assets, backgrounds, CLASSES, Path(tmp) / "a", count=20, cfg=cfg, seed=5)
            b = generate_dataset(assets, backgrounds, CLASSES, Path(tmp) / "b", count=20, cfg=cfg, seed=5)
            labels_a = sorted(f.read_text() for f in (Path(tmp) / "a" / "labels").rglob("*.txt"))
            labels_b = sorted(f.read_text() for f in (Path(tmp) / "b" / "labels").rglob("*.txt"))
        self.assertEqual(a, b)
        self.assertEqual(labels_a, labels_b)

    def test_unknown_class_and_missing_inputs_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            assets, backgrounds = self._setup(tmp)
            with self.assertRaises(ValueError):
                generate_dataset({"Nope": assets["Kill"]}, backgrounds, CLASSES, Path(tmp) / "o", count=1)
            with self.assertRaises(ValueError):
                generate_dataset(assets, [], CLASSES, Path(tmp) / "o", count=1)
            with self.assertRaises(ValueError):
                generate_dataset({}, backgrounds, CLASSES, Path(tmp) / "o", count=1)


if __name__ == "__main__":
    unittest.main()
