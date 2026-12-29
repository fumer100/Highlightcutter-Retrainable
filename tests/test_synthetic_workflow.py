import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import yaml

from app.dataset.dataset_manager import DatasetManager
from app.synthetic.workflow import (
    build_synthetic_dataset, extract_backgrounds, import_assets, synthetic_dir, synthetic_status, validate_assets,
)
from app.training.trainer import Trainer
from config.games import GAMES, Game

CLASSES = ["Kill", "Revive"]


def _png(path: Path, w=40, h=14):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, enc = cv2.imencode(".png", np.full((h, w, 3), 180, dtype=np.uint8))
    assert ok
    enc.tofile(str(path))


def _jpg(path: Path, shape=(180, 320, 3)):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full(shape, 60, dtype=np.uint8))


class AssetImportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_import_copies_files_and_replaces_previous_ones_of_the_class(self):
        a, b = self.root / "src" / "a.png", self.root / "src" / "b.png"
        _png(a)
        _png(b)
        ds = self.root / "ds"

        self.assertEqual(import_assets(ds, {"Kill": [str(a), str(b)]}, CLASSES), {"Kill": 2})
        self.assertEqual(import_assets(ds, {"Kill": [str(a)]}, CLASSES), {"Kill": 1})

        files = sorted(p.name for p in (synthetic_dir(ds) / "assets" / "Kill").iterdir())
        self.assertEqual(files, ["1.png"])

    def test_validation_rejects_unknown_class_missing_and_non_image_files(self):
        good = self.root / "ok.png"
        _png(good)
        text = self.root / "note.png"
        text.write_text("not an image")
        with self.assertRaises(ValueError):
            validate_assets({"Nope": [str(good)]}, CLASSES)
        with self.assertRaises(ValueError):
            validate_assets({"Kill": [str(self.root / "missing.png")]}, CLASSES)
        with self.assertRaises(ValueError):
            validate_assets({"Kill": [str(text)]}, CLASSES)
        with self.assertRaises(ValueError):
            validate_assets({"Kill": [str(self.root / "a.txt")]}, CLASSES)
        validate_assets({"Kill": [str(good)]}, CLASSES)  # kein Fehler

    def test_status_is_ready_only_with_assets_and_backgrounds(self):
        ds = self.root / "ds"
        self.assertFalse(synthetic_status(ds, CLASSES)["ready"])

        src = self.root / "a.png"
        _png(src)
        import_assets(ds, {"Kill": [str(src)]}, CLASSES)
        self.assertFalse(synthetic_status(ds, CLASSES)["ready"])

        _jpg(synthetic_dir(ds) / "backgrounds" / "bg.jpg")
        status = synthetic_status(ds, CLASSES)
        self.assertTrue(status["ready"])
        self.assertEqual((status["assetClasses"], status["totalClasses"]), (1, 2))
        self.assertEqual(status["missingClasses"], ["Revive"])
        self.assertEqual(status["backgrounds"], 1)


class BuildDatasetTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.ds = Path(self.tmp.name) / "ds"
        src = Path(self.tmp.name) / "a.png"
        _png(src)
        import_assets(self.ds, {"Kill": [str(src)]}, CLASSES)
        _jpg(synthetic_dir(self.ds) / "backgrounds" / "bg.jpg", shape=(1080, 1920, 3))

    def test_output_keeps_background_aspect_ratio_and_ignores_missing_classes(self):
        stats = build_synthetic_dataset(self.ds, CLASSES, count=12)
        image = next((synthetic_dir(self.ds) / "images").rglob("*.jpg"))

        self.assertEqual(cv2.imread(str(image)).shape[:2], (720, 1280))
        self.assertEqual(stats["missing_classes"], ["Revive"])
        self.assertEqual(stats["objects_per_class"]["Revive"], 0)
        data = yaml.safe_load((synthetic_dir(self.ds) / "dataset.yaml").read_text(encoding="utf-8"))
        self.assertEqual(data["names"], {0: "Kill", 1: "Revive"})

    def test_rebuild_replaces_old_images_but_keeps_assets_and_backgrounds(self):
        build_synthetic_dataset(self.ds, CLASSES, count=12)
        build_synthetic_dataset(self.ds, CLASSES, count=5)

        root = synthetic_dir(self.ds)
        self.assertEqual(len(list((root / "images").rglob("*.jpg"))), 5)
        self.assertTrue((root / "assets" / "Kill" / "1.png").is_file())
        self.assertTrue((root / "backgrounds" / "bg.jpg").is_file())

    def test_missing_inputs_raise_clear_errors(self):
        empty = Path(self.tmp.name) / "empty"
        with self.assertRaises(ValueError):
            build_synthetic_dataset(empty, CLASSES, count=1)
        _png(synthetic_dir(empty) / "assets" / "Kill" / "1.png")
        with self.assertRaises(ValueError):
            build_synthetic_dataset(empty, CLASSES, count=1)  # Hintergruende fehlen


class ExtractBackgroundsTest(unittest.TestCase):
    def test_extracts_frames_spread_over_the_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "v.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 90))
            for i in range(60):
                writer.write(np.full((90, 160, 3), i * 4, dtype=np.uint8))
            writer.release()

            count = extract_backgrounds([str(video)], Path(tmp) / "ds", target=5)
            files = sorted((synthetic_dir(Path(tmp) / "ds") / "backgrounds").glob("*.jpg"))

        self.assertEqual(count, len(files))
        self.assertGreaterEqual(count, 4)


def _make_manager(root: Path) -> DatasetManager:
    GAMES["SyntheticTestGame"] = Game(
        name="SyntheticTestGame", model_path=root / "models" / "current.pt",
        dataset_path=root / "ds", review_queue_path=root / "rq", classes=CLASSES,
    )
    return DatasetManager("SyntheticTestGame")


class TrainerSyntheticYamlTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.dm = _make_manager(self.root)
        self.addCleanup(lambda: GAMES.pop("SyntheticTestGame", None))

    def _trainer(self, use_synthetic):
        return Trainer(self.dm, model_path=str(self.dm.game.model_path), base_weights="yolo26n.pt",
                       use_synthetic=use_synthetic)

    def _yaml(self, trainer):
        return yaml.safe_load(Path(trainer._create_dataset_yaml()).read_text(encoding="utf-8"))

    def test_default_yaml_is_unchanged(self):
        data = self._yaml(self._trainer(False))
        self.assertEqual((data["train"], data["val"]), ("images/train", "images/val"))

    def test_synthetic_only_uses_synthetic_train_and_val_when_no_real_images_exist(self):
        _jpg(synthetic_dir(self.dm.dataset) / "images" / "train" / "s.jpg")
        data = self._yaml(self._trainer(True))
        self.assertEqual(data["train"], "synthetic/images/train")
        self.assertEqual(data["val"], "synthetic/images/val")

    def test_mix_trains_on_real_and_synthetic_and_validates_on_real(self):
        _jpg(synthetic_dir(self.dm.dataset) / "images" / "train" / "s.jpg")
        _jpg(self.dm.train_images / "r.jpg")
        _jpg(self.dm.val_images / "v.jpg")
        data = self._yaml(self._trainer(True))
        self.assertEqual(data["train"], ["images/train", "synthetic/images/train"])
        self.assertEqual(data["val"], "images/val")

    def test_synthetic_training_without_generated_images_fails_clearly(self):
        with self.assertRaises(RuntimeError):
            self._trainer(True)._create_dataset_yaml()

    def test_synthetic_model_without_any_real_eval_images_is_accepted_without_comparison(self):
        best = self.root / "best.pt"
        best.write_bytes(b"x")
        result = self._trainer(True)._evaluate_candidate(best, 640, "cpu")
        self.assertTrue(result["accepted"])
        self.assertIsNone(result["eval_set"])


if __name__ == "__main__":
    unittest.main()
