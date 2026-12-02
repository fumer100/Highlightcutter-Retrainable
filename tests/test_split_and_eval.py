import json
import tempfile
import unittest
from pathlib import Path

from app.core.pipeline_controller import review_priority
from app.dataset import video_split
from app.dataset.dataset_manager import MIN_VIDEOS_FOR_VIDEO_SPLIT, DatasetManager
from app.training import evaluation
from config.games import GAMES, Game


def make_manager(root: Path) -> DatasetManager:
    GAMES["TestGame"] = Game(
        name="TestGame",
        model_path=root / "models" / "current.pt",
        dataset_path=root / "ds",
        review_queue_path=root / "rq",
        classes=["kill", "rare"],
    )
    return DatasetManager("TestGame")


def add_review_sample(dm: DatasetManager, sample_id: str, video: str, label: str = "0 0.5 0.5 0.1 0.1"):
    (dm.review_images / f"{sample_id}.jpg").write_bytes(b"x")
    (dm.review_labels / f"{sample_id}.txt").write_text(label)
    (dm.review_metadata / f"{sample_id}.json").write_text(json.dumps({"video_name": video}))


def promote(dm: DatasetManager, sample_id: str, human: bool = True):
    return dm.route_promoted_sample(
        dm.review_images / f"{sample_id}.jpg", dm.review_labels / f"{sample_id}.txt", human_reviewed=human
    )


class VideoSplitRoutingTest(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dm = make_manager(Path(self._tmp.name))

    def _sample(self, sample_id, video):
        add_review_sample(self.dm, sample_id, video)
        return sample_id

    def test_few_videos_stay_mixed(self):
        for i in range(MIN_VIDEOS_FOR_VIDEO_SPLIT):
            self.assertEqual(self.dm.split_for_sample(self._sample(f"s{i}", f"v{i}.mp4")), "mixed")

    def test_video_always_goes_to_same_split_and_golden_is_used(self):
        folders = {}
        for v in range(12):
            for n in range(3):
                sid = self._sample(f"v{v}_{n}", f"video{v}.mp4")
                img_dst, _ = promote(self.dm, sid)
                folders.setdefault(f"video{v}.mp4", set()).add(img_dst.parent)
        self.assertTrue(all(len(s) == 1 or {p.name for p in s} <= {"train", "val"} for s in folders.values()), folders)
        used = {p for s in folders.values() for p in s}
        self.assertIn(self.dm.golden_images, used)
        self.assertIn(self.dm.val_images, used)
        self.assertIn(self.dm.train_images, used)
        clean = {k: s for k, s in self.dm.load_video_splits().items() if s != "mixed"}
        for key, split in clean.items():
            self.assertEqual({p for p in folders[key]}, {self.dm.split_dirs(split)[0]})

    def test_auto_labels_only_reach_train(self):
        for v in range(12):
            self._sample(f"v{v}_0", f"video{v}.mp4")
            self.dm.split_for_sample(f"v{v}_0")
        splits = self.dm.load_video_splits()
        blocked = next(f"v{v}_0" for v in range(12) if splits[f"video{v}.mp4"] in ("val", "golden"))
        self.assertFalse(self.dm.can_auto_promote(blocked))
        with self.assertRaises(ValueError):
            promote(self.dm, blocked, human=False)

        allowed = next(f"v{v}_0" for v in range(12) if splits[f"video{v}.mp4"] == "train")
        img_dst, _ = promote(self.dm, allowed, human=False)
        self.assertEqual(img_dst.parent, self.dm.train_images)

    def test_mixed_video_auto_label_never_goes_to_val(self):
        sid = self._sample("m_0", "legacy.mp4")
        img_dst, _ = promote(self.dm, sid, human=False)
        self.assertEqual(img_dst.parent, self.dm.train_images)

    def test_seed_marks_videos_in_both_splits_as_mixed(self):
        for name, folder in (("a1", self.dm.train_images), ("a2", self.dm.val_images), ("b1", self.dm.train_images)):
            add_review_sample(self.dm, name, "a.mp4" if name.startswith("a") else "b.mp4")
            (folder / f"{name}.jpg").write_bytes(b"x")
        self.assertEqual(self.dm.load_video_splits(), {"a.mp4": "mixed", "b.mp4": "train"})

    def test_new_video_prefers_check_sets_first(self):
        splits = {f"v{i}": "mixed" for i in range(10)}
        self.assertEqual(DatasetManager.choose_split_for_new_video(splits), "golden")


class PlanSplitTest(unittest.TestCase):

    @staticmethod
    def _videos():
        videos = {}
        for i in range(8):
            info = video_split.VideoInfo()
            info.images = [(f"v{i}_{n}", "train") for n in range(20)]
            info.classes.update({0: 40})
            if i in (2, 5):
                info.classes.update({1: 2})
            videos[f"v{i}"] = info
        return videos

    def test_plan_covers_rare_class_in_golden_and_keeps_train(self):
        plan = video_split.plan_split(self._videos())
        self.assertEqual(set(plan), {f"v{i}" for i in range(8)})
        golden = [k for k, s in plan.items() if s == "golden"]
        self.assertTrue(any(k in ("v2", "v5") for k in golden))
        self.assertGreater(sum(1 for s in plan.values() if s == "train"), 3)

    def test_apply_moves_whole_videos(self):
        with tempfile.TemporaryDirectory() as tmp:
            dm = make_manager(Path(tmp))
            for i in range(6):
                for n in range(4):
                    sid = f"v{i}_{n}"
                    add_review_sample(dm, sid, f"v{i}.mp4")
                    img_dir, lbl_dir = dm.split_dirs("val" if n == 0 else "train")
                    (img_dir / f"{sid}.jpg").write_bytes(b"x")
                    (lbl_dir / f"{sid}.txt").write_text("0 0.5 0.5 0.1 0.1")
            videos, unknown = video_split.collect_videos(dm)
            self.assertEqual(unknown, 0)
            plan = video_split.plan_split(videos)
            video_split.apply_plan(dm, videos, plan)

            for key, target in plan.items():
                img_dir, lbl_dir = dm.split_dirs(target)
                idx = key[1]
                for n in range(4):
                    self.assertTrue((img_dir / f"v{idx}_{n}.jpg").is_file())
                    self.assertTrue((lbl_dir / f"v{idx}_{n}.txt").is_file())
            self.assertEqual(dm.load_video_splits()["v0.mp4"], plan["v0.mp4"])
            self.assertTrue(dm.baseline_reset_flag.is_file())


class ReviewPriorityTest(unittest.TestCase):

    def test_rare_class_beats_common_class_at_same_uncertainty(self):
        counts = {0: 445, 1: 11}
        common = {"confidence": 0.5, "classes": [0]}
        rare = {"confidence": 0.5, "classes": [1]}
        self.assertGreater(review_priority(rare, 0.5, 0.2, counts), review_priority(common, 0.5, 0.2, counts))

    def test_more_uncertain_wins_for_same_class(self):
        counts = {0: 100}
        near = {"confidence": 0.5, "classes": [0]}
        far = {"confidence": 0.95, "classes": [0]}
        self.assertGreater(review_priority(near, 0.5, 0.2, counts), review_priority(far, 0.5, 0.2, counts))

    def test_handles_empty_inputs(self):
        self.assertEqual(review_priority({"confidence": 0.0}, 0.5, 0.2, {}), 0.0)


class DecideTest(unittest.TestCase):

    @staticmethod
    def metrics(map50, per_class, names=("kill", "rare")):
        return {"map50": map50, "class_names": list(names), "per_class_ap50": per_class}

    def test_accepts_without_baseline(self):
        ok, _ = evaluation.decide(self.metrics(0.5, {"kill": 0.5}), None, {})
        self.assertTrue(ok)

    def test_rejects_overall_drop(self):
        base = self.metrics(0.79, {"kill": 0.8})
        ok, reason = evaluation.decide(self.metrics(0.73, {"kill": 0.75}), base, {"kill": 100})
        self.assertFalse(ok)
        self.assertIn("mAP50", reason)

    def test_tolerates_noise(self):
        base = self.metrics(0.790, {"kill": 0.8})
        ok, _ = evaluation.decide(self.metrics(0.787, {"kill": 0.8}), base, {"kill": 100})
        self.assertTrue(ok)

    def test_rejects_single_class_collapse_even_if_average_holds(self):
        base = self.metrics(0.70, {"kill": 0.7, "rare": 0.7})
        cand = self.metrics(0.72, {"kill": 0.95, "rare": 0.4})
        ok, reason = evaluation.decide(cand, base, {"kill": 200, "rare": 25})
        self.assertFalse(ok)
        self.assertIn("rare", reason)

    def test_ignores_class_with_too_few_instances(self):
        base = self.metrics(0.70, {"kill": 0.7, "rare": 0.7})
        cand = self.metrics(0.72, {"kill": 0.95, "rare": 0.4})
        ok, _ = evaluation.decide(cand, base, {"kill": 200, "rare": 3})
        self.assertTrue(ok)

    def test_class_change_is_not_compared(self):
        base = self.metrics(0.9, {"kill": 0.9}, names=("kill",))
        ok, _ = evaluation.decide(self.metrics(0.1, {"kill": 0.1}), base, {})
        self.assertTrue(ok)

    def test_class_change_still_catches_common_class_regression(self):
        # Reale Faelle: eine neue Klasse wird ergaenzt, aber eine BESTEHENDE Klasse bricht ein.
        # Die Gesamt-mAP50 ist wegen der neuen Klasse nicht vergleichbar, der Pro-Klasse-Check
        # fuer die gemeinsame Klasse "kill" muss trotzdem greifen.
        base = self.metrics(0.9, {"kill": 0.9}, names=("kill",))
        cand = self.metrics(0.5, {"kill": 0.3, "rare": 0.9}, names=("kill", "rare"))
        ok, reason = evaluation.decide(cand, base, {"kill": 50, "rare": 50})
        self.assertFalse(ok)
        self.assertIn("kill", reason)


if __name__ == "__main__":
    unittest.main()
