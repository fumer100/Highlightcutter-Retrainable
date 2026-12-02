import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app.dataset.dataset_manager import DatasetManager
from app.training.trainer import Trainer
from config.games import GAMES, Game


def _make_manager(root: Path) -> DatasetManager:
    GAMES["TrainerTestGame"] = Game(
        name="TrainerTestGame", model_path=root / "models" / "current.pt",
        dataset_path=root / "ds", review_queue_path=root / "rq", classes=["kill", "rare"],
    )
    return DatasetManager("TrainerTestGame")


class _FakeYOLO:
    """Ersetzt ultralytics.YOLO in app.training.trainer - zeichnet auf, mit welchem
    Pfad sie konstruiert wurde (Startgewichte), und simuliert ein `train()`, das eine
    (ungueltige, aber vorhandene) best.pt ins erwartete Verzeichnis schreibt. Die
    anschliessende Bewertung (evaluation.evaluate_weights) laedt die echte ultralytics.YOLO
    auf diese ungueltige Datei und schlaegt dadurch fehl -> Trainer._evaluate_candidate()
    faengt das (bestehendes "fail-open"-Verhalten) ab und akzeptiert ohne Vergleich -
    genau das wollen wir hier: wir testen NUR, von welchen Gewichten aus gestartet wird,
    nicht die Bewertungslogik selbst (die ist in test_split_and_eval.py abgedeckt)."""

    constructed_with = []

    def __init__(self, path):
        _FakeYOLO.constructed_with.append(str(path))

    def add_callback(self, *a, **k):
        pass

    def train(self, **kwargs):
        save_dir = Path(kwargs["project"]) / kwargs["name"]
        (save_dir / "weights").mkdir(parents=True, exist_ok=True)
        (save_dir / "weights" / "best.pt").write_bytes(b"not a real checkpoint")
        return SimpleNamespace(save_dir=str(save_dir))


class TrainerFromScratchTest(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.dm = _make_manager(self.root)
        _FakeYOLO.constructed_with = []
        self._patches = [
            patch("app.training.trainer.YOLO", _FakeYOLO),
        ]
        for p in self._patches:
            p.start()
            self.addCleanup(p.stop)

    def _trainer(self) -> Trainer:
        base_weights = self.root / "yolo26n.pt"
        base_weights.write_bytes(b"base")
        return Trainer(self.dm, model_path=str(self.dm.game.model_path), base_weights=str(base_weights))

    def test_uses_base_weights_when_no_model_exists_yet(self):
        trainer = self._trainer()
        self.assertFalse(trainer.model_path.exists())
        trainer.train(epochs=1)
        self.assertEqual(_FakeYOLO.constructed_with, [str(trainer.base_weights)])

    def test_continues_from_current_model_by_default(self):
        trainer = self._trainer()
        trainer.model_path.parent.mkdir(parents=True, exist_ok=True)
        trainer.model_path.write_bytes(b"existing current.pt")

        trainer.train(epochs=1)

        self.assertEqual(_FakeYOLO.constructed_with, [str(trainer.model_path)])

    def test_from_scratch_ignores_existing_model_and_uses_base_weights(self):
        trainer = self._trainer()
        trainer.model_path.parent.mkdir(parents=True, exist_ok=True)
        trainer.model_path.write_bytes(b"existing current.pt")

        trainer.train(epochs=1, from_scratch=True)

        self.assertEqual(_FakeYOLO.constructed_with, [str(trainer.base_weights)])


if __name__ == "__main__":
    unittest.main()
