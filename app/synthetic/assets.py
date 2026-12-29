"""
Beispiel-PNGs pro Klasse laden (und fuer Experimente aus einem echten Datensatz ausschneiden).

Ordnerstruktur: <assets_dir>/<Klassenname>/<beliebig>.png  - mehrere Bilder pro Klasse = mehrere Erscheinungsbilder.
PNGs mit Transparenz werden an der sichtbaren Flaeche beschnitten; rechteckige Ausschnitte ohne Transparenz gehen
auch (der Generator blendet deren Raender weich aus).
"""

import random
from pathlib import Path

import cv2
import numpy as np

IMAGE_SUFFIXES = {".png", ".webp"}
ALPHA_VISIBLE = 8  # Alpha ab diesem Wert (0-255) zaehlt als sichtbar


def _to_bgra(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 3:
        alpha = np.full(image.shape[:2], 255, dtype=np.uint8)
        return np.dstack([image, alpha])
    return image


def trim_transparent(image: np.ndarray) -> np.ndarray | None:
    """Schneidet vollstaendig transparente Raender ab. None, wenn nichts Sichtbares uebrig ist."""
    ys, xs = np.where(image[..., 3] >= ALPHA_VISIBLE)
    if len(ys) == 0:
        return None
    return image[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def load_assets(assets_dir, classes: list[str]) -> dict[str, list[np.ndarray]]:
    """Laedt pro Klasse alle Bilder (BGRA). Klassen ohne Bild fehlen im Ergebnis; der Aufrufer entscheidet."""
    assets: dict[str, list[np.ndarray]] = {}
    for name in classes:
        folder = Path(assets_dir) / name
        if not folder.is_dir():
            continue
        images = []
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            data = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if data is None:
                continue
            trimmed = trim_transparent(_to_bgra(data))
            if trimmed is not None and min(trimmed.shape[:2]) >= 4:
                images.append(np.ascontiguousarray(trimmed))
        if images:
            assets[name] = images
    return assets


def crop_assets_from_dataset(images_dir, labels_dir, classes: list[str], out_dir, per_class: int = 3,
                             seed: int = 0, min_side_px: int = 12) -> dict[str, int]:
    """
    Experiment: schneidet aus einem echten, gelabelten Datensatz pro Klasse `per_class` Boxen als PNG aus -
    so wie du sie beim Anlegen eines Spiels als Beispiele liefern wuerdest. Gibt {Klasse: Anzahl} zurueck.
    """
    rng = random.Random(seed)
    boxes: dict[int, list[tuple[Path, tuple]]] = {i: [] for i in range(len(classes))}
    for label_path in sorted(Path(labels_dir).glob("*.txt")):
        image_path = Path(images_dir) / f"{label_path.stem}.jpg"
        if not image_path.exists():
            continue
        for line in label_path.read_text().splitlines():
            parts = line.split()
            if len(parts) == 5 and int(parts[0]) in boxes:
                boxes[int(parts[0])].append((image_path, tuple(float(v) for v in parts[1:])))

    saved: dict[str, int] = {}
    for class_id, name in enumerate(classes):
        candidates = boxes[class_id]
        rng.shuffle(candidates)
        folder = Path(out_dir) / name
        folder.mkdir(parents=True, exist_ok=True)
        count = 0
        for image_path, (cx, cy, w, h) in candidates:
            if count >= per_class:
                break
            image = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
            ih, iw = image.shape[:2]
            x0, x1 = int(round((cx - w / 2) * iw)), int(round((cx + w / 2) * iw))
            y0, y1 = int(round((cy - h / 2) * ih)), int(round((cy + h / 2) * ih))
            crop = image[max(0, y0):y1, max(0, x0):x1]
            if min(crop.shape[:2]) < min_side_px:
                continue
            ok, encoded = cv2.imencode(".png", crop)
            if ok:
                encoded.tofile(str(folder / f"{count + 1}.png"))
                count += 1
        saved[name] = count
    return saved
