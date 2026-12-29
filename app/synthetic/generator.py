"""
Erzeugt einen YOLO-Trainingsdatensatz aus Beispiel-PNGs pro Klasse und echten Hintergrund-Frames.
Labels entstehen automatisch beim Einsetzen. Ein Teil der Bilder bleibt absichtlich ohne Objekt (Negativbilder),
damit das Modell nicht auf jedem Hintergrund etwas "sieht".

Ausgabe: <out_dir>/images/{train,val}/*.jpg, labels/{train,val}/*.txt, dataset.yaml
"""

import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml


@dataclass
class SyntheticConfig:
    width: int = 1280
    height: int = 720
    asset_reference_width: int = 2560  # Breite der Frames, aus denen die Beispiel-PNGs stammen (Skalierung auf width)
    negative_ratio: float = 0.35  # Anteil Bilder ganz ohne Objekt
    count_weights: tuple = (0.5, 0.3, 0.2)  # Wahrscheinlichkeit fuer 1, 2, 3 Objekte pro Bild
    scale_range: tuple = (0.85, 1.15)
    alpha_range: tuple = (0.85, 1.0)  # Deckkraft (HUD-Einblendungen sind oft leicht durchsichtig)
    brightness_range: tuple = (0.85, 1.15)
    blur_prob: float = 0.25
    jpeg_quality: tuple = (70, 95)
    feather_px: int = 2  # weiche Kante bei rechteckigen Ausschnitten ohne Transparenz
    val_ratio: float = 0.15
    max_place_tries: int = 25


def _soft_alpha(asset: np.ndarray, feather: int) -> np.ndarray:
    """Alpha 0-1. Voll deckende Ausschnitte bekommen eine weiche Kante, damit kein harter Rahmen entsteht."""
    alpha = asset[..., 3].astype(np.float32) / 255.0
    if feather > 0 and alpha.min() > 0.99:
        mask = np.ones(alpha.shape, dtype=np.float32)
        f = min(feather, alpha.shape[0] // 3, alpha.shape[1] // 3)
        if f > 0:
            mask[:f, :] = mask[-f:, :] = 0
            mask[:, :f] = mask[:, -f:] = 0
            k = 2 * f + 1
            alpha = np.clip(cv2.GaussianBlur(mask, (k, k), f / 2) * 1.6, 0, 1)
    return alpha


def _iou(a, b) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    iw = max(0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / union if union > 0 else 0.0


def _prepare_asset(asset: np.ndarray, rng: random.Random, cfg: SyntheticConfig):
    """Skaliert/faerbt ein Beispielbild zufaellig. Gibt (BGR float32, alpha float32) zurueck."""
    scale = cfg.width / cfg.asset_reference_width * rng.uniform(*cfg.scale_range)
    h, w = asset.shape[:2]
    new_w = max(2, int(round(w * scale)))
    new_h = max(2, int(round(h * scale)))
    if new_w > cfg.width:  # z.B. ein bildbreiter Banner
        new_h = max(2, int(round(new_h * cfg.width / new_w)))
        new_w = cfg.width
    new_h = min(new_h, cfg.height)
    resized = cv2.resize(asset, (new_w, new_h), interpolation=cv2.INTER_AREA)

    alpha = _soft_alpha(resized, cfg.feather_px) * rng.uniform(*cfg.alpha_range)
    color = resized[..., :3].astype(np.float32) * rng.uniform(*cfg.brightness_range)
    if rng.random() < cfg.blur_prob:
        color = cv2.GaussianBlur(color, (3, 3), 0)
    return np.clip(color, 0, 255), alpha


def compose_image(background: np.ndarray, placements: list[tuple[str, np.ndarray]], classes: list[str],
                  rng: random.Random, cfg: SyntheticConfig) -> tuple[np.ndarray, list[str]]:
    """Setzt die Beispielbilder auf den Hintergrund. placements: [(Klassenname, BGRA-Beispiel)]."""
    canvas = cv2.resize(background, (cfg.width, cfg.height), interpolation=cv2.INTER_AREA).astype(np.float32)
    boxes: list[tuple[int, int, int, int]] = []
    labels: list[str] = []

    for name, asset in placements:
        color, alpha = _prepare_asset(asset, rng, cfg)
        h, w = color.shape[:2]
        for _ in range(cfg.max_place_tries):
            x = rng.randint(0, cfg.width - w)
            y = rng.randint(0, cfg.height - h)
            box = (x, y, x + w, y + h)
            if all(_iou(box, other) == 0 for other in boxes):
                break
        else:
            continue  # kein freier Platz: Objekt weglassen statt ueberlappende Labels zu erzeugen

        region = canvas[y:y + h, x:x + w]
        canvas[y:y + h, x:x + w] = region * (1 - alpha[..., None]) + color * alpha[..., None]
        boxes.append(box)
        cx, cy = (x + w / 2) / cfg.width, (y + h / 2) / cfg.height
        labels.append(f"{classes.index(name)} {cx:.6f} {cy:.6f} {w / cfg.width:.6f} {h / cfg.height:.6f}")

    return np.clip(canvas, 0, 255).astype(np.uint8), labels


def generate_dataset(assets: dict[str, list[np.ndarray]], background_paths: list, classes: list[str],
                     out_dir, count: int, cfg: SyntheticConfig | None = None, seed: int = 0,
                     progress_callback=None, cancel_event=None) -> dict:
    """Schreibt `count` Bilder samt Labels. Gibt eine Statistik (Bilder, Objekte pro Klasse) zurueck.
    progress_callback(fertig, gesamt) wird regelmaessig aufgerufen; ein gesetztes cancel_event bricht ab."""
    cfg = cfg or SyntheticConfig()
    if not assets:
        raise ValueError("Keine Beispielbilder gefunden.")
    if not background_paths:
        raise ValueError("Keine Hintergrund-Frames angegeben.")
    unknown = [name for name in assets if name not in classes]
    if unknown:
        raise ValueError(f"Beispielbilder fuer unbekannte Klassen: {', '.join(unknown)}")

    rng = random.Random(seed)
    out = Path(out_dir)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    available = sorted(assets)
    per_class = {name: 0 for name in classes}
    negatives = 0
    # Klassen gleichmaessig abwechseln, damit auch seltene Klassen genug Beispiele bekommen
    class_cycle: list[str] = []

    for i in range(count):
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Vorgang abgebrochen.")
        if progress_callback is not None and i % 50 == 0:
            progress_callback(i, count)
        split = "val" if rng.random() < cfg.val_ratio else "train"
        background = cv2.imdecode(np.fromfile(str(rng.choice(background_paths)), dtype=np.uint8), cv2.IMREAD_COLOR)
        if background is None:
            continue

        placements: list[tuple[str, np.ndarray]] = []
        if rng.random() >= cfg.negative_ratio:
            n_objects = rng.choices([1, 2, 3], weights=cfg.count_weights)[0]
            for _ in range(n_objects):
                if not class_cycle:
                    class_cycle = available[:]
                    rng.shuffle(class_cycle)
                name = class_cycle.pop()
                placements.append((name, rng.choice(assets[name])))

        image, labels = compose_image(background, placements, classes, rng, cfg)
        if not labels:
            negatives += 1
        for line in labels:
            per_class[classes[int(line.split()[0])]] += 1

        stem = f"synth_{i:06d}"
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(*cfg.jpeg_quality)])
        if not ok:
            continue
        encoded.tofile(str(out / "images" / split / f"{stem}.jpg"))
        (out / "labels" / split / f"{stem}.txt").write_text("\n".join(labels), encoding="utf-8")

    if progress_callback is not None:
        progress_callback(count, count)
    (out / "dataset.yaml").write_text(
        yaml.safe_dump({"path": str(out.resolve()), "train": "images/train", "val": "images/val",
                        "names": dict(enumerate(classes))}, allow_unicode=True, sort_keys=False),
        encoding="utf-8")
    return {"images": count, "negatives": negatives, "objects_per_class": per_class}
