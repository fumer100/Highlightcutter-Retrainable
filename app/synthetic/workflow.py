"""
Synthetischer Kaltstart (Beta) fuer ein Spiel: Beispiel-PNGs und Hintergrund-Frames ablegen, daraus einen
YOLO-Datensatz erzeugen. Alles liegt getrennt vom echten Datensatz unter <dataset_path>/synthetic/, damit
synthetische Bilder weder in die Statistik (adaptive Schwellen) noch ins Review/Golden Set geraten.

    synthetic/assets/<Klasse>/N.png     Beispielbilder (vom Nutzer)
    synthetic/backgrounds/*.jpg         echte Frames aus den Spielvideos
    synthetic/images|labels/{train,val} erzeugter Datensatz
"""

import shutil
from pathlib import Path

import cv2
import numpy as np

from app.core.bootstrap import plan_bootstrap_timestamps
from app.synthetic.assets import IMAGE_SUFFIXES, load_assets
from app.synthetic.generator import SyntheticConfig, generate_dataset

SYNTHETIC_DIRNAME = "synthetic"
BACKGROUND_TARGET = 150
SYNTHETIC_IMAGE_COUNT = 2000
OUTPUT_WIDTH = 1280


def synthetic_dir(dataset_path) -> Path:
    return Path(dataset_path) / SYNTHETIC_DIRNAME


def validate_assets(assets: dict, classes: list[str]) -> None:
    """Prueft Klassen und Dateien, ohne etwas zu veraendern (Aufruf VOR dem Anlegen eines Spiels)."""
    unknown = [name for name in assets if name not in classes]
    if unknown:
        raise ValueError(f"Beispielbilder fuer unbekannte Klasse: {unknown[0]}")
    for paths in assets.values():
        for path in (Path(p) for p in (paths or []) if p):
            if path.suffix.lower() not in IMAGE_SUFFIXES or not path.is_file():
                raise ValueError(f"'{path.name}' ist keine PNG-/WebP-Datei oder wurde nicht gefunden.")
            if cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED) is None:
                raise ValueError(f"'{path.name}' konnte nicht als Bild gelesen werden.")


def import_assets(dataset_path, assets: dict, classes: list[str]) -> dict[str, int]:
    """Kopiert die gewaehlten Beispielbilder nach synthetic/assets/<Klasse>/ (ersetzt vorhandene der Klasse).
    Gibt {Klasse: Anzahl} zurueck."""
    validate_assets(assets, classes)
    root = synthetic_dir(dataset_path) / "assets"
    saved: dict[str, int] = {}
    for name, paths in assets.items():
        paths = [Path(p) for p in (paths or []) if p]
        if not paths:
            continue
        folder = root / name
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        for n, path in enumerate(paths, start=1):
            shutil.copy2(path, folder / f"{n}{path.suffix.lower()}")
        saved[name] = len(paths)
    return saved


def extract_backgrounds(video_paths: list, dataset_path, target: int = BACKGROUND_TARGET,
                        progress_callback=None, cancel_event=None) -> int:
    """Legt ca. `target` gleichmaessig verteilte Frames der Videos als Hintergruende ab (Originalaufloesung)."""
    out = synthetic_dir(dataset_path) / "backgrounds"
    out.mkdir(parents=True, exist_ok=True)

    durations = []
    for path in video_paths:
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        cap.release()
        durations.append(frames / fps if fps > 0 else 0.0)

    plan = plan_bootstrap_timestamps(durations, target)
    total = sum(len(t) for t in plan)
    written = 0
    for video_idx, (path, timestamps) in enumerate(zip(video_paths, plan)):
        cap = cv2.VideoCapture(str(path))
        try:
            for ts in timestamps:
                if cancel_event is not None and cancel_event.is_set():
                    raise RuntimeError("Vorgang abgebrochen.")
                cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
                ok, frame = cap.read()
                if ok:
                    cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(
                        str(out / f"bg_{video_idx:02d}_{written:04d}.jpg"))
                    written += 1
                if progress_callback is not None and total:
                    progress_callback("Hintergruende", 100.0 * written / total)
        finally:
            cap.release()
    return written


def synthetic_status(dataset_path, classes: list[str]) -> dict:
    """Kurzstatus fuers UI. ready = es gibt Beispielbilder UND Hintergruende, also laesst sich etwas erzeugen."""
    root = synthetic_dir(dataset_path)
    assets = load_assets(root / "assets", classes) if (root / "assets").is_dir() else {}
    backgrounds = len(list((root / "backgrounds").glob("*.jpg"))) if (root / "backgrounds").is_dir() else 0
    generated = len(list((root / "images" / "train").glob("*.jpg"))) if (root / "images" / "train").is_dir() else 0
    return {
        "ready": bool(assets) and backgrounds > 0,
        "assetClasses": len(assets),
        "totalClasses": len(classes),
        "assetImages": sum(len(v) for v in assets.values()),
        "missingClasses": [c for c in classes if c not in assets],
        "backgrounds": backgrounds,
        "generated": generated,
    }


def build_synthetic_dataset(dataset_path, classes: list[str], count: int = SYNTHETIC_IMAGE_COUNT, seed: int = 0,
                            progress_callback=None, cancel_event=None) -> dict:
    """Erzeugt den synthetischen Datensatz neu (alte Bilder werden ersetzt). Beispielbilder und Hintergruende
    bleiben unangetastet. Ausgabegroesse: 1280 px Breite im Seitenverhaeltnis der Hintergrund-Frames; die Skalierung
    der Beispielbilder richtet sich nach der Aufloesung dieser Frames (PNGs sollten in Videoaufloesung vorliegen)."""
    root = synthetic_dir(dataset_path)
    assets = load_assets(root / "assets", classes)
    backgrounds = sorted((root / "backgrounds").glob("*.jpg")) if (root / "backgrounds").is_dir() else []
    if not assets:
        raise ValueError("Es sind keine Beispiel-PNGs vorhanden.")
    if not backgrounds:
        raise ValueError("Es sind keine Hintergrund-Frames vorhanden (Spiel mit Video(s) anlegen).")

    first = cv2.imdecode(np.fromfile(str(backgrounds[0]), dtype=np.uint8), cv2.IMREAD_COLOR)
    native_h, native_w = first.shape[:2]
    cfg = SyntheticConfig(width=OUTPUT_WIDTH, height=int(round(OUTPUT_WIDTH * native_h / native_w)),
                          asset_reference_width=native_w)

    for folder in ("images", "labels"):
        shutil.rmtree(root / folder, ignore_errors=True)
    stats = generate_dataset(assets, backgrounds, classes, root, count, cfg, seed,
                             progress_callback=progress_callback, cancel_event=cancel_event)
    stats["missing_classes"] = [c for c in classes if c not in assets]
    return stats
