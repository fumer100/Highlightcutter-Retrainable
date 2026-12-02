"""
Exportiert ein bestehendes YOLO-Dataset (Bilder + Labels) als Projekt mit
Vorannotationen (Predictions) in eine lokal laufende Label-Studio-Instanz.

Die Bilder werden dabei tatsaechlich zu Label Studio hochgeladen (echte,
zusaetzliche Kopie dort) - es wird NICHT der Local-Files-Storage verwendet.

Nutzung (PowerShell):
    $env:LABEL_STUDIO_TOKEN = "<dein-api-token>"
    python -m app.export.label_studio_export --game "The Finals" --splits train val

Der Import ist idempotent: bereits hochgeladene Bilder werden anhand einer
lokalen Zuordnungsdatei (<dataset>/label_studio_import_state.json) uebersprungen.
Ein Abbruch (z.B. Strg+C) und erneuter Lauf wiederholt also nicht alles von vorne.
Diese Datei liegt unter datasets/ und wird daher nie committed (siehe .gitignore).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import requests
from PIL import Image

from config.games import GAMES, Game

# Pfade relativ zum Dataset-Root (DatasetManager-Konvention, siehe dataset_manager.py)
SPLIT_DIRS = {
    "train": ("images/train", "labels/train"),
    "val": ("images/val", "labels/val"),
    "golden": ("golden/images", "golden/labels"),
}

STATE_FILENAME = "label_studio_import_state.json"
SAVE_STATE_EVERY = 25


def _xml_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def build_label_config(classes: list[str]) -> str:
    """Baut eine einfache Image+RectangleLabels-Konfiguration aus den Spiel-Klassen."""
    labels = "\n".join(f'    <Label value="{_xml_escape(c)}"/>' for c in classes)
    return (
        '<View>\n'
        '  <Image name="image" value="$image"/>\n'
        '  <RectangleLabels name="label" toName="image">\n'
        f'{labels}\n'
        '  </RectangleLabels>\n'
        '</View>'
    )


def yolo_line_to_result(line: str, classes: list[str], img_w: int, img_h: int) -> dict | None:
    """Wandelt eine YOLO-Label-Zeile (class cx cy w h, alle normiert 0..1) in ein
    Label-Studio-Prediction-Result (Prozentwerte) um. None bei ungueltiger Zeile."""
    parts = line.split()
    if len(parts) < 5:
        return None
    try:
        cls_id = int(float(parts[0]))
        cx, cy, w, h = (float(p) for p in parts[1:5])
    except ValueError:
        return None
    if not (0 <= cls_id < len(classes)):
        return None
    x = max(0.0, (cx - w / 2) * 100)
    y = max(0.0, (cy - h / 2) * 100)
    return {
        "original_width": img_w,
        "original_height": img_h,
        "image_rotation": 0,
        "value": {
            "x": x,
            "y": y,
            "width": w * 100,
            "height": h * 100,
            "rotation": 0,
            "rectanglelabels": [classes[cls_id]],
        },
        "from_name": "label",
        "to_name": "image",
        "type": "rectanglelabels",
    }


class LabelStudioClient:
    def __init__(self, url: str, token: str, timeout: float = 60.0):
        self.base = url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers["Authorization"] = f"Token {token}"

    def find_project(self, title: str) -> int | None:
        page = 1
        while True:
            resp = self.session.get(
                f"{self.base}/api/projects/",
                params={"page": page, "page_size": 100},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            results = data.get("results", data if isinstance(data, list) else [])
            for proj in results:
                if proj.get("title") == title:
                    return proj["id"]
            if not data.get("next"):
                return None
            page += 1

    def create_project(self, title: str, label_config: str) -> int:
        resp = self.session.post(
            f"{self.base}/api/projects/",
            json={"title": title, "label_config": label_config},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()["id"]

    def upload_image(self, project_id: int, image_path: Path) -> int:
        """Laedt ein einzelnes Bild hoch und gibt die neu erzeugte Task-ID zurueck."""
        with open(image_path, "rb") as f:
            resp = self.session.post(
                f"{self.base}/api/projects/{project_id}/import",
                params={"return_task_ids": "true"},
                files={"file": (image_path.name, f, "image/jpeg")},
                timeout=self.timeout,
            )
        resp.raise_for_status()
        data = resp.json()

        # Enterprise/Cloud-Editionen importieren asynchron ({"import": <id>}),
        # die lokale Community-Edition synchron (direkt mit task_ids).
        if "import" in data and "task_ids" not in data:
            data = self._wait_for_async_import(project_id, data["import"])

        task_ids = data.get("task_ids") or []
        if not task_ids:
            raise RuntimeError(f"Kein Task fuer {image_path.name} erstellt: {data}")
        return task_ids[0]

    def _wait_for_async_import(self, project_id: int, import_id: int, poll_interval: float = 1.0) -> dict:
        while True:
            resp = self.session.get(
                f"{self.base}/api/projects/{project_id}/imports/{import_id}",
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            if data.get("status") in ("completed", "failed", "error"):
                return data
            time.sleep(poll_interval)

    def create_prediction(self, task_id: int, results: list[dict], model_version: str):
        resp = self.session.post(
            f"{self.base}/api/predictions/",
            json={"task": task_id, "result": results, "model_version": model_version},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()


def load_state(state_file: Path) -> dict:
    if state_file.is_file():
        try:
            return json.loads(state_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    return {}


def save_state(state_file: Path, state: dict):
    state_file.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def run_import(game: Game, splits: list[str], client: LabelStudioClient, project_title: str) -> None:
    project_id = client.find_project(project_title)
    if project_id is None:
        project_id = client.create_project(project_title, build_label_config(game.classes))
        print(f"Projekt '{project_title}' angelegt (id={project_id}).")
    else:
        print(f"Bestehendes Projekt '{project_title}' gefunden (id={project_id}), Tasks werden ergaenzt.")

    state_file = game.dataset_path / STATE_FILENAME
    state = load_state(state_file)

    total = imported = skipped = failed = 0
    try:
        for split in splits:
            img_rel, lbl_rel = SPLIT_DIRS[split]
            img_dir = game.dataset_path / img_rel
            lbl_dir = game.dataset_path / lbl_rel
            if not img_dir.is_dir():
                print(f"[{split}] uebersprungen, Ordner fehlt: {img_dir}")
                continue

            images = sorted(img_dir.glob("*.jpg"))
            print(f"[{split}] {len(images)} Bilder gefunden")

            for img_path in images:
                total += 1
                key = f"{split}/{img_path.stem}"
                if key in state:
                    skipped += 1
                    continue

                label_path = lbl_dir / f"{img_path.stem}.txt"
                try:
                    with Image.open(img_path) as im:
                        img_w, img_h = im.size

                    results = []
                    if label_path.is_file():
                        for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                            res = yolo_line_to_result(line, game.classes, img_w, img_h)
                            if res:
                                res["id"] = f"r{len(results)}"
                                results.append(res)

                    task_id = client.upload_image(project_id, img_path)
                    if results:
                        client.create_prediction(task_id, results, model_version=f"yolo-import-{split}")

                    state[key] = task_id
                    imported += 1
                except Exception as e:
                    failed += 1
                    print(f"  FEHLER bei {img_path.name}: {e}")

                if total % SAVE_STATE_EVERY == 0:
                    save_state(state_file, state)
                    print(f"  ... {imported} importiert, {skipped} uebersprungen, {failed} Fehler")
    finally:
        save_state(state_file, state)

    print(f"Fertig: {imported} importiert, {skipped} uebersprungen (schon vorhanden), {failed} Fehler.")
    if failed:
        print("Hinweis: Fehlgeschlagene Bilder sind NICHT im Status-File vermerkt - "
              "ein erneuter Lauf versucht sie automatisch wieder.")


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--game", default="The Finals", help="Name wie in config/games.json")
    parser.add_argument(
        "--splits", nargs="+", default=["train", "val"], choices=sorted(SPLIT_DIRS),
        help="Welche Dataset-Teile importiert werden (Default: train val)",
    )
    parser.add_argument("--url", default=os.environ.get("LABEL_STUDIO_URL", "http://localhost:8080"))
    parser.add_argument(
        "--token", default=os.environ.get("LABEL_STUDIO_TOKEN"),
        help="API-Token; wird aus LABEL_STUDIO_TOKEN gelesen, falls nicht angegeben",
    )
    parser.add_argument(
        "--project", default=None,
        help="Projektname in Label Studio (Default: Spielname). Wird angelegt, falls nicht vorhanden.",
    )
    args = parser.parse_args(argv)

    if not args.token:
        sys.exit("Kein API-Token angegeben: --token verwenden oder LABEL_STUDIO_TOKEN setzen.")

    if args.game not in GAMES:
        sys.exit(f"Unbekanntes Spiel '{args.game}'. Verfuegbar: {', '.join(GAMES)}")

    game = GAMES[args.game]
    project_title = args.project or game.name

    client = LabelStudioClient(args.url, args.token)
    run_import(game, args.splits, client, project_title)


if __name__ == "__main__":
    main()
