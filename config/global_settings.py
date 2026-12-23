"""
Speichert rechner-/dienstbezogene Einstellungen, die fuer ALLE Spiele gleich sind (LLM-Modell, Whisper-
Modellgroesse, Encoding ...), in config/global_settings.json.

Gespeichert werden nur Werte, die vom Standard abweichen (wie bei config/game_settings.py).
"""

import json
import os
import shutil
from pathlib import Path

SETTINGS_FILE = Path(__file__).resolve().parent / "global_settings.json"


def get_global_settings() -> dict:
    if not SETTINGS_FILE.is_file():
        return {}
    try:
        data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return dict(data) if isinstance(data, dict) else {}


def save_global_settings(values: dict) -> None:
    """Leere Werte entfernen die Datei (= alle Standardwerte)."""
    if not values:
        SETTINGS_FILE.unlink(missing_ok=True)
        return

    # Defekte Datei vor dem Ueberschreiben sichern, damit keine Einstellungen still verloren gehen
    if SETTINGS_FILE.is_file():
        try:
            json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            shutil.copy2(SETTINGS_FILE, SETTINGS_FILE.with_suffix(".json.corrupt"))

    tmp = SETTINGS_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(values, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, SETTINGS_FILE)
