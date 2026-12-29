"""
Lokaler Flask-Server als Ersatz fuer die pywebview-Variante (app/webui/api.py +
main.py), die auf manchen Windows-Systemen wegen eines pythonnet/WinForms-Bugs
abstuerzt ("window.native...: maximum recursion depth exceeded"). Hier laeuft
ein ganz normaler lokaler Webserver, den man im normalen Browser oeffnet.

Start: python app/webui/server.py  ->  http://127.0.0.1:8765 im Browser oeffnen.

Die Business-Logik (Schneiden, Pseudo-Labeling, Training, Dataset-Verwaltung)
ist identisch zu app/webui/api.py, nur die Uebertragung ist jetzt HTTP/JSON +
Server-Sent-Events statt der pywebview-JS-Bruecke.
"""

import dataclasses
import hashlib
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
from tkinter import filedialog
import webbrowser
from pathlib import Path

from flask import Flask, Response, abort, jsonify, request, send_file, send_from_directory

root_path = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if root_path not in sys.path:
    sys.path.insert(0, root_path)

from app.cutter.highlight_cutter_pointbased import (
    Config, analyze_fcpxml_source, export_fcpxml_timeline, preload_yolo_events, probe_video_format,
    process_video, write_combined_fcpxml_timeline,
)
from app.cutter.coop_sync import PerspectiveSyncSpec
from app.cutter.coop_multicam import export_coop_multicam_fcpxml
from app.core.pipeline_controller import (
    COLLECT_EVENT_SHARE, COLLECT_MIN_CONFIDENCE, PipelineController, split_quota, video_duration,
)
from app.core.bootstrap import BOOTSTRAP_FRAME_TARGET, FIRST_MODEL_MIN_LABELED, extract_bootstrap_frames
from app.core.adaptive_thresholds import resolve_ml_params
from app.core.fast_scan import collect_events
from app.export.naming import build_combined_stem, build_timeline_stems, resolve_stems
from app.export.combine import find_format_mismatch, format_label
from app.synthetic.workflow import (
    build_synthetic_dataset, extract_backgrounds, import_assets, synthetic_status, validate_assets,
)
from app.scoring.transcriber import count_audio_streams
from app.core.model_tester import test_model_on_video
from app.dataset.dataset_manager import DatasetManager
from app.extractor.frame_extractor import FrameExtractor
from app.training.trainer import Trainer
from app.training.training_history import append_history, build_training_overview, compute_dataset_snapshot
from config.game_settings import get_game_settings, pop_game_settings, save_game_settings
from config.global_settings import get_global_settings, save_global_settings
from config.games import (
    GAMES,
    GAMES_CONFIG_FILE,
    PROJECT_ROOT,
    GamesConfigError,
    reload_games,
)

FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"
OUTPUT_DIR = r"D:\EDITED CLIPS\Skript Cutted\Fertig zur Finalisierung"
# COOP-Multicam-Cutter (mehrere Perspektiven -> ein Schnitt) - bewusst in einem eigenen
# Unterordner, klar getrennt vom klassischen Single-Video-Workflow.
COOP_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "COOP")

SETTINGS_SCHEMA = [
    ("export_name_prefix", "Export: Namenspraefix (FCPXML + Logs)", "text", "Praefix vor dem Dateinamen der FCPXML-Timeline und ihrer Log-Dateien, z.B. 'timeline - ' ergibt 'timeline - <Name>.fcpxml' und 'timeline - <Name>_log.txt'. Der Name ist auch der Timeline-Name in DaVinci Resolve. Leer = kein Praefix. Den Namen selbst gibst du im Popup nach dem Klick auf einen FCPXML-Button ein (Standard = Praefix + Videoname)"),
    ("ignore_audio", "Nur YOLO-Events (Audio ignorieren)", "bool", "Audio wird bei der Clip-Erkennung gar nicht beachtet: keine Audio-Peaks, kein Lautstaerke-Bonus, keine Stille-Luecken (Stufe 2) und kein Mikro-Trim (Stufe 3). Nur YOLO-Events bestimmen die Clips. Die Audio-Einstellungen (Peaks, Lautstaerke-Bonus, Stufe 2/3) werden dann ausgeblendet"),
    ("audio_threshold_percentile", "Audio Peak-Threshold Percentile", "float", "Ab welchem RMS-Percentile ein Audio-Punkt zaehlt (hoch = nur sehr laute Stellen)"),
    ("cluster_max_gap_sec", "Cluster Max. Abstand (s)", "float", "Max. Abstand (s) zwischen Punkten im selben Cluster"),
    ("audio_pre_buffer_sec", "Audio Pre-Buffer (s)", "float", "Puffer VOR einem Audio-Peak-Cluster"),
    ("yolo_pre_buffer_sec", "YOLO Pre-Buffer (s)", "float", "Puffer VOR einem YOLO-Event-Cluster"),
    ("base_post_buffer_sec", "Basis Post-Buffer (s)", "float", "Basis-Nachlaufzeit nach letztem Punkt im Cluster"),
    ("loud_threshold_percentile", "Lautstaerke Threshold Percentile", "float", "Ab wann ein Sample im Fenster als 'laut' gilt (fuer Post-Buffer-Wachstum)"),
    ("loud_growth_per_sec", "Lautstaerke Wachstum pro Sek.", "float", "Post-Buffer-Zuwachs pro Sekunde lauter Zeit im Fenster"),
    ("loud_growth_max_sec", "Lautstaerke Wachstum Max. (s)", "float", "Kappung des lautstaerke-bedingten Post-Buffer-Zuwachses"),
    ("size_bonus_per_point_sec", "Cluster-Groessen-Bonus pro Punkt (s)", "float", "Bonus-Sekunden pro zusaetzlichem Punkt im Cluster"),
    ("size_bonus_max_sec", "Cluster-Groessen-Bonus Max. (s)", "float", "Kappung des Groessen-Bonus"),
    ("density_bonus_enabled", "Dichte-Bonus aktiv", "bool", "Ob dichter beieinanderliegende Punkte einen staerkeren Bonus bekommen"),
    ("density_reference_gap_sec", "Dichte Referenz-Abstand (s)", "float", "Bei diesem Abstand = Bonus-Faktor 1.0"),
    ("density_bonus_max_multiplier", "Dichte Max. Multiplikator", "float", "Maximaler Multiplikator auf den Groessen-Bonus bei sehr dichten Clustern"),
    ("min_cluster_confidence_enabled", "Rausch-Filter aktiv", "bool", "Ob isolierte Einzel-Punkte ein kuerzeres Fenster bekommen"),
    ("isolated_point_post_buffer_sec", "Einzel-Punkt Post-Buffer (s)", "float", "Post-Buffer fuer isolierte Einzel-Punkte (wenn Rausch-Filter aktiv)"),
    ("discard_isolated_audio_points", "Isolierte Audio-Punkte verwerfen", "bool", "Isolierte Audio-Einzel-Punkte komplett verwerfen"),
    ("max_clip_duration_sec", "Max. Clip-Laenge (s)", "float", "Sicherheitslimit: maximale Laenge eines einzelnen Clips"),
    ("enable_internal_gap_removal", "Stufe 2: Luecken entfernen", "bool", "Lange Stille-Abschnitte innerhalb eines Clips herausschneiden"),
    ("internal_silence_threshold_percentile", "Stufe 2: Stille-Threshold Percentile", "float", "Unter diesem Percentile gilt ein Sample als 'still'"),
    ("internal_min_gap_sec", "Stufe 2: Min. Luecken-Laenge (s)", "float", "Mindest-Stilledauer bevor intern geschnitten wird"),
    ("internal_gap_padding_sec", "Stufe 2: Luecken-Padding (s)", "float", "Puffer vor/nach der internen Luecke der erhalten bleibt"),
    ("enable_micro_trim", "Stufe 3: Mikro-Trimming aktiv", "bool", "Schnittkanten auf naechste leise Stelle snappen"),
    ("micro_trim_search_window_sec", "Stufe 3: Trim Suchfenster (s)", "float", "Wie weit links/rechts nach einer leisen Stelle gesucht wird"),
    ("micro_trim_silence_percentile", "Stufe 3: Trim Stille-Percentile", "float", "Unter diesem Percentile gilt eine Stelle als 'leise' zum Snappen"),
    ("merge_gap_sec", "Merge: Max. Abstand (s)", "float", "Cluster-Fenster die naeher beieinander liegen werden zusammengefuehrt"),
    ("use_gpu_encoding", "GPU-Encoding (NVENC)", "bool", "RTX-GPU fuer schnelles Encoding nutzen"),
    ("nvenc_cq", "NVENC Qualitaet (CQ, niedriger=besser)", "int", "Qualitaets-Wert fuer GPU-Encoding (15=sehr gut, 19=gut)"),
    ("crf", "CPU CRF (niedriger=besser)", "int", "Qualitaets-Wert fuer CPU-Encoding (14=sehr gut, 18=gut)"),
    ("yolo_sample_every_n_frames", "YOLO: jeden N-ten Frame pruefen", "int", "Performanz: nur jeden N-ten Frame durch YOLO analysieren"),
    ("yolo_confidence", "YOLO: Mindest-Konfidenz", "float", "Mindest-Erkennungssicherheit fuer YOLO-Treffer (0.0-1.0)"),
    ("yolo_batch_size", "YOLO: Batch-Groesse", "int", "Wie viele Sample-Frames pro GPU-Forward-Pass gebuendelt werden (hoeher = schneller, mehr VRAM)"),
    ("cache_yolo_analysis", "YOLO-Analyse cachen", "bool", "Speichert YOLO-Treffer pro Video+Modell+Parameter - erneute Laeufe (z.B. FCPXML-Export mit anderen Cutter-Einstellungen) ueberspringen den GPU-Durchlauf"),
    ("max_parallel_cuts", "Schneiden: parallele Segmente", "int", "Wie viele Segmente gleichzeitig per ffmpeg geschnitten werden (NVENC-Sessions begrenzen!)"),
    ("scoring_mode", "Wertigkeits-Scoring", "choice", "legacy = nur Lautstaerke-Heuristik, llm = LLM entscheidet rein/raus"),
    ("min_worthiness_score", "Mindest-Wertigkeitsscore (0-100)", "float", "Fenster mit LLM-Score darunter werden verworfen (nur bei scoring_mode=llm)"),
    ("llm_provider", "LLM-Anbieter", "choice", "ollama = komplett lokal (empfohlen, kein API-Key), openai = Cloud (braucht OPENAI_API_KEY)"),
    ("llm_model", "LLM-Modell", "text", "Bei Ollama z.B. 'llama3.1:8b' (muss vorher per 'ollama pull' geladen sein), bei OpenAI z.B. 'gpt-4o-mini'"),
    ("ollama_base_url", "Ollama-Server-URL", "text", "Nur relevant bei llm_provider=ollama, Standard: http://localhost:11434/v1"),
    ("llm_batch_size", "LLM: Fenster pro Anfrage", "int", "Wie viele Kandidaten-Fenster pro LLM-Aufruf gebuendelt werden (kleiner = zuverlaessiger bei lokalen Modellen)"),
    ("enable_speech_to_text", "Speech-to-Text aktiv", "bool", "Audiospur transkribieren, damit das LLM Humor/Kommentare mitbewerten kann"),
    ("whisper_model_size", "Whisper-Modellgroesse", "choice", "Groesser = genauer aber langsamer (tiny/base/small/medium/large-v3)"),
    ("whisper_language", "Whisper-Sprache (leer = Auto)", "text", "Sprachcode wie 'de' oder 'en', leer lassen fuer automatische Erkennung"),
    ("whisper_audio_track", "Whisper: Audio-Spur (0 = Standard)", "int", "Liegt dein Mikrofon in OBS auf einer eigenen Tonspur, trage hier ihre Nummer ein (1 = erste Spur, 2 = zweite ...). Whisper hoert dann nur diese Spur - ohne Spielgeraeusche werden Woerter und Sprechpausen viel zuverlaessiger erkannt. 0 = Standard (erste Spur). Gilt fuer alle Spiele; hat das Video weniger Spuren, wird Spur 1 genutzt"),
    ("whisper_initial_prompt", "Whisper: Fachbegriffe/Insider", "text", "Namen und Begriffe, die Whisper richtig schreiben soll, z.B. 'Battlefield 6, BF6, Arquator, Roblox, Gamescom'. Am besten als kurze Wortliste oder Satz. Aenderungen starten die Transkription fuer das Video neu (eigener Cache)"),
    ("enable_conversation_mode", "Gespraechsmodus (Beta)", "bool", "Zusaetzlich zu den Gameplay-Highlights werden Gespraeche/lustige Momente aus dem Transkript uebernommen. Das LLM fasst sie zu Themen zusammen (Titel, Score, Vorschlag), du waehlst vor dem Export, welche Themen und Saetze rein kommen. Innerhalb der Auswahl werden Sprechpausen per Jump-Cut entfernt, ausser dort passiert etwas (YOLO-Event/Lachen). Transkribiert automatisch (Whisper) und braucht ein erreichbares LLM"),
    ("conversation_review", "Gespraech: Auswahl vor dem Export", "bool", "An: vor der finalen Timeline oeffnet sich eine Liste mit Themen und Saetzen, du waehlst aus. Aus: der LLM-Vorschlag (Score ab Vorschlags-Schwelle) wird automatisch uebernommen"),
    ("conversation_auto_reuse", "Gespraech: Gespeicherte Auswahl automatisch nutzen", "bool", "Deine bestaetigte Auswahl wird pro Video gespeichert. Aus: der Dialog oeffnet sich erneut, die letzte Auswahl ist vorausgewaehlt. An: gibt es fuer dieses Video (und dieselben Themenbloecke) schon eine gespeicherte Auswahl, wird sie ohne Dialog uebernommen - praktisch, wenn du nur Puffer/Jump-Cuts aenderst. Aendert sich das Transkript oder die Blockbildung, wird wieder gefragt"),
    ("conversation_topic_gap_sec", "Gespraech: Themenwechsel-Pause (s)", "float", "Sprechpause ab dieser Laenge beendet einen Themenblock"),
    ("conversation_max_block_sec", "Gespraech: Max. Blocklaenge (s)", "float", "Laengere Bloecke werden an der groessten Pause geteilt und einzeln bewertet"),
    ("conversation_min_speech_sec", "Gespraech: Min. Sprechzeit pro Block (s)", "float", "Bloecke mit weniger gesprochener Zeit werden nicht bewertet"),
    ("conversation_interest_threshold", "Gespraech: Vorschlags-Schwelle (0-100)", "float", "Themen ab diesem LLM-Score sind im Auswahl-Dialog vorausgewaehlt (ohne Dialog: automatisch uebernommen). Faellt das LLM aus, gibt es keine Vorschlaege"),
    ("conversation_cut_gap_sec", "Gespraech: Jump-Cut ab Pause (s)", "float", "Sprechpausen ab dieser Laenge werden herausgeschnitten (nicht bei YOLO-Events/lauten Momenten)"),
    ("conversation_pad_sec", "Gespraech: Jump-Cut-Padding (s)", "float", "Wird vor/nach jedem Sprech-Stueck behalten"),
    ("conversation_loud_gap_percentile", "Gespraech: Laut-Pause Percentile", "float", "Eine Pause gilt als nicht still (z.B. Lachen ohne Text), wenn sie ueber diesem RMS-Percentile liegt"),
    ("conversation_loud_gap_ratio", "Gespraech: Laut-Pause Anteil (0-1)", "float", "Anteil der Pause, der laut sein muss, damit sie nicht herausgeschnitten wird"),
    ("ml_auto_train_threshold", "ML: Auto-Training ab Konfidenz", "float", "Bilder, bei denen auch die SCHWAECHSTE Box mindestens so sicher ist, gehen ohne Review direkt ins Training (0.0-1.0). Gilt nicht bei Spielen mit automatischer Stufen-Schwelle (Spiel bearbeiten)"),
    ("ml_review_min_confidence", "ML: Review ab Konfidenz", "float", "Zwischen diesem Wert und der Auto-Training-Schwelle landet ein Bild in der Review Queue, darunter (nichts erkannt) wird es verworfen. Gilt nicht bei automatischer Stufen-Schwelle"),
    ("ml_max_review_per_video", "ML: Max. Review-Bilder pro Video", "int", "Begrenzt die Review Queue pro Video auf die unsichersten Bilder (0 = unbegrenzt). Gilt nicht bei automatischer Stufen-Schwelle"),
    ("ml_collect_frames", "ML: Frames beim Daten sammeln", "int", "Ziel-Anzahl Frames pro Lauf von 'Daten sammeln' (auf alle gewaehlten Videos nach Laenge verteilt). Etwa die Haelfte stammt von Modell-Events, der Rest sind neue Frames. Alles landet in der Review Queue, nichts geht automatisch ins Training"),
    ("ml_fast_scan", "ML: Schnell-Scan beim Daten sammeln", "bool", "An: das Video wird in gleichmaessig verteilten 30-s-Abschnitten geprueft und der Scan stoppt, sobald genug Events fuer die Frame-Anzahl gefunden sind (deutlich schneller). Aus: das ganze Video wird geprueft"),
    ("ml_decode_mode", "ML: Video-Dekodierung beim Daten sammeln", "choice", "cpu = wie bisher (exakt); hybrid = GPU (NVDEC) und CPU gleichzeitig, ca. 2,5x schneller; gpu = nur GPU, die CPU bleibt fuer Spiel/OBS frei, ca. 2,4x schneller. GPU-Modi verkleinern die Frames auf der GPU und finden dadurch ca. 90 % der Events, die der CPU-Modus findet (leicht andere Auswahl). Ist die GPU nicht nutzbar, wird automatisch die CPU genutzt"),
    ("ml_event_group_gap_sec", "ML: Event-Zusammenfassung (s)", "float", "Erkennungen mit kleinerem zeitlichen Abstand gelten als ein Event"),
    ("ml_frames_per_event", "ML: Frames pro Event", "int", "Wie viele Frames pro Event extrahiert werden"),
    ("ml_duplicate_threshold", "ML: Duplikat-Schwelle", "float", "Frames, die einem schon gespeicherten Frame so aehnlich sind (mittlere Grauwert-Abweichung 0-255), werden uebersprungen"),
]

# Rechner-/Dienst-bezogen und daher fuer ALLE Spiele gleich (gespeichert in config/global_settings.json)
GLOBAL_SETTINGS = {
    "use_gpu_encoding", "nvenc_cq", "crf", "max_parallel_cuts",
    "llm_provider", "llm_model", "ollama_base_url", "llm_batch_size", "whisper_model_size", "whisper_audio_track",
}

# Einstellungen der Spalte "YOLO / LLM / Whisper" (zusaetzlich zu allen Namen mit yolo_/llm_/ollama_/whisper_)
AI_SETTINGS = {"cache_yolo_analysis", "scoring_mode", "min_worthiness_score", "enable_speech_to_text"}

CHOICE_OPTIONS = {
    "scoring_mode": ["legacy", "llm"],
    "llm_provider": ["ollama", "openai"],
    "whisper_model_size": ["tiny", "base", "small", "medium", "large-v3"],
    "ml_decode_mode": ["cpu", "hybrid", "gpu"],
}


VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".m4v", ".flv", ".ts"}
THUMB_DIR = Path(tempfile.gettempdir()) / "highlight_cutter_thumbs"
THUMB_WIDTH = 320


def make_video_thumbnail(video_path: str):
    """Gibt den Pfad zu einem JPEG-Vorschaubild des Videos zurueck (None, falls keins erzeugt werden kann)."""
    try:
        src = Path(video_path)
        if src.suffix.lower() not in VIDEO_EXTENSIONS or not src.is_file():
            return None
        stat = src.stat()
        key = hashlib.sha1(f"{src.resolve()}|{stat.st_size}|{stat.st_mtime_ns}".encode("utf-8")).hexdigest()
        thumb = THUMB_DIR / f"{key}.jpg"
        if thumb.is_file() and thumb.stat().st_size > 0:
            return thumb
        THUMB_DIR.mkdir(parents=True, exist_ok=True)
        tmp = THUMB_DIR / f"{key}.{threading.get_ident()}.tmp.jpg"
        # erst ein Bild nach 5 s (vermeidet schwarze Intro-Frames), bei sehr kurzen Videos vom Anfang
        for offset in ("5", "0"):
            cmd = ["ffmpeg", "-hide_banner", "-v", "error", "-y", "-ss", offset, "-i", str(src),
                   "-frames:v", "1", "-vf", f"scale={THUMB_WIDTH}:-2", "-q:v", "4", str(tmp)]
            subprocess.run(cmd, capture_output=True, timeout=60)
            if tmp.is_file() and tmp.stat().st_size > 0:
                os.replace(tmp, thumb)
                return thumb
        tmp.unlink(missing_ok=True)
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _written_files_note(stems: list) -> str:
    """Kurzer Hinweis fuer die Fertig-Meldung, welche FCPXML-Dateien geschrieben wurden."""
    if not stems:
        return ""
    shown = ", ".join(f"{s}.fcpxml" for s in stems[:3])
    more = f" (+{len(stems) - 3} weitere)" if len(stems) > 3 else ""
    return f"\nDatei: {shown}{more} (+ Log-Dateien) in {OUTPUT_DIR}"


def _parse_coop_timecode(raw) -> float:
    """Erlaubt sowohl 'MM:SS(.ms)' als auch reine Sekundenangaben fuer die manuelle
    Sync-Zeitpunkt-Eingabe pro Perspektive. Wirft ValueError bei ungueltiger Eingabe."""
    raw = str(raw).strip()
    if not raw:
        raise ValueError("Zeitangabe fehlt.")
    if ":" in raw:
        minutes_str, seconds_str = raw.rsplit(":", 1)
        return abs(int(minutes_str)) * 60 + float(seconds_str)
    return float(raw)


MAX_COLLECT_FRAMES = 5000  # Obergrenze fuer 'Daten sammeln' (Schutz vor Tippfehlern)

_ML_SUM_KEYS = ("events", "groups", "duplicates", "candidates", "auto_train", "auto_val",
                "review", "review_capped", "review_empty", "filled", "discarded",
                "prelabeled", "collect_events", "collect_new", "collect_quota")


def _new_ml_totals() -> dict:
    totals = {k: 0 for k in _ML_SUM_KEYS}
    totals["conf_buckets"] = {}
    return totals


def _add_ml_stats(totals: dict, stats: dict):
    for k in _ML_SUM_KEYS:
        totals[k] += stats.get(k, 0)
    for label, n in stats.get("conf_buckets", {}).items():
        totals["conf_buckets"][label] = totals["conf_buckets"].get(label, 0) + n


def _build_collect_report(totals: dict, cfg: Config, target: int, detect_conf: float, scan_notes=None) -> dict:
    rows = [
        ("Modus", "Daten sammeln", "alles kommt in die Review Queue, nichts geht automatisch ins Training"),
        ("Ziel-Frames", target, f"Einstellung 'ML: Frames beim Daten sammeln'"),
    ]
    for note in (scan_notes or []):
        rows.append(("Scan", "", note))
    rows += [
        ("Erkennungen im Video", totals["events"], f"Event-Erkennung ab Konfidenz {detect_conf:.2f}"),
        ("Zusammengefasste Events", totals["groups"], f"Treffer < {cfg.ml_event_group_gap_sec:g}s Abstand = 1 Event"),
        ("In der Review gelandet", totals["review"], f"{totals['review']} von {target} Ziel-Frames"),
        ("  von Modell-Events", totals["collect_events"], "Frames an Stellen, wo das Modell etwas erkannt hat"),
        ("  neue Frames", totals["collect_new"], "gleichmaessig im Video verteilt, unabhaengig vom Modell"),
        ("  mit Vorlabel", totals["prelabeled"], "Modell schlaegt Boxen vor - bitte pruefen und korrigieren"),
        ("  ohne Vorlabel", totals["review_empty"], "Modell erkennt nichts - bitte selbst Boxen zeichnen (oder leer lassen)"),
        ("Duplikate uebersprungen", totals["duplicates"], "fast identische Frames"),
    ]
    buckets = [{"label": k, "count": v} for k, v in totals["conf_buckets"].items()]
    lines = ["===== ML-Bericht (Daten sammeln) ====="]
    lines += [f"{label:<28}{value:>6}   ({hint})" for label, value, hint in rows]
    lines.append("Konfidenz der Vorlabels (schwaechste Box):")
    lines += [f"  {b['label']}: {b['count']}" for b in buckets]
    return {
        "rows": [{"label": l, "value": v, "hint": h} for l, v, h in rows],
        "buckets": buckets,
        "text": "\n".join(lines),
    }


def _build_ml_report(totals: dict, cfg: Config, params: dict) -> dict:
    auto = totals["auto_train"] + totals["auto_val"]
    auto_on = params["auto_threshold"] <= 1.0
    auto_hint = (
        f"schwaechste Box >= {params['auto_threshold']:.2f} (davon {totals['auto_val']} in val)"
        if auto_on else "in dieser Stufe aus - alles geht durch deine Review"
    )
    review_hint = (
        f"Konfidenz {params['review_min']:.2f}-{params['auto_threshold']:.2f}"
        if auto_on else f"Konfidenz ab {params['review_min']:.2f}"
    )
    stage_hint = (
        f"automatisch nach Datenstand ({params['labeled_images']} gelabelte Bilder mit Boxen)"
        if params["adaptive"] else "feste Werte aus den Einstellungen"
    )
    rows = [
        ("Schwellen-Stufe", params["stage"], stage_hint),
        ("Erkennungen im Video", totals["events"], "YOLO-Treffer auf den geprueften Frames"),
        ("Zusammengefasste Events", totals["groups"], f"Treffer < {cfg.ml_event_group_gap_sec:g}s Abstand = 1 Event"),
        ("Gleichmaessig ergaenzt", totals["filled"],
         "Frames ohne Event, damit ein fruehes Modell genug Material zum Labeln liefert"),
        ("Duplikate uebersprungen", totals["duplicates"], "fast identische Frames"),
        ("Frames vorgelabelt", totals["candidates"], "gespeicherte Kandidaten"),
        ("Auto -> Training", auto, auto_hint),
        ("Zur Review", totals["review"], review_hint),
        ("  davon ohne Vorlabel", totals["review_empty"], "Modell erkennt noch nichts - bitte selbst Boxen zeichnen"),
        ("Review-Limit gekappt", totals["review_capped"],
         f"mehr als {params['max_review']} pro Video, am wenigsten unsichere entfernt"),
        ("Verworfen", totals["discarded"],
         f"nichts >= {params['review_min']:.2f} erkannt" if not params["keep_empty"] else "-"),
    ]
    buckets = [{"label": k, "count": v} for k, v in totals["conf_buckets"].items()]

    lines = ["===== ML-Bericht ====="]
    lines += [f"{label:<28}{value:>6}   ({hint})" for label, value, hint in rows]
    lines.append("Verteilung nach Konfidenz (schwaechste Box):")
    lines += [f"  {b['label']}: {b['count']}" for b in buckets]
    return {
        "rows": [{"label": l, "value": v, "hint": h} for l, v, h in rows],
        "buckets": buckets,
        "text": "\n".join(lines),
    }


class _LogStream:
    """Leitet print()-Ausgaben waehrend eines Hintergrund-Jobs live an die SSE-Clients um."""

    def __init__(self, core: "Core"):
        self.core = core

    def write(self, msg):
        if msg:
            self.core._push("log", msg)
        return len(msg)

    def flush(self):
        pass


class _AnyEvent:
    """Event-Ersatz: gilt als gesetzt, wenn der aeussere Abbruch ODER ein eigenes Stop-Signal gesetzt ist.
    set() loest nur das eigene Signal aus - der aeussere Abbruch-Event (und damit die Fehlermeldung des
    Workers) bleibt unberuehrt."""

    def __init__(self, outer):
        self._outer = outer
        self._own = threading.Event()

    def is_set(self) -> bool:
        return self._outer.is_set() or self._own.is_set()

    def set(self) -> None:
        self._own.set()


MAX_SNIPPET_SEC = 120.0
SNIPPET_DIR = Path(tempfile.gettempdir()) / "highlight_cutter_audio"


class Core:
    def __init__(self):
        self.current_game = next(iter(GAMES), None)
        self.cfg = Config(yolo_model_path=None)
        self._load_global_cfg()
        self._load_game_cfg(self.current_game)
        self._dataset_managers = {}
        self._pipeline_controllers = {}
        self._review_images: list[Path] = []
        self._subscribers: list = []  # eine Queue je offener Browser-Verbindung (SSE)
        self._subscribers_lock = threading.Lock()
        self.cancel_event = None
        self.last_test_output = None
        self._conv_review = None  # {"event", "items", "result", "tools"} solange der Auswahl-Dialog offen ist
        self._review_cond = threading.Condition()
        self._review_turn = 0  # welches Video (Index) als naechstes seinen Auswahl-Dialog zeigen darf
        self.last_export = None  # Parameter des letzten FCPXML-Exports mit Gespraechsmodus (fuer "Auswahl bearbeiten")

    # ------------------------------------------------------------
    # Interna
    # ------------------------------------------------------------

    def _push(self, event: str, data=None):
        item = {"event": event, "data": data}
        with self._subscribers_lock:
            for q in self._subscribers:
                q.put(item)

    def subscribe(self) -> "queue.Queue":
        """Eigene Event-Queue fuer eine Browser-Verbindung. Jede Verbindung bekommt ALLE Events; mit einer
        gemeinsamen Queue wuerde eine abgerissene Alt-Verbindung einzelne Events (z.B. "fertig") wegschnappen."""
        q: "queue.Queue[dict]" = queue.Queue()
        with self._subscribers_lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q) -> None:
        with self._subscribers_lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def _conversation_review_for(self, cancel_event, idx=None, total=1, release=None):
        """Callback fuer den Gespraechsmodus: schickt Themen/Saetze an die Oberflaeche und blockiert
        den Analyse-Thread, bis der Nutzer bestaetigt (oder abbricht).

        idx/total/release: nur bei mehreren Videos mit ueberlappender Analyse (siehe _pipelined_results).
        release() gibt die Analyse des naechsten Videos frei, sobald dieses hier an der Auswahl wartet;
        die Dialoge selbst kommen strikt in Videoreihenfolge."""
        def review(items: dict, tools: dict | None = None):
            if release is not None:
                release()
            if idx is not None:
                with self._review_cond:
                    while self._review_turn < idx:
                        if cancel_event.is_set():
                            raise RuntimeError("Vorgang abgebrochen.")
                        self._review_cond.wait(0.5)

            shown = {**items, "position": {"index": (idx or 0) + 1, "total": total}}
            slot = {"event": threading.Event(), "items": shown, "result": None, "tools": tools or {}}
            self._conv_review = slot
            self._push("conversationReview", shown)
            try:
                while not slot["event"].wait(0.5):
                    if cancel_event.is_set():
                        raise RuntimeError("Vorgang abgebrochen.")
                return slot["result"]
            finally:
                self._conv_review = None
                if idx is not None:
                    self._advance_review_turn(idx + 1)
        return review

    def _advance_review_turn(self, turn: int) -> None:
        with self._review_cond:
            self._review_turn = max(self._review_turn, turn)
            self._review_cond.notify_all()

    def _pipelined_results(self, videos: list, analyze, cancel_event):
        """Analysiert mehrere Videos und liefert (Index, Ergebnis) in Videoreihenfolge.

        Die Analyse des naechsten Videos startet, sobald die vorherige an der Gespraechs-Auswahl wartet (oder
        fertig ist) - so arbeitet die Analyse weiter, waehrend du auswaehlst. Ohne Auswahl-Dialog ist es
        identisch zum sequentiellen Ablauf. analyze(idx, video, release, cancel) -> Ergebnis."""
        n = len(videos)
        stop = _AnyEvent(cancel_event)
        self._review_turn = 0
        gates = [threading.Event() for _ in range(n)]
        finished = [threading.Event() for _ in range(n)]
        results = [None] * n
        errors = [None] * n

        def run(i):
            try:
                results[i] = analyze(i, videos[i], gates[i].set, stop)
            except BaseException as e:  # noqa: BLE001 - wird im Worker-Thread erneut ausgeloest
                errors[i] = e
            finally:
                gates[i].set()
                finished[i].set()
                self._advance_review_turn(i + 1)

        def launcher():
            for i in range(n):
                if stop.is_set():
                    return
                threading.Thread(target=run, args=(i,), daemon=True).start()
                while not gates[i].wait(0.5):
                    if stop.is_set():
                        return
                if errors[i] is not None:
                    return

        threading.Thread(target=launcher, daemon=True).start()
        try:
            for i in range(n):
                while not finished[i].wait(0.5):
                    if cancel_event.is_set():
                        raise RuntimeError("Vorgang abgebrochen.")
                if errors[i] is not None:
                    raise errors[i]
                yield i, results[i]
        finally:
            stop.set()  # beendet wartende Nachzuegler-Threads (nur intern, loest kein "abgebrochen" aus)

    def submit_conversation_review(self, selected, cancel: bool = False):
        """selected: {Themen-Index: [Satz-Indizes]} (JSON-Schluessel sind Strings)."""
        slot = self._conv_review
        if slot is None:
            return {"ok": False, "error": "Es wird gerade keine Auswahl angefordert."}
        if cancel:
            slot["result"] = None
        else:
            try:
                slot["result"] = {int(k): [int(i) for i in v] for k, v in (selected or {}).items()}
            except (TypeError, ValueError):
                return {"ok": False, "error": "Ungueltige Auswahl."}
        slot["event"].set()
        return {"ok": True}

    def estimate_conversation(self, selected):
        """Laenge der Gespraechs-Clips nach den Jump-Cuts fuer die aktuelle (unfertige) Auswahl."""
        slot = self._conv_review
        estimate = slot["tools"].get("estimate") if slot else None
        if estimate is None:
            return {"ok": False, "error": "Keine Auswahl offen."}
        try:
            selection = {int(k): [int(i) for i in v] for k, v in (selected or {}).items()}
        except (TypeError, ValueError):
            return {"ok": False, "error": "Ungueltige Auswahl."}
        return {"ok": True, **estimate(selection)}

    def conversation_audio_snippet(self, start: float, end: float):
        """Pfad zu einem kurzen WAV-Ausschnitt (Vorhoeren im Auswahl-Dialog) oder None.
        Nur fuer das Video, dessen Auswahl gerade offen ist."""
        slot = self._conv_review
        video_path = slot["tools"].get("video_path") if slot else None
        if not video_path or not os.path.isfile(video_path):
            return None
        start = max(0.0, float(start))
        duration = min(MAX_SNIPPET_SEC, max(0.5, float(end) - start))
        key = hashlib.sha1(f"{video_path}|{os.path.getmtime(video_path)}|{start:.2f}|{duration:.2f}".encode()).hexdigest()
        SNIPPET_DIR.mkdir(parents=True, exist_ok=True)
        out = SNIPPET_DIR / f"{key}.wav"
        if out.is_file() and out.stat().st_size > 0:
            return out

        streams = count_audio_streams(video_path)
        cmd = ["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.2f}", "-t", f"{duration:.2f}", "-i", video_path]
        if streams > 1:  # Spiel- und Mikrofon-Spur zusammen abspielen
            pads = "".join(f"[0:a:{i}]" for i in range(streams))
            cmd += ["-filter_complex", f"{pads}amix=inputs={streams}:duration=longest,volume={streams}[a]", "-map", "[a]"]
        else:
            cmd += ["-map", "0:a:0"]
        tmp = out.with_suffix(f".{threading.get_ident()}.tmp.wav")
        cmd += ["-vn", "-ac", "1", "-ar", "22050", str(tmp)]
        try:
            result = subprocess.run(cmd, capture_output=True, timeout=120)
        except (OSError, subprocess.SubprocessError):
            return None
        if result.returncode != 0 or not tmp.is_file() or tmp.stat().st_size == 0:
            tmp.unlink(missing_ok=True)
            return None
        os.replace(tmp, out)
        return out

    def _dm_for(self, game_name: str) -> DatasetManager:
        if game_name not in self._dataset_managers:
            self._dataset_managers[game_name] = DatasetManager(game_name)
        return self._dataset_managers[game_name]

    def _dm(self) -> DatasetManager:
        return self._dm_for(self.current_game)

    def _require_model(self):
        """Gibt eine Fehlermeldung zurueck, solange das aktuelle Spiel noch kein Modell hat."""
        if not self._dm().game.model_path.is_file():
            return {
                "ok": False,
                "error": (
                    f"'{self.current_game}' hat noch kein Modell. Bitte zuerst die Frames in der Review Queue "
                    "labeln und das erste Modell trainieren (Button 'Erstes Modell trainieren')."
                ),
            }
        return None

    def _pc(self) -> PipelineController:
        if self.current_game not in self._pipeline_controllers:
            dm = self._dm()
            self._pipeline_controllers[self.current_game] = PipelineController(
                game_name=self.current_game,
                model_path=str(dm.game.model_path),
            )
        return self._pipeline_controllers[self.current_game]

    def _event_classes(self) -> list:
        """YOLO-Event-Klassen des aktuellen Spiels (Standard fuer Spiele ohne eigene Liste)."""
        game = self._dm().game
        return list(game.event_classes) if game.event_classes else list(Config().yolo_target_classes)

    def _sync_model_path(self):
        game = self._dm().game
        self.cfg.yolo_model_path = str(game.model_path)
        # Pro Spiel: eigene Event-Klassen, sonst der globale Standard (bestehende Spiele)
        self.cfg.yolo_target_classes = self._event_classes()

    def _resolve_event_classes(self, event_classes):
        """
        Auswahl aus dem Timeline-Popup (nur fuer die Timeline-Analyse). Gibt (Klassen | None, Fehler) zurueck;
        None = keine Auswahl uebergeben, also alle Event-Klassen.
        """
        if event_classes is None:
            return None, None
        available = self._event_classes()
        if not isinstance(event_classes, list) or any(c not in available for c in event_classes):
            return None, {"ok": False, "error": "Ungueltige Event-Klassen-Auswahl."}
        return [c for c in available if c in event_classes], None

    def _review_count(self) -> int:
        try:
            return len(list(self._dm().review_images.glob("*.jpg")))
        except Exception:
            return 0

    # ------------------------------------------------------------
    # Allgemeiner Status / Spiele
    # ------------------------------------------------------------

    def get_state(self):
        classes, model_path, review_count = [], "", 0
        has_model, dataset_stats, synthetic = True, {}, {"ready": False}
        if self.current_game:
            dm = self._dm()
            classes = dm.game.classes
            model_path = str(dm.game.model_path)
            review_count = self._review_count()
            has_model = dm.game.model_path.is_file()
            dataset_stats = dm.labeled_stats()
            synthetic = synthetic_status(dm.dataset, classes)

        return {
            "games": list(GAMES.keys()),
            "currentGame": self.current_game,
            "classes": classes,
            "modelPath": model_path,
            "hasModel": has_model,
            "datasetStats": dataset_stats,
            "synthetic": synthetic,
            "firstModelMinLabeled": FIRST_MODEL_MIN_LABELED,
            "reviewCount": review_count,
            "settingsCustomized": bool(self.current_game and get_game_settings(self.current_game)),
            "settingsSchema": self._settings_schema(),
            "conversationReview": self._conv_review["items"] if self._conv_review else None,
            "busy": self.cancel_event is not None,
            "canReexport": bool(self.last_export and self.last_export["game"] == self.current_game),
        }

    def _settings_schema(self):
        return [
            {"attr": a, "label": l, "type": t, "desc": d, "value": getattr(self.cfg, a),
             "options": CHOICE_OPTIONS.get(a), "global": a in GLOBAL_SETTINGS,
             "group": ("ml" if a.startswith("ml_")
                       else "conversation" if a.startswith("conversation_") or a == "enable_conversation_mode"
                       else "ai" if (a.startswith(("yolo_", "llm_", "ollama_", "whisper_")) or a in AI_SETTINGS)
                       else "cutter")}
            for (a, l, t, d) in SETTINGS_SCHEMA
        ]

    def select_game(self, name: str):
        if name not in GAMES:
            return {"ok": False, "error": f"Unbekanntes Spiel: {name}"}
        if self.cancel_event is not None and name != self.current_game:
            return {"ok": False, "error": "Waehrend eines laufenden Vorgangs kann das Spiel nicht gewechselt werden."}
        self.current_game = name
        self._load_game_cfg(name)
        return {"ok": True, "state": self.get_state()}

    def refresh_games(self):
        try:
            reload_games()
        except (GamesConfigError, FileNotFoundError) as e:
            return {"ok": False, "error": str(e)}

        self._dataset_managers.clear()
        self._pipeline_controllers.clear()
        if self.current_game not in GAMES:
            self.current_game = next(iter(GAMES), None)
        self._load_game_cfg(self.current_game)
        return {"ok": True, "state": self.get_state()}

    # ------------------------------------------------------------
    # Einstellungen (pro Spiel gespeichert, siehe config/game_settings.py)
    # ------------------------------------------------------------

    @staticmethod
    def _coerce_setting(attr: str, typ: str, raw):
        if typ == "bool":
            return bool(raw)
        if typ == "int":
            value = int(raw)
            return max(0, value) if attr == "whisper_audio_track" else value
        if typ == "float":
            value = float(raw)
            if value != value or value in (float("inf"), float("-inf")):
                raise ValueError("keine endliche Zahl")
            return value
        if attr == "export_name_prefix":
            return str(raw).lstrip()  # abschliessendes Leerzeichen ("timeline - ") muss erhalten bleiben
        text = str(raw).strip()  # "text" | "choice"
        return (text or None) if attr == "whisper_language" else text

    def _load_global_cfg(self):
        """Wendet die gespeicherten spielunabhaengigen Einstellungen (LLM, Whisper, Encoding) auf self.cfg an."""
        saved = get_global_settings()
        for attr, _label, typ, _desc in SETTINGS_SCHEMA:
            if attr in GLOBAL_SETTINGS and attr in saved:
                try:
                    setattr(self.cfg, attr, self._coerce_setting(attr, typ, saved[attr]))
                except (ValueError, TypeError):
                    pass

    def _persist_global_cfg(self):
        """Speichert nur die vom Standard abweichenden spielunabhaengigen Werte."""
        defaults = Config()
        diff = {}
        for attr, _label, _typ, _desc in SETTINGS_SCHEMA:
            if attr in GLOBAL_SETTINGS and getattr(self.cfg, attr) != getattr(defaults, attr):
                diff[attr] = getattr(self.cfg, attr)
        save_global_settings(diff)

    def _load_game_cfg(self, name):
        """Setzt die spielbezogenen Einstellungen auf Standard + gespeicherte Werte des Spiels."""
        defaults = Config()
        saved = get_game_settings(name) if name else {}
        for attr, _label, typ, _desc in SETTINGS_SCHEMA:
            if attr in GLOBAL_SETTINGS:
                continue
            value = getattr(defaults, attr)
            if attr in saved:
                try:
                    value = self._coerce_setting(attr, typ, saved[attr])
                except (ValueError, TypeError):
                    pass
            setattr(self.cfg, attr, value)

    def _persist_game_cfg(self, name):
        """Speichert nur die vom Standard abweichenden spielbezogenen Werte."""
        defaults = Config()
        diff = {}
        for attr, _label, _typ, _desc in SETTINGS_SCHEMA:
            if attr in GLOBAL_SETTINGS:
                continue
            if getattr(self.cfg, attr) != getattr(defaults, attr):
                diff[attr] = getattr(self.cfg, attr)
        save_game_settings(name, diff)
        return bool(diff)

    def apply_settings(self, values: dict):
        errors = []
        for attr, _label, typ, _desc in SETTINGS_SCHEMA:
            if attr not in values:
                continue
            try:
                setattr(self.cfg, attr, self._coerce_setting(attr, typ, values[attr]))
            except (ValueError, TypeError):
                errors.append(attr)

        customized = False
        try:
            self._persist_global_cfg()
            if self.current_game:
                customized = self._persist_game_cfg(self.current_game)
        except OSError as e:
            return {"ok": False, "errors": [], "error": f"Einstellungen konnten nicht gespeichert werden: {e}"}

        return {"ok": not errors, "errors": errors, "game": self.current_game, "customized": customized}

    def reset_settings(self):
        """Setzt die Einstellungen des aktuellen Spiels zurueck. Spielunabhaengige Werte (LLM, Whisper,
        Encoding) bleiben bewusst erhalten - sie gelten fuer alle Spiele."""
        defaults = Config()
        for attr, _label, _typ, _desc in SETTINGS_SCHEMA:
            if attr not in GLOBAL_SETTINGS:
                setattr(self.cfg, attr, getattr(defaults, attr))
        if self.current_game:
            try:
                save_game_settings(self.current_game, {})
            except OSError as e:
                return {"ok": False, "error": f"Einstellungen konnten nicht zurueckgesetzt werden: {e}"}
        return {"ok": True, "settingsSchema": self._settings_schema(), "customized": False}

    # ------------------------------------------------------------
    # Server-seitiger Datei-Browser (Ersatz fuer native Dialoge)
    # ------------------------------------------------------------

    def pick_native_files(self, title: str, filter_str: str, multiple: bool):
        """Zeigt den echten Windows-Explorer-Dateidialog an."""
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        filetypes = [("Videos", "*.mp4 *.mkv *.avi *.mov"), ("Alle Dateien", "*.*")]
        if filter_str.startswith("YOLO"):
            filetypes = [("YOLO-Modell", "*.pt")]
        elif filter_str.startswith("JSON"):
            filetypes = [("JSON", "*.json")]
        elif filter_str.startswith("PNG"):
            filetypes = [("Bilder", "*.png *.webp")]
        try:
            if multiple:
                paths = filedialog.askopenfilenames(title=title, filetypes=filetypes, parent=root)
            else:
                path = filedialog.askopenfilename(title=title, filetypes=filetypes, parent=root)
                paths = (path,) if path else ()
            return list(paths)
        finally:
            root.destroy()

    def extract_classes_from_json(self, path: str):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            classes = self._parse_classes(data)
            return {"ok": True, "classes": classes}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    @staticmethod
    def _parse_classes(data):
        if isinstance(data, list):
            classes = data
        elif isinstance(data, dict):
            if "classes" in data:
                classes = data["classes"]
            elif "names" in data:
                names = data["names"]
                classes = list(names.values()) if isinstance(names, dict) else list(names)
            elif "categories" in data:
                classes = [c["name"] for c in data["categories"]]
            else:
                raise ValueError("Kein 'classes', 'names' oder 'categories' Feld gefunden.")
        else:
            raise ValueError("Unerwartetes JSON-Format.")

        classes = [str(c).strip() for c in classes if str(c).strip()]
        if not classes:
            raise ValueError("Keine Klassennamen gefunden.")
        return classes

    # ------------------------------------------------------------
    # Neues Spiel anlegen
    # ------------------------------------------------------------

    def add_game(self, name: str, model_source_path: str, classes: list, video_paths: list | None = None,
                 synthetic_assets: dict | None = None):
        """
        Legt ein Spiel an. Pflicht: ENTWEDER ein vorhandenes YOLO-Modell (.pt) ODER
        mindestens ein Video. Bei Video werden ca. 100 Frames in die Review Queue
        gelegt, die der Nutzer labelt; damit wird anschliessend das erste Modell trainiert.

        synthetic_assets (Beta, nur mit Video): {Klasse: [PNG-Pfade]} - daraus laesst sich spaeter synthetisches
        Trainingsmaterial erzeugen (Hintergruende kommen aus den Videos).
        """
        name = (name or "").strip()
        classes = [c.strip() for c in (classes or []) if c and c.strip()]
        model_source_path = (model_source_path or "").strip()
        video_paths = [v for v in (video_paths or []) if v]
        synthetic_assets = {k: v for k, v in (synthetic_assets or {}).items() if v}

        if not name:
            return {"ok": False, "error": "Bitte einen Spielnamen eingeben."}
        if name in GAMES:
            return {"ok": False, "error": f"Ein Spiel namens '{name}' existiert bereits."}
        if model_source_path and video_paths:
            return {"ok": False, "error": "Bitte nur EINE Quelle waehlen: entweder ein Modell (.pt) oder Video(s)."}
        if not model_source_path and not video_paths:
            return {"ok": False, "error": "Bitte ein YOLO-Modell (.pt) ODER ein Video zum Spiel auswaehlen."}
        if model_source_path and not Path(model_source_path).is_file():
            return {"ok": False, "error": "Bitte ein gueltiges YOLO-Modell (.pt) auswaehlen."}
        missing = [v for v in video_paths if not Path(v).is_file()]
        if missing:
            return {"ok": False, "error": f"Video nicht gefunden: {missing[0]}"}
        if not classes:
            return {"ok": False, "error": "Bitte mindestens eine Klasse angeben."}
        if len(classes) != len(set(classes)):
            return {"ok": False, "error": "Doppelte Klassennamen gefunden."}
        if video_paths and self.cancel_event is not None:
            return {"ok": False, "error": "Es laeuft bereits ein Vorgang."}
        if synthetic_assets and not video_paths:
            return {"ok": False, "error": "Synthetische Beispiele (Beta) brauchen Video(s) als Hintergrund-Quelle."}
        unknown_assets = [c for c in synthetic_assets if c not in classes]
        if unknown_assets:
            return {"ok": False, "error": f"Beispiel-PNGs fuer unbekannte Klasse '{unknown_assets[0]}'."}
        try:
            validate_assets(synthetic_assets, classes)
        except ValueError as e:
            return {"ok": False, "error": str(e)}

        try:
            model_dst = PROJECT_ROOT / "models" / name / "current.pt"
            model_dst.parent.mkdir(parents=True, exist_ok=True)
            if model_source_path:
                shutil.copy2(model_source_path, model_dst)

            with open(GAMES_CONFIG_FILE, "r", encoding="utf-8") as f:
                raw = json.load(f)

            raw.setdefault("games", {})[name] = {
                "model_path": f"models/{name}/current.pt",
                "dataset_path": f"datasets/{name}",
                "review_queue_path": f"review_queue/{name}",
                "classes": classes,
                "event_classes": list(classes),  # neue Spiele: alle eigenen Klassen werden von YOLO erkannt/als Event genutzt
                "adaptive_thresholds": True,  # neue Spiele: ML-Schwellen wachsen mit dem Datenstand
            }

            with open(GAMES_CONFIG_FILE, "w", encoding="utf-8") as f:
                json.dump(raw, f, indent=2, ensure_ascii=False)

            reload_games()
            DatasetManager(name)  # legt Ordnerstruktur (images/labels/train/val) sofort an
            if synthetic_assets:
                import_assets(GAMES[name].dataset_path, synthetic_assets, classes)
        except (GamesConfigError, OSError, ValueError) as e:
            return {"ok": False, "error": str(e)}

        self.current_game = name
        self._load_game_cfg(name)
        if video_paths:
            self.cancel_event = threading.Event()
            threading.Thread(
                target=self._bootstrap_worker,
                args=(name, video_paths, self.cancel_event, bool(synthetic_assets)),
                daemon=True,
            ).start()
        return {"ok": True, "state": self.get_state(), "bootstrap": bool(video_paths)}

    # ------------------------------------------------------------
    # Spiel bearbeiten / loeschen
    # ------------------------------------------------------------

    @staticmethod
    def _game_dirs(game) -> dict:
        return {
            "models": game.model_path.parent,
            "datasets": game.dataset_path,
            "review_queue": game.review_queue_path,
        }

    @staticmethod
    def _dir_size(path: Path) -> int:
        return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.is_dir() else 0

    def get_game_info(self, name: str):
        if name not in GAMES:
            return {"ok": False, "error": f"Unbekanntes Spiel: {name}"}
        game = GAMES[name]
        dm = self._dm_for(name)
        stats = dm.labeled_stats()
        size_mb = sum(self._dir_size(p) for p in self._game_dirs(game).values()) / (1024 * 1024)
        return {
            "ok": True,
            "name": name,
            "classes": game.classes,
            "hasModel": game.model_path.is_file(),
            "train": stats["train"],
            "val": stats["val"],
            "withBoxes": stats["with_boxes"],
            "review": stats["review"],
            "sizeMb": round(size_mb, 1),
            "isLast": len(GAMES) <= 1,
            # Klassen duerfen nur erweitert werden, sobald Modell oder Labels existieren
            "classesLocked": game.model_path.is_file() or stats["with_boxes"] > 0,
            "adaptiveThresholds": game.adaptive_thresholds,
            "stage": resolve_ml_params(self.cfg, True, stats["with_boxes"]),
            # COOP-Multicam-Cutter (siehe docs/coop-multicam-cutter-roadmap.md)
            "coopSyncClass": game.coop_sync_class,
            "coopDeathScreenClass": game.coop_death_screen_class,
            "coopEventWeights": game.coop_event_weights,
            # Startwert des Reglers "hoch bewertet ab Gewicht X" (R2/R5) im COOP-Export-Panel.
            "coopHighEventThresholdDefault": self.cfg.coop_high_event_threshold,
        }

    def delete_game(self, name: str, confirm_name: str):
        """
        Entfernt ein Spiel aus der Liste. Modell, Datensatz und Review Queue werden NICHT
        sofort geloescht, sondern nach _deleted_games/<Spiel>_<Zeitstempel>/ verschoben.
        """
        if name not in GAMES:
            return {"ok": False, "error": f"Unbekanntes Spiel: {name}"}
        if (confirm_name or "").strip() != name:
            return {"ok": False, "error": "Der eingegebene Spielname stimmt nicht ueberein."}
        if self.cancel_event is not None:
            return {"ok": False, "error": "Es laeuft gerade ein Vorgang. Bitte abwarten oder abbrechen."}
        if len(GAMES) <= 1:
            return {"ok": False, "error": "Das letzte Spiel kann nicht geloescht werden."}

        game = GAMES[name]
        dirs = self._game_dirs(game)

        try:
            with open(GAMES_CONFIG_FILE, "r", encoding="utf-8") as f:
                raw = json.load(f)
            raw.get("games", {}).pop(name, None)
            with open(GAMES_CONFIG_FILE, "w", encoding="utf-8") as f:
                json.dump(raw, f, indent=2, ensure_ascii=False)
            reload_games()
        except (OSError, ValueError, GamesConfigError) as e:
            return {"ok": False, "error": str(e)}

        trash = PROJECT_ROOT / "_deleted_games" / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}"
        moved, problems = [], []
        for label, src in dirs.items():
            try:
                src_resolved = src.resolve()
                if not src_resolved.is_dir():
                    continue
                if PROJECT_ROOT.resolve() not in src_resolved.parents:
                    problems.append(f"{label}: Ordner liegt ausserhalb des Projekts und wurde nicht angefasst")
                    continue
                trash.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src_resolved), str(trash / label))
                moved.append(label)
            except OSError as e:
                problems.append(f"{label}: {e}")

        removed_settings = pop_game_settings(name)
        if removed_settings:
            trash.mkdir(parents=True, exist_ok=True)
            (trash / "game_settings.json").write_text(
                json.dumps(removed_settings, indent=2, ensure_ascii=False), encoding="utf-8")
            if "settings" not in moved:
                moved.append("settings")

        self._dataset_managers.pop(name, None)
        self._pipeline_controllers.pop(name, None)
        if self.current_game == name or self.current_game not in GAMES:
            self.current_game = next(iter(GAMES), None)
            self._load_game_cfg(self.current_game)

        return {
            "ok": True,
            "state": self.get_state(),
            "trashDir": str(trash) if moved else None,
            "problems": problems,
        }

    def edit_game(self, name: str, classes: list, adaptive_thresholds: bool | None = None):
        if name not in GAMES:
            return {"ok": False, "error": f"Unbekanntes Spiel: {name}"}
        if self.cancel_event is not None:
            return {"ok": False, "error": "Es laeuft gerade ein Vorgang."}

        classes = [c.strip() for c in (classes or []) if c and c.strip()]
        if not classes:
            return {"ok": False, "error": "Bitte mindestens eine Klasse angeben."}
        if len(classes) != len(set(classes)):
            return {"ok": False, "error": "Doppelte Klassennamen gefunden."}

        info = self.get_game_info(name)
        old = list(GAMES[name].classes)
        if info["classesLocked"] and classes[:len(old)] != old:
            return {
                "ok": False,
                "error": (
                    "Dieses Spiel hat schon ein Modell bzw. gelabelte Bilder. Bestehende Klassen duerfen nicht "
                    "umbenannt, umsortiert oder entfernt werden (die Klassen-Nummern in den Labels wuerden "
                    "sonst nicht mehr passen). Neue Klassen koennen nur am Ende ergaenzt werden."
                ),
            }

        try:
            with open(GAMES_CONFIG_FILE, "r", encoding="utf-8") as f:
                raw = json.load(f)
            entry = raw["games"][name]
            entry["classes"] = classes
            if entry.get("event_classes") is not None:
                # Spiele mit eigenen Event-Klassen (neu angelegt): alle Klassen bleiben Event-Klassen
                entry["event_classes"] = list(classes)
            # Nur schreiben, wenn der Nutzer den Schalter wirklich geaendert hat
            if adaptive_thresholds is not None and bool(adaptive_thresholds) != GAMES[name].adaptive_thresholds:
                entry["adaptive_thresholds"] = bool(adaptive_thresholds)
            with open(GAMES_CONFIG_FILE, "w", encoding="utf-8") as f:
                json.dump(raw, f, indent=2, ensure_ascii=False)
            reload_games()
        except (OSError, ValueError, KeyError, GamesConfigError) as e:
            return {"ok": False, "error": str(e)}

        self._dataset_managers.pop(name, None)
        self._pipeline_controllers.pop(name, None)
        return {"ok": True, "state": self.get_state()}

    # ------------------------------------------------------------
    # COOP-Multicam-Cutter (siehe docs/coop-multicam-cutter-roadmap.md) -
    # bewusst eigene Methoden, getrennt vom klassischen Single-Video-Workflow.
    # ------------------------------------------------------------

    def save_coop_settings(self, name: str, sync_class: str | None, death_screen_class: str | None,
                            event_weights: dict | None):
        """Speichert coop_sync_class/coop_death_screen_class/coop_event_weights im Spiel-Profil
        (config/games.json) - dieselbe Validierung wie beim Laden greift ueber _validate_game_entry."""
        if name not in GAMES:
            return {"ok": False, "error": f"Unbekanntes Spiel: {name}"}
        if self.cancel_event is not None:
            return {"ok": False, "error": "Es laeuft gerade ein Vorgang."}

        sync_class = (sync_class or "").strip() or None
        death_screen_class = (death_screen_class or "").strip() or None
        weights = {}
        for cls_name, weight in (event_weights or {}).items():
            if cls_name == death_screen_class:
                continue  # Death-Screen-Klasse ist bewusst aus der Ranking-Liste ausgeschlossen (siehe Roadmap #15)
            try:
                weight = float(weight)
            except (TypeError, ValueError):
                return {"ok": False, "error": f"Ungueltiges Gewicht fuer Klasse '{cls_name}'."}
            if weight:
                weights[cls_name] = weight

        try:
            with open(GAMES_CONFIG_FILE, "r", encoding="utf-8") as f:
                raw = json.load(f)
            entry = raw["games"][name]
            entry["coop_sync_class"] = sync_class
            entry["coop_death_screen_class"] = death_screen_class
            entry["coop_event_weights"] = weights
            with open(GAMES_CONFIG_FILE, "w", encoding="utf-8") as f:
                json.dump(raw, f, indent=2, ensure_ascii=False)
            reload_games()
        except (OSError, ValueError, KeyError, GamesConfigError) as e:
            return {"ok": False, "error": str(e)}

        return {"ok": True, "gameInfo": self.get_game_info(name)}

    def start_coop_export(self, perspectives: list, output_name: str = "", debug_segment_titles: bool = False,
                          high_event_threshold=None):
        """
        perspectives: [{"path": str, "syncMode": "yolo_class"|"manual_timecode",
                         "manualValue": str}, ...] - perspectives[0] ist IMMER die
        Anker-Perspektive (Reihenfolge entscheidet, siehe Roadmap Entscheidung #4).
        high_event_threshold: optionaler Regler-Wert "hoch bewertet ab Gewicht X"
                         (R2/R5) - gilt nur fuer DIESEN Lauf, None = Config-Standard.
        """
        if self.cancel_event is not None:
            return {"ok": False, "error": "Es laeuft bereits ein Vorgang."}
        if high_event_threshold is not None:
            try:
                high_event_threshold = float(high_event_threshold)
            except (TypeError, ValueError):
                return {"ok": False, "error": f"Ungueltige Schwelle fuer hoch bewertete Ereignisse: {high_event_threshold!r}"}
            if not math.isfinite(high_event_threshold):
                return {"ok": False, "error": "Die Schwelle fuer hoch bewertete Ereignisse muss eine endliche Zahl sein."}
        if (err := self._require_model()):
            return err
        if not perspectives or len(perspectives) < 2:
            return {"ok": False, "error": "Der COOP-Multicam-Cutter braucht mindestens 2 Perspektiven."}

        specs = []
        labels = {}
        seen_paths = set()
        for p in perspectives:
            path = (p.get("path") or "").strip()
            if not path or not os.path.isfile(path):
                return {"ok": False, "error": f"Video nicht gefunden: {path or '(leer)'}"}
            if path in seen_paths:
                return {"ok": False, "error": f"Video mehrfach ausgewaehlt: {path}"}
            seen_paths.add(path)

            sync_mode = p.get("syncMode") or "yolo_class"
            spec_kwargs = {"video_path": path, "sync_mode": sync_mode}
            if sync_mode == "manual_timecode":
                try:
                    spec_kwargs["manual_timecode_sec"] = _parse_coop_timecode(p.get("manualValue"))
                except ValueError as e:
                    return {"ok": False, "error": f"Ungueltige Zeitangabe fuer {os.path.basename(path)}: {e}"}
            specs.append(PerspectiveSyncSpec(**spec_kwargs))
            labels[path] = p.get("label") or os.path.splitext(os.path.basename(path))[0]

        name = (output_name or "").strip() or f"COOP_{self.current_game}_{time.strftime('%Y%m%d_%H%M%S')}"
        name = re.sub(r'[\\/:*?"<>|]', "_", name)
        output_path = os.path.join(COOP_OUTPUT_DIR, f"{name}.fcpxml")

        self.cancel_event = threading.Event()
        threading.Thread(
            target=self._coop_export_worker,
            args=(specs, labels, output_path, self.cancel_event, bool(debug_segment_titles), high_event_threshold),
            daemon=True,
        ).start()
        return {"ok": True}

    def _coop_export_worker(self, perspectives, labels, output_path, cancel_event, debug_segment_titles=False,
                            high_event_threshold=None):
        real_stdout = sys.stdout
        sys.stdout = _LogStream(self)
        self._push("busy", True)
        try:
            os.makedirs(COOP_OUTPUT_DIR, exist_ok=True)
            self._sync_model_path()
            self._push("status", f"COOP-Multicam-Analyse ({len(perspectives)} Perspektiven) ...")
            # Debug-Option gilt nur fuer DIESEN Lauf - self.cfg bleibt unveraendert
            # (keine persistente Einstellung, siehe COOP-Export-Panel in der WebUI).
            run_cfg = dataclasses.replace(self.cfg, coop_debug_segment_titles=debug_segment_titles)
            # Regler "hoch bewertet ab Gewicht X" (R2/R5) - ebenfalls nur fuer diesen Lauf.
            if high_event_threshold is not None:
                run_cfg = dataclasses.replace(run_cfg, coop_high_event_threshold=high_event_threshold)
            print(f"[COOP] Hoch bewertete Ereignisse ab Gewicht {run_cfg.coop_high_event_threshold:g} "
                  f"(Pflicht-Ereignis-Modus: {run_cfg.coop_must_show_mode}).")

            result = export_coop_multicam_fcpxml(
                perspectives=perspectives,
                cfg=run_cfg,
                game_name=self.current_game,
                output_path=output_path,
                labels=labels,
                progress_callback=lambda phase, pct: self._push("progress", {"phase": phase, "percent": pct}),
                cancel_event=cancel_event,
            )

            self._push("status", "COOP-Export fertig")
            metrics = result["metrics"]
            self._push("done", {
                "message": (
                    f"{result['segment_count']} Director-Segmente, {len(perspectives)} Perspektiven-Spuren, "
                    f"{metrics['switches_per_minute']:.1f} Wechsel/Min, "
                    f"Einstellungen im Mittel {metrics['mean_shot_sec']:.1f}s. "
                    f"Datei: {output_path}\nEntscheidungs-Log: {result['decision_log_path']}"
                ),
            })
        except Exception as e:
            self._push("cancelled" if cancel_event.is_set() else "error", str(e))
        finally:
            sys.stdout = real_stdout
            self.cancel_event = None
            self._push("busy", False)

    def _bootstrap_worker(self, game_name, video_paths, cancel_event, with_backgrounds: bool = False):
        real_stdout = sys.stdout
        sys.stdout = _LogStream(self)
        self._push("busy", True)
        try:
            dm = self._dm_for(game_name)
            self._push("status", f"Erstelle Start-Frames fuer '{game_name}' ...")
            stats = extract_bootstrap_frames(
                FrameExtractor(dm),
                video_paths,
                target=BOOTSTRAP_FRAME_TARGET,
                duplicate_threshold=self.cfg.ml_duplicate_threshold,
                progress_callback=lambda phase, pct: self._push("progress", {"phase": phase, "percent": pct}),
                cancel_event=cancel_event,
            )
            backgrounds = 0
            if with_backgrounds:
                self._push("status", "Erstelle Hintergrund-Frames fuer die synthetische Datenerzeugung (Beta) ...")
                backgrounds = extract_backgrounds(
                    video_paths, dm.dataset,
                    progress_callback=lambda phase, pct: self._push("progress", {"phase": phase, "percent": pct}),
                    cancel_event=cancel_event,
                )
            self._push("reviewCount", self._review_count())
            self._push("stateChanged")
            self._push("status", "Start-Frames fertig")
            next_step = ("Als Naechstes: Frames labeln, dann das erste Modell trainieren."
                         if not with_backgrounds else
                         f"{backgrounds} Hintergrund-Frames fuer die Synthetik (Beta) sind bereit. Empfohlen: erst 30-100 "
                         "echte Frames labeln, dann 'Synthetik + Training (Beta)' starten.")
            self._push("done", {
                "message": f"{stats['extracted']} Frames liegen in der Review Queue von '{game_name}'. {next_step}",
            })
        except Exception as e:
            self._push("cancelled" if cancel_event.is_set() else "error", str(e))
        finally:
            sys.stdout = real_stdout
            self.cancel_event = None
            self._push("busy", False)

    # ------------------------------------------------------------
    # Verarbeitung (Hintergrund-Threads, Fortschritt/Log via SSE-Queue)
    # ------------------------------------------------------------

    def start_processing(self, video_paths: list):
        if not video_paths:
            return {"ok": False, "error": "Keine Videos ausgewaehlt."}
        if (err := self._require_model()):
            return err
        if self.cancel_event is not None:
            return {"ok": False, "error": "Es laeuft bereits ein Vorgang."}
        self.cancel_event = threading.Event()
        threading.Thread(target=self._process_worker, args=(list(video_paths), self.cancel_event), daemon=True).start()
        return {"ok": True}

    def _process_worker(self, video_paths, cancel_event):
        real_stdout = sys.stdout
        sys.stdout = _LogStream(self)
        self._push("busy", True)
        try:
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            self._sync_model_path()
            total = len(video_paths)

            for idx, video in enumerate(video_paths, start=1):
                if cancel_event.is_set():
                    raise RuntimeError("Vorgang abgebrochen.")

                self._push("status", f"Bearbeite {idx}/{total}: {os.path.basename(video)}")
                base = os.path.splitext(os.path.basename(video))[0]
                output_path = os.path.join(OUTPUT_DIR, f"{base}_highlight.mp4")

                process_video(
                    video_path=video,
                    output_path=output_path,
                    cfg=self.cfg,
                    progress_callback=lambda phase, pct: self._push("progress", {"phase": phase, "percent": pct}),
                    cancel_event=cancel_event,
                    game_name=self.current_game,
                    game_context=self._dm().game.llm_context,
                    conversation_review=self._conversation_review_for(cancel_event),
                )
                self._push("overallProgress", {"idx": idx, "total": total})

            self._push("status", "Fertig")
            self._push("done", {"message": "Alle Videos wurden verarbeitet."})
        except Exception as e:
            self._push("cancelled" if cancel_event.is_set() else "error", str(e))
        finally:
            sys.stdout = real_stdout
            self.cancel_event = None
            self._push("busy", False)

    def run_ml_pipeline(self, video_paths: list, export_fcpxml: bool = False, ml_only: bool = False,
                        collect_frames=None, timeline_name: str = "", timeline_names=None, event_classes=None,
                        combine: bool = False):
        """
        export_fcpxml=True: ML-Pipeline + FCPXML-Timeline, ohne das Video zu schneiden.
        ml_only=True: nur Events erkennen + ML-Pipeline (Daten sammeln), weder schneiden noch FCPXML.
        collect_frames: Ziel-Frames fuer 'Daten sammeln'; wird fuer das aktuelle Spiel gespeichert.
        timeline_name: eigener Name fuer FCPXML + Log-Dateien (leer = Videoname).
        timeline_names: eine Eingabe pro Video (Popup); hat Vorrang vor timeline_name.
        event_classes: Event-Klassen, die die FCPXML-Analyse beruecksichtigt (None = alle). Betrifft NICHT die
            ML-Pipeline (Autolabeling arbeitet immer mit allen erkannten Events).
        combine: mehrere Videos (in der Reihenfolge von video_paths) in EINE FCPXML-Timeline; timeline_names
            enthaelt dann nur einen Namen.
        """
        if not video_paths:
            return {"ok": False, "error": "Keine Videos ausgewaehlt."}
        if (err := self._require_model()):
            return err
        if self.cancel_event is not None:
            return {"ok": False, "error": "Es laeuft bereits ein Vorgang."}

        stems = None
        combine = bool(combine) and bool(export_fcpxml) and not ml_only and len(video_paths) > 1
        if export_fcpxml and not ml_only:
            if combine:
                stems, err = self._resolve_combined_stem(video_paths, timeline_name, timeline_names)
                err = err or self._check_combined_formats(video_paths)
            else:
                stems, err = self._resolve_stems(video_paths, timeline_name, timeline_names)
            if err:
                return err
            event_classes, err = self._resolve_event_classes(event_classes)
            if err:
                return err
        else:
            event_classes = None
        customized = None
        if ml_only and collect_frames is not None:
            try:
                value = int(collect_frames)
            except (TypeError, ValueError):
                return {"ok": False, "error": "Die Frame-Anzahl muss eine ganze Zahl sein."}
            if not 1 <= value <= MAX_COLLECT_FRAMES:
                return {"ok": False, "error": f"Die Frame-Anzahl muss zwischen 1 und {MAX_COLLECT_FRAMES} liegen."}
            self.cfg.ml_collect_frames = value
            try:
                customized = self._persist_game_cfg(self.current_game)
            except OSError as e:
                return {"ok": False, "error": f"Einstellung konnte nicht gespeichert werden: {e}"}
        self.cancel_event = threading.Event()
        threading.Thread(
            target=self._ml_pipeline_worker,
            args=(list(video_paths), self.cancel_event, bool(export_fcpxml), bool(ml_only), stems, event_classes,
                  combine),
            daemon=True,
        ).start()
        return {"ok": True, "customized": customized, "collectFrames": self.cfg.ml_collect_frames}

    def _ml_pipeline_worker(self, video_paths, cancel_event, export_fcpxml=False, ml_only=False, stems=None,
                            event_classes=None, combine=False):
        real_stdout = sys.stdout
        sys.stdout = _LogStream(self)
        self._push("busy", True)
        try:
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            self._sync_model_path()
            if combine:
                stems = stems or [build_combined_stem(video_paths, "", self.cfg.export_name_prefix)]
            else:
                stems = stems or build_timeline_stems(video_paths, "", self.cfg.export_name_prefix)
            total = len(video_paths)
            totals = _new_ml_totals()
            total_clips = 0
            written: list[str] = []
            combined_sources: list[dict] = []
            dm = self._dm()
            params = None
            if ml_only:
                # Daten sammeln: festes Frame-Ziel, nach Videolaenge auf die Videos verteilt
                target = max(1, int(self.cfg.ml_collect_frames))
                quotas = split_quota([video_duration(v) for v in video_paths], target)
                scan_notes: list[str] = []
                collect_conf = min(self.cfg.yolo_confidence, COLLECT_MIN_CONFIDENCE)
                print(f"[ML] Daten sammeln: Ziel {target} Frames (je ca. {COLLECT_EVENT_SHARE:.0%} von Events und "
                      f"neue Frames), Event-Erkennung und Vorlabels ab {collect_conf:.2f}, alles in die Review")
            else:
                params = resolve_ml_params(self.cfg, dm.game.adaptive_thresholds, dm.labeled_stats()["with_boxes"])
                auto_txt = f"{params['auto_threshold']:.2f}" if params["auto_threshold"] <= 1.0 else "aus"
                print(f"[ML] Schwellen-Stufe '{params['stage']}' ({params['labeled_images']} gelabelte Bilder): "
                      f"Auto-Training {auto_txt}, Review ab {params['review_min']:.2f}, "
                      f"max. {params['max_review']} Review-Bilder pro Video, "
                      f"Event-Erkennung ab {params['detect_conf']:.2f}")
            for idx, video in enumerate(video_paths, start=1):
                if cancel_event.is_set():
                    raise RuntimeError("Vorgang abgebrochen.")

                self._push("status", f"Analyse {idx}/{total}: {os.path.basename(video)}")
                base = os.path.splitext(os.path.basename(video))[0]
                progress_cb = lambda phase, pct: self._push("progress", {"phase": phase, "percent": pct})
                analysis_kwargs = dict(
                    video_path=video,
                    cfg=self.cfg,
                    progress_callback=progress_cb,
                    cancel_event=cancel_event,
                    game_name=self.current_game,
                    game_context=self._dm().game.llm_context,
                    conversation_review=self._conversation_review_for(cancel_event),
                )

                if ml_only:
                    if quotas[idx - 1] <= 0:
                        print(f"[ML] {os.path.basename(video)}: Laenge unbekannt/zu kurz, uebersprungen.")
                    else:
                        quota = quotas[idx - 1]
                        decode_mode = self.cfg.ml_decode_mode
                        if self.cfg.ml_fast_scan or decode_mode != "cpu":
                            # Stichproben-Scan: stoppt, sobald genug Events fuer die Event-Haelfte gefunden sind.
                            # Ohne Schnell-Scan wird das ganze Video geprueft (need=None), ggf. auf der GPU.
                            need = int(quota * COLLECT_EVENT_SHARE * 1.5) + 5 if self.cfg.ml_fast_scan else None
                            scan = collect_events(
                                video, self.cfg.yolo_model_path, collect_conf, self.cfg.yolo_target_classes,
                                every_n=self.cfg.yolo_sample_every_n_frames, need_groups=need,
                                group_gap_sec=self.cfg.ml_event_group_gap_sec, decode_mode=decode_mode,
                                progress_callback=progress_cb, cancel_event=cancel_event,
                            )
                            events = scan["events"]
                            used = {"cpu": "CPU", "hybrid": "GPU + CPU", "gpu": "GPU"}[scan["decode_mode"]]
                            if scan["decode_mode"] != "cpu":
                                used += f" ({scan['gpu_chunks']} Abschnitte GPU, {scan['cpu_chunks']} CPU)"
                            if scan.get("gpu_failed"):
                                used += ", GPU ausgefallen -> CPU"
                            note = (f"{os.path.basename(video)}: {scan['scanned_sec']:.0f}s von {scan['duration']:.0f}s geprueft "
                                    f"({scan['windows_done']}/{scan['chunks_total']} Abschnitte, {scan['seconds']:.0f}s Scan-Zeit, "
                                    f"Dekodierung: {used}"
                                    + (", gestoppt: genug Events" if scan["stopped_early"] else ", ganzes Video") + ")")
                            if scan["decode_note"]:
                                note += f" | {scan['decode_note']}"
                            scan_notes.append(note)
                            print(f"[ML] Scan: {note}")
                        else:
                            detect_cfg = dataclasses.replace(self.cfg, yolo_confidence=collect_conf)
                            events = sorted(preload_yolo_events(video, detect_cfg, progress_cb, cancel_event))
                            scan_notes.append(f"{os.path.basename(video)}: ganzes Video geprueft (Schnell-Scan aus)")
                        stats = self._pc().run_collect_cycle(
                            video_path=video,
                            events=events,
                            quota=quota,
                            event_group_gap_sec=self.cfg.ml_event_group_gap_sec,
                            frames_per_event=self.cfg.ml_frames_per_event,
                            duplicate_threshold=self.cfg.ml_duplicate_threshold,
                            min_confidence=collect_conf,
                            progress_callback=progress_cb,
                            status_callback=lambda text: self._push("status", text),
                            cancel_event=cancel_event,
                        )
                        _add_ml_stats(totals, stats)
                    self._push("overallProgress", {"idx": idx, "total": total})
                    continue

                if export_fcpxml and combine:
                    source = analyze_fcpxml_source(
                        top_marker_count=5,
                        analysis_event_classes=event_classes,
                        clip_label_prefix=f"{base} - ",
                        **analysis_kwargs,
                    )
                    combined_sources.append(source)
                    result = source["analysis"]
                elif export_fcpxml:
                    result = export_fcpxml_timeline(
                        output_path=os.path.join(OUTPUT_DIR, f"{stems[idx - 1]}.fcpxml"),
                        analysis_event_classes=event_classes,
                        **analysis_kwargs,
                    )
                    total_clips += result["clip_count"]
                    if result["clip_count"]:
                        written.append(stems[idx - 1])
                else:
                    result = process_video(
                        output_path=os.path.join(OUTPUT_DIR, f"{base}_highlight.mp4"),
                        **analysis_kwargs,
                    )

                stats = self._pc().run_full_cycle(
                    video_path=video,
                    events=result["yolo_event_times"],
                    event_group_gap_sec=self.cfg.ml_event_group_gap_sec,
                    frames_per_event=self.cfg.ml_frames_per_event,
                    duplicate_threshold=self.cfg.ml_duplicate_threshold,
                    auto_threshold=params["auto_threshold"],
                    review_min_confidence=params["review_min"],
                    max_review_per_video=params["max_review"],
                    keep_empty=params["keep_empty"],
                    fill_to=params["fill_frames"],
                    progress_callback=progress_cb,
                    status_callback=lambda text: self._push("status", text),
                    cancel_event=cancel_event,
                )
                _add_ml_stats(totals, stats)
                self._push("overallProgress", {"idx": idx, "total": total})

            if combine and combined_sources:
                combined = write_combined_fcpxml_timeline(
                    combined_sources, os.path.join(OUTPUT_DIR, f"{stems[0]}.fcpxml"))
                total_clips = combined["clip_count"]
                if total_clips:
                    written.append(stems[0])

            if ml_only:
                report = _build_collect_report(totals, self.cfg, target, collect_conf, scan_notes)
                message = (
                    f"Daten sammeln fertig: {totals['review']} Frames in der Review Queue "
                    f"({totals['prelabeled']} mit Vorlabel, {totals['review_empty']} ohne). "
                    f"Bitte in der Review pruefen und korrigieren."
                )
            else:
                report = _build_ml_report(totals, self.cfg, params)
                message = (
                    f"ML-Pipeline fertig: {totals['auto_train'] + totals['auto_val']} automatisch ins Training, "
                    f"{totals['review']} zur Review, {totals['discarded']} verworfen "
                    f"(Details im ML-Bericht)."
                )
            print("\n" + report["text"])
            self._push("mlReport", report)
            self._push("reviewCount", self._review_count())
            self._push("status", "ML-Pipeline fertig")
            if export_fcpxml:
                message += f"\n{total_clips} Clips als FCPXML exportiert (KEIN Video geschnitten)"
                message += _written_files_note(written)
            self._push("done", {"message": message})
        except Exception as e:
            self._push("cancelled" if cancel_event.is_set() else "error", str(e))
        finally:
            sys.stdout = real_stdout
            self.cancel_event = None
            self._push("busy", False)

    def get_training_overview(self):
        if not self.current_game:
            return {"ok": False, "error": "Kein Spiel ausgewaehlt."}
        return {"ok": True, **build_training_overview(self._dm(), FIRST_MODEL_MIN_LABELED)}

    def run_training(self, from_scratch: bool = False, synthetic: bool = False):
        if self.cancel_event is not None:
            return {"ok": False, "error": "Es laeuft bereits ein Vorgang."}

        dm = self._dm()
        first_model = not dm.game.model_path.is_file()
        if synthetic:
            if not synthetic_status(dm.dataset, dm.game.classes)["ready"]:
                return {"ok": False, "error": (
                    "Fuer die Synthetik (Beta) fehlen Beispiel-PNGs oder Hintergrund-Frames. "
                    "Sie lassen sich beim Anlegen eines Spiels mit Video(s) angeben.")}
        elif first_model:
            stats = dm.labeled_stats()
            if stats["with_boxes"] < FIRST_MODEL_MIN_LABELED or stats["val"] < 1:
                return {
                    "ok": False,
                    "error": (
                        f"Fuer das erste Modell werden mindestens {FIRST_MODEL_MIN_LABELED} gelabelte Bilder "
                        f"mit Boxen benoetigt (aktuell {stats['with_boxes']}, davon {stats['val']} in val). "
                        "Bitte in der Review Queue weitere Bilder labeln und mit 'Accept' bestaetigen."
                    ),
                }

        self.cancel_event = threading.Event()
        threading.Thread(
            target=self._train_worker,
            args=(self.cancel_event, first_model, bool(from_scratch), bool(synthetic)),
            daemon=True,
        ).start()
        return {"ok": True}

    def _train_worker(self, cancel_event, first_model=False, from_scratch: bool = False, synthetic: bool = False):
        real_stdout = sys.stdout
        sys.stdout = _LogStream(self)
        self._push("busy", True)
        try:
            dm = self._dm()
            game_name = self.current_game
            if synthetic:
                self._push("status", "Erzeuge synthetische Trainingsbilder (Beta) ...")
                stats = build_synthetic_dataset(
                    dm.dataset, dm.game.classes, cancel_event=cancel_event,
                    progress_callback=lambda done, total: self._push(
                        "progress", {"phase": "Synthetik erzeugen", "percent": 100.0 * done / max(1, total)}),
                )
                print(f"[Synthetik] {stats['images']} Bilder erzeugt ({stats['negatives']} ohne Objekt). "
                      f"Objekte pro Klasse: {stats['objects_per_class']}")
                if stats["missing_classes"]:
                    print(f"[Synthetik] Ohne Beispielbild (werden nur aus echten Bildern gelernt): "
                          f"{', '.join(stats['missing_classes'])}")
            base_weights = PROJECT_ROOT / "yolo26n.pt"
            trainer = Trainer(
                dm,
                model_path=str(dm.game.model_path),
                base_weights=str(base_weights) if base_weights.is_file() else "yolo26n.pt",
                use_synthetic=synthetic,
            )
            if from_scratch:
                self._push("status", "Training laeuft (von Grund auf neu, kompletter Datensatz)...")
            elif synthetic:
                self._push("status", "Training mit Synthetik + echten Bildern (Beta) laeuft...")
            else:
                self._push("status", "Erstes Modell wird trainiert..." if first_model else "Training laeuft...")
            # Von Grund auf neu braucht wie das erste Modell mehr Epochen, da nicht von einem
            # bereits eingespielten Checkpoint fein-abgestimmt wird, sondern komplett neu gelernt wird.
            # Mit Synthetik sind es ~2000 zusaetzliche Bilder pro Epoche: 30 Epochen reichen (im Test ~17 Min.).
            epochs = 30 if synthetic else (60 if (first_model or from_scratch) else 30)
            # Datenstand VOR dem Training merken: genau damit wird trainiert
            snapshot = compute_dataset_snapshot(dm)
            trainer.train(epochs=epochs, cancel_event=cancel_event, from_scratch=from_scratch)
            evaluation = trainer.last_evaluation
            append_history(dm.game.model_path, snapshot, epochs, first_model, evaluation)
            accepted = evaluation is None or evaluation["accepted"]
            self._push("status", "Training fertig" if accepted else "Training fertig - neues Modell abgelehnt")

            # Gecachte Pipeline nutzt sonst weiter das alte (bzw. kein) Modell
            if accepted:
                self._pipeline_controllers.pop(game_name, None)
            self._push("stateChanged")

            if not accepted:
                self._push("done", {"message": (
                    f"Retraining fertig, aber das neue Modell ist auf dem Pruefset ({evaluation['eval_set']}) "
                    f"nicht besser und wurde NICHT uebernommen: {evaluation['reason']} "
                    "Das bisherige Modell bleibt aktiv."
                )})
            elif first_model:
                model_path = str(dm.game.model_path)
                self._push("firstModelReady", {
                    "game": game_name,
                    "modelPath": model_path,
                    "versionsDir": str(trainer.version_dir),
                })
                self._push("done", {"message": (
                    f"Erstes Modell fuer '{game_name}' gespeichert: {model_path}"
                    + (" - Synthetik-Modell (Beta): bitte mit 'Modell testen' pruefen, dann ueber 'Daten sammeln' "
                       "echte Frames vorlabeln und korrigieren." if synthetic else ""))})
            else:
                self._push("done", {"message": "Retraining abgeschlossen."})
        except Exception as e:
            self._push("cancelled" if cancel_event.is_set() else "error", str(e))
        finally:
            sys.stdout = real_stdout
            self.cancel_event = None
            self._push("busy", False)

    def test_model(self, video_path: str, confidence: float, sample_every_n: int,
                   start_minute: float = 0.0, end_minute: float = 0.0):
        if not video_path or not Path(video_path).is_file():
            return {"ok": False, "error": "Bitte ein gueltiges Testvideo auswaehlen."}
        if self.cancel_event is not None:
            return {"ok": False, "error": "Es laeuft bereits ein Vorgang."}
        if (err := self._require_model()):
            return err
        try:
            confidence = float(confidence)
            sample_every_n = int(sample_every_n)
            start_minute = float(start_minute or 0)
            end_minute = float(end_minute or 0)
        except (TypeError, ValueError):
            return {"ok": False, "error": "Ungueltige Test-Einstellungen."}
        if not 0 < confidence < 1 or sample_every_n < 1 or start_minute < 0 or end_minute < 0:
            return {"ok": False, "error": "Konfidenz muss zwischen 0 und 1 liegen, 'jeder N-te Frame' >= 1."}
        if end_minute and end_minute <= start_minute:
            return {"ok": False, "error": "Die 'Bis Minute'-Angabe muss hinter der 'Ab Minute'-Angabe liegen."}

        self.cancel_event = threading.Event()
        threading.Thread(
            target=self._test_model_worker,
            args=(video_path, confidence, sample_every_n, start_minute, end_minute, self.cancel_event),
            daemon=True,
        ).start()
        return {"ok": True}

    def _test_model_worker(self, video_path, confidence, sample_every_n, start_minute, end_minute, cancel_event):
        real_stdout = sys.stdout
        sys.stdout = _LogStream(self)
        self._push("busy", True)
        try:
            game = self._dm().game
            out_dir = PROJECT_ROOT / "model_tests" / game.name
            stamp = time.strftime("%Y%m%d_%H%M%S")
            output_path = str(out_dir / f"{Path(video_path).stem}_modelltest_{stamp}.mp4")

            self._push("status", f"Modell-Test: {os.path.basename(video_path)}")
            result = test_model_on_video(
                model_path=str(game.model_path),
                video_path=video_path,
                output_path=output_path,
                confidence=confidence,
                sample_every_n=sample_every_n,
                start_minute=start_minute,
                end_minute=end_minute,
                progress_callback=lambda phase, pct: self._push("progress", {"phase": phase, "percent": pct}),
                cancel_event=cancel_event,
            )
            self.last_test_output = output_path
            result["game"] = game.name
            result["modelPath"] = str(game.model_path)
            self._push("status", "Modell-Test fertig")
            self._push("modelTestResult", result)
            self._push("done", {"message": f"Modell-Test fertig: {result['detections']} Erkennungen."})
        except Exception as e:
            self._push("cancelled" if cancel_event.is_set() else "error", str(e))
        finally:
            sys.stdout = real_stdout
            self.cancel_event = None
            self._push("busy", False)

    def open_last_test_output(self, folder: bool = False):
        path = self.last_test_output
        if not path or not os.path.isfile(path):
            return {"ok": False, "error": "Noch kein Test-Video vorhanden."}
        if folder:
            subprocess.Popen(["explorer", "/select,", os.path.normpath(path)])
        else:
            os.startfile(path)
        return {"ok": True}

    def _resolve_stems(self, video_paths: list, timeline_name: str = "", timeline_names=None):
        """
        Endgueltige Datei-Stems je Video. timeline_names (eine Eingabe pro Video, z.B. aus dem Popup) hat
        Vorrang; sonst gilt Praefix + eigener Name (timeline_name) bzw. Videoname. Gibt (stems, fehler) zurueck.
        """
        defaults = build_timeline_stems(video_paths, str(timeline_name or ""), self.cfg.export_name_prefix)
        if timeline_names is None:
            return defaults, None
        if not isinstance(timeline_names, list) or len(timeline_names) != len(video_paths):
            return None, {"ok": False, "error": "Die Anzahl der Timeline-Namen passt nicht zur Anzahl der Videos."}
        return resolve_stems([str(n or "") for n in timeline_names], defaults), None

    def _resolve_combined_stem(self, video_paths: list, timeline_name: str = "", timeline_names=None):
        """Dateiname der gemeinsamen Timeline (eine Eingabe aus dem Popup hat Vorrang). Gibt ([stem], fehler) zurueck."""
        default = build_combined_stem(video_paths, str(timeline_name or ""), self.cfg.export_name_prefix)
        if timeline_names is None:
            return [default], None
        if not isinstance(timeline_names, list) or len(timeline_names) != 1:
            return None, {"ok": False, "error": "Fuer die gemeinsame Timeline wird genau ein Name erwartet."}
        return resolve_stems([str(timeline_names[0] or "")], [default]), None

    def _check_combined_formats(self, video_paths: list):
        """Fehler-dict, wenn die Videos nicht in EINE Timeline passen (andere Framerate/Aufloesung), sonst None."""
        try:
            infos = [probe_video_format(v) for v in video_paths]
        except (OSError, subprocess.SubprocessError, ValueError) as e:
            return {"ok": False, "error": f"Videoformat konnte nicht gelesen werden: {e}"}
        mismatch = find_format_mismatch(infos)
        return {"ok": False, "error": mismatch} if mismatch else None

    def video_info(self, video_paths: list):
        """
        Infos fuer das Reihenfolge-Popup: Dauer, Format und Erstellungsdatum je Video. 'mismatch' ist ein
        Text, wenn die Videos nicht in eine gemeinsame Timeline passen (unterschiedliche FPS/Aufloesung).
        """
        videos = []
        infos = []
        for path in [str(v) for v in (video_paths or [])][:500]:
            entry = {"path": path, "name": os.path.basename(path), "duration": None, "format": "",
                     "created": None, "error": None}
            try:
                stat = os.stat(path)
                # Kopierte Dateien haben ein neues ctime, das mtime bleibt das der Aufnahme -> das fruehere zaehlt
                entry["created"] = min(stat.st_ctime, stat.st_mtime)
                info = probe_video_format(path)
                entry["duration"] = info["duration"]
                entry["format"] = format_label(info)
                infos.append(info)
            except (OSError, subprocess.SubprocessError, ValueError) as e:
                entry["error"] = f"Video konnte nicht gelesen werden: {e}"
            videos.append(entry)
        return {"ok": True, "videos": videos, "mismatch": find_format_mismatch(infos)}

    def timeline_names(self, video_paths: list, timeline_name: str = "", names=None, combine: bool = False):
        """
        Vorschau der Dateinamen (gleiche Logik wie beim Export). 'defaults' sind die Standardnamen
        (Praefix + Videoname bzw. eigener Name), 'stems' die Namen nach Auswertung der Eingaben 'names',
        'exists' zeigt, ob die FCPXML-Datei im Ausgabeordner schon vorhanden ist (wuerde ueberschrieben).
        combine=True: eine gemeinsame Timeline, also genau ein Name.
        """
        videos = [str(v) for v in (video_paths or [])][:500] or ["Videoname.mp4"]
        if combine and len(videos) > 1:
            defaults = [build_combined_stem(videos, str(timeline_name or ""), self.cfg.export_name_prefix)]
            stems = defaults
            if isinstance(names, list) and names:
                stems = resolve_stems([str(names[0] or "")], defaults)
        else:
            defaults = build_timeline_stems(videos, str(timeline_name or ""), self.cfg.export_name_prefix)
            stems = defaults
            if isinstance(names, list):
                typed = [str(n or "") for n in names][:len(videos)]
                typed += [""] * (len(videos) - len(typed))
                stems = resolve_stems(typed, defaults)
        placeholder = not video_paths
        exists = [False] * len(stems) if placeholder else [
            os.path.isfile(os.path.join(OUTPUT_DIR, f"{s}.fcpxml")) for s in stems
        ]
        return {"ok": True, "stems": stems, "defaults": defaults, "exists": exists,
                "placeholder": placeholder, "dir": OUTPUT_DIR,
                "eventClasses": self._event_classes() if self.current_game else []}

    def export_fcpxml(self, video_paths: list, timeline_name: str = "", timeline_names=None, event_classes=None,
                      combine: bool = False, force_review: bool = False):
        if not video_paths:
            return {"ok": False, "error": "Keine Videos ausgewaehlt."}
        if (err := self._require_model()):
            return err
        if self.cancel_event is not None:
            return {"ok": False, "error": "Es laeuft bereits ein Vorgang."}
        combine = bool(combine) and len(video_paths) > 1
        if combine:
            stems, err = self._resolve_combined_stem(video_paths, timeline_name, timeline_names)
            err = err or self._check_combined_formats(video_paths)
        else:
            stems, err = self._resolve_stems(video_paths, timeline_name, timeline_names)
        if err:
            return err
        event_classes, err = self._resolve_event_classes(event_classes)
        if err:
            return err
        self.cancel_event = threading.Event()
        threading.Thread(
            target=self._fcpxml_worker,
            args=(list(video_paths), self.cancel_event, stems, event_classes, combine, force_review),
            daemon=True,
        ).start()
        return {"ok": True}

    def reexport_last(self):
        """Wiederholt den letzten FCPXML-Export (gleiche Videos/Namen/Events) mit geoeffnetem Auswahl-Dialog.
        Transkript, YOLO-Treffer und LLM-Bewertung kommen aus den Caches - das geht ohne neue Analyse."""
        last = self.last_export
        if not last:
            return {"ok": False, "error": "Es gibt noch keinen Export mit Gespraechsmodus, den man bearbeiten koennte."}
        if (err := self._require_model()):
            return err
        if self.cancel_event is not None:
            return {"ok": False, "error": "Es laeuft bereits ein Vorgang."}
        if last["game"] != self.current_game:
            return {"ok": False, "error": f"Der letzte Export gehoerte zu '{last['game']}'. Bitte dieses Spiel auswaehlen."}
        missing = [v for v in last["videos"] if not os.path.isfile(v)]
        if missing:
            return {"ok": False, "error": f"Video nicht mehr gefunden: {missing[0]}"}
        self.cancel_event = threading.Event()
        threading.Thread(
            target=self._fcpxml_worker,
            args=(list(last["videos"]), self.cancel_event, last["stems"], last["event_classes"], last["combine"], True),
            daemon=True,
        ).start()
        return {"ok": True}

    def _fcpxml_worker(self, video_paths, cancel_event, stems=None, event_classes=None, combine=False,
                       force_review=False):
        real_stdout = sys.stdout
        sys.stdout = _LogStream(self)
        self._push("busy", True)
        try:
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            self._sync_model_path()
            # Fuer "Auswahl bearbeiten": Dialog immer zeigen, auch wenn "gespeicherte Auswahl automatisch nutzen" an ist
            cfg = (dataclasses.replace(self.cfg, conversation_auto_reuse=False, conversation_review=True)
                   if force_review else self.cfg)
            if combine:
                stems = stems or [build_combined_stem(video_paths, "", cfg.export_name_prefix)]
            else:
                stems = stems or build_timeline_stems(video_paths, "", cfg.export_name_prefix)
            written: list[str] = []
            total = len(video_paths)
            total_clips = 0
            total_top = 0
            sources: list[dict] = []
            game_context = self._dm().game.llm_context
            progress_cb = lambda phase, pct: self._push("progress", {"phase": phase, "percent": pct})

            def analyze(i, video, release, cancel):
                self._push("status", f"FCPXML-Export: {os.path.basename(video)}")
                review = self._conversation_review_for(cancel, i, total, release)
                if combine:
                    return analyze_fcpxml_source(
                        video, cfg, progress_cb, cancel, self.current_game, game_context,
                        analysis_event_classes=event_classes,
                        clip_label_prefix=f"{os.path.splitext(os.path.basename(video))[0]} - ",
                        conversation_review=review,
                    )
                return export_fcpxml_timeline(
                    video_path=video,
                    output_path=os.path.join(OUTPUT_DIR, f"{stems[i]}.fcpxml"),
                    cfg=cfg,
                    progress_callback=progress_cb,
                    cancel_event=cancel,
                    game_name=self.current_game,
                    game_context=game_context,
                    analysis_event_classes=event_classes,
                    conversation_review=review,
                )

            for idx, outcome in self._pipelined_results(video_paths, analyze, cancel_event):
                if combine:
                    sources.append(outcome)
                else:
                    total_clips += outcome["clip_count"]
                    total_top += len(outcome["top_clip_indices"])
                    if outcome["clip_count"]:
                        written.append(stems[idx])
                self._push("overallProgress", {"idx": idx + 1, "total": total})

            if combine:
                result = write_combined_fcpxml_timeline(sources, os.path.join(OUTPUT_DIR, f"{stems[0]}.fcpxml"))
                total_clips, total_top = result["clip_count"], result["top_marker_count"]
                if total_clips:
                    written.append(stems[0])

            if cfg.enable_conversation_mode:
                self.last_export = {"videos": list(video_paths), "stems": list(stems), "event_classes": event_classes,
                                    "combine": combine, "game": self.current_game}
                self._push("lastExport", {"available": True})

            self._push("status", "FCPXML-Export fertig")
            timelines = 1 if combine else total
            self._push("done", {
                "message": (
                    f"{total_clips} Clips in {timelines} Timeline(s) exportiert "
                    f"({total_top} Top-Marker gesetzt). Es wurde KEIN Video geschnitten."
                    + _written_files_note(written)
                ),
            })
        except Exception as e:
            # Abbruch ueber den Dialog-Knopf ist kein Fehler
            self._push("cancelled" if cancel_event.is_set() or "abgebrochen" in str(e) else "error", str(e))
        finally:
            sys.stdout = real_stdout
            self.cancel_event = None
            self._push("busy", False)

    def cancel_current_operation(self):
        if self.cancel_event is None:
            return {"ok": False, "error": "Kein Vorgang laeuft."}
        self.cancel_event.set()
        return {"ok": True}

    # ------------------------------------------------------------
    # Review / Labeling
    # ------------------------------------------------------------

    def review_open(self):
        dm = self._dm()
        self._review_images = sorted(dm.review_images.glob("*.jpg"))
        return {
            "classes": dm.game.classes,
            "images": [{"id": p.stem} for p in self._review_images],
        }

    _SAMPLE_ID_RE = re.compile(r"^[A-Za-z0-9_\-]+$")

    def find_review_image_path(self, sample_id: str):
        """Sucht das Bild direkt im Review-Ordner des AKTUELLEN Spiels (kein veralteter Zwischenspeicher)."""
        if not self._SAMPLE_ID_RE.match(sample_id or ""):
            return None
        path = self._dm().review_images / f"{sample_id}.jpg"
        return path if path.is_file() else None

    # ------------------------------------------------------------
    # Dataset-Ansicht: train/val/golden-Bilder samt Labels (lesen, Boxen bearbeiten, Bild loeschen)
    # ------------------------------------------------------------

    _DATASET_SPLITS = ("train", "val", "golden")

    @staticmethod
    def _read_label_boxes(label_file: Path) -> list:
        """Liest eine YOLO-Label-Datei; ungueltige Zeilen werden uebersprungen."""
        boxes = []
        try:
            text = label_file.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return boxes
        for line in text.splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            try:
                cls = int(float(parts[0]))
                x, y, w, h = (float(v) for v in parts[1:5])
            except ValueError:
                continue
            boxes.append({"cls": cls, "x": x, "y": y, "w": w, "h": h})
        return boxes

    def _dataset_dirs(self, split: str):
        dm = self._dm()
        if split == "train":
            return dm.train_images, dm.train_labels
        if split == "val":
            return dm.val_images, dm.val_labels
        if split == "golden":
            return dm.golden_images, dm.golden_labels
        return None, None

    def dataset_list(self):
        if not self.current_game:
            return {"ok": False, "error": "Kein Spiel ausgewaehlt."}
        dm = self._dm()
        items = []
        per_class: dict[int, int] = {}
        counts = {"train": 0, "val": 0, "golden": 0}
        for split in self._DATASET_SPLITS:
            img_dir, lbl_dir = self._dataset_dirs(split)
            for img in img_dir.glob("*.jpg"):
                boxes = self._read_label_boxes(lbl_dir / f"{img.stem}.txt")
                classes = sorted({b["cls"] for b in boxes})
                for b in boxes:
                    per_class[b["cls"]] = per_class.get(b["cls"], 0) + 1
                items.append({"id": img.stem, "split": split, "n": len(boxes), "cls": classes})
                counts[split] += 1
        items.sort(key=lambda it: it["id"])
        return {
            "ok": True,
            "game": dm.game.name,
            "classes": dm.game.classes,
            "items": items,
            "counts": counts,
            "boxesPerClass": {str(k): v for k, v in sorted(per_class.items())},
        }

    def dataset_image_path(self, split: str, sample_id: str):
        if split not in self._DATASET_SPLITS or not self._SAMPLE_ID_RE.match(sample_id or ""):
            return None
        img_dir, _ = self._dataset_dirs(split)
        path = img_dir / f"{sample_id}.jpg"
        return path if path.is_file() else None

    def dataset_labels(self, split: str, sample_id: str):
        if self.dataset_image_path(split, sample_id) is None:
            return {"ok": False, "error": "Bild nicht gefunden."}
        _, lbl_dir = self._dataset_dirs(split)
        result = {"ok": True, "boxes": self._read_label_boxes(lbl_dir / f"{sample_id}.txt"), "meta": None}

        # Herkunft (Video/Zeitpunkt/Konfidenz) steht in den Metadaten, die beim Review-Ordner liegen bleiben
        meta_file = self._dm().review_metadata / f"{sample_id}.json"
        if meta_file.is_file():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                result["meta"] = {
                    "video": meta.get("video_name") or None,
                    "timestampSec": meta.get("timestamp_sec") or None,
                    "frame": meta.get("frame_number"),
                    "confidence": meta.get("confidence"),
                    "modelVersion": meta.get("model_version") or None,
                }
            except (OSError, ValueError):
                pass
        return result

    def _dataset_edit_guard(self, split: str, sample_id: str):
        """Fehlerdict, falls das Bild nicht bearbeitet werden darf (Vorgang laeuft / nicht vorhanden), sonst None."""
        if self.cancel_event is not None:
            return {"ok": False, "error": "Es laeuft gerade ein Vorgang (z.B. Training) - bitte warten."}
        if self.dataset_image_path(split, sample_id) is None:
            return {"ok": False, "error": "Bild nicht gefunden."}
        return None

    def dataset_save_labels(self, split: str, sample_id: str, boxes: list):
        error = self._dataset_edit_guard(split, sample_id)
        if error:
            return error

        n_classes = len(self._dm().game.classes)
        clean = []
        try:
            for b in boxes or []:
                cls = int(b["cls"])
                x, y, w, h = (min(1.0, max(0.0, float(b[k]))) for k in ("x", "y", "w", "h"))
                if not 0 <= cls < n_classes:
                    return {"ok": False, "error": f"Ungueltige Klasse: {cls}"}
                if w <= 0 or h <= 0:
                    continue
                clean.append({"cls": cls, "x": x, "y": y, "w": w, "h": h})
        except (KeyError, TypeError, ValueError):
            return {"ok": False, "error": "Ungueltige Box-Daten."}

        _, lbl_dir = self._dataset_dirs(split)
        text = "".join(f"{b['cls']} {b['x']:.6f} {b['y']:.6f} {b['w']:.6f} {b['h']:.6f}\n" for b in clean)
        try:
            self._retry_locked(lambda: (lbl_dir / f"{sample_id}.txt").write_text(text, encoding="utf-8"))
        except OSError as e:
            return {"ok": False, "error": f"Speichern fehlgeschlagen: {e}"}
        return {"ok": True, "n": len(clean), "cls": sorted({b["cls"] for b in clean}), "boxes": clean}

    def dataset_delete(self, split: str, sample_id: str):
        error = self._dataset_edit_guard(split, sample_id)
        if error:
            return error
        try:
            self._retry_locked(lambda: self._dm().discard_dataset_sample(split, sample_id))
        except OSError as e:
            return {"ok": False, "error": f"Loeschen fehlgeschlagen: {e}"}
        return {"ok": True}

    def review_get_labels(self, sample_id: str):
        dm = self._dm()
        label_file = dm.review_labels / f"{sample_id}.txt"
        boxes = []
        if label_file.exists():
            for line in label_file.read_text().splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls, x, y, w, h = parts
                boxes.append({"cls": int(cls), "x": float(x), "y": float(y), "w": float(w), "h": float(h)})
        return {"boxes": boxes}

    def review_save_labels(self, sample_id: str, boxes: list):
        dm = self._dm()
        label_file = dm.review_labels / f"{sample_id}.txt"
        lines = [f"{b['cls']} {b['x']} {b['y']} {b['w']} {b['h']}" for b in boxes]
        label_file.write_text("\n".join(lines))
        return {"ok": True}

    def _mark_meta(self, sample_id: str, accepted: bool):
        dm = self._dm()
        meta_file = dm.review_metadata / f"{sample_id}.json"
        if meta_file.exists():
            with open(meta_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            data["reviewed"] = True
            data["accepted"] = accepted
            with open(meta_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4, ensure_ascii=False)

    @staticmethod
    def _retry_locked(action, attempts: int = 6, delay: float = 0.25):
        """Windows sperrt Dateien kurz, solange der Browser sie noch laedt: kurz erneut versuchen."""
        for attempt in range(attempts):
            try:
                return action()
            except PermissionError:
                if attempt == attempts - 1:
                    raise
                time.sleep(delay)

    def review_accept(self, sample_id: str):
        dm = self._dm()
        img_path = self.find_review_image_path(sample_id)
        if img_path is None:
            return {"ok": False, "error": "Bild nicht gefunden (evtl. schon bearbeitet)."}

        label_path = dm.review_labels / f"{sample_id}.txt"
        try:
            self._mark_meta(sample_id, True)
            self._retry_locked(lambda: dm.route_promoted_sample(img_path, label_path))
        except OSError as e:
            return {"ok": False, "error": f"Accept fehlgeschlagen: {e}"}

        self._review_images = [p for p in self._review_images if p.stem != sample_id]
        return {"ok": True, "remaining": len(self._review_images)}

    def review_reject(self, sample_id: str):
        dm = self._dm()
        img_path = self.find_review_image_path(sample_id)
        if img_path is None:
            return {"ok": False, "error": "Bild nicht gefunden (evtl. schon bearbeitet)."}

        try:
            self._mark_meta(sample_id, False)
            self._retry_locked(lambda: dm.discard_sample(sample_id))
        except OSError as e:
            return {"ok": False, "error": f"Reject fehlgeschlagen: {e}"}

        self._review_images = [p for p in self._review_images if p.stem != sample_id]
        return {"ok": True, "remaining": len(self._review_images)}


core = Core()
app = Flask(__name__)


@app.route("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/<path:filename>")
def static_files(filename):
    return send_from_directory(FRONTEND_DIR, filename)


@app.route("/api/state")
def api_state():
    return jsonify(core.get_state())


@app.route("/api/select_game", methods=["POST"])
def api_select_game():
    return jsonify(core.select_game(request.get_json(force=True)["name"]))


@app.route("/api/refresh_games", methods=["POST"])
def api_refresh_games():
    return jsonify(core.refresh_games())


@app.route("/api/apply_settings", methods=["POST"])
def api_apply_settings():
    return jsonify(core.apply_settings(request.get_json(force=True) or {}))


@app.route("/api/reset_settings", methods=["POST"])
def api_reset_settings():
    return jsonify(core.reset_settings())


@app.route("/api/video_thumb")
def api_video_thumb():
    """Vorschaubild fuer ein ausgewaehltes Video (erzeugt per ffmpeg, danach aus dem Cache)."""
    path = request.args.get("path", "")
    thumb = make_video_thumbnail(path)
    if thumb is None:
        abort(404)
    resp = send_file(thumb, mimetype="image/jpeg")
    resp.headers["Cache-Control"] = "private, max-age=86400"
    return resp


@app.route("/api/pick_files", methods=["POST"])
def api_pick_files():
    data = request.get_json(force=True)
    kind = data.get("kind")
    dialogs = {
        "video": ("Videos auswählen", "Videos (*.mp4;*.mkv;*.avi;*.mov)|*.mp4;*.mkv;*.avi;*.mov|Alle Dateien (*.*)|*.*", True),
        "model": ("YOLO-Modell auswählen", "YOLO-Modell (*.pt)|*.pt", False),
        "json": ("Klassen-JSON auswählen", "JSON (*.json)|*.json", False),
        "png": ("Beispiel-PNGs auswählen", "PNG (*.png;*.webp)|*.png;*.webp", True),
    }
    if kind not in dialogs:
        return jsonify({"ok": False, "error": "Unbekannter Dialog-Typ."})

    title, filter_str, multiple = dialogs[kind]
    paths = core.pick_native_files(title, filter_str, multiple)
    return jsonify({"ok": True, "paths": paths})


@app.route("/api/extract_classes_from_json", methods=["POST"])
def api_extract_classes_from_json():
    return jsonify(core.extract_classes_from_json(request.get_json(force=True)["path"]))


@app.route("/api/add_game", methods=["POST"])
def api_add_game():
    data = request.get_json(force=True)
    return jsonify(core.add_game(
        data.get("name"), data.get("modelPath"), data.get("classes"), data.get("videoPaths"),
        data.get("syntheticAssets"),
    ))


@app.route("/api/game_info")
def api_game_info():
    return jsonify(core.get_game_info(request.args.get("name", "")))


@app.route("/api/delete_game", methods=["POST"])
def api_delete_game():
    d = request.get_json(force=True)
    return jsonify(core.delete_game(d.get("name"), d.get("confirmName")))


@app.route("/api/edit_game", methods=["POST"])
def api_edit_game():
    d = request.get_json(force=True)
    return jsonify(core.edit_game(d.get("name"), d.get("classes"), d.get("adaptiveThresholds")))


# --- COOP-Multicam-Cutter: eigene Routen, getrennt vom klassischen Workflow ---

@app.route("/api/coop/save_settings", methods=["POST"])
def api_coop_save_settings():
    d = request.get_json(force=True)
    return jsonify(core.save_coop_settings(
        d.get("name"), d.get("syncClass"), d.get("deathScreenClass"), d.get("eventWeights"),
    ))


@app.route("/api/coop/export", methods=["POST"])
def api_coop_export():
    d = request.get_json(force=True)
    return jsonify(core.start_coop_export(
        d.get("perspectives", []), d.get("outputName") or "", bool(d.get("debugSegmentTitles", False)),
        d.get("highEventThreshold"),
    ))


@app.route("/api/start_processing", methods=["POST"])
def api_start_processing():
    return jsonify(core.start_processing(request.get_json(force=True).get("videos", [])))


@app.route("/api/run_ml_pipeline", methods=["POST"])
def api_run_ml_pipeline():
    data = request.get_json(force=True)
    return jsonify(core.run_ml_pipeline(
        data.get("videos", []), bool(data.get("exportFcpxml", False)), bool(data.get("mlOnly", False)),
        data.get("collectFrames"), data.get("timelineName") or "", data.get("timelineNames"),
        data.get("eventClasses"), bool(data.get("combine", False)),
    ))


@app.route("/api/timeline_names", methods=["POST"])
def api_timeline_names():
    data = request.get_json(force=True)
    return jsonify(core.timeline_names(
        data.get("videos") or [], data.get("name") or "", data.get("names"), bool(data.get("combine", False))
    ))


@app.route("/api/video_info", methods=["POST"])
def api_video_info():
    return jsonify(core.video_info(request.get_json(force=True).get("videos") or []))


@app.route("/api/test_model", methods=["POST"])
def api_test_model():
    d = request.get_json(force=True)
    return jsonify(core.test_model(
        d.get("videoPath"), d.get("confidence", 0.4), d.get("sampleEveryN", 10),
        d.get("startMinute", 0), d.get("endMinute", 0),
    ))


@app.route("/api/open_test_output", methods=["POST"])
def api_open_test_output():
    return jsonify(core.open_last_test_output(bool(request.get_json(force=True).get("folder", False))))


@app.route("/api/export_fcpxml", methods=["POST"])
def api_export_fcpxml():
    data = request.get_json(force=True)
    return jsonify(core.export_fcpxml(
        data.get("videos", []), data.get("timelineName") or "", data.get("timelineNames"), data.get("eventClasses"),
        bool(data.get("combine", False)),
    ))


@app.route("/api/conversation_review", methods=["POST"])
def api_conversation_review():
    data = request.get_json(force=True)
    return jsonify(core.submit_conversation_review(data.get("selected"), bool(data.get("cancel", False))))


@app.route("/api/conversation_estimate", methods=["POST"])
def api_conversation_estimate():
    return jsonify(core.estimate_conversation(request.get_json(force=True).get("selected")))


@app.route("/api/conversation_audio")
def api_conversation_audio():
    try:
        start, end = float(request.args.get("start", "")), float(request.args.get("end", ""))
    except ValueError:
        abort(400)
    path = core.conversation_audio_snippet(start, end)
    if path is None:
        abort(404)
    return send_file(path, mimetype="audio/wav", conditional=True)


@app.route("/api/reexport_last", methods=["POST"])
def api_reexport_last():
    return jsonify(core.reexport_last())


@app.route("/api/training_overview")
def api_training_overview():
    return jsonify(core.get_training_overview())


@app.route("/api/run_training", methods=["POST"])
def api_run_training():
    data = request.get_json(silent=True) or {}
    return jsonify(core.run_training(
        from_scratch=bool(data.get("fromScratch", False)), synthetic=bool(data.get("synthetic", False))))


@app.route("/api/cancel", methods=["POST"])
def api_cancel():
    return jsonify(core.cancel_current_operation())


@app.route("/api/events")
def api_events():
    def gen():
        q = core.subscribe()
        try:
            yield "retry: 2000\n\n"
            while True:
                try:
                    item = q.get(timeout=15)
                except queue.Empty:
                    # Keepalive: haelt die Verbindung waehrend langer Pausen (z.B. Gespraechs-Auswahl) offen
                    # und laesst eine getrennte Verbindung beim Schreiben auffliegen
                    yield ": keepalive\n\n"
                    continue
                yield f"data: {json.dumps(item)}\n\n"
        finally:
            core.unsubscribe(q)

    return Response(gen(), mimetype="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.route("/api/review/open", methods=["POST"])
def api_review_open():
    return jsonify(core.review_open())


@app.route("/api/review/image/<sample_id>")
def api_review_image(sample_id):
    p = core.find_review_image_path(sample_id)
    if p is None or not p.exists():
        abort(404)
    return send_file(p)


@app.route("/api/dataset/list")
def api_dataset_list():
    return jsonify(core.dataset_list())


@app.route("/api/dataset/image/<split>/<sample_id>")
def api_dataset_image(split, sample_id):
    p = core.dataset_image_path(split, sample_id)
    if p is None:
        abort(404)
    return send_file(p, max_age=0)


@app.route("/api/dataset/labels/<split>/<sample_id>")
def api_dataset_labels(split, sample_id):
    return jsonify(core.dataset_labels(split, sample_id))


@app.route("/api/dataset/labels/<split>/<sample_id>", methods=["POST"])
def api_dataset_save_labels(split, sample_id):
    return jsonify(core.dataset_save_labels(split, sample_id, request.get_json(force=True).get("boxes", [])))


@app.route("/api/dataset/delete/<split>/<sample_id>", methods=["POST"])
def api_dataset_delete(split, sample_id):
    return jsonify(core.dataset_delete(split, sample_id))


@app.route("/api/review/labels/<sample_id>")
def api_review_labels(sample_id):
    return jsonify(core.review_get_labels(sample_id))


@app.route("/api/review/labels/<sample_id>", methods=["POST"])
def api_review_save_labels(sample_id):
    return jsonify(core.review_save_labels(sample_id, request.get_json(force=True).get("boxes", [])))


@app.errorhandler(Exception)
def _api_error(exc):
    """API-Fehler immer als JSON melden, damit das Frontend sie anzeigen kann (statt HTML-Fehlerseite)."""
    from werkzeug.exceptions import HTTPException

    if not request.path.startswith("/api/"):
        if isinstance(exc, HTTPException):
            return exc
        raise exc
    if isinstance(exc, HTTPException):
        return jsonify({"ok": False, "error": exc.description}), exc.code
    print(f"[API-Fehler] {request.path}: {type(exc).__name__}: {exc}")
    return jsonify({"ok": False, "error": f"Interner Fehler: {exc}"}), 500


@app.route("/api/review/accept/<sample_id>", methods=["POST"])
def api_review_accept(sample_id):
    return jsonify(core.review_accept(sample_id))


@app.route("/api/review/reject/<sample_id>", methods=["POST"])
def api_review_reject(sample_id):
    return jsonify(core.review_reject(sample_id))


def main():
    try:
        from config.games import GAMES as _  # loest Validierung von games.json aus
    except Exception as e:
        print(f"Konfigurationsfehler in config/games.json: {e}")
        raise SystemExit(1)

    host, port = "127.0.0.1", 8765
    url = f"http://{host}:{port}"
    print(f"Highlight Cutter Web-UI laeuft auf {url}")
    threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    app.run(host=host, port=port, threaded=True)


if __name__ == "__main__":
    main()
