"""
Highlight-Cutter (Punktbasiert) fuer Gameplay-Videos
======================================================
Alternative zum linearen/zustandsbehafteten Sustain-Algorithmus
(highlight_cutter.py). Hier laeuft die Erkennung in zwei klar getrennten
Phasen:

  Phase A - Punkte sammeln
    Alle Trigger-Punkte im gesamten Video werden unabhaengig voneinander
    erfasst: Audio-Peaks (hoher RMS-Percentile) und YOLO-Events. Jeder
    Punkt ist zu diesem Zeitpunkt komplett eigenstaendig, es gibt noch
    keine Reihenfolge-Abhaengigkeit.

  Phase B - Clustering
    Punkte die zeitlich nah beieinander liegen werden zu Clustern
    gruppiert (unabhaengig vom Trigger-Typ). Ein Cluster kann aus einem
    einzelnen Punkt bestehen oder aus vielen (z.B. Multi-Kill-Serie).

  Phase C - Fenster pro Cluster aufspannen
    Jeder Cluster bekommt ein Zeitfenster:
      - Pre-Buffer abhaengig vom Trigger-Typ des ERSTEN Punkts im Cluster
        (audio_pre_buffer_sec vs yolo_pre_buffer_sec)
      - Post-Buffer abhaengig von:
          a) der Lautstaerke IM GESAMTEN Cluster-Fenster (laenger laut
             im fusionierten Fenster -> laengeres Fenster, iterativ neu
             berechnet bis stabil)
          b) Cluster-Groesse (mehr Punkte im Cluster -> mehr Bonus)
          c) Cluster-Dichte (dichter beieinander -> staerkerer Bonus
             pro Punkt als ein lockeres Cluster)
      - Isolierte Einzel-Punkte (Cluster-Groesse 1, kein Nachbar in der
        Naehe) bekommen ein kuerzeres Basis-Fenster und koennen optional
        als Rauschen verworfen werden (min_cluster_confidence)

  Phase D - Merge
    Ueberlappende/nahe finale Fenster werden zusammengefuehrt.

Anschliessend laufen optional dieselben Stufe 2 (interne Luecken
entfernen) und Stufe 3 (Mikro-Trimming) wie im linearen Skript.

NEU: process_video / preload_yolo_events / cut_and_concat nehmen
optional einen progress_callback(phase: str, percent: float) entgegen,
damit z.B. eine tkinter-GUI live einen Fortschrittsbalken anzeigen kann.
Alle bisherigen print()-Ausgaben bleiben unveraendert erhalten.

Benoetigte Installation:
    pip install librosa numpy ultralytics opencv-python

ffmpeg muss installiert und im PATH verfuegbar sein.
"""

import os
import subprocess
import sys
import tempfile
import threading
import queue
import concurrent.futures
import hashlib
from pathlib import Path
from dataclasses import dataclass, field
import json
import numpy as np
import librosa
import torch

# Root-Verzeichnis auf sys.path, damit 'app.scoring...' auch beim direkten
# Aufruf dieser Datei (python app/cutter/highlight_cutter_pointbased.py ...)
# aufloesbar ist, nicht nur beim Import ueber die Web-UI.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.scoring.transcriber import transcribe_audio
from app.scoring.conversation_segmenter import (
    apply_selection,
    build_conversation_blocks,
    build_review_items,
    estimate_selection,
    format_conversation_log,
    group_events,
    load_saved_selection,
    save_selection,
    score_conversation_blocks,
    shape_selected_spans,
)
from app.scoring.worthiness_scorer import score_windows as _llm_score_windows
from app.export.fcpxml_exporter import build_fcpxml, build_fcpxml_combined
from app.export.combine import find_format_mismatch, merge_reports
from app.learning.features import compute_clip_features
from app.learning.run_record import build_run_record, save_run_record
print("=" * 40)
print(f"PyTorch Version: {torch.__version__}")
print(f"CUDA verfügbar?: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"Aktuelle Grafikkarte: {torch.cuda.get_device_name(0)}")
print("=" * 40)
try:
    from ultralytics import YOLO
    import cv2
except ImportError:
    YOLO = None
    cv2 = None


# ----------------------------------------------------------------------
# Konfiguration
# ----------------------------------------------------------------------

@dataclass
class Config:
    # --- Phase A: Trigger-Erkennung ---
    ignore_audio: bool = False  # True = Audio wird nirgends beachtet, nur YOLO-Events bestimmen die Clips
    audio_threshold_percentile: float = 92   # Schwelle fuer Audio-Peak-Punkte
    yolo_model_path: str | None = None
    yolo_sample_every_n_frames: int = 5
    yolo_confidence: float = 0.4
    yolo_target_classes: list = field(default_factory=lambda: ["event", "hitmarker"])
    yolo_batch_size: int = 8  # wie viele sample-Frames pro GPU-Forward-Pass gebuendelt werden
    cache_yolo_analysis: bool = True  # YOLO-Treffer pro Video+Modell+Parameter cachen (spart GPU-Durchlauf bei erneuten Laeufen, z.B. FCPXML-Export mit anderen Cutter-Einstellungen)

    # --- Phase B: Clustering ---
    cluster_max_gap_sec: float = 1.75         # max. Abstand zwischen Punkten im selben Cluster

    # --- Phase C: Fenster pro Cluster ---
    audio_pre_buffer_sec: float = 1.5       # Pre-Buffer wenn Cluster mit Audio-Peak beginnt
    yolo_pre_buffer_sec: float = 1.5        # Pre-Buffer wenn Cluster mit YOLO-Event beginnt

    base_post_buffer_sec: float = 1.25      # Basis-Nachlaufzeit nach letztem Punkt im Cluster

    # Lautstaerke-abhaengiges Wachstum (bezieht sich auf das GESAMTE,
    # bereits fusionierte Cluster-Fenster, iterativ berechnet)
    loud_threshold_percentile: float = 75.0  # ab wann ein Sample im Fenster als "laut" gilt
    loud_growth_per_sec: float = 0.125        # Post-Buffer-Zuwachs pro Sekunde "laute" Zeit im Fenster
    loud_growth_max_sec: float = 1.5         # Kappung des lautstaerke-bedingten Zuwachses

    # Cluster-Groesse-Bonus (mehr Punkte im Cluster = mehr Post-Buffer)
    size_bonus_per_point_sec: float = 0.175   # Bonus-Sekunden pro zusaetzlichem Punkt im Cluster
    size_bonus_max_sec: float = 1.75       # Kappung des Groessen-Bonus

    # Cluster-Dichte-Bonus (je dichter die Punkte, desto staerker der
    # Bonus PRO Punkt - kompensiert/verstaerkt den Groessen-Bonus)
    density_bonus_enabled: bool = True
    density_reference_gap_sec: float = 1.0   # Referenz-Abstand: bei diesem Abstand = Bonus-Faktor 1.0
    density_bonus_max_multiplier: float = 2.0  # max. Multiplikator auf den Groessen-Bonus bei sehr dichten Clustern

    # Rausch-Filter fuer isolierte Einzel-Punkte
    min_cluster_confidence_enabled: bool = True
    isolated_point_post_buffer_sec: float = 1.5  # kuerzeres Fenster fuer Cluster-Groesse 1
    discard_isolated_audio_points: bool = True  # isolierte reine Audio-Punkte komplett verwerfen?

    max_clip_duration_sec: float = 30.0

    # --- Stufe 2: Interne Lücken entfernen (wie im linearen Skript) ---
    enable_internal_gap_removal: bool = True
    internal_silence_threshold_percentile: float = 60.0
    internal_min_gap_sec: float = 2.5
    internal_gap_padding_sec: float = 0.8

    # --- Stufe 3: Mikro-Trimming ---
    enable_micro_trim: bool = True
    micro_trim_search_window_sec: float = 0.2
    micro_trim_silence_percentile: float = 50.0

    # --- Merge ---
    merge_gap_sec: float = 1.0

    # --- Export-Dateinamen (FCPXML + Log-Dateien) ---
    export_name_prefix: str = "timeline - "  # Praefix vor dem Namen, ist zugleich der Timeline-Name in Resolve

    # --- Encoding ---
    use_gpu_encoding: bool = True
    crf: int = 14
    nvenc_cq: int = 15
    max_parallel_cuts: int = 3  # wie viele Segmente gleichzeitig per ffmpeg geschnitten werden

    # --- Phase E: LLM-Wertigkeits-Scoring (ersetzt/ergaenzt Lautstaerke-Heuristik) ---
    scoring_mode: str = "legacy"  # "legacy" (nur Heuristik) | "llm" (LLM entscheidet rein/raus)
    min_worthiness_score: float = 55.0  # Mindest-Score (0-100), sonst wird das Fenster verworfen
    llm_provider: str = "ollama"  # "ollama" (lokal, Standard) | "openai" (Cloud, braucht OPENAI_API_KEY)
    llm_model: str = "llama3.1:8b"
    ollama_base_url: str = "http://localhost:11434/v1"
    llm_batch_size: int = 10  # wie viele Fenster pro LLM-Anfrage gebuendelt werden (kleiner = zuverlaessigeres JSON bei lokalen 8B-Modellen)

    # --- Speech-to-Text (Kontext fuer Humor-/Interessantheits-Bewertung) ---
    enable_speech_to_text: bool = False
    whisper_model_size: str = "small"  # tiny|base|small|medium|large-v3
    whisper_language: str | None = None  # None = Auto-Erkennung
    whisper_audio_track: int = 0  # 0 = Standard (erste Spur); N >= 1 = N-te Audiospur, z.B. Mikrofon auf eigener OBS-Spur
    whisper_initial_prompt: str = ""  # Fachbegriffe/Namen/Insider, die Whisper richtig schreiben soll (Wortliste oder Beispielsatz)

    # --- Gespraechsmodus (ruhige, aber interessante Gespraeche; braucht Whisper + LLM, nur Solo-Pipeline) ---
    enable_conversation_mode: bool = False
    conversation_review: bool = True  # Themen/Saetze vor dem Export in der Oberflaeche auswaehlen (aus = LLM-Vorschlag gilt automatisch)
    conversation_auto_reuse: bool = False  # gibt es zu diesem Video schon eine bestaetigte Auswahl (gleiche Themenbloecke), wird sie ohne Dialog uebernommen
    conversation_topic_gap_sec: float = 6.0  # so lange Sprechpause = Thema zuende, neuer Block
    conversation_max_block_sec: float = 90.0  # laengere Bloecke werden an der groessten Pause geteilt (fuer die LLM-Bewertung)
    conversation_min_speech_sec: float = 4.0  # Bloecke mit weniger Gesprochenem werden gar nicht erst bewertet
    conversation_interest_threshold: float = 60.0  # ab diesem LLM-Score (0-100) ist ein Thema ein Vorschlag (im Dialog vorausgewaehlt; ohne Dialog automatisch uebernommen)
    conversation_cut_gap_sec: float = 1.0  # Sprechpausen ab dieser Laenge werden per Jump-Cut entfernt
    conversation_pad_sec: float = 0.25  # bleibt vor/nach jedem Sprech-Stueck erhalten
    conversation_loud_gap_percentile: float = 90.0  # Pause ist "nicht still" (Lachen etc.), wenn sie ueber diesem RMS-Percentile liegt ...
    conversation_loud_gap_ratio: float = 0.3  # ... und zwar in mindestens diesem Anteil der Pause

    # --- ML-Pipeline (Frame-Extraktion + Vorlabeln fuer Retraining) ---
    ml_event_group_gap_sec: float = 0.5  # Erkennungen mit kleinerem Abstand zaehlen als EIN Event
    ml_frames_per_event: int = 1  # wie viele Frames pro Event gespeichert werden
    ml_duplicate_threshold: float = 3.0  # Frames mit kleinerer Grauwert-Abweichung (0-255) zu einem schon gespeicherten gelten als Duplikat
    ml_auto_train_threshold: float = 0.85  # ab dieser Konfidenz (schwaechste Box!) automatisch ins Training
    ml_review_min_confidence: float = 0.25  # darunter wird verworfen, dazwischen Review Queue
    ml_max_review_per_video: int = 30  # max. Review-Bilder pro Video (0 = unbegrenzt)
    ml_collect_frames: int = 400  # Ziel-Anzahl Frames pro Lauf im Modus "Daten sammeln" (alles landet in der Review)
    ml_fast_scan: bool = True  # "Daten sammeln": Schnell-Scan (Keyframes + dichte Pruefung nur um Treffer) statt ganzes Video
    ml_decode_mode: str = "cpu"  # "Daten sammeln": Video-Dekodierung "cpu" (exakt) | "hybrid" (GPU + CPU) | "gpu" (nur GPU)

    # --- COOP-Multicam-Cutter (mehrere Perspektiven -> ein Schnitt, siehe app/cutter/coop_*.py) ---
    coop_bin_size_sec: float = 0.25  # Diskretisierung der globalen Zeitachse fuer das Action-Signal/den Director
    coop_sync_group_gap_sec: float = 1.0  # Clustering-Gap, um Einzelframe-Fehltrigger der Sync-Klasse zu ignorieren
    coop_death_screen_cooldown_sec: float = 3.0  # Perspektive bleibt gesperrt bis X Sek. nach letzter Death-Screen-Erkennung
    coop_death_screen_penalty: float = 1000.0  # weiche, sehr negative Gewichtung waehrend Death-Screen (kein hartes Veto)
    # Director-Regelwerk v2 (R1-R7, siehe app/cutter/coop_director.py + Roadmap #26-#32):
    coop_event_merge_gap_sec: float = 0.5  # R1: Erkennungen derselben Klasse mit <= X s Luecke = EIN Ereignis
    coop_high_event_threshold: float = 7.0  # R2/R5: ab diesem Gewicht "hoch bewertet" (Vorlauf + Pflicht-Ereignis); WebUI-Regler pro Lauf
    coop_high_event_pre_roll_sec: float = 2.0  # R2: Vorlauf vor hoch bewerteten Ereignissen
    coop_event_post_roll_sec: float = 2.0  # R2: Nachlauf nach jedem Ereignis
    coop_switch_penalty: float = 10.0  # R3: Kosten eines Wechsels in Punkt-Sekunden (Kill 9 x 4s = 36 lohnt, Hitmarker 1 x 2s = 2 nicht)
    coop_min_shot_sec: float = 4.0  # R4: Mindestdauer; vorher nur Wechsel, wenn Wert(neu) >= Startwert der laufenden Einstellung
    # ENTSCHEIDUNG-R5b (VORLAEUFIG, noch ausprobieren): "all" = jedes hoch bewertete Ereignis ist Pflicht,
    # "chains" = nur Ketten ueber >= 2 Perspektiven mit <= coop_chain_gap_sec Abstand.
    coop_must_show_mode: str = "all"
    coop_chain_gap_sec: float = 5.0  # R5 (nur Modus "chains"): max. Abstand innerhalb einer Kette
    coop_must_show_pre_sec: float = 2.0  # R5: Pflicht-Bereich beginnt X s vor dem Ereignis
    coop_must_show_post_sec: float = 1.0  # R5: Pflicht-Bereich endet X s nach dem Ereignis
    coop_must_show_conflict_gap_sec: float = 1.5  # R5: darunter (versch. Perspektiven) ist nur das hoeher gewichtete Pflicht
    coop_idle_return_sec: float = 8.0  # R6: ab dieser Flaute-Dauer zurueck zum Anker
    coop_idle_grace_sec: float = 2.0  # R6: ... nach dieser Wartezeit ab Flaute-Beginn
    # sync_mode="audio_correlation": Sync-Offset per Kreuzkorrelation der Lautstaerke-Huellkurve
    # (RMS), ohne trainierte YOLO-Klasse - z.B. wenn alle Spieler kurz vor dem Match etwas sagen.
    coop_audio_calibration_window_sec: float = 45.0  # wie viele Sekunden vom Anfang jeder Aufnahme geladen werden
    coop_audio_calibration_retry_window_sec: float = 90.0  # groesseres Fenster, falls die Konfidenz zu niedrig ist
    coop_audio_max_lag_sec: float = 15.0  # gesuchter Versatz-Bereich (deckt Aufnahme-Start-Unkoordiniertheit ab)
    coop_audio_min_confidence: float = 0.3  # darunter gilt die Korrelation als zu unsicher (0-1)
    # Debug: blendet "Segment #001 - <Perspektive>" oben mittig als eigene Titel-Spur in die
    # FCPXML ein (siehe app/export/fcpxml_exporter.build_fcpxml_multicam) - zum Abgleich mit
    # dem Entscheidungs-Log, ohne dieses separat oeffnen zu muessen.
    coop_debug_segment_titles: bool = False


def fmt_time(sec: float) -> str:
    """Formatiert Sekunden als MM:SS.ss (Sek)."""
    m = int(sec) // 60
    s = sec % 60
    return f"{m:02d}:{s:05.2f} ({sec:.1f}s)"


# ----------------------------------------------------------------------
# Phase A: Trigger-Punkte sammeln
# ----------------------------------------------------------------------

def compute_rms(video_path: str):
    print(f"[Audio] Lade Audiospur ...")
    y, sr = librosa.load(video_path, sr=22050, mono=True)
    hop_length = 512
    rms = librosa.feature.rms(y=y, hop_length=hop_length)[0]
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)
    return rms, times


# ----------------------------------------------------------------------
# YOLO-Erkennungs-Cache
# ----------------------------------------------------------------------
# Cacht die fertigen Zeitstempel+Klassen pro Video+Modell+YOLO-Parameter auf
# der Platte. Solange sich Video, Modell und die YOLO-Einstellungen (Sample-
# Rate, Konfidenz, Zielklassen) nicht aendern, wird der teure GPU-Durchlauf
# uebersprungen - z.B. wenn nur "Cutter"-Einstellungen (Puffer, Scoring,
# Export-Format) fuer einen erneuten Lauf/FCPXML-Export geaendert werden.

_YOLO_CACHE_DIR = _PROJECT_ROOT / "cache" / "yolo_detections"


def _yolo_cache_key(video_path: str, cfg: Config) -> str:
    video_file = Path(video_path).resolve()
    video_stat = video_file.stat()

    model_path_str = "none"
    model_mtime = 0.0
    if cfg.yolo_model_path:
        model_file = Path(cfg.yolo_model_path)
        if model_file.exists():
            model_path_str = str(model_file.resolve())
            model_mtime = model_file.stat().st_mtime

    raw = "|".join([
        str(video_file),
        str(video_stat.st_size),
        str(video_stat.st_mtime),
        model_path_str,
        str(model_mtime),
        str(cfg.yolo_sample_every_n_frames),
        str(cfg.yolo_confidence),
        ",".join(sorted(cfg.yolo_target_classes or [])),
    ])
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def _load_yolo_cache(video_path: str, cfg: Config) -> dict | None:
    if not cfg.cache_yolo_analysis:
        return None
    path = _YOLO_CACHE_DIR / f"{_yolo_cache_key(video_path, cfg)}.json"
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return {float(t): set(names) for t, names in raw.items()}
    except Exception:
        return None


def _save_yolo_cache(video_path: str, cfg: Config, detections: dict) -> None:
    if not cfg.cache_yolo_analysis:
        return
    try:
        _YOLO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path = _YOLO_CACHE_DIR / f"{_yolo_cache_key(video_path, cfg)}.json"
        serializable = {str(t): sorted(names) for t, names in detections.items()}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(serializable, f)
    except Exception as e:
        print(f"[YOLO] Cache konnte nicht gespeichert werden: {e}")


def _run_yolo_batch(model, batch, cfg, event_times, fps):
    """Fuehrt einen gebuendelten GPU-Forward-Pass fuer mehrere Sample-Frames aus."""
    frame_indices = [idx for idx, _ in batch]
    frames = [f for _, f in batch]
    results = model.predict(frames, conf=cfg.yolo_confidence, verbose=False)
    for frame_idx, r in zip(frame_indices, results):
        found = set()
        for box in r.boxes:
            cls_id = int(box.cls[0])
            cls_name = model.names.get(cls_id, str(cls_id))
            if cfg.yolo_target_classes and cls_name not in cfg.yolo_target_classes:
                continue
            found.add(cls_name)
        if found:
            event_times.setdefault(round(frame_idx / fps, 2), set()).update(found)


def preload_yolo_events(video_path: str, cfg: Config, progress_callback=None, cancel_event=None) -> set:
    """Zeitstempel aller erkannten Events (siehe preload_yolo_detections)."""
    return set(preload_yolo_detections(video_path, cfg, progress_callback, cancel_event))


def preload_yolo_detections(video_path: str, cfg: Config, progress_callback=None, cancel_event=None) -> dict:
    """
    Gibt {Zeitstempel: {Klassennamen}} aller erkannten Event-Klassen (cfg.yolo_target_classes) zurueck.


    progress_callback(phase: str, percent: float) wird optional bei
    jedem analysierten Batch mit dem aktuellen Fortschritt (0-100) aufgerufen.

    Parallelisierung: Ein Hintergrund-Thread liest/dekodiert Frames per
    OpenCV (CPU), waehrend der Hauptthread gesammelte Sample-Frames in
    Baetches an YOLO (GPU) uebergibt. Decode und Inferenz laufen dadurch
    ueberlappend statt strikt nacheinander, und die Batch-Inferenz nutzt
    die GPU deutlich effizienter aus als Einzel-Frame-Aufrufe.
    """
    if cfg.yolo_model_path is None or YOLO is None:
        print("[YOLO] Kein Modell konfiguriert - YOLO uebersprungen.")
        return {}

    cached = _load_yolo_cache(video_path, cfg)
    if cached is not None:
        print(f"[YOLO] Cache-Treffer: {len(cached)} Event-Zeitstempel wiederverwendet "
              f"(kein erneuter GPU-Durchlauf noetig).")
        if progress_callback is not None:
            progress_callback("YOLO-Analyse", 100.0)
        return cached

    print(f"[YOLO] Lade Modell: {cfg.yolo_model_path}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = YOLO(cfg.yolo_model_path).to(device)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    event_times = {}
    batch_size = max(1, cfg.yolo_batch_size)

    frame_queue: queue.Queue = queue.Queue(maxsize=batch_size * 3)
    _STOP = object()
    reader_error = {}

    def reader():
        frame_idx = 0
        step = cfg.yolo_sample_every_n_frames
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    break
                # Nicht benoetigte Frames nur dekodieren (grab), ohne sie in ein Bild umzuwandeln (retrieve):
                # liefert dieselben Sample-Frames, ist aber ca. 3-4x schneller
                if frame_idx % step == 0:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frame_queue.put((frame_idx, frame))
                elif not cap.grab():
                    break
                frame_idx += 1
        except Exception as e:
            reader_error["error"] = e
        finally:
            frame_queue.put(_STOP)

    reader_thread = threading.Thread(target=reader, daemon=True)
    reader_thread.start()

    print(f"[YOLO] Analysiere Video (Batch-Groesse {batch_size}) ...")
    batch = []
    sampled_seen = 0
    total_sampled = max(1, total_frames // cfg.yolo_sample_every_n_frames)

    while True:
        item = frame_queue.get()

        if item is _STOP:
            if batch and (cancel_event is None or not cancel_event.is_set()):
                _run_yolo_batch(model, batch, cfg, event_times, fps)
            break

        if cancel_event is not None and cancel_event.is_set():
            continue

        batch.append(item)
        sampled_seen += 1
        if len(batch) >= batch_size:
            _run_yolo_batch(model, batch, cfg, event_times, fps)
            batch = []
            if progress_callback is not None:
                progress_callback("YOLO-Analyse", min(100.0, sampled_seen / total_sampled * 100))

    cap.release()
    reader_thread.join(timeout=5)

    if reader_error:
        raise reader_error["error"]
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("Vorgang abgebrochen.")

    print(f"[YOLO] {len(event_times)} Event-Zeitstempel gefunden.")
    _save_yolo_cache(video_path, cfg, event_times)
    if progress_callback is not None:
        progress_callback("YOLO-Analyse", 100.0)
    return event_times


def collect_trigger_points(
    rms: np.ndarray,
    times: np.ndarray,
    cfg: Config,
    yolo_event_times: set,
) -> list[dict]:
    """
    PHASE A: Sammelt ALLE Trigger-Punkte unabhaengig voneinander.
    Jeder Punkt: {"time": float, "type": "audio"|"yolo"}
    """
    points = []

    if cfg.ignore_audio:
        print("[Phase A] Audio ignoriert - nur YOLO-Events zaehlen als Trigger.")
    else:
        peak_threshold = np.percentile(rms, cfg.audio_threshold_percentile)
        print(f"[Phase A] Audio-Peak-Threshold (P{cfg.audio_threshold_percentile}): {peak_threshold:.4f}")

        for i in range(len(rms)):
            if rms[i] >= peak_threshold:
                points.append({"time": float(times[i]), "type": "audio", "rms": float(rms[i])})

    for t in yolo_event_times:
        points.append({"time": float(t), "type": "yolo", "rms": None})

    points.sort(key=lambda p: p["time"])

    print(f"[Phase A] {len(points)} Trigger-Punkte gesammelt "
          f"({sum(1 for p in points if p['type']=='audio')} Audio, "
          f"{sum(1 for p in points if p['type']=='yolo')} YOLO).")

    return points


# ----------------------------------------------------------------------
# Phase B: Clustering
# ----------------------------------------------------------------------

def cluster_points(points: list[dict], cfg: Config) -> list[list[dict]]:
    """
    PHASE B: Gruppiert Punkte die zeitlich naeher als cluster_max_gap_sec
    beieinander liegen in gemeinsame Cluster (typ-unabhaengig).
    """
    if not points:
        return []

    clusters = [[points[0]]]

    for p in points[1:]:
        last_cluster = clusters[-1]
        if p["time"] - last_cluster[-1]["time"] <= cfg.cluster_max_gap_sec:
            last_cluster.append(p)
        else:
            clusters.append([p])

    print(f"[Phase B] {len(points)} Punkte zu {len(clusters)} Clustern gruppiert.")
    return clusters


# ----------------------------------------------------------------------
# Phase C: Fenster pro Cluster aufspannen
# ----------------------------------------------------------------------

def compute_cluster_window(
    cluster: list[dict],
    rms: np.ndarray,
    times: np.ndarray,
    cfg: Config,
) -> dict:
    """
    PHASE C: Berechnet das finale (start, end) Fenster fuer einen
    einzelnen Cluster, inkl. aller Boni. Gibt zusaetzlich eine
    Begruendung fuer das Logging zurueck.
    """
    first_point = cluster[0]
    last_point = cluster[-1]
    cluster_size = len(cluster)

    # --- Pre-Buffer abhaengig vom Typ des ERSTEN Punkts ---
    if first_point["type"] == "audio":
        pre_buffer = cfg.audio_pre_buffer_sec
        start_reason = f"Audio-Peak bei {fmt_time(first_point['time'])} (RMS={first_point['rms']:.4f})"
    else:
        pre_buffer = cfg.yolo_pre_buffer_sec
        start_reason = f"YOLO-Event bei {fmt_time(first_point['time'])}"

    raw_start = max(0.0, first_point["time"] - pre_buffer)

    # --- Isolierter Einzel-Punkt: kuerzeres Basis-Fenster ---
    is_isolated = cluster_size == 1

    if is_isolated and cfg.min_cluster_confidence_enabled:
        base_post = cfg.isolated_point_post_buffer_sec
        size_bonus = 0.0
        density_info = "isoliert (kein Cluster-Bonus)"
    else:
        base_post = cfg.base_post_buffer_sec

        # --- Groessen-Bonus ---
        extra_points = cluster_size - 1
        size_bonus = min(extra_points * cfg.size_bonus_per_point_sec, cfg.size_bonus_max_sec)

        # --- Dichte-Bonus (multipliziert den Groessen-Bonus) ---
        if cfg.density_bonus_enabled and extra_points > 0:
            gaps = [cluster[k+1]["time"] - cluster[k]["time"] for k in range(len(cluster)-1)]
            avg_gap = sum(gaps) / len(gaps)
            # je kleiner avg_gap relativ zur Referenz, desto hoeher der Multiplikator
            density_multiplier = min(
                cfg.density_reference_gap_sec / max(avg_gap, 0.1),
                cfg.density_bonus_max_multiplier,
            )
            density_multiplier = max(density_multiplier, 1.0)
            size_bonus = min(size_bonus * density_multiplier, cfg.size_bonus_max_sec)
            density_info = f"avg_gap={avg_gap:.2f}s, Dichte-Multiplikator={density_multiplier:.2f}x"
        else:
            density_info = "kein Dichte-Bonus (nur 1 Punkt oder deaktiviert)"

    raw_end = last_point["time"] + base_post + size_bonus

    # --- Lautstaerke-Bonus: iterativ auf dem FUSIONIERTEN Fenster berechnen ---
    loud_threshold = np.percentile(rms, cfg.loud_threshold_percentile)
    current_end = raw_end
    loud_bonus = 0.0

    for _ in range(0 if cfg.ignore_audio else 5):  # wenige Iterationen reichen zur Stabilisierung
        mask = (times >= raw_start) & (times <= current_end)
        window_times = times[mask]
        window_rms = rms[mask]

        if len(window_times) == 0:
            break

        loud_mask = window_rms >= loud_threshold
        loud_duration = 0.0
        if np.any(loud_mask):
            # zusammenhaengende laute Zeit grob ueber Anteil * Fensterlaenge schaetzen
            loud_ratio = np.sum(loud_mask) / len(loud_mask)
            window_span = window_times[-1] - window_times[0] if len(window_times) > 1 else 0
            loud_duration = loud_ratio * window_span

        new_loud_bonus = min(loud_duration * cfg.loud_growth_per_sec, cfg.loud_growth_max_sec)

        if abs(new_loud_bonus - loud_bonus) < 0.05:
            loud_bonus = new_loud_bonus
            break

        loud_bonus = new_loud_bonus
        current_end = raw_end + loud_bonus

    final_end = min(raw_end + loud_bonus, first_point["time"] + cfg.max_clip_duration_sec)
    final_end = min(final_end, times[-1])

    loud_info = ("Audio ignoriert" if cfg.ignore_audio
                 else f"Lautstaerke-Bonus {loud_bonus:.1f}s (P{cfg.loud_threshold_percentile} im Fenster)")
    end_reason = (f"letzter Punkt @ {fmt_time(last_point['time'])} + Basis {base_post:.1f}s "
                  f"+ Groessen-Bonus {size_bonus:.1f}s ({density_info}) + {loud_info}")

    return {
        "start": raw_start,
        "end": final_end,
        "cluster_size": cluster_size,
        "is_isolated": is_isolated,
        "start_reason": start_reason,
        "end_reason": end_reason,
        "point_types": [p["type"] for p in cluster],
    }


def build_windows_from_clusters(
    clusters: list[list[dict]],
    rms: np.ndarray,
    times: np.ndarray,
    cfg: Config,
) -> list[dict]:
    print(f"\n[Phase C] Berechne Fenster fuer {len(clusters)} Cluster ...")
    windows = []

    for idx, cluster in enumerate(clusters, start=1):
        w = compute_cluster_window(cluster, rms, times, cfg)

        if w["is_isolated"] and cfg.discard_isolated_audio_points and cluster[0]["type"] == "audio":
            print(f"  [Cluster #{idx}] VERWORFEN (isolierter Audio-Punkt, Rausch-Filter aktiv) "
                  f"@ {fmt_time(cluster[0]['time'])}")
            continue

        print(f"  [Cluster #{idx}] {len(cluster)} Punkt(e) [{', '.join(w['point_types'])}]")
        print(f"      Start : {fmt_time(w['start'])}  ({w['start_reason']})")
        print(f"      Ende  : {fmt_time(w['end'])}  ({w['end_reason']})")

        windows.append(w)

    return windows


# ----------------------------------------------------------------------
# Phase D: Merge ueberlappender Fenster
# ----------------------------------------------------------------------

def merge_windows(windows: list[dict], gap_sec: float) -> list[dict]:
    if not windows:
        return []

    windows = sorted(windows, key=lambda w: w["start"])
    merged = [dict(windows[0])]

    for w in windows[1:]:
        last = merged[-1]
        if w["start"] <= last["end"] + gap_sec:
            if w["end"] > last["end"]:
                last["end"] = w["end"]
                last["end_reason"] = w["end_reason"]
            last["start_reason"] = last["start_reason"] + " [mit nachfolgendem Cluster-Fenster verschmolzen]"
            last["cluster_size"] = last["cluster_size"] + w["cluster_size"]
            last["point_types"] = last["point_types"] + w["point_types"]
        else:
            merged.append(dict(w))

    print(f"[Phase D] {len(windows)} Fenster -> {len(merged)} nach Merge (gap={gap_sec:.1f}s).")
    return merged


# ----------------------------------------------------------------------
# Phase E: LLM-Wertigkeits-Scoring (ersetzt/ergaenzt die Lautstaerke-Heuristik)
# ----------------------------------------------------------------------

def _transcript_excerpt(transcript_segments: list, start: float, end: float) -> str:
    parts = [seg.text for seg in transcript_segments if seg.end >= start and seg.start <= end]
    return " ".join(parts).strip()


def _build_scoring_payload(
    window: dict,
    rms: np.ndarray,
    times: np.ndarray,
    transcript_segments: list,
    game_name: str | None,
    game_context: dict | None,
) -> dict:
    start, end = window["start"], window["end"]
    mask = (times >= start) & (times <= end)
    window_rms = rms[mask]
    loud_threshold = np.percentile(rms, 75.0)
    loud_ratio = float(np.mean(window_rms >= loud_threshold)) if len(window_rms) else 0.0

    return {
        "game": game_name or "unbekannt",
        "game_glossary": game_context or {},
        "duration_sec": round(end - start, 2),
        "cluster_size": window["cluster_size"],
        "point_types": window["point_types"],
        "loud_ratio_in_window": round(loud_ratio, 3),
        "transcript": _transcript_excerpt(transcript_segments, start, end),
    }


def score_and_filter_windows(
    windows: list[dict],
    rms: np.ndarray,
    times: np.ndarray,
    transcript_segments: list,
    cfg: Config,
    game_name: str | None = None,
    game_context: dict | None = None,
) -> list[dict]:
    """Bewertet jedes Fenster per LLM und verwirft alles unter min_worthiness_score."""
    payloads = [
        _build_scoring_payload(w, rms, times, transcript_segments, game_name, game_context)
        for w in windows
    ]
    if cfg.ignore_audio:
        for p in payloads:
            p.pop("loud_ratio_in_window", None)

    print(f"\n[Scoring] Bewerte {len(payloads)} Fenster per LLM ({cfg.llm_provider}/{cfg.llm_model}) ...")
    results = _llm_score_windows(
        payloads,
        llm_model=cfg.llm_model,
        batch_size=cfg.llm_batch_size,
        provider=cfg.llm_provider,
        ollama_base_url=cfg.ollama_base_url,
    )

    kept = []
    for w, r in zip(windows, results):
        w = dict(w)
        w["worthiness_score"] = r["score"]
        w["humor_score"] = r["humor_score"]
        w["interest_score"] = r["interest_score"]
        w["score_reason"] = r["reason"]

        tag = "BEHALTEN" if r["score"] >= cfg.min_worthiness_score else "VERWORFEN"
        print(f"  [Scoring] {tag} score={r['score']:.0f} (humor={r['humor_score']:.0f}, "
              f"interesse={r['interest_score']:.0f}) {fmt_time(w['start'])} -> {fmt_time(w['end'])} - {r['reason']}")

        if r["score"] >= cfg.min_worthiness_score:
            kept.append(w)

    print(f"[Scoring] {len(kept)}/{len(windows)} Fenster behalten (Mindest-Score {cfg.min_worthiness_score}).")
    return kept


def merge_segment_records(records: list[dict], merge_gap_sec: float) -> list[dict]:
    """
    Fuehrt Action- und Gespraechs-Segmente auf einer Zeitachse zusammen. Ueberlappende Segmente
    verschmelzen immer; ein Action- und ein Gespraechs-Segment auch bei Abstand <= merge_gap_sec
    (z.B. Reden direkt vor/nach dem Gunfight). Zwei Segmente derselben Art verschmelzen NICHT
    bei kleinem Abstand - sonst wuerden die Jump-Cuts zwischen Sprechpausen wieder zugeklebt.
    """
    merged: list[dict] = []
    for rec in sorted(records, key=lambda r: r["seg"][0]):
        if merged:
            last = merged[-1]
            same_kind = last["kinds"] == rec["kinds"] and len(rec["kinds"]) == 1
            allowed_gap = 0.0 if same_kind else merge_gap_sec
            overlaps = rec["seg"][0] < last["seg"][1] if same_kind else rec["seg"][0] <= last["seg"][1] + allowed_gap
            if overlaps:
                last["seg"] = (last["seg"][0], max(last["seg"][1], rec["seg"][1]))
                last["origin"] = last["origin"] + " || " + rec["origin"]
                last["kinds"] = last["kinds"] | rec["kinds"]
                # Action-Score hat Vorrang, der Gespraechs-Score bleibt separat erhalten
                last["score_info"] = last["score_info"] or rec["score_info"]
                if last["conv_info"] and rec["conv_info"]:
                    # beide Themen bleiben in der Titel-Liste erhalten (kein gemeinsames dict veraendern)
                    last["conv_info"] = {**last["conv_info"],
                                         "titles": last["conv_info"].get("titles", []) + rec["conv_info"].get("titles", [])}
                else:
                    last["conv_info"] = last["conv_info"] or rec["conv_info"]
                continue
        merged.append({**rec, "kinds": set(rec["kinds"])})
    return merged


# ----------------------------------------------------------------------
# Stufe 2: Interne Lücken entfernen (identisch zum linearen Skript)
# ----------------------------------------------------------------------

def remove_internal_gaps(
    clip: tuple[float, float],
    rms: np.ndarray,
    times: np.ndarray,
    cfg: Config,
    yolo_event_times: set,
) -> list[tuple[float, float]]:
    start, end = clip

    if not cfg.enable_internal_gap_removal or cfg.ignore_audio:
        return [clip]

    silence_threshold = np.percentile(rms, cfg.internal_silence_threshold_percentile)

    mask = (times >= start) & (times <= end)
    clip_times = times[mask]
    clip_rms = rms[mask]

    if len(clip_times) == 0:
        return [clip]

    yolo_sorted = sorted(t for t in yolo_event_times if start <= t <= end)

    def has_yolo_in_range(a: float, b: float) -> bool:
        for t in yolo_sorted:
            if a <= t <= b:
                return True
        return False

    segments = []
    seg_start = start
    silence_start = None

    for k in range(len(clip_times)):
        t = clip_times[k]
        is_silent = clip_rms[k] < silence_threshold

        if is_silent:
            if silence_start is None:
                silence_start = t
        else:
            if silence_start is not None:
                silence_duration = t - silence_start
                if silence_duration >= cfg.internal_min_gap_sec and not has_yolo_in_range(silence_start, t):
                    seg_end = min(silence_start + cfg.internal_gap_padding_sec, t)
                    next_start = max(t - cfg.internal_gap_padding_sec, seg_end)

                    if seg_end > seg_start:
                        segments.append((seg_start, seg_end))
                        print(f"  [Stufe 2] Interne Luecke entfernt: {fmt_time(silence_start)} -> {fmt_time(t)} "
                              f"({silence_duration:.1f}s Stille) | Segment: {fmt_time(seg_start)} -> {fmt_time(seg_end)}")

                    seg_start = next_start
                silence_start = None

    if seg_start < end:
        segments.append((seg_start, end))

    if len(segments) > 1:
        print(f"  [Stufe 2] Clip in {len(segments)} Sub-Segmente zerlegt (statt 1 durchgehendem Clip)")

    return segments if segments else [clip]


# ----------------------------------------------------------------------
# Stufe 3: Mikro-Trimming (identisch zum linearen Skript)
# ----------------------------------------------------------------------

def micro_trim_edge(
    target_time: float,
    rms: np.ndarray,
    times: np.ndarray,
    cfg: Config,
) -> float:
    if not cfg.enable_micro_trim or cfg.ignore_audio:
        return target_time

    window = cfg.micro_trim_search_window_sec
    mask = (times >= target_time - window) & (times <= target_time + window)

    candidates_t = times[mask]
    candidates_rms = rms[mask]

    if len(candidates_t) == 0:
        return target_time

    silence_threshold = np.percentile(rms, cfg.micro_trim_silence_percentile)
    quiet_mask = candidates_rms <= silence_threshold

    if np.any(quiet_mask):
        quiet_times = candidates_t[quiet_mask]
        quiet_rms = candidates_rms[quiet_mask]
        best_idx = np.argmin(quiet_rms)
        return float(quiet_times[best_idx])

    best_idx = np.argmin(candidates_rms)
    return float(candidates_t[best_idx])


def apply_micro_trim_to_segments(
    segments: list[tuple[float, float]],
    rms: np.ndarray,
    times: np.ndarray,
    cfg: Config,
) -> list[tuple[float, float]]:
    if not cfg.enable_micro_trim or cfg.ignore_audio:
        return segments

    trimmed = []
    for start, end in segments:
        new_start = micro_trim_edge(start, rms, times, cfg)
        new_end = micro_trim_edge(end, rms, times, cfg)

        if new_end <= new_start:
            new_start, new_end = start, end

        if abs(new_start - start) > 0.01 or abs(new_end - end) > 0.01:
            print(f"  [Stufe 3] Mikro-Trim: ({fmt_time(start)} -> {fmt_time(end)}) "
                  f"=> ({fmt_time(new_start)} -> {fmt_time(new_end)})")

        trimmed.append((new_start, new_end))

    return trimmed


# ----------------------------------------------------------------------
# ffmpeg: Schneiden & Zusammenfügen
# ----------------------------------------------------------------------

def get_video_duration(video_path: str) -> float:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        video_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(result.stdout.strip())


def get_video_fps(video_path: str) -> tuple[int, int]:
    """Gibt (Zaehler, Nenner) der Framerate zurueck, z.B. (30000, 1001) fuer 29.97fps."""
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=r_frame_rate",
        "-of", "default=noprint_wrappers=1:nokey=1",
        video_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    raw = result.stdout.strip()
    if "/" in raw:
        num_str, den_str = raw.split("/", 1)
        return int(num_str), int(den_str)
    return int(round(float(raw))), 1


def get_video_resolution(video_path: str) -> tuple[int, int]:
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-of", "csv=s=x:p=0",
        video_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    width_str, height_str = result.stdout.strip().split("x")
    return int(width_str), int(height_str)

import subprocess
import json

def get_stream_maps(video_path: str) -> list[str]:
    """
    Ermittelt alle tatsächlich vorhandenen Streams (Video + Audio)
    und gibt die passenden -map Argumente zurück.
    """
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "stream=index,codec_type",
            "-of", "json",
            str(video_path),
        ],
        capture_output=True, text=True, check=True,
    )
    data = json.loads(result.stdout)
    streams = data.get("streams", [])

    video_indices = [s["index"] for s in streams if s["codec_type"] == "video"]
    audio_indices = [s["index"] for s in streams if s["codec_type"] == "audio"]

    maps = []
    for idx in video_indices:
        maps += ["-map", f"0:{idx}"]
    for idx in audio_indices:
        maps += ["-map", f"0:{idx}"]

    return maps

def cut_and_concat(
    video_path: str,
    segments: list[tuple[float, float]],
    output_path: str,
    cfg: Config,
    progress_callback=None,
    cancel_event=None,
) -> None:
    if not segments:
        print("Keine Segmente zum Schneiden.")
        return

    with tempfile.TemporaryDirectory() as tmpdir:
        clip_paths: list = [None] * len(segments)
        completed = 0
        completed_lock = threading.Lock()
        running_processes: list = []
        running_processes_lock = threading.Lock()

        def cut_one(i: int, start: float, end: float):
            nonlocal completed

            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Vorgang abgebrochen.")

            clip_path = os.path.join(tmpdir, f"clip_{i:03d}.mp4")
            duration = end - start

            stream_maps = get_stream_maps(video_path)

            # NVDEC-Decode nur, wenn auch NVENC encodiert wird - so bleiben die
            # Frames fuer den kompletten Weg im GPU-Speicher (kein CPU-Roundtrip).
            if cfg.use_gpu_encoding:
                hwaccel_flags = ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
            else:
                hwaccel_flags = ["-hwaccel", "cuda"]

            cmd = [
                "ffmpeg", "-y",
                *hwaccel_flags,
                "-ss", f"{start:.3f}",
                "-i", video_path,
                "-t", f"{duration:.3f}",
                *stream_maps,
                "-avoid_negative_ts", "make_zero",
            ]

            if cfg.use_gpu_encoding:
                cmd += ["-c:v", "h264_nvenc", "-cq", str(cfg.nvenc_cq), "-preset", "p7"]
            else:
                cmd += ["-c:v", "libx264", "-crf", str(cfg.crf), "-preset", "slow"]

            cmd += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", clip_path]

            print(f"[Cut] Segment {i+1}/{len(segments)}: {fmt_time(start)} -> {fmt_time(end)} ({duration:.1f}s)")
            process = subprocess.Popen(cmd)
            with running_processes_lock:
                running_processes.append(process)
            while process.poll() is None:
                if cancel_event is not None and cancel_event.is_set():
                    process.terminate()
                    process.wait()
                    raise RuntimeError("Vorgang abgebrochen.")
            if process.returncode != 0:
                raise subprocess.CalledProcessError(process.returncode, cmd)

            subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-select_streams", "a", clip_path], check=True)
            clip_paths[i] = clip_path

            with completed_lock:
                completed += 1
                if progress_callback is not None:
                    # Cutting zaehlt als 0-80% dieser Phase, Concat danach als 80-100%
                    progress_callback("Schneiden", completed / len(segments) * 80)

        # Mehrere Segmente parallel schneiden (CPU-Decode + GPU-Encode ueberlappen
        # sich dadurch ueber mehrere ffmpeg-Prozesse hinweg). Begrenzt ueber
        # cfg.max_parallel_cuts (Standard 3, u.a. wegen NVENC-Session-Limits).
        max_workers = max(1, min(cfg.max_parallel_cuts, len(segments)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(cut_one, i, s, e) for i, (s, e) in enumerate(segments)]
            try:
                for future in concurrent.futures.as_completed(futures):
                    future.result()
            except BaseException:
                for f in futures:
                    f.cancel()
                with running_processes_lock:
                    for p in running_processes:
                        if p.poll() is None:
                            p.terminate()
                raise

        if progress_callback is not None:
            progress_callback("Zusammenfuegen", 85)

        concat_file = os.path.join(tmpdir, "concat.txt")
        with open(concat_file, "w") as f:
            for cp in clip_paths:
                f.write(f"file '{cp.replace(chr(92), '/')}'\n")

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

        print("[Concat] Fuege Segmente zusammen ...")
        first_clip_maps = get_stream_maps(clip_paths[0])  # erster Zwischen-Clip als Referenz

        concat_process = subprocess.Popen([
            "ffmpeg", "-y",
            "-fflags", "+genpts",
            "-f", "concat", "-safe", "0",
            "-i", concat_file,
            *first_clip_maps,
            "-c:v", "copy",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
            output_path,
        ])
        while concat_process.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                concat_process.terminate()
                concat_process.wait()
                raise RuntimeError("Vorgang abgebrochen.")
        if concat_process.returncode != 0:
            raise subprocess.CalledProcessError(concat_process.returncode, concat_process.args)

    print(f"[Done] Gespeichert: {output_path}")
    if progress_callback is not None:
        progress_callback("Zusammenfuegen", 100.0)


# ----------------------------------------------------------------------
# Log-Erfassung pro Analyse (thread-sicher: Analysen mehrerer Videos duerfen ueberlappen, z.B. waehrend
# der Nutzer im Auswahl-Dialog sitzt - ihre Logs duerfen sich nicht vermischen)
# ----------------------------------------------------------------------

_log_local = threading.local()
_log_lock = threading.Lock()
_log_users = 0


class _ThreadLogRouter:
    """stdout-Ersatz: reicht alles an das vorherige stdout weiter und schreibt es zusaetzlich in den
    Log-Puffer des aktuellen Threads (falls dieser Thread gerade eine Analyse erfasst)."""

    def __init__(self, target):
        self.target = target

    def write(self, msg):
        if self.target is not None:
            self.target.write(msg)
        buffer = getattr(_log_local, "buffer", None)
        if buffer is not None:
            buffer.write(msg)
        return len(msg)

    def flush(self):
        if self.target is not None:
            self.target.flush()

    def __getattr__(self, name):
        return getattr(self.target, name)


def _begin_log_capture(buffer) -> None:
    global _log_users
    _log_local.buffer = buffer
    with _log_lock:
        if not isinstance(sys.stdout, _ThreadLogRouter):
            sys.stdout = _ThreadLogRouter(sys.stdout)
        _log_users += 1


def _end_log_capture() -> None:
    global _log_users
    _log_local.buffer = None
    with _log_lock:
        _log_users = max(0, _log_users - 1)
        if _log_users == 0 and isinstance(sys.stdout, _ThreadLogRouter):
            sys.stdout = sys.stdout.target


# ----------------------------------------------------------------------
# Hauptablauf
# ----------------------------------------------------------------------

def _analyze_segments(video_path: str, cfg: Config, progress_callback=None, cancel_event=None,
                       game_name: str | None = None, game_context: dict | None = None,
                       analysis_event_classes: list | None = None, conversation_review=None) -> dict:
    """
    Gemeinsame Erkennungs-/Scoring-/Trimming-Pipeline (Phase A-E + Stufe 2/3),
    OHNE das Video zu schneiden. Wird von process_video() (schneidet
    anschliessend per ffmpeg) und export_fcpxml_timeline() (schreibt
    stattdessen eine FCPXML-Timeline) gemeinsam genutzt.

    analysis_event_classes: nur diese YOLO-Klassen zaehlen als Trigger/Luecken-Anker der Analyse
    (None = alle). "yolo_event_times" im Ergebnis bleibt davon unberuehrt und enthaelt immer alle Events.

    conversation_review: optional, nur Gespraechsmodus. Callable(items: dict, tools: dict) ->
    {Themen-Index: [Satz-Indizes]} (oder None = abgebrochen); blockiert, bis der Nutzer Themen/Saetze gewaehlt hat.
    tools = {"video_path": str, "estimate": Callable(selection) -> {"seconds", "clips"}} (Vorhoeren/Live-Laenge).
    Ohne Callback (oder mit cfg.conversation_review=False) gilt automatisch der LLM-Vorschlag.
    Gibt ein dict zurueck: yolo_event_times, all_segments, intro_metadata,
    timeline_rows, final_timeline_rows, log_text.
    """
    import io

    log_buffer = io.StringIO()
    # Log-Erfassung nur, wenn stdout nicht schon von aussen ersetzt wurde (z.B. durch den QueueWriter der GUI)
    gui_already_capturing = hasattr(sys.stdout, 'log_queue')
    if not gui_already_capturing:
        _begin_log_capture(log_buffer)
    timeline_rows = []
    final_timeline_rows = []
    empty_result = {
        "yolo_event_times": [],
        "all_segments": [],
        "intro_metadata": [],
        "timeline_rows": [],
        "final_timeline_rows": [],
        "log_text": "",
        "conversation_rows": [],
    }

    try:
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Vorgang abgebrochen.")

        duration = get_video_duration(video_path)
        print(f"Video: {video_path}")
        print(f"Video-Laenge: {fmt_time(duration)}")

        detections = preload_yolo_detections(video_path, cfg, progress_callback, cancel_event)
        # Alle erkannten Events (auch fuer ML-Pipeline/Autolabeling); die Klassenauswahl betrifft nur die Trigger unten
        yolo_event_times = set(detections)
        empty_result["yolo_event_times"] = yolo_event_times
        trigger_times = yolo_event_times
        if analysis_event_classes is not None:
            wanted = set(analysis_event_classes)
            trigger_times = {t for t, names in detections.items() if names & wanted}
            print(f"[YOLO] Analyse nur mit Event-Klassen: {', '.join(sorted(wanted)) or 'keine'} "
                  f"({len(trigger_times)} von {len(yolo_event_times)} Event-Zeitstempeln).")
        if cfg.ignore_audio:
            print("[Audio] Audio-Analyse uebersprungen (nur YOLO-Events).")
            # Platzhalter-Zeitachse, damit Fenster-Berechnung/Kappung auf die Videolaenge weiter funktioniert
            times = np.append(np.arange(0.0, duration, 0.05), duration)
            rms = np.zeros(len(times), dtype=float)
        else:
            if progress_callback is not None:
                progress_callback("Audio-Analyse", 0.0)
            rms, times = compute_rms(video_path)
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Vorgang abgebrochen.")
        if progress_callback is not None:
            progress_callback("Audio-Analyse", 100.0)

        # --- Phase A: Punkte sammeln ---
        conversation_on = cfg.enable_conversation_mode
        points = collect_trigger_points(rms, times, cfg, trigger_times)

        merged_windows = []
        if not points:
            print("Keine Trigger-Punkte gefunden.")
        else:
            # --- Phase B: Clustering ---
            clusters = cluster_points(points, cfg)

            # --- Phase C: Fenster pro Cluster ---
            windows = build_windows_from_clusters(clusters, rms, times, cfg)

            if not windows:
                print("Keine Fenster nach Filterung uebrig.")
            else:
                # --- Phase D: Merge ---
                merged_windows = merge_windows(windows, cfg.merge_gap_sec)

        if not merged_windows and not conversation_on:
            return empty_result

        # --- Transkript (fuer LLM-Scoring und/oder Gespraechsmodus) ---
        transcript_segments = []
        if conversation_on or (cfg.scoring_mode == "llm" and cfg.enable_speech_to_text):
            if progress_callback is not None:
                progress_callback("Transkription", 0.0)
            transcript_segments = transcribe_audio(
                video_path,
                model_size=cfg.whisper_model_size,
                language=cfg.whisper_language,
                progress_callback=progress_callback,
                cancel_event=cancel_event,
                audio_track=cfg.whisper_audio_track,
                initial_prompt=cfg.whisper_initial_prompt,
            )
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Vorgang abgebrochen.")

        # --- Phase E: LLM-Wertigkeits-Scoring der Action-Fenster (optional) ---
        if cfg.scoring_mode == "llm" and merged_windows:
            merged_windows = score_and_filter_windows(
                merged_windows, rms, times, transcript_segments, cfg,
                game_name=game_name, game_context=game_context,
            )

            if not merged_windows:
                print("Nach Wertigkeits-Scoring keine Fenster mehr uebrig.")

        # --- Phase G: Gespraechs-Bloecke (optional, zusaetzlich zu den Action-Fenstern) ---
        conversation_blocks = []
        conversation_rows = []
        if conversation_on:
            if not transcript_segments:
                print("[Gespraech] Kein Transkript vorhanden - Gespraechsmodus uebersprungen.")
            else:
                scored_blocks, conversation_rows = score_conversation_blocks(
                    build_conversation_blocks(transcript_segments, cfg),
                    rms, times, cfg, game_name=game_name, game_context=game_context, video_path=video_path,
                    progress_callback=progress_callback,
                )
                empty_result["conversation_rows"] = conversation_rows

                selection = None
                if scored_blocks and cfg.conversation_review and conversation_review is not None:
                    saved = load_saved_selection(video_path, scored_blocks)
                    if saved and cfg.conversation_auto_reuse:
                        print(f"[Gespraech] Gespeicherte Auswahl vom {saved['saved_at']} wird automatisch uebernommen.")
                        selection = saved["selection"]
                    else:
                        print("[Gespraech] Warte auf deine Themen-/Satz-Auswahl in der Oberflaeche ...")
                        review_events = group_events(
                            {t: names for t, names in detections.items() if t in trigger_times},
                            cfg.ml_event_group_gap_sec,
                        )
                        tools = {
                            "video_path": video_path,
                            "estimate": lambda sel: estimate_selection(
                                scored_blocks, sel, rms, times, trigger_times, cfg, duration),
                        }
                        selection = conversation_review(build_review_items(
                            scored_blocks, os.path.basename(video_path), review_events, merged_windows,
                            saved=saved, threshold=cfg.conversation_interest_threshold), tools)
                        if selection is None or (cancel_event is not None and cancel_event.is_set()):
                            raise RuntimeError("Vorgang abgebrochen.")
                        save_selection(video_path, scored_blocks, selection)
                conversation_blocks = apply_selection(scored_blocks, selection, conversation_rows)

        if not merged_windows and not conversation_blocks:
            print("Keine Action-Fenster und keine interessanten Gespraeche uebrig.")
            return empty_result

        # --- Stufe 2: interne Luecken pro Fenster entfernen (Action) / Jump-Cuts (Gespraech) ---
        records = []

        for w_idx, w in enumerate(merged_windows, start=1):
            clip = (w["start"], w["end"])
            sub_segments = remove_internal_gaps(clip, rms, times, cfg, trigger_times)

            phase_reason = (f"Cluster-Groesse: {w['cluster_size']} Punkt(e) [{', '.join(w['point_types'])}] | "
                             f"Start-Trigger: {w['start_reason']} | "
                             f"End-Berechnung: {w['end_reason']}")

            score_info = None
            if "worthiness_score" in w:
                score_info = {
                    "worthiness_score": w["worthiness_score"],
                    "humor_score": w["humor_score"],
                    "interest_score": w["interest_score"],
                    "reason": w["score_reason"],
                }
                phase_reason += (f" | LLM-Score: {w['worthiness_score']:.0f} "
                                  f"(Humor {w['humor_score']:.0f}, Interesse {w['interest_score']:.0f}) - "
                                  f"{w['score_reason']}")

            for sub_idx, seg in enumerate(sub_segments, start=1):
                if len(sub_segments) > 1:
                    origin = (f"Fenster #{w_idx} ({fmt_time(clip[0])}-{fmt_time(clip[1])}), "
                               f"Teil {sub_idx}/{len(sub_segments)} (Stufe 2 gesplittet) || {phase_reason}")
                else:
                    origin = f"Fenster #{w_idx} ({fmt_time(clip[0])}-{fmt_time(clip[1])}) || {phase_reason}"
                records.append({"seg": seg, "origin": origin, "score_info": score_info,
                                "kinds": {"action"}, "conv_info": None})

        action_segment_count = len(records)

        for b_idx, block in enumerate(conversation_blocks, start=1):
            spans = shape_selected_spans(block, rms, times, trigger_times, cfg, duration)
            conv_info = {
                "worthiness_score": block["score"],
                "humor_score": block["humor_score"],
                "interest_score": block["interest_score"],
                "reason": block["reason"],
            }
            for span_idx, seg in enumerate(spans, start=1):
                origin = (f"Gespraech #{b_idx} ({fmt_time(block['start'])}-{fmt_time(block['end'])}), "
                           f"Teil {span_idx}/{len(spans)} (Jump-Cuts auf Sprechpausen) || "
                           f"LLM-Score: {block['score']:.0f} (Humor {block['humor_score']:.0f}, "
                           f"Interesse {block['interest_score']:.0f}) - {block['reason']}")
                # Den Themen-Titel traegt nur das ERSTE Stueck des Themas (ein Marker je Thema in der Timeline)
                record_conv = {**conv_info, "titles": [block["title"]] if span_idx == 1 else []}
                records.append({"seg": seg, "origin": origin, "score_info": None,
                                "kinds": {"conversation"}, "conv_info": record_conv})

        records = merge_segment_records(records, cfg.merge_gap_sec)

        print(f"\n[Stufe 2] Insgesamt {len(records)} Segmente nach Luecken-Entfernung/Jump-Cuts "
              f"({len(merged_windows)} Action-Fenster -> {action_segment_count} Segmente, "
              f"{len(conversation_blocks)} Gespraechs-Bloecke).")

        segment_origin = [r["origin"] for r in records]
        segment_scores = [r["score_info"] or r["conv_info"] for r in records]
        segment_kinds = [r["kinds"] for r in records]
        segment_conv = [r["conv_info"] for r in records]
        all_segments = [r["seg"] for r in records]

        # --- Stufe 3: Mikro-Trimming ---
        pre_trim_segments = list(all_segments)
        all_segments = apply_micro_trim_to_segments(all_segments, rms, times, cfg)

        combined = [
            (s, e, origin, pre_s, pre_e, score_info, kinds, conv_info)
            for (s, e), origin, (pre_s, pre_e), score_info, kinds, conv_info
            in zip(all_segments, segment_origin, pre_trim_segments, segment_scores, segment_kinds, segment_conv)
            if e > s
        ]
        combined.sort(key=lambda x: x[0])

        all_segments = [c[0:2] for c in combined]

        print(f"\nFinale Segmente ({len(all_segments)}):")
        total = 0
        clip_nr = 0
        for s, e, origin, *_ in combined:
            clip_nr += 1
            print(f"  #{clip_nr:03d}  {fmt_time(s)} -> {fmt_time(e)}  ({e-s:.1f}s)  [{origin}]")
            total += e - s
            timeline_rows.append((clip_nr, s, e, e - s))
        print(f"Gesamt-Highlight-Laenge: {fmt_time(total)}\n")

        # --- Finale Timeline berechnen (Zeitstempel IM Output-Video) ---
        cumulative = 0.0

        intro_metadata = []

        # Merkmale fuers Feedback-Lernen; ein Fehler hier darf den Export nie verhindern
        try:
            clip_features = compute_clip_features(
                all_segments, duration, detections, rms, times, transcript_segments)
        except Exception as e:
            print(f"[Feedback] Clip-Merkmale konnten nicht berechnet werden: {e}")
            clip_features = [{} for _ in all_segments]

        for clip_nr, (s, e, origin, pre_s, pre_e, score_info, kinds, conv_info) in enumerate(combined, start=1):
            seg_duration = e - s

            final_start = cumulative
            final_end = cumulative + seg_duration

            reasons = [f"Quelle: {fmt_time(s)} -> {fmt_time(e)} im Originalvideo"]
            reasons.append(origin)

            if abs(s - pre_s) > 0.01 or abs(e - pre_e) > 0.01:
                reasons.append(
                    f"Stufe 3 Mikro-Trim angepasst (vorher {fmt_time(pre_s)} -> {fmt_time(pre_e)})"
                )

            final_timeline_rows.append(
                (
                    clip_nr,
                    final_start,
                    final_end,
                    seg_duration,
                    " | ".join(reasons),
                )
            )

            cluster_size = 1
            point_types = []

            try:
                if "Cluster-Groesse:" in origin:
                    part = origin.split("Cluster-Groesse:")[1]

                    cluster_size = int(
                        part.split("Punkt")[0].strip()
                    )

                    if "[" in part and "]" in part:
                        point_types = (
                            part.split("[")[1]
                                .split("]")[0]
                                .replace(" ", "")
                                .split(",")
                        )
            except Exception:
                pass

            if "conversation" in kinds:
                point_types.append("conversation")

            llm_worthiness_score = llm_humor_score = llm_interest_score = None
            llm_score_reason = None
            if score_info is not None:
                llm_worthiness_score = score_info["worthiness_score"]
                llm_humor_score = score_info["humor_score"]
                llm_interest_score = score_info["interest_score"]
                llm_score_reason = score_info["reason"]

            yolo_count = point_types.count("yolo")
            audio_count = point_types.count("audio")

            score = (
                cluster_size * 1.5
                + yolo_count * 3.0
                + audio_count * 0.25
                + seg_duration * 0.2
            )

            intro_metadata.append(
                {
                    "clip_nr": clip_nr,

                    # Position im fertigen Highlight
                    "start_in_output": round(final_start, 3),
                    "end_in_output": round(final_end, 3),

                    # Position im Originalvideo
                    "source_start": round(s, 3),
                    "source_end": round(e, 3),

                    "duration": round(seg_duration, 3),

                    "cluster_size": cluster_size,
                    "point_types": point_types,

                    "yolo_count": yolo_count,
                    "audio_count": audio_count,

                    "score": round(score, 3),

                    # LLM-Wertigkeits-Scoring (nur gefuellt wenn cfg.scoring_mode == "llm")
                    "llm_worthiness_score": llm_worthiness_score,
                    "llm_humor_score": llm_humor_score,
                    "llm_interest_score": llm_interest_score,
                    "llm_score_reason": llm_score_reason,

                    # Gespraechsmodus (nur gefuellt wenn der Clip aus einem Gespraechs-Block stammt)
                    "conversation_score": conv_info["worthiness_score"] if conv_info else None,
                    "conversation_reason": conv_info["reason"] if conv_info else None,
                    "conversation_titles": conv_info.get("titles", []) if conv_info else [],

                    "origin": origin,

                    # Messbare Clip-Merkmale (Grundlage fuers Lernen aus Resolve-Rueckimporten)
                    "features": clip_features[clip_nr - 1],
                }
            )

            cumulative = final_end

        return {
            "yolo_event_times": yolo_event_times,
            "all_segments": all_segments,
            "intro_metadata": intro_metadata,
            "timeline_rows": timeline_rows,
            "final_timeline_rows": final_timeline_rows,
            "log_text": log_buffer.getvalue(),
            "conversation_rows": conversation_rows,
        }
    finally:
        if not gui_already_capturing:
            _end_log_capture()


def _write_conversation_log(output_path: str, conversation_rows: list) -> None:
    """Schreibt _gespraeche.txt (Themen-Titel + Interessantheits-Score je Gespraechs-Block)."""
    if not conversation_rows:
        return
    path = output_path.rsplit(".", 1)[0] + "_gespraeche.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write(format_conversation_log(conversation_rows))
    print(f"[Log] Gespraechs-Log gespeichert: {path}")


def _write_report_files(output_path: str, log_text: str, timeline_rows: list, final_timeline_rows: list,
                         intro_metadata: list, conversation_rows: list | None = None) -> None:
    """Schreibt _log.txt / _timeline.txt / _final_timeline.txt / _metadata.json (+ _gespraeche.txt
    im Gespraechsmodus) neben output_path."""
    log_path = output_path.rsplit(".", 1)[0] + "_log.txt"
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(log_text)
    print(f"[Log] Gespeichert: {log_path}")

    table_path = output_path.rsplit(".", 1)[0] + "_timeline.txt"
    with open(table_path, "w", encoding="utf-8") as f:
        f.write(f"{'Clip':<6}{'Start':<18}{'Ende':<18}{'Dauer':<10}\n")
        f.write("-" * 52 + "\n")
        for nr, s, e, d in timeline_rows:
            start_str = fmt_time(s).split(" ")[0]
            end_str = fmt_time(e).split(" ")[0]
            f.write(f"{nr:<6}{start_str:<18}{end_str:<18}{d:.1f}s\n")
    print(f"[Log] Timeline-Tabelle gespeichert: {table_path}")

    final_table_path = output_path.rsplit(".", 1)[0] + "_final_timeline.txt"
    with open(final_table_path, "w", encoding="utf-8") as f:
        f.write("Finale Timeline - Zeitstempel im FERTIGEN Output-Video\n")
        f.write("=" * 90 + "\n\n")
        for nr, fs, fe, d, reason in final_timeline_rows:
            start_str = fmt_time(fs).split(" ")[0]
            end_str = fmt_time(fe).split(" ")[0]
            f.write(f"Clip #{nr:03d}  |  {start_str} -> {end_str}  ({d:.1f}s)\n")

            parts = reason.split(" || ")
            for part in parts:
                sub_parts = part.split(" | ")
                for sp in sub_parts:
                    f.write(f"    - {sp.strip()}\n")
            f.write("\n")
    print(f"[Log] Finale Output-Timeline gespeichert: {final_table_path}")

    json_path = output_path.rsplit(".", 1)[0] + "_metadata.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(intro_metadata, f, indent=2, ensure_ascii=False)
    print(f"[Log] Intro-Metadaten gespeichert: {json_path}")

    _write_conversation_log(output_path, conversation_rows)


def process_video(video_path: str, output_path: str, cfg: Config, progress_callback=None, cancel_event=None,
                   game_name: str | None = None, game_context: dict | None = None,
                   conversation_review=None) -> dict:
    """
    progress_callback(phase: str, percent: float) wird optional bei
    den wichtigsten Phasen aufgerufen:
      "YOLO-Analyse"   (0-100, pro Frame)
      "Audio-Analyse"  (0/100, da nicht granular messbar)
      "Transkription"  (0-100, nur wenn enable_speech_to_text aktiv)
      "Schneiden"      (0-80, pro Segment)
      "Zusammenfuegen" (85/100)

    game_name/game_context: optional - Spielname + Klassen-Glossar fuer das
    LLM-Scoring (cfg.scoring_mode == "llm"). Ohne diese Angaben bewertet das
    LLM ohne Spiel-Kontext.
    """
    analysis = _analyze_segments(video_path, cfg, progress_callback, cancel_event, game_name, game_context,
                                 conversation_review=conversation_review)

    result = {
        "yolo_event_times": analysis["yolo_event_times"],
        "intro_metadata": analysis["intro_metadata"],
        "output_path": output_path,
    }

    if not analysis["all_segments"]:
        _write_conversation_log(output_path, analysis["conversation_rows"])
        return result

    cut_and_concat(video_path, analysis["all_segments"], output_path, cfg, progress_callback, cancel_event)

    _write_report_files(output_path, analysis["log_text"], analysis["timeline_rows"],
                         analysis["final_timeline_rows"], analysis["intro_metadata"],
                         analysis["conversation_rows"])

    return result


def _record_feedback_run(game_name: str | None, output_path: str, sources: list[dict], cfg: Config,
                         combined: bool) -> None:
    """Speichert den Run-Snapshot fuers Feedback-Lernen. Ohne Spielnamen oder bei Fehlern wird nur
    uebersprungen - der Export selbst darf dadurch nie scheitern."""
    if not game_name:
        return
    try:
        record = build_run_record(game_name, Path(output_path).stem, output_path, sources, cfg, combined=combined)
        path = save_run_record(record)
        print(f"[Feedback] Run gespeichert: {path}")
    except Exception as e:
        print(f"[Feedback] Run konnte nicht gespeichert werden: {e}")


def export_fcpxml_timeline(
    video_path: str,
    output_path: str,
    cfg: Config,
    progress_callback=None,
    cancel_event=None,
    game_name: str | None = None,
    game_context: dict | None = None,
    top_marker_count: int = 5,
    analysis_event_classes: list | None = None,
    conversation_review=None,
) -> dict:
    """
    Erstellt eine FCPXML-Timeline (DaVinci Resolve importierbar) aus denselben
    Kandidaten-Segmenten wie process_video() - OHNE das Video zu schneiden
    oder zu rendern. Jeder Clip verweist per In-/Out-Punkt auf das
    Originalvideo. Die Top-N Clips (nach LLM-Wertigkeitsscore, sonst nach dem
    Heuristik-Score) bekommen einen roten Marker in der Clip-Mitte.
    analysis_event_classes: nur diese YOLO-Event-Klassen loesen Clips aus (None = alle).
    conversation_review: siehe _analyze_segments (Auswahl-Dialog im Gespraechsmodus).
    """
    source = analyze_fcpxml_source(video_path, cfg, progress_callback, cancel_event, game_name, game_context,
                                   top_marker_count, analysis_event_classes,
                                   conversation_review=conversation_review)
    analysis = source["analysis"]

    result = {
        "yolo_event_times": analysis["yolo_event_times"],
        "intro_metadata": analysis["intro_metadata"],
        "output_path": output_path,
        "clip_count": 0,
        "top_clip_indices": [],
    }

    if not source["clips"]:
        _write_conversation_log(output_path, analysis["conversation_rows"])
        return result

    clips = source["clips"]
    top_indices = source["top_marker_indices"]

    xml_text = build_fcpxml(
        video_path=video_path,
        clips=clips,
        fps_num=source["fps_num"],
        fps_den=source["fps_den"],
        width=source["width"],
        height=source["height"],
        source_duration_sec=source["source_duration_sec"],
        project_name=Path(output_path).stem,
        top_marker_indices=top_indices,
    )

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(xml_text)

    print(f"[FCPXML] Timeline gespeichert: {output_path} ({len(clips)} Clips, "
          f"{len(top_indices)} Top-Marker)")

    _record_feedback_run(game_name, output_path, [source], cfg, combined=False)

    _write_report_files(output_path, analysis["log_text"], analysis["timeline_rows"],
                         analysis["final_timeline_rows"], analysis["intro_metadata"],
                         analysis["conversation_rows"])

    result["clip_count"] = len(clips)
    result["top_clip_indices"] = sorted(top_indices)
    return result


def analyze_fcpxml_source(
    video_path: str,
    cfg: Config,
    progress_callback=None,
    cancel_event=None,
    game_name: str | None = None,
    game_context: dict | None = None,
    top_marker_count: int = 5,
    analysis_event_classes: list | None = None,
    clip_label_prefix: str = "",
    conversation_review=None,
) -> dict:
    """
    Analysiert EIN Video und liefert alles, was fuer die FCPXML-Timeline noetig ist (ohne etwas zu
    schreiben): "analysis" (Ergebnis von _analyze_segments), "clips", "top_marker_indices" und - nur
    wenn es Clips gibt - Format/Dauer des Videos. Wird fuer Einzel- und Kombi-Timelines genutzt.
    clip_label_prefix: optionaler Praefix der Clip-Namen (z.B. Videoname in der Kombi-Timeline).
    """
    analysis = _analyze_segments(video_path, cfg, progress_callback, cancel_event, game_name, game_context,
                                 analysis_event_classes, conversation_review=conversation_review)
    source = {
        "video_path": video_path,
        "analysis": analysis,
        "clips": [],
        "top_marker_indices": set(),
    }
    if not analysis["all_segments"]:
        return source

    intro_metadata = analysis["intro_metadata"]

    def _rank_value(meta: dict) -> float:
        if meta.get("llm_worthiness_score") is not None:
            return meta["llm_worthiness_score"]
        return meta["score"]

    ranked_indices = sorted(range(len(intro_metadata)), key=lambda i: _rank_value(intro_metadata[i]), reverse=True)
    source["top_marker_indices"] = set(ranked_indices[:max(0, top_marker_count)])

    for i, (s, e) in enumerate(analysis["all_segments"]):
        meta = intro_metadata[i]
        titles = meta.get("conversation_titles") or []
        label = f"{clip_label_prefix}Clip {i + 1:03d}"
        if titles:
            label += f" - {titles[0]}"
        clip = {
            "start": s,
            "end": e,
            "label": label,
            "marker_label": f"Top Highlight (Score {_rank_value(meta):.0f})",
        }
        if titles:
            clip["topic_marker"] = " | ".join(titles)
        source["clips"].append(clip)

    source["fps_num"], source["fps_den"] = get_video_fps(video_path)
    source["width"], source["height"] = get_video_resolution(video_path)
    source["source_duration_sec"] = get_video_duration(video_path)
    return source


def probe_video_format(video_path: str) -> dict:
    """Format-Infos eines Videos (fuer die Pruefung 'passen alle Videos in eine Timeline?')."""
    fps_num, fps_den = get_video_fps(video_path)
    width, height = get_video_resolution(video_path)
    return {"path": video_path, "fps_num": fps_num, "fps_den": fps_den, "width": width, "height": height,
            "duration": get_video_duration(video_path)}


def write_combined_fcpxml_timeline(sources: list[dict], output_path: str, cfg: Config | None = None,
                                   game_name: str | None = None) -> dict:
    """
    Schreibt EINE FCPXML-Timeline aus den Ergebnissen von analyze_fcpxml_source() mehrerer Videos - in der
    Reihenfolge der Liste. Videos ohne Clips werden uebersprungen. Alle Videos muessen dasselbe Format
    (Framerate/Aufloesung) haben (sonst ValueError). Schreibt zusaetzlich die zusammengefuehrten Log-Dateien.
    Mit game_name wird zusaetzlich der Run-Snapshot fuers Feedback-Lernen gespeichert (cfg = Cutter-Einstellungen).
    Gibt {"clip_count", "top_marker_count", "output_path"} zurueck; ohne Clips wird keine Datei geschrieben.
    """
    used = [s for s in sources if s["clips"]]
    result = {"output_path": output_path, "clip_count": 0, "top_marker_count": 0}
    if not used:
        return result

    mismatch = find_format_mismatch([
        {"path": s["video_path"], "fps_num": s["fps_num"], "fps_den": s["fps_den"],
         "width": s["width"], "height": s["height"]} for s in used
    ])
    if mismatch:
        raise ValueError(mismatch)

    first = used[0]
    xml_text = build_fcpxml_combined(
        sources=used,
        fps_num=first["fps_num"],
        fps_den=first["fps_den"],
        width=first["width"],
        height=first["height"],
        project_name=Path(output_path).stem,
    )

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(xml_text)

    clip_count = sum(len(s["clips"]) for s in used)
    top_count = sum(len(s["top_marker_indices"]) for s in used)
    print(f"[FCPXML] Kombi-Timeline gespeichert: {output_path} ({len(used)} Videos, {clip_count} Clips, "
          f"{top_count} Top-Marker)")

    _record_feedback_run(game_name, output_path, used, cfg, combined=True)

    merged = merge_reports(used)
    conversation_rows = [
        {**row, "source_video": Path(s["video_path"]).name, "source_order": order}
        for order, s in enumerate(sources)
        for row in s["analysis"].get("conversation_rows", [])
    ]
    _write_report_files(output_path, merged["log_text"], merged["timeline_rows"],
                         merged["final_timeline_rows"], merged["intro_metadata"], conversation_rows)

    result["clip_count"] = clip_count
    result["top_marker_count"] = top_count
    return result


# ----------------------------------------------------------------------
# Aufruf
# ----------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    from datetime import datetime

    parser = argparse.ArgumentParser(description="Schneidet ein einzelnes Highlight-Video (Stand-alone-Aufruf ohne GUI).")
    parser.add_argument("video_path", help="Pfad zum Quellvideo")
    parser.add_argument("--yolo-model", default=r"D:\YOLO_Training\runs\hitmarkerEvents\weights\best.pt", help="Pfad zum YOLO-Modell")
    parser.add_argument("--output-dir", default=r"D:\EDITED CLIPS\Skript Cutted", help="Basis-Verzeichnis fuer die fertigen Schnitte")
    args = parser.parse_args()

    if not os.path.isfile(args.video_path):
        raise FileNotFoundError(f"Video nicht gefunden: {args.video_path}")

    config = Config(yolo_model_path=args.yolo_model)

    # Präziser Zeitstempel inklusive Sekunden und Millisekunden (%f)
    # Erzeugt z. B.: "2026-06-20_12-45-30_102" (Jahr-Monat-Tag_Stunde-Minute-Sekunde_Millisekunde)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")[:-3]

    # Den neuen, absolut einzigartigen Unterordner definieren und erstellen
    target_folder = os.path.join(args.output_dir, f"Render_{timestamp}")
    os.makedirs(target_folder, exist_ok=True)

    # Auch die Videodatei bekommt den Zeitstempel im Namen
    video_filename = f"Highlight_Video_{timestamp}.mp4"
    dynamic_output_path = os.path.join(target_folder, video_filename)

    process_video(
        video_path=args.video_path,
        output_path=dynamic_output_path,
        cfg=config,
    )

    # --- Mehrere Videos parallel (falls du das mal nutzt) ---
    # from concurrent.futures import ProcessPoolExecutor
    #
    # videos = [r"D:\OBS CLIPS\video1.mkv", r"D:\OBS CLIPS\video2.mkv"]
    #
    # def worker(path):
    #     # Für parallele Videos nutzen wir den Originalnamen + Zeitstempel
    #     orig_name = os.path.splitext(os.path.basename(path))[0]
    #     video_name = f"{orig_name}_highlight_{timestamp}.mp4"
    #     out = os.path.join(target_folder, video_name)
    #     process_video(path, out, config)
    #
    # with ProcessPoolExecutor(max_workers=3) as executor:
    #     executor.map(worker, videos)