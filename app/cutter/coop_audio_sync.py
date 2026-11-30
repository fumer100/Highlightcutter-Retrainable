"""
COOP-Multicam-Cutter - Audio-Kalibrierung (Sync via Lautstaerke-Huellkurve)
=============================================================================
Dritter Sync-Modus (sync_mode="audio_correlation", siehe coop_sync.py):
berechnet den Zeit-Offset zwischen zwei Perspektiven rein aus der
Lautstaerke-HUELLKURVE (RMS), NICHT aus den absoluten dB-Werten - robust
gegen unterschiedliche Aufnahme-Pegel (verschiedene PCs/Mikros/Spiel-
Lautstaerke-Einstellungen). Braucht KEINE trainierte YOLO-Klasse und
funktioniert dadurch spielunabhaengig.

Idee: Nur die ersten paar Sekunden jeder Aufnahme laden (Kalibrierungs-
fenster) statt das ganze Video - schnell, guenstig, und eindeutiger als eine
Korrelation ueber das gesamte (lange) Match. Funktioniert am besten, wenn
alle Perspektiven kurz nach Aufnahmestart ein gemeinsames Audio-Ereignis
einfangen (z.B. ein Spieler sagt "Ich starte jetzt die Aufnahme", oder
gemeinsamer Voice-Chat wird mitaufgenommen).

Bei niedriger Konfidenz (Korrelations-Peak nicht eindeutig) wird automatisch
EINMAL mit einem groesseren Fenster erneut versucht, bevor aufgegeben wird -
dann muss die betroffene Perspektive manuell synchronisiert werden
(sync_mode="manual_timecode") oder per YOLO-Sync-Klasse.

Siehe docs/coop-multicam-cutter-roadmap.md fuer die Entscheidungsgrundlage.
"""

import librosa
import numpy as np

from app.cutter.coop_sync import SyncError

AUDIO_SR = 22050
AUDIO_HOP_LENGTH = 512

DEFAULT_CALIBRATION_WINDOW_SEC = 45.0
DEFAULT_RETRY_WINDOW_SEC = 90.0
DEFAULT_MAX_LAG_SEC = 15.0
DEFAULT_MIN_CONFIDENCE = 0.3


def load_calibration_rms(
    video_path: str, window_sec: float, sr: int = AUDIO_SR, hop_length: int = AUDIO_HOP_LENGTH
) -> np.ndarray:
    """Laedt NUR die ersten `window_sec` Sekunden der Audiospur und baut die
    RMS-Lautstaerke-Huellkurve (dieselbe Methode wie
    highlight_cutter_pointbased.compute_rms, aber bewusst zeitlich begrenzt -
    fuer die Kalibrierung reicht der Anfang, das ganze Video zu laden waere
    unnoetig teuer)."""
    y, _ = librosa.load(video_path, sr=sr, mono=True, duration=window_sec)
    return librosa.feature.rms(y=y, hop_length=hop_length)[0]


def _normalize(x: np.ndarray) -> np.ndarray:
    """Z-Normalisierung (Mittelwert 0, Standardabweichung 1) - damit die
    Korrelation nur auf die FORM der Huellkurve reagiert, nicht auf
    unterschiedliche absolute Pegel zwischen den Aufnahmen."""
    x = np.asarray(x, dtype=float)
    std = x.std()
    if std < 1e-9:
        return np.zeros_like(x)
    return (x - x.mean()) / std


def find_best_lag(anchor_rms: np.ndarray, other_rms: np.ndarray, max_lag_frames: int,
                   min_overlap_frames: int = 5) -> tuple:
    """Sucht das Lag (in Frames, nicht Sekunden), bei dem anchor_rms[n] am
    besten mit other_rms[n + lag] uebereinstimmt (z-normalisierte
    Kreuzkorrelation ueber den ueberlappenden Bereich).

    Gibt (best_lag_frames, confidence) zurueck. confidence in [0, 1]: wie
    deutlich sich der beste Treffer von der naechstbesten, NICHT direkt
    benachbarten Alternative abhebt (1 = sehr eindeutig, 0 = mehrdeutig/
    kein verwertbares Ergebnis).
    """
    a = _normalize(anchor_rms)
    b = _normalize(other_rms)

    scores = {}
    for lag in range(-max_lag_frames, max_lag_frames + 1):
        if lag >= 0:
            a_seg, o_seg = (a[: len(a) - lag] if lag else a), b[lag:]
        else:
            a_seg, o_seg = a[-lag:], b[: len(b) + lag]
        n = min(len(a_seg), len(o_seg))
        if n < min_overlap_frames:
            continue
        scores[lag] = float(np.dot(a_seg[:n], o_seg[:n]) / n)

    if not scores:
        return 0, 0.0

    best_lag = max(scores, key=scores.get)
    best_score = scores[best_lag]

    # Nebenmaxima in UNMITTELBARER Nachbarschaft des Treffers sind erwartbar
    # (glatte Kurve) und zaehlen nicht als "Konkurrenz" - nur Treffer ausserhalb
    # einer kleinen Ausschlusszone (1s) werden fuer die Konfidenz verglichen.
    exclusion_frames = max(1, int(round(1.0 / (AUDIO_HOP_LENGTH / AUDIO_SR))))
    competing = [s for lag, s in scores.items() if abs(lag - best_lag) > exclusion_frames]
    second_best = max(competing) if competing else 0.0

    if best_score <= 0:
        confidence = 0.0
    else:
        confidence = max(0.0, min(1.0, 1.0 - (second_best / best_score)))

    return best_lag, confidence


def compute_audio_correlation_offset(
    anchor_video_path: str,
    other_video_path: str,
    window_sec: float = DEFAULT_CALIBRATION_WINDOW_SEC,
    retry_window_sec: float = DEFAULT_RETRY_WINDOW_SEC,
    max_lag_sec: float = DEFAULT_MAX_LAG_SEC,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> dict:
    """Berechnet den Sync-Offset zwischen `other_video_path` und der
    Anker-Perspektive `anchor_video_path` per Kreuzkorrelation der
    Lautstaerke-Huellkurven der ersten `window_sec` Sekunden beider
    Aufnahmen. Bei niedriger Konfidenz wird automatisch EINMAL mit
    `retry_window_sec` (groesseres Fenster) erneut versucht.

    Gibt zurueck: {"offset": float, "confidence": float, "window_used_sec": float}
    (offset folgt derselben Konvention wie coop_sync: global_time = local_time - offset).

    Wirft SyncError, wenn auch der Retry nicht sicher genug ist - dann sollte
    die Perspektive stattdessen manuell synchronisiert werden.
    """
    frame_duration = AUDIO_HOP_LENGTH / AUDIO_SR
    max_lag_frames = max(1, int(round(max_lag_sec / frame_duration)))

    confidence = 0.0
    for attempt_window in (window_sec, retry_window_sec):
        anchor_rms = load_calibration_rms(anchor_video_path, attempt_window)
        other_rms = load_calibration_rms(other_video_path, attempt_window)

        best_lag_frames, confidence = find_best_lag(anchor_rms, other_rms, max_lag_frames)
        if confidence >= min_confidence:
            return {
                "offset": best_lag_frames * frame_duration,
                "confidence": confidence,
                "window_used_sec": attempt_window,
            }

    raise SyncError(
        f"Perspektive '{other_video_path}': Audio-Kalibrierung unsicher (Konfidenz {confidence:.2f} "
        f"< {min_confidence:.2f}) - auch mit groesserem Fenster ({retry_window_sec:.0f}s) kein "
        f"eindeutiger Treffer. Bitte manuell synchronisieren (sync_mode='manual_timecode') oder "
        f"ueber eine YOLO-Sync-Klasse."
    )
