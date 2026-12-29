"""
Messbare Merkmale pro exportiertem Clip. Sie werden beim Export im Run-Snapshot gespeichert und spaeter
zusammen mit deiner Entscheidung (behalten/angepasst/geloescht) fuers Lernen genutzt.

Alle Zeiten in Sekunden im ORIGINAL-Video. Fehlt eine Datenquelle (z.B. kein Transkript, Audio ignoriert),
ist der Wert None - "nicht gemessen" ist etwas anderes als "0".
"""

from bisect import bisect_left, bisect_right

import numpy as np

TAIL_SEC = 4.0  # so weit nach dem Clip-Ende wird geschaut (Lachen/Gespraech/weitere Aktion)
LOUD_PERCENTILE = 75.0  # Lautstaerke-Schwelle relativ zum ganzen Video


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _speech_seconds(transcript_segments, start: float, end: float) -> float:
    return sum(_overlap(seg.start, seg.end, start, end) for seg in transcript_segments)


def _round_or_none(value):
    return None if value is None else round(value, 3)


def _loud_ratio(rms, times, loud_threshold, start: float, end: float):
    if loud_threshold is None or end <= start:
        return None
    i0 = int(np.searchsorted(times, start))
    i1 = int(np.searchsorted(times, end))
    if i1 <= i0:
        return None
    return float(np.mean(rms[i0:i1] > loud_threshold))


def compute_clip_features(segments, duration: float, detections: dict, rms, times,
                          transcript_segments=None, tail_sec: float = TAIL_SEC) -> list[dict]:
    """
    segments: [(start, end), ...] in finaler Reihenfolge. detections: {Zeit: {Klassennamen}} (alle YOLO-Events).
    rms/times: Lautstaerke-Huellkurve (leer/nur Nullen = Audio wurde ignoriert).
    Gibt pro Segment ein dict zurueck (gleiche Reihenfolge).
    """
    det_times = sorted(detections)
    has_audio = rms is not None and len(rms) > 0 and float(np.max(rms)) > 0.0
    loud_threshold = float(np.percentile(rms, LOUD_PERCENTILE)) if has_audio else None
    transcript_segments = transcript_segments or []

    def classes_between(start, end):
        names = set()
        count = 0
        for t in det_times[bisect_left(det_times, start):bisect_right(det_times, end)]:
            names |= set(detections[t])
            count += 1
        return sorted(names), count

    result = []
    for i, (start, end) in enumerate(segments):
        tail_end = min(end + tail_sec, duration) if duration else end + tail_sec
        in_classes, in_count = classes_between(start, end)
        tail_classes, _ = classes_between(end, tail_end)
        result.append({
            "event_classes": in_classes,
            "event_count": in_count,
            "tail_event_classes": tail_classes,
            "tail_speech_sec": round(_speech_seconds(transcript_segments, end, tail_end), 3)
            if transcript_segments else None,
            "clip_speech_sec": round(_speech_seconds(transcript_segments, start, end), 3)
            if transcript_segments else None,
            "tail_loud_ratio": _round_or_none(_loud_ratio(rms, times, loud_threshold, end, tail_end)),
            "gap_prev_sec": round(start - segments[i - 1][1], 3) if i > 0 else None,
            "gap_next_sec": round(segments[i + 1][0] - end, 3) if i + 1 < len(segments) else None,
            "position": round(start / duration, 4) if duration else None,
            "tail_window_sec": round(max(0.0, tail_end - end), 3),
        })
    return result
