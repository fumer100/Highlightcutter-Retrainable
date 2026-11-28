"""
COOP-Multicam-Cutter - Synchronisation mehrerer Perspektiven
=============================================================
Bringt 2..n Perspektiven-Videos eines gemeinsamen Coop-Matches auf eine
gemeinsame (globale) Zeitachse, BEVOR irgendein Action-Signal/Director
berechnet wird.

Drei Sync-Modi pro Perspektive (individuell waehlbar, siehe
docs/coop-multicam-cutter-roadmap.md Entscheidung #1-#3/#22):

  "yolo_class"         - der Zeitpunkt des N-ten (stabilen) Vorkommens einer
                         pro Spiel fest hinterlegten YOLO-Klasse
                         (Game.coop_sync_class) dient als Sync-Punkt.
  "manual_timecode"    - der Nutzer gibt den Sync-Zeitpunkt direkt als
                         Sekunden (MM:SS) vor - Override/Fallback, falls
                         die Automatik fehlt oder falsch liegt.
  "audio_correlation"  - der Offset wird per Kreuzkorrelation der
                         Lautstaerke-Huellkurve (RMS) der ersten paar
                         Sekunden beider Aufnahmen berechnet - braucht
                         KEINE YOLO-Klasse, funktioniert spielunabhaengig
                         (siehe app/cutter/coop_audio_sync.py). Fuer die
                         ANKER-Perspektive nicht zulaessig (nichts, wogegen
                         man sie korrelieren wuerde - sie ist die Referenz).

Die ERSTE Perspektive in der Liste ist immer die Anker-Spur (Entscheidung
#4): ihre native Zeitachse ist die globale Zeitachse, ihr Offset ist immer
0.0. Alle anderen Perspektiven werden relativ dazu verschoben:

    global_time = local_time - offset[video_path]
"""

from dataclasses import dataclass
from typing import Callable


class SyncError(ValueError):
    """Der Sync-Zeitpunkt einer Perspektive konnte nicht bestimmt werden
    (z.B. Sync-Klasse nicht konfiguriert/nicht gefunden, zu wenige
    Vorkommen fuer den angeforderten sync_occurrence_index, oder
    Audio-Kalibrierung zu unsicher)."""
    pass


@dataclass
class PerspectiveSyncSpec:
    """Sync-Konfiguration einer einzelnen Perspektive."""
    video_path: str
    sync_mode: str = "yolo_class"  # "yolo_class" | "manual_timecode" | "audio_correlation"
    # Nur bei sync_mode == "manual_timecode" genutzt.
    manual_timecode_sec: float | None = None
    # Nur bei sync_mode == "yolo_class" genutzt: welches Vorkommen der
    # Sync-Klasse (0 = erstes) als Sync-Punkt dient - wichtig, wenn eine
    # Perspektive erst ab einer spaeteren Runde aufgezeichnet wurde.
    sync_occurrence_index: int = 0


def cluster_sync_timestamps(timestamps: list[float], group_gap_sec: float) -> list[list[float]]:
    """Gruppiert zeitlich nahe Zeitstempel (Abstand <= group_gap_sec) zu
    Clustern. Verhindert, dass ein kurzes Aufflackern der Sync-Klasse ueber
    mehrere Sample-Frames hinweg faelschlich als mehrere eigene Vorkommen
    gezaehlt wird - nur der erste Zeitstempel eines Clusters zaehlt als
    "ein" Vorkommen."""
    if not timestamps:
        return []
    ts = sorted(timestamps)
    clusters = [[ts[0]]]
    for t in ts[1:]:
        if t - clusters[-1][-1] <= group_gap_sec:
            clusters[-1].append(t)
        else:
            clusters.append([t])
    return clusters


def resolve_sync_time(
    spec: PerspectiveSyncSpec,
    detections: dict[float, set] | None,
    sync_class: str | None,
    group_gap_sec: float = 1.0,
) -> float:
    """Bestimmt den Sync-Zeitpunkt EINER Perspektive in ihrer eigenen
    (lokalen) Zeit.

    detections: {Zeitstempel: {Klassennamen}} dieser EINEN Perspektive, wie
    von preload_yolo_detections() geliefert. Wird bei sync_mode ==
    "manual_timecode" ignoriert (darf None sein).
    """
    if spec.sync_mode == "manual_timecode":
        if spec.manual_timecode_sec is None:
            raise SyncError(
                f"Perspektive '{spec.video_path}': sync_mode='manual_timecode', aber "
                f"kein manual_timecode_sec gesetzt."
            )
        return spec.manual_timecode_sec

    if spec.sync_mode != "yolo_class":
        raise SyncError(
            f"Perspektive '{spec.video_path}': sync_mode {spec.sync_mode!r} wird von "
            f"resolve_sync_time() nicht unterstuetzt (erwartet 'yolo_class' oder "
            f"'manual_timecode' - 'audio_correlation' wird direkt in "
            f"compute_perspective_offsets() behandelt)."
        )

    if not sync_class:
        raise SyncError(
            f"Perspektive '{spec.video_path}': sync_mode='yolo_class', aber fuer dieses "
            f"Spiel ist noch keine Sync-Klasse konfiguriert (Game.coop_sync_class)."
        )

    detections = detections or {}
    matching = [t for t, classes in detections.items() if sync_class in classes]
    clusters = cluster_sync_timestamps(matching, group_gap_sec)

    if spec.sync_occurrence_index >= len(clusters):
        raise SyncError(
            f"Perspektive '{spec.video_path}': nur {len(clusters)} Vorkommen von "
            f"'{sync_class}' gefunden, aber Vorkommen Nr. {spec.sync_occurrence_index} "
            f"wurde angefordert."
        )

    return clusters[spec.sync_occurrence_index][0]


def compute_perspective_offsets(
    perspectives: list[PerspectiveSyncSpec],
    detections_by_video: dict[str, dict[float, set]],
    sync_class: str | None,
    group_gap_sec: float = 1.0,
    anchor_index: int = 0,
    audio_correlation_resolver: Callable[[str, str], float] | None = None,
) -> dict[str, float]:
    """Berechnet fuer jede Perspektive den Offset relativ zur Anker-Perspektive.

    Es gilt: global_time = local_time - offsets[video_path]. Die
    Anker-Perspektive (perspectives[anchor_index], per Vorgabe immer die
    erste) bekommt dadurch immer Offset 0.0 - ihre native Zeitachse WIRD die
    globale Zeitachse.

    audio_correlation_resolver: nur noetig, wenn mindestens eine Perspektive
    sync_mode="audio_correlation" nutzt - Callable(anchor_video_path,
    other_video_path) -> offset_sec. Bewusst injiziert statt hier direkt
    numpy/librosa zu importieren: dieses Modul bleibt dadurch leichtgewichtig
    und ohne Video-/Audio-Abhaengigkeit (die eigentliche Berechnung lebt in
    app/cutter/coop_audio_sync.py).
    """
    if not perspectives:
        return {}
    if not (0 <= anchor_index < len(perspectives)):
        raise SyncError(
            f"anchor_index {anchor_index} liegt ausserhalb von 0..{len(perspectives) - 1}."
        )

    anchor = perspectives[anchor_index]
    if anchor.sync_mode == "audio_correlation":
        raise SyncError(
            f"Die Anker-Perspektive ('{anchor.video_path}') kann nicht per "
            f"'audio_correlation' synchronisiert werden - sie ist die Referenz, gegen "
            f"die alle anderen Perspektiven korreliert werden."
        )

    # anchor_sync_t wird NUR gebraucht, wenn mindestens eine andere Perspektive
    # per yolo_class/manual_timecode synchronisiert wird (deren Offset = eigener
    # Sync-Zeitpunkt MINUS anchor_sync_t). Reine audio_correlation-Perspektiven
    # brauchen das gar nicht (ihr Offset kommt direkt aus der Kreuzkorrelation) -
    # also nicht unnoetig von der Anker-Perspektive eine Sync-Klasse/einen
    # manuellen Zeitstempel verlangen, wenn sie dafuer gar nicht gebraucht wird.
    needs_anchor_sync_t = any(
        spec.video_path != anchor.video_path and spec.sync_mode != "audio_correlation"
        for spec in perspectives
    )
    anchor_sync_t = None
    if needs_anchor_sync_t:
        anchor_sync_t = resolve_sync_time(
            anchor, detections_by_video.get(anchor.video_path), sync_class, group_gap_sec
        )

    offsets: dict[str, float] = {anchor.video_path: 0.0}
    for spec in perspectives:
        if spec.video_path == anchor.video_path:
            continue
        if spec.sync_mode == "audio_correlation":
            if audio_correlation_resolver is None:
                raise SyncError(
                    f"Perspektive '{spec.video_path}': sync_mode='audio_correlation', aber "
                    f"kein audio_correlation_resolver uebergeben."
                )
            offsets[spec.video_path] = audio_correlation_resolver(anchor.video_path, spec.video_path)
            continue
        local_sync_t = resolve_sync_time(
            spec, detections_by_video.get(spec.video_path), sync_class, group_gap_sec
        )
        offsets[spec.video_path] = local_sync_t - anchor_sync_t

    return offsets


def to_global_time(local_time: float, offset: float) -> float:
    """Lokale Zeit einer Perspektive -> globale (Anker-)Zeitachse."""
    return local_time - offset


def to_local_time(global_time: float, offset: float) -> float:
    """Globale Zeit -> lokale Zeit einer Perspektive (Umkehrung von to_global_time)."""
    return global_time + offset
