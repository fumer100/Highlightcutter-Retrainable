"""
COOP-Multicam-Cutter - Synchronisation mehrerer Perspektiven
=============================================================
Bringt 2..n Perspektiven-Videos eines gemeinsamen Coop-Matches auf eine
gemeinsame (globale) Zeitachse, BEVOR irgendein Action-Signal/Director
berechnet wird.

Zwei Sync-Modi pro Perspektive (individuell waehlbar, siehe
docs/coop-multicam-cutter-roadmap.md Entscheidung #1-#3):

  "yolo_class"      - der Zeitpunkt des N-ten (stabilen) Vorkommens einer
                       pro Spiel fest hinterlegten YOLO-Klasse
                       (Game.coop_sync_class) dient als Sync-Punkt.
  "manual_timecode" - der Nutzer gibt den Sync-Zeitpunkt direkt als Sekunden
                       (MM:SS) vor - Override/Fallback, falls die Automatik
                       fehlt oder falsch liegt.

Die ERSTE Perspektive in der Liste ist immer die Anker-Spur (Entscheidung
#4): ihre native Zeitachse ist die globale Zeitachse, ihr Offset ist immer
0.0. Alle anderen Perspektiven werden relativ dazu verschoben:

    global_time = local_time - offset[video_path]
"""

from dataclasses import dataclass


class SyncError(ValueError):
    """Der Sync-Zeitpunkt einer Perspektive konnte nicht bestimmt werden
    (z.B. Sync-Klasse nicht konfiguriert/nicht gefunden, zu wenige
    Vorkommen fuer den angeforderten sync_occurrence_index)."""
    pass


@dataclass
class PerspectiveSyncSpec:
    """Sync-Konfiguration einer einzelnen Perspektive."""
    video_path: str
    sync_mode: str = "yolo_class"  # "yolo_class" | "manual_timecode"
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
            f"Perspektive '{spec.video_path}': unbekannter sync_mode {spec.sync_mode!r} "
            f"(erwartet 'yolo_class' oder 'manual_timecode')."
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
) -> dict[str, float]:
    """Berechnet fuer jede Perspektive den Offset relativ zur Anker-Perspektive.

    Es gilt: global_time = local_time - offsets[video_path]. Die
    Anker-Perspektive (perspectives[anchor_index], per Vorgabe immer die
    erste) bekommt dadurch immer Offset 0.0 - ihre native Zeitachse WIRD die
    globale Zeitachse.
    """
    if not perspectives:
        return {}
    if not (0 <= anchor_index < len(perspectives)):
        raise SyncError(
            f"anchor_index {anchor_index} liegt ausserhalb von 0..{len(perspectives) - 1}."
        )

    anchor = perspectives[anchor_index]
    anchor_sync_t = resolve_sync_time(
        anchor, detections_by_video.get(anchor.video_path), sync_class, group_gap_sec
    )

    offsets: dict[str, float] = {}
    for spec in perspectives:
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
