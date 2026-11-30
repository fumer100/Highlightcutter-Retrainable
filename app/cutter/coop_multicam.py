"""
COOP-Multicam-Cutter - Verdrahtung (Orchestrierung)
======================================================
Verbindet die reinen Algorithmus-Bausteine (coop_sync.py, coop_director.py -
beide ohne jede Video-/YOLO-Abhaengigkeit und voll unit-testbar) mit der
bestehenden YOLO-/Video-Infrastruktur aus highlight_cutter_pointbased.py zu
einer einzigen Einstiegsfunktion: analyze_coop_match().

Ablauf:
  1. YOLO-Erkennungen pro Perspektive laden - EIN gebuendelter Durchlauf pro
     Video ueber die Vereinigung aus Sync-Klasse + Death-Screen-Klasse +
     Event-Ranking-Klassen (nutzt den bestehenden Cache aus
     preload_yolo_detections/_yolo_cache_key).
  2. Sync-Offsets berechnen (Anker = perspectives[anchor_index], per
     Vorgabe die erste Perspektive - siehe coop_sync.compute_perspective_offsets).
     Fuer sync_mode="audio_correlation" wird app/cutter/coop_audio_sync.py
     als Resolver injiziert (Kreuzkorrelation der Lautstaerke-Huellkurve,
     keine YOLO-Klasse noetig).
  3. Erkennungen + Verfuegbarkeitsfenster jeder Perspektive auf die globale
     (Anker-)Zeitachse umrechnen. Die globale Zeitachse umfasst [0, Dauer
     der Anker-Perspektive] - der Anker "laeuft immer zuerst" (Entscheidung #4).
  4. Gewichtetes Action-Signal pro Perspektive bauen (inkl. Death-Screen-
     Zustandsmaschine und Verfuegbarkeitsfenster).
  5. DP-Director laufen lassen.
  6. Segmente extrahieren und zurueck auf die LOKALE Zeit der jeweils
     gewaehlten Perspektive umrechnen - das Ergebnis ist die fertige
     Clip-Liste, Grundlage fuer den (spaeteren) Multicam-Export.

Zusaetzlich: export_coop_multicam_fcpxml() fuehrt analyze_coop_match() aus
UND schreibt direkt eine FCPXML-Mehrspuren-Timeline (siehe
app/export/fcpxml_exporter.build_fcpxml_multicam) - OHNE das Video zu
schneiden/zu rendern, analog zu export_fcpxml_timeline() im Single-Video-Flow.

Siehe docs/coop-multicam-cutter-roadmap.md fuer die Entscheidungsgrundlage.
"""

import os
from dataclasses import replace
from pathlib import Path

from config.games import GAMES

from app.cutter.coop_audio_sync import compute_audio_correlation_offset
from app.cutter.coop_director import (
    PerspectiveTimeline,
    build_action_score,
    explain_segments,
    extract_segments,
    generate_bin_times,
    run_director,
)
from app.cutter.coop_sync import (
    PerspectiveSyncSpec,
    compute_perspective_offsets,
    to_global_time,
    to_local_time,
)
from app.cutter.highlight_cutter_pointbased import (
    Config,
    fmt_time,
    get_video_duration,
    get_video_fps,
    get_video_resolution,
    preload_yolo_detections,
)
from app.export.fcpxml_exporter import build_fcpxml_multicam


def _relevant_yolo_classes(game, perspectives: list) -> list:
    """Vereinigung aller Klassen, die fuer diesen COOP-Lauf gebraucht werden
    (Sync-Marker + Death-Screen-Marker + Event-Ranking) - damit EIN YOLO-
    Durchlauf pro Video alle drei Zwecke gleichzeitig abdeckt, statt
    mehrfach ueber dasselbe Video zu laufen."""
    classes = set(game.coop_event_weights.keys())
    if game.coop_sync_class and any(p.sync_mode == "yolo_class" for p in perspectives):
        classes.add(game.coop_sync_class)
    if game.coop_death_screen_class:
        classes.add(game.coop_death_screen_class)
    return sorted(classes)


def analyze_coop_match(
    perspectives: list[PerspectiveSyncSpec],
    cfg: Config,
    game_name: str,
    anchor_index: int = 0,
    progress_callback=None,
    cancel_event=None,
) -> dict:
    """Fuehrt die komplette COOP-Multicam-Analyse fuer 2..n Perspektiven durch.

    perspectives: Reihenfolge entscheidet ueber die Anker-Rolle -
                  perspectives[anchor_index] (per Vorgabe die erste) ist
                  die Anker-Spur, deren native Zeitachse zur globalen Zeitachse wird.
    cfg:          wiederverwendete Config aus highlight_cutter_pointbased.py
                  (YOLO-Parameter + neue coop_*-Felder).
    game_name:    Schluessel in config.games.GAMES - liefert
                  coop_sync_class/coop_death_screen_class/coop_event_weights.

    Gibt ein dict zurueck:
      {
        "offsets": {video_path: offset_sec},        # global_time = local_time - offset
        "durations": {video_path: duration_sec},    # Videolaenge pro Perspektive
        "bin_times": [float, ...],                  # globale Zeitachse
        "scores": {video_path: [float, ...]},       # gewichtetes Action-Signal pro Bin
        "available": {video_path: [bool, ...]},     # Verfuegbarkeitsfenster pro Bin
        "detections": {video_path: {float: {str}}}, # YOLO-Erkennungen, auf GLOBALE Zeit umgerechnet
        "chosen_path": [video_path, ...],            # eine Perspektive pro Bin
        "segments": [                                # fertige Clip-Liste
          {"perspective": video_path, "global_start": .., "global_end": ..,
           "local_start": .., "local_end": ..},
          ...
        ],
      }
    """
    if len(perspectives) < 2:
        raise ValueError("Der COOP-Multicam-Cutter braucht mindestens 2 Perspektiven.")
    if not (0 <= anchor_index < len(perspectives)):
        raise ValueError(
            f"anchor_index {anchor_index} liegt ausserhalb von 0..{len(perspectives) - 1}."
        )
    if game_name not in GAMES:
        raise ValueError(f"Unbekanntes Spiel: {game_name}")

    game = GAMES[game_name]
    n = len(perspectives)

    relevant_classes = _relevant_yolo_classes(game, perspectives)
    detection_cfg = replace(cfg, yolo_target_classes=relevant_classes) if relevant_classes else cfg

    detections_by_video = {}
    durations_by_video = {}
    for i, spec in enumerate(perspectives):
        if cancel_event is not None and cancel_event.is_set():
            return {"offsets": {}, "bin_times": [], "chosen_path": [], "segments": []}

        def _video_progress(phase, percent, _i=i):
            if progress_callback is not None:
                overall = (_i + percent / 100.0) / n * 100.0
                progress_callback(f"YOLO-Analyse Perspektive {_i + 1}/{n}", overall)

        detections_by_video[spec.video_path] = preload_yolo_detections(
            spec.video_path, detection_cfg, progress_callback=_video_progress, cancel_event=cancel_event,
        )
        durations_by_video[spec.video_path] = get_video_duration(spec.video_path)

    def _audio_correlation_resolver(anchor_path: str, other_path: str) -> float:
        result = compute_audio_correlation_offset(
            anchor_path, other_path,
            window_sec=cfg.coop_audio_calibration_window_sec,
            retry_window_sec=cfg.coop_audio_calibration_retry_window_sec,
            max_lag_sec=cfg.coop_audio_max_lag_sec,
            min_confidence=cfg.coop_audio_min_confidence,
        )
        print(f"[COOP-Sync] Audio-Kalibrierung '{other_path}': Offset {result['offset']:.2f}s, "
              f"Konfidenz {result['confidence']:.2f} (Fenster {result['window_used_sec']:.0f}s).")
        return result["offset"]

    offsets = compute_perspective_offsets(
        perspectives, detections_by_video, sync_class=game.coop_sync_class,
        group_gap_sec=cfg.coop_sync_group_gap_sec, anchor_index=anchor_index,
        audio_correlation_resolver=_audio_correlation_resolver,
    )

    anchor_video = perspectives[anchor_index].video_path
    # Die globale Zeitachse umfasst [0, Dauer der Anker-Perspektive] - der Anker
    # "laeuft immer zuerst" (Entscheidung #4), er definiert Beginn UND Ende der Timeline.
    global_end = to_global_time(durations_by_video[anchor_video], offsets[anchor_video])
    bin_times = generate_bin_times(0.0, global_end, cfg.coop_bin_size_sec)

    scores = {}
    available = {}
    global_detections_by_video = {}
    for spec in perspectives:
        video_path = spec.video_path
        offset = offsets[video_path]
        global_detections = {
            to_global_time(t, offset): classes
            for t, classes in detections_by_video[video_path].items()
        }
        global_detections_by_video[video_path] = global_detections
        timeline = PerspectiveTimeline(
            video_path=video_path,
            detections=global_detections,
            availability_start=to_global_time(0.0, offset),
            availability_end=to_global_time(durations_by_video[video_path], offset),
        )
        scores[video_path], available[video_path] = build_action_score(
            timeline, game.coop_event_weights, game.coop_death_screen_class, bin_times,
            smoothing_window_sec=cfg.coop_smoothing_window_sec,
            death_screen_cooldown_sec=cfg.coop_death_screen_cooldown_sec,
            death_screen_penalty=cfg.coop_death_screen_penalty,
        )

    perspective_ids = [p.video_path for p in perspectives]
    chosen_path = run_director(
        perspective_ids, scores, available,
        switch_penalty=cfg.coop_switch_penalty, anchor_id=anchor_video,
        anchor_idle_bonus=cfg.coop_anchor_idle_bonus,
    )

    global_segments = extract_segments(bin_times, chosen_path)
    segments = []
    for seg in global_segments:
        offset = offsets[seg["perspective"]]
        video_duration = durations_by_video[seg["perspective"]]
        # Der letzte Bin reicht per Definition (siehe extract_segments) um
        # eine Bin-Breite ueber seinen Zeitstempel hinaus - auf die reale
        # Videolaenge kappen, damit lokale Zeiten nie ausserhalb der
        # eigentlichen Aufnahme liegen (analog zum frame_clips-Clamping in
        # fcpxml_exporter.build_fcpxml).
        local_start = max(0.0, to_local_time(seg["start"], offset))
        local_end = min(video_duration, to_local_time(seg["end"], offset))
        segments.append({
            "perspective": seg["perspective"],
            "global_start": seg["start"],
            "global_end": seg["end"],
            "local_start": local_start,
            "local_end": local_end,
        })

    if progress_callback is not None:
        progress_callback("Director", 100.0)

    return {
        "offsets": offsets,
        "durations": durations_by_video,
        "bin_times": bin_times,
        "scores": scores,
        "available": available,
        "detections": global_detections_by_video,
        "chosen_path": chosen_path,
        "segments": segments,
    }


def _segment_explanation_lines(e: dict, name) -> list[str]:
    """Baut die Text-Zeilen fuer EIN Segment (Header + Bullet-Punkte) - wird
    sowohl fuer die `_decision_log.txt` (format_decision_log) als auch fuer
    die Debug-Segment-Titel im Video (build_debug_title_texts) verwendet,
    damit beide exakt dieselben Informationen zeigen."""
    duration = e["global_end"] - e["global_start"]
    start_str = fmt_time(e["global_start"]).split(" ")[0]
    end_str = fmt_time(e["global_end"]).split(" ")[0]
    lines = [
        f"Segment #{e['index'] + 1:03d}  |  {start_str} -> {end_str}  ({duration:.1f}s)  "
        f"-> {name(e['perspective'])}"
    ]

    if e["triggering_classes"]:
        cls_str = ", ".join(
            f"{c['class']} (Gewicht {c['weight']:g}, {c['count']}x)" for c in e["triggering_classes"]
        )
        lines.append(f"    - Ausloeser: {cls_str}")
    else:
        lines.append("    - Ausloeser: keine gewichteten Events erkannt")

    lines.append(f"    - Peak-Score dieser Perspektive im Segment: {e['peak_score']:.1f}")
    if e["runner_up"] is not None:
        lines.append(
            f"    - Naechstbeste Alternative am Segment-Start: {name(e['runner_up']['perspective'])} "
            f"(Score {e['runner_up']['score']:.1f})"
        )
    else:
        lines.append("    - Keine Alternative am Segment-Start verfuegbar")

    if e["is_anchor_default"]:
        lines.append("    - AUSNAHME: Leerlauf - Anker-Default (keine nennenswerte Aktion auf irgendeiner Perspektive)")
    elif e["is_idle"]:
        lines.append("    - AUSNAHME: Leerlauf (kein nennenswerter Score - Perspektive beibehalten statt unnoetig zu wechseln)")
    if e["death_screen_on_chosen"]:
        lines.append("    - AUSNAHME: trotz Death-Screen-Abwertung gezeigt (keine bessere Alternative verfuegbar)")
    for p in e["death_screen_elsewhere"]:
        lines.append(f"    - AUSNAHME: {name(p)} war in diesem Zeitraum durch Death-Screen abgewertet/gesperrt")
    for p in e["unavailable_elsewhere"]:
        lines.append(f"    - Hinweis: {name(p)} war in diesem Zeitraum (teilweise) nicht verfuegbar")

    return lines


def _build_explanations(analysis: dict, game, anchor_video: str, death_screen_cooldown_sec: float) -> list[dict]:
    return explain_segments(
        analysis["segments"], analysis["bin_times"], analysis["scores"], analysis["available"],
        analysis["detections"], game.coop_event_weights, game.coop_death_screen_class,
        death_screen_cooldown_sec=death_screen_cooldown_sec,
        anchor_id=anchor_video,
    )


def format_decision_log(analysis: dict, game, anchor_video: str, death_screen_cooldown_sec: float,
                         labels: dict | None = None) -> str:
    """Baut das lesbare Entscheidungs-Log (Text), das neben der FCPXML
    gespeichert wird: pro Segment Zeitraum, gezeigte Perspektive, ausloesende
    YOLO-Klassen+Gewichte, Score-Vergleich zur naechstbesten Alternative und
    Ausnahmefaelle (Leerlauf/Anker-Default, Death-Screen, Nichtverfuegbarkeit).

    analysis: Rueckgabe von analyze_coop_match() (braucht "segments",
              "bin_times", "scores", "available", "detections").
    game:     config.games.Game des verwendeten Spiels (liefert
              coop_event_weights/coop_death_screen_class).
    death_screen_cooldown_sec: wie lange die Death-Screen-Sperre nach der
              letzten Erkennung nachwirkt (cfg.coop_death_screen_cooldown_sec,
              dieselbe Zahl wie beim Scoring - siehe Entscheidung #12).
    labels:   optionale {video_path: Anzeigename}, sonst Dateiname.
    """
    labels = labels or {}

    def name(video_path: str) -> str:
        return labels.get(video_path) or Path(video_path).stem

    explanations = _build_explanations(analysis, game, anchor_video, death_screen_cooldown_sec)

    lines = [
        "COOP-Multicam-Director - Entscheidungs-Log",
        "=" * 78,
        "Erklaert pro Segment, warum der Director zu diesem Zeitpunkt auf diese",
        "Perspektive geschnitten hat (ausloesende YOLO-Klassen, Score-Vergleich zur",
        "naechstbesten Alternative, Ausnahmefaelle wie Leerlauf/Death-Screen).",
        "",
    ]

    for e in explanations:
        lines.extend(_segment_explanation_lines(e, name))
        lines.append("")

    return "\n".join(lines)


def build_debug_title_texts(analysis: dict, game, anchor_video: str, death_screen_cooldown_sec: float,
                            labels: dict | None = None) -> list[str]:
    """Baut pro Segment (gleiche Reihenfolge wie analysis["segments"]) den
    kompletten Entscheidungs-Log-Text als EIN mehrzeiliger String - wird als
    Debug-Segment-Titel ins Video eingeblendet (siehe
    Config.coop_debug_segment_titles), damit beim Durchscrubben in Resolve
    dieselben Infos sichtbar sind wie in der `_decision_log.txt`, ohne staendig
    die Datei danebenlegen zu muessen."""
    labels = labels or {}

    def name(video_path: str) -> str:
        return labels.get(video_path) or Path(video_path).stem

    explanations = _build_explanations(analysis, game, anchor_video, death_screen_cooldown_sec)
    return ["\n".join(_segment_explanation_lines(e, name)) for e in explanations]


def export_coop_multicam_fcpxml(
    perspectives: list[PerspectiveSyncSpec],
    cfg: Config,
    game_name: str,
    output_path: str,
    anchor_index: int = 0,
    labels: dict | None = None,
    project_name: str | None = None,
    progress_callback=None,
    cancel_event=None,
) -> dict:
    """Fuehrt analyze_coop_match() aus und schreibt direkt eine
    FCPXML-Mehrspuren-Timeline (siehe fcpxml_exporter.build_fcpxml_multicam)
    - OHNE das Video zu schneiden/zu rendern (analog zu
    highlight_cutter_pointbased.export_fcpxml_timeline() im Single-Video-Flow).

    labels: optional {video_path: Anzeigename} fuer die Spurbeschriftung in
            Resolve (z.B. Spielername) - Default ist der Dateiname.
    """
    analysis = analyze_coop_match(
        perspectives, cfg, game_name, anchor_index=anchor_index,
        progress_callback=progress_callback, cancel_event=cancel_event,
    )

    anchor_video = perspectives[anchor_index].video_path
    fps_num, fps_den = get_video_fps(anchor_video)
    width, height = get_video_resolution(anchor_video)
    global_duration = analysis["durations"][anchor_video]

    labels = labels or {}
    perspective_payload = [
        {
            "video_path": spec.video_path,
            "label": labels.get(spec.video_path),
            "offset": analysis["offsets"][spec.video_path],
            "duration": analysis["durations"][spec.video_path],
        }
        for spec in perspectives
    ]

    game = GAMES[game_name]
    debug_segment_texts = None
    if cfg.coop_debug_segment_titles:
        # Volle Entscheidungs-Log-Zeilen pro Segment (Ausloeser, Peak-Score,
        # Alternative, Ausnahmefaelle) - identischer Inhalt wie in der
        # `_decision_log.txt`, damit der Debug-Titel im Video dieselben
        # Infos zeigt statt nur "Segment #001 - Perspektive".
        debug_segment_texts = build_debug_title_texts(
            analysis, game, anchor_video, cfg.coop_death_screen_cooldown_sec, labels=labels,
        )

    xml_text = build_fcpxml_multicam(
        perspectives=perspective_payload,
        segments=analysis["segments"],
        global_duration_sec=global_duration,
        fps_num=fps_num, fps_den=fps_den, width=width, height=height,
        project_name=project_name or Path(output_path).stem,
        debug_segment_titles=cfg.coop_debug_segment_titles,
        debug_segment_texts=debug_segment_texts,
    )

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(xml_text)

    decision_log_path = output_path.rsplit(".", 1)[0] + "_decision_log.txt"
    decision_log_text = format_decision_log(
        analysis, game, anchor_video, cfg.coop_death_screen_cooldown_sec, labels=labels,
    )
    with open(decision_log_path, "w", encoding="utf-8") as f:
        f.write(decision_log_text)

    print(f"[COOP-FCPXML] Multicam-Timeline gespeichert: {output_path} "
          f"({len(perspectives)} Perspektiven-Spuren + 1 Auto-Schnitt-Spur, "
          f"{len(analysis['segments'])} Director-Segmente).")
    print(f"[COOP-FCPXML] Entscheidungs-Log gespeichert: {decision_log_path}")

    return {
        "output_path": output_path,
        "decision_log_path": decision_log_path,
        "offsets": analysis["offsets"],
        "durations": analysis["durations"],
        "segments": analysis["segments"],
        "segment_count": len(analysis["segments"]),
    }
