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
  4. Gewichtetes Action-Signal pro Perspektive bauen (Regelwerk v2: R1
     Ereignisse statt Einzelbilder, R2 Vor-/Nachlauf, inkl. Death-Screen-
     Zustandsmaschine und Verfuegbarkeitsfenster).
  5. Pflicht-Ereignisse (R5) und Anker-Rueckkehr (R6) bestimmen, dann den
     DP-Director mit Mindestdauer (R4) und Wechselkosten (R3) laufen lassen.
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
    MUST_SHOW_MODE_ALL,
    REASON_ANCHOR_RETURN,
    REASON_EARLY_SWITCH,
    REASON_MUST_SHOW,
    REASON_PREVIOUS_UNAVAILABLE,
    REASON_REGULAR,
    REASON_START,
    PerspectiveTimeline,
    build_action_score,
    combine_forced,
    compute_cut_metrics,
    explain_segments,
    extract_moments,
    extract_segments,
    find_anchor_return,
    find_must_show,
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
    moments_by_video = {}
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
            merge_gap_sec=cfg.coop_event_merge_gap_sec,
            high_event_threshold=cfg.coop_high_event_threshold,
            high_event_pre_roll_sec=cfg.coop_high_event_pre_roll_sec,
            post_roll_sec=cfg.coop_event_post_roll_sec,
            death_screen_cooldown_sec=cfg.coop_death_screen_cooldown_sec,
            death_screen_penalty=cfg.coop_death_screen_penalty,
        )
        moments_by_video[video_path] = extract_moments(
            global_detections, game.coop_event_weights, game.coop_death_screen_class,
            merge_gap_sec=cfg.coop_event_merge_gap_sec,
        )

    perspective_ids = [p.video_path for p in perspectives]

    # R5 - Pflicht-Ereignisse. ENTSCHEIDUNG-R5b (VORLAEUFIG): cfg.coop_must_show_mode
    # ist per Vorgabe "all" (jedes hoch bewertete Ereignis), alternativ "chains".
    must_show_forced, must_show_events = find_must_show(
        perspective_ids, moments_by_video, available, bin_times,
        high_event_threshold=cfg.coop_high_event_threshold,
        mode=cfg.coop_must_show_mode,
        chain_gap_sec=cfg.coop_chain_gap_sec,
        pre_sec=cfg.coop_must_show_pre_sec,
        post_sec=cfg.coop_must_show_post_sec,
        conflict_gap_sec=cfg.coop_must_show_conflict_gap_sec,
    )
    # R6 - Rueckkehr zum Anker nach Flauten (und Start-Default auf dem Anker).
    anchor_forced, idle_regions = find_anchor_return(
        perspective_ids, scores, available, bin_times, anchor_video,
        idle_return_sec=cfg.coop_idle_return_sec, grace_sec=cfg.coop_idle_grace_sec,
    )

    chosen_path = run_director(
        perspective_ids, scores, available,
        switch_penalty=cfg.coop_switch_penalty, anchor_id=anchor_video,
        bin_size_sec=cfg.coop_bin_size_sec, min_shot_sec=cfg.coop_min_shot_sec,
        forced=combine_forced(must_show_forced, anchor_forced),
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
        # Regelwerk v2 - Grundlage fuer Entscheidungs-Log und Kennzahlen (R5/R6/R7).
        "must_show_forced": must_show_forced,
        "must_show_events": must_show_events,
        "anchor_forced": anchor_forced,
        "idle_regions": idle_regions,
        "director_params": _director_params(cfg),
    }


def _director_params(cfg: Config) -> dict:
    """Die fuer Begruendung/Kennzahlen noetigen Director-Parameter eines Laufs."""
    return {
        "merge_gap_sec": cfg.coop_event_merge_gap_sec,
        "high_event_threshold": cfg.coop_high_event_threshold,
        "high_event_pre_roll_sec": cfg.coop_high_event_pre_roll_sec,
        "post_roll_sec": cfg.coop_event_post_roll_sec,
        "switch_penalty": cfg.coop_switch_penalty,
        "min_shot_sec": cfg.coop_min_shot_sec,
        "must_show_mode": cfg.coop_must_show_mode,
        "chain_gap_sec": cfg.coop_chain_gap_sec,
        "must_show_pre_sec": cfg.coop_must_show_pre_sec,
        "must_show_post_sec": cfg.coop_must_show_post_sec,
        "idle_return_sec": cfg.coop_idle_return_sec,
        "idle_grace_sec": cfg.coop_idle_grace_sec,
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

    lines.append(f"    - Wechselgrund: {_switch_reason_text(e, name)}")
    for ev in e.get("must_show_events", []):
        lines.append(
            f"    - Pflicht-Ereignis (R5): {', '.join(ev['classes'])} (Gewicht {ev['weight']:g}) "
            f"bei {_short_time(ev['time'])}"
        )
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


def _short_time(t: float) -> str:
    return fmt_time(t).split(" ")[0]


def _switch_reason_text(e: dict, name) -> str:
    """Lesbarer Wechselgrund (R4/R5/R6) fuer Log und Debug-Einblendung."""
    reason = e.get("switch_reason")
    if reason == REASON_START:
        return "Match-Beginn"
    if reason == REASON_MUST_SHOW:
        return "Pflicht-Ereignis (R5) - hat Vorrang vor der Mindestdauer"
    if reason == REASON_ANCHOR_RETURN:
        return "Rueckkehr zum Anker nach Flaute (R6)"
    if reason == REASON_PREVIOUS_UNAVAILABLE:
        return "vorherige Perspektive nicht mehr verfuegbar (Aufnahme zu Ende/noch nicht gestartet)"
    if reason == REASON_EARLY_SWITCH:
        es = e.get("early_switch") or {}
        return (
            f"vorzeitiger Wechsel nach {es.get('shot_sec', 0.0):.1f}s (R4): Wert {es.get('new_value', 0.0):g} "
            f">= Startwert {es.get('start_value', 0.0):g} der Einstellung auf {name(es.get('previous', ''))}"
        )
    if reason == REASON_REGULAR:
        return "regulaerer Wechsel (Mindestdauer erfuellt, Wertgewinn > Wechselkosten)"
    return "unbekannt"


def _build_explanations(analysis: dict, game, anchor_video: str, death_screen_cooldown_sec: float) -> list[dict]:
    params = analysis.get("director_params") or _director_params(Config())
    return explain_segments(
        analysis["segments"], analysis["bin_times"], analysis["scores"], analysis["available"],
        analysis["detections"], game.coop_event_weights, game.coop_death_screen_class,
        death_screen_cooldown_sec=death_screen_cooldown_sec,
        anchor_id=anchor_video,
        merge_gap_sec=params["merge_gap_sec"],
        high_event_threshold=params["high_event_threshold"],
        high_event_pre_roll_sec=params["high_event_pre_roll_sec"],
        post_roll_sec=params["post_roll_sec"],
        min_shot_sec=params["min_shot_sec"],
        must_show_forced=analysis.get("must_show_forced"),
        anchor_forced=analysis.get("anchor_forced"),
        must_show_events=analysis.get("must_show_events"),
    )


def _total_duration(analysis: dict) -> float:
    bins = analysis["bin_times"]
    if not bins:
        return 0.0
    bin_size = bins[1] - bins[0] if len(bins) > 1 else 0.0
    return bins[-1] + bin_size - bins[0]


def build_cut_metrics(analysis: dict, game, anchor_video: str, death_screen_cooldown_sec: float) -> dict:
    """R7: Kennzahlen zum Schnittrhythmus eines analyze_coop_match()-Ergebnisses."""
    params = analysis.get("director_params") or _director_params(Config())
    explanations = _build_explanations(analysis, game, anchor_video, death_screen_cooldown_sec)
    return compute_cut_metrics(
        explanations, _total_duration(analysis), min_shot_sec=params["min_shot_sec"],
        must_show_event_count=len(analysis.get("must_show_events") or []),
    )


def format_cut_metrics(metrics: dict) -> list[str]:
    """R7: Kennzahlen als Textzeilen (Entscheidungs-Log + Live-Log der WebUI)."""
    return [
        f"Segmente: {metrics['segment_count']}  |  Wechsel: {metrics['switch_count']} "
        f"({metrics['switches_per_minute']:.1f} pro Minute)",
        f"Einstellungsdauer: Mittel {metrics['mean_shot_sec']:.1f}s, Median {metrics['median_shot_sec']:.1f}s, "
        f"kuerzeste {metrics['min_shot_sec']:.1f}s",
        f"Einstellungen unter {metrics['min_shot_threshold_sec']:g}s: {metrics['short_shot_count']} "
        f"({metrics['short_shot_share'] * 100:.0f}%)",
        f"Vorzeitige Wechsel (R4): {metrics['early_switch_count']}  |  "
        f"Pflicht-Ereignisse (R5): {metrics['must_show_event_count']} "
        f"(davon {metrics['must_show_switch_count']} mit Wechsel)  |  "
        f"Anker-Rueckkehr (R6): {metrics['anchor_return_count']}",
    ]


def _format_params(params: dict) -> list[str]:
    mode = params["must_show_mode"]
    mode_text = (
        "jedes hoch bewertete Ereignis" if mode == MUST_SHOW_MODE_ALL
        else f"nur Ketten ueber >= 2 Perspektiven (Abstand <= {params['chain_gap_sec']:g}s)"
    )
    return [
        f"Hoch bewertet ab Gewicht {params['high_event_threshold']:g}  |  Vorlauf {params['high_event_pre_roll_sec']:g}s, "
        f"Nachlauf {params['post_roll_sec']:g}s  |  Wechselkosten {params['switch_penalty']:g} Punkt-Sekunden",
        f"Mindestdauer {params['min_shot_sec']:g}s  |  Pflicht-Ereignisse: {mode_text} "
        f"[{params['must_show_pre_sec']:g}s vorher bis {params['must_show_post_sec']:g}s nachher] (VORLAEUFIG)",
        f"Anker-Rueckkehr ab {params['idle_return_sec']:g}s Flaute, nach {params['idle_grace_sec']:g}s",
    ]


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
    params = analysis.get("director_params") or _director_params(Config())
    metrics = compute_cut_metrics(
        explanations, _total_duration(analysis), min_shot_sec=params["min_shot_sec"],
        must_show_event_count=len(analysis.get("must_show_events") or []),
    )

    lines = [
        "COOP-Multicam-Director - Entscheidungs-Log",
        "=" * 78,
        "Erklaert pro Segment, warum der Director zu diesem Zeitpunkt auf diese",
        "Perspektive geschnitten hat (ausloesende YOLO-Klassen, Wechselgrund,",
        "Score-Vergleich zur naechstbesten Alternative, Ausnahmefaelle wie",
        "Leerlauf/Death-Screen).",
        "",
        "Kennzahlen (R7)",
        "-" * 78,
        *format_cut_metrics(metrics),
        "",
        "Regel-Parameter dieses Laufs",
        "-" * 78,
        *_format_params(params),
        "",
        "=" * 78,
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

    metrics = build_cut_metrics(analysis, game, anchor_video, cfg.coop_death_screen_cooldown_sec)
    for line in format_cut_metrics(metrics):
        print(f"[COOP-Kennzahlen] {line}")

    return {
        "metrics": metrics,
        "output_path": output_path,
        "decision_log_path": decision_log_path,
        "offsets": analysis["offsets"],
        "durations": analysis["durations"],
        "segments": analysis["segments"],
        "segment_count": len(analysis["segments"]),
    }
