"""
COOP-Multicam-Cutter - Action-Signal und Director-Algorithmus
================================================================
Baut aus den YOLO-Erkennungen mehrerer (bereits synchronisierter, siehe
coop_sync.py) Perspektiven ein kontinuierliches, gewichtetes Action-Signal
pro Perspektive und entscheidet per Dynamischer Programmierung (Viterbi),
welche Perspektive zu welchem Zeitpunkt gezeigt wird.

Siehe docs/coop-multicam-cutter-roadmap.md Abschnitt 3 fuer die Begruendung
der einzelnen Mechanismen (Entscheidungen #9-17).

Alle Zeiten in diesem Modul sind GLOBALE Zeiten (Anker-Zeitachse) - die
Umrechnung auf die lokale Zeit jeder Perspektive passiert ausserhalb (siehe
coop_sync.to_local_time), z.B. beim finalen Export.
"""

import bisect
from dataclasses import dataclass

DEFAULT_BIN_SIZE_SEC = 0.25
# Breite des gleitenden Summen-Fensters um jeden Bin fuers Action-Signal.
DEFAULT_SMOOTHING_WINDOW_SEC = 2.0
DEFAULT_DEATH_SCREEN_COOLDOWN_SEC = 3.0
# Weiche, sehr negative Gewichtung (Entscheidung #11) - kein hartes Veto,
# aber in der Praxis dominant genug, dass eine Death-Screen-Perspektive nur
# gezeigt wird, wenn wirklich keine Alternative mit normalem Action-Score da ist.
DEFAULT_DEATH_SCREEN_PENALTY = 1000.0
# Kleiner konstanter Bonus auf den Anker-Score in jedem Bin - sorgt fuer das
# gewuenschte Idle/Flaute-Verhalten (Entscheidung #10), OHNE dass bei jedem
# Gleichstand haektisch zum Anker zurueckgesprungen wird (das uebernimmt
# zusammen mit switch_penalty die DP von selbst).
DEFAULT_ANCHOR_IDLE_BONUS = 0.01
DEFAULT_SWITCH_PENALTY = 5.0

NEG_INF = float("-inf")


@dataclass
class PerspectiveTimeline:
    """Eingabedaten einer einzelnen Perspektive fuer den Director - bereits
    auf die globale (Anker-)Zeitachse umgerechnet."""
    video_path: str
    detections: dict  # {globaler Zeitstempel (float): {Klassennamen}}
    availability_start: float  # erster global gueltiger Zeitpunkt (Aufnahme-Start)
    availability_end: float    # letzter global gueltiger Zeitpunkt (Aufnahme-Ende)


def generate_bin_times(start: float, end: float, bin_size_sec: float = DEFAULT_BIN_SIZE_SEC) -> list:
    """Erzeugt die diskreten Zeit-Bins [start, end] in Schritten von bin_size_sec."""
    if end <= start or bin_size_sec <= 0:
        return []
    n_bins = int((end - start) / bin_size_sec) + 1
    return [start + i * bin_size_sec for i in range(n_bins)]


def build_action_score(
    timeline: PerspectiveTimeline,
    event_weights: dict,
    death_screen_class: str | None,
    bin_times: list,
    smoothing_window_sec: float = DEFAULT_SMOOTHING_WINDOW_SEC,
    death_screen_cooldown_sec: float = DEFAULT_DEATH_SCREEN_COOLDOWN_SEC,
    death_screen_penalty: float = DEFAULT_DEATH_SCREEN_PENALTY,
) -> tuple:
    """Baut (scores, available) fuer EINE Perspektive, je ein Wert pro Eintrag
    in bin_times.

    scores[i]:     gewichtetes Action-Signal im Bin bin_times[i]. Pro
                   Erkennungs-Zeitpunkt zaehlt das MAXIMUM der Gewichte der
                   dort gleichzeitig aktiven Klassen (Entscheidung #17,
                   ein Moment ist kein Moment doppelt wertvoller nur weil
                   mehrere Klassen gleichzeitig feuern); ueber die Zeit wird
                   innerhalb eines gleitenden Fensters SUMMIERT (ersetzt die
                   vorherige separate Cluster-Groessen-Bonus-Formel - ein
                   dichtes Cluster mehrerer Events stapelt sich von selbst
                   zu einem hoeheren Score).
                   Ist death_screen_class in einem Bin (zustandsbasiert,
                   siehe unten) aktiv, wird eine sehr grosse, aber ENDLICHE
                   Strafe abgezogen (weiche Sperre, Entscheidung #11).
    available[i]:  False ausserhalb von [availability_start, availability_end]
                   dieser Perspektive (harte Sperre - hier existiert schlicht
                   keine Aufnahme). Death-Screen macht eine Perspektive NICHT
                   "unavailable" - nur sehr unattraktiv.
    """
    half_window = smoothing_window_sec / 2.0

    point_times = []
    point_values = []
    death_screen_times = []

    for t in sorted(timeline.detections.keys()):
        classes = timeline.detections[t]
        if death_screen_class and death_screen_class in classes:
            death_screen_times.append(t)
        relevant_weights = [
            event_weights.get(c, 0.0) for c in classes if c != death_screen_class
        ]
        point_times.append(t)
        point_values.append(max(relevant_weights) if relevant_weights else 0.0)

    # Praefixsummen fuer schnelle Fenster-Summen (O(log n) pro Bin statt O(n)).
    prefix = [0.0]
    for v in point_values:
        prefix.append(prefix[-1] + v)

    def window_sum(lo_t: float, hi_t: float) -> float:
        left = bisect.bisect_left(point_times, lo_t)
        right = bisect.bisect_right(point_times, hi_t)
        return prefix[right] - prefix[left]

    scores = []
    available = []
    for bt in bin_times:
        s = window_sum(bt - half_window, bt + half_window)

        # Zustandsbasierte Death-Screen-Sperre: solange die letzte Erkennung
        # <= death_screen_cooldown_sec zurueckliegt, bleibt die Strafe aktiv.
        ds_pos = bisect.bisect_right(death_screen_times, bt) - 1
        if ds_pos >= 0 and (bt - death_screen_times[ds_pos]) <= death_screen_cooldown_sec:
            s -= death_screen_penalty

        scores.append(s)
        available.append(timeline.availability_start <= bt <= timeline.availability_end)

    return scores, available


def run_director(
    perspective_ids: list,
    scores: dict,
    available: dict,
    switch_penalty: float = DEFAULT_SWITCH_PENALTY,
    anchor_id: str | None = None,
    anchor_idle_bonus: float = DEFAULT_ANCHOR_IDLE_BONUS,
) -> list:
    """Waehlt per Viterbi/DP fuer jeden Zeit-Bin die zu zeigende Perspektive.

    Maximiert Σ_t score[p(t)][t] - switch_penalty * Anzahl(Wechsel).

    perspective_ids: Reihenfolge der Perspektiven, Index 0 (bzw. anchor_id)
                      ist die Anker-Perspektive.
    scores/available: {perspective_id: [Wert pro Bin]}, gleiche Laenge fuer
                       alle Perspektiven.

    Gibt eine Liste von perspective_id zurueck, eine pro Bin.
    """
    if not perspective_ids:
        return []

    anchor_id = anchor_id if anchor_id is not None else perspective_ids[0]
    anchor_idx = perspective_ids.index(anchor_id)
    n_p = len(perspective_ids)
    n_bins = len(scores[perspective_ids[0]])

    if n_bins == 0:
        return []

    # Anker-Idle-Bonus + harte Verfuegbarkeits-Sperre vorab einrechnen.
    eff_scores = []
    for i, pid in enumerate(perspective_ids):
        row = []
        for t in range(n_bins):
            if not available[pid][t]:
                row.append(NEG_INF)
                continue
            v = scores[pid][t]
            if i == anchor_idx:
                v += anchor_idle_bonus
            row.append(v)
        eff_scores.append(row)

    dp = [[NEG_INF] * n_bins for _ in range(n_p)]
    back = [[anchor_idx] * n_bins for _ in range(n_p)]

    for i in range(n_p):
        dp[i][0] = eff_scores[i][0]

    for t in range(1, n_bins):
        for i in range(n_p):
            if eff_scores[i][t] == NEG_INF:
                continue

            # Default: auf derselben Perspektive bleiben (kein Wechsel-Malus).
            best_prev = i
            best_val = dp[i][t - 1]

            for j in range(n_p):
                if j == i or dp[j][t - 1] == NEG_INF:
                    continue
                val = dp[j][t - 1] - switch_penalty
                is_better = val > best_val
                # Deterministischer Tie-Breaker bei echtem numerischem
                # Gleichstand (Entscheidung #10, zweiter Fall): Anker bevorzugen.
                is_tie_prefer_anchor = (
                    val == best_val and j == anchor_idx and best_prev != anchor_idx
                )
                if is_better or is_tie_prefer_anchor:
                    best_val, best_prev = val, j

            dp[i][t] = best_val + eff_scores[i][t] if best_val != NEG_INF else NEG_INF
            back[i][t] = best_prev

    # Backtracking, Start beim besten Endzustand (Tie-Break: Anker bevorzugen).
    last_col = [dp[i][n_bins - 1] for i in range(n_p)]
    best_last = max(last_col)
    candidates = [i for i, v in enumerate(last_col) if v == best_last]
    current = anchor_idx if anchor_idx in candidates else candidates[0]

    path_idx = [anchor_idx] * n_bins
    path_idx[n_bins - 1] = current
    for t in range(n_bins - 1, 0, -1):
        current = back[current][t]
        path_idx[t - 1] = current

    return [perspective_ids[i] for i in path_idx]


def extract_segments(bin_times: list, chosen_path: list) -> list:
    """Fasst die pro-Bin-Entscheidung des Directors zu zusammenhaengenden
    Segmenten zusammen: [{"perspective": str, "start": float, "end": float}].
    Zeiten sind weiterhin auf der GLOBALEN Zeitachse - Umrechnung auf die
    lokale Zeit jeder Perspektive passiert separat (coop_sync.to_local_time)."""
    if not chosen_path:
        return []

    bin_size = bin_times[1] - bin_times[0] if len(bin_times) > 1 else 0.0

    segments = []
    seg_start_idx = 0
    for i in range(1, len(chosen_path) + 1):
        if i == len(chosen_path) or chosen_path[i] != chosen_path[seg_start_idx]:
            segments.append({
                "perspective": chosen_path[seg_start_idx],
                "start": bin_times[seg_start_idx],
                "end": bin_times[i - 1] + bin_size,
            })
            seg_start_idx = i

    return segments


def explain_segments(
    segments: list,
    bin_times: list,
    scores: dict,
    available: dict,
    detections_by_video: dict,
    event_weights: dict,
    death_screen_class: str | None,
    death_screen_cooldown_sec: float,
    anchor_id: str,
    idle_score_threshold: float = 1e-9,
) -> list:
    """Baut fuer jedes Segment eine strukturierte Begruendung, WARUM der
    Director an dieser Stelle auf diese Perspektive geschnitten hat -
    Grundlage fuer das Entscheidungs-Log neben dem FCPXML-Export.

    segments: Segmente auf der GLOBALEN Zeitachse (mind. "perspective",
              "global_start", "global_end" - direkt aus
              coop_multicam.analyze_coop_match()["segments"] verwendbar).
    detections_by_video: {perspective_id: {globaler Zeitstempel: {Klassen}}}.

    Gibt pro Segment ein dict zurueck:
      {
        "index", "perspective", "global_start", "global_end",
        "peak_score":            hoechster Action-Score der gezeigten Perspektive im Segment,
        "is_idle":                kein nennenswerter Score im ganzen Segment,
        "is_anchor_default":      is_idle UND es ist die Anker-Perspektive,
        "triggering_classes":     [{"class", "weight", "count"}, ...] - gewichtete
                                   Klassen, die im Segment auf der gezeigten
                                   Perspektive erkannt wurden (absteigend nach Gewicht),
        "runner_up":              {"perspective", "score"} | None - beste verfuegbare
                                   Alternative am Segment-Start,
        "death_screen_on_chosen": Death-Screen war WAEHREND dieses Segments auf der
                                   gezeigten Perspektive aktiv (trotzdem gezeigt,
                                   weiche Abwertung statt hartem Veto),
        "unavailable_elsewhere":  [perspective_id, ...] - andere Perspektiven, die
                                   waehrend dieses Segments (teilweise) nicht
                                   verfuegbar waren,
        "death_screen_elsewhere": [perspective_id, ...] - andere Perspektiven mit
                                   aktivem Death-Screen waehrend dieses Segments,
      }
    """
    perspective_ids = list(scores.keys())
    explanations = []

    for idx, seg in enumerate(segments):
        chosen = seg["perspective"]
        g_start, g_end = seg["global_start"], seg["global_end"]

        start_idx = bisect.bisect_left(bin_times, g_start)
        end_idx = max(bisect.bisect_left(bin_times, g_end), start_idx + 1)

        chosen_scores = scores[chosen][start_idx:end_idx]
        peak_score = max(chosen_scores) if chosen_scores else 0.0
        is_idle = peak_score <= idle_score_threshold
        is_anchor_default = is_idle and chosen == anchor_id

        # Ausloesende Klassen: alle gewichteten (!= Death-Screen-Klasse, Gewicht != 0)
        # Erkennungen auf der gezeigten Perspektive innerhalb des Segment-Zeitraums.
        class_counts = {}
        for t, classes in detections_by_video.get(chosen, {}).items():
            if not (g_start <= t < g_end):
                continue
            for c in classes:
                if c == death_screen_class:
                    continue
                weight = event_weights.get(c, 0.0)
                if not weight:
                    continue
                entry = class_counts.setdefault(c, {"class": c, "weight": weight, "count": 0})
                entry["count"] += 1
        triggering_classes = sorted(class_counts.values(), key=lambda e: (-abs(e["weight"]), -e["count"]))

        # Death-Screen waehrend des eigenen Segments: weiche Abwertung, aber trotzdem
        # gezeigt (keine bessere Alternative) - inkl. Cooldown-Nachlauf (Entscheidung #12).
        death_screen_on_chosen = False
        if death_screen_class:
            for t, classes in detections_by_video.get(chosen, {}).items():
                if death_screen_class in classes and (g_start - death_screen_cooldown_sec) <= t < g_end:
                    death_screen_on_chosen = True
                    break

        # Beste verfuegbare Alternative am Segment-Start (fuer den Score-Vergleich im Log).
        runner_up = None
        best_score = None
        for p in perspective_ids:
            if p == chosen:
                continue
            if start_idx >= len(available.get(p, [])) or not available[p][start_idx]:
                continue
            s = scores[p][start_idx]
            if best_score is None or s > best_score:
                best_score, runner_up = s, p
        runner_up_info = {"perspective": runner_up, "score": best_score} if runner_up is not None else None

        unavailable_elsewhere = []
        death_screen_elsewhere = []
        for p in perspective_ids:
            if p == chosen:
                continue
            if not all(available.get(p, [])[start_idx:end_idx]):
                unavailable_elsewhere.append(p)
            if death_screen_class:
                for t, classes in detections_by_video.get(p, {}).items():
                    if death_screen_class in classes and (g_start - death_screen_cooldown_sec) <= t < g_end:
                        death_screen_elsewhere.append(p)
                        break

        explanations.append({
            "index": idx,
            "perspective": chosen,
            "global_start": g_start,
            "global_end": g_end,
            "peak_score": peak_score,
            "is_idle": is_idle,
            "is_anchor_default": is_anchor_default,
            "triggering_classes": triggering_classes,
            "runner_up": runner_up_info,
            "death_screen_on_chosen": death_screen_on_chosen,
            "unavailable_elsewhere": unavailable_elsewhere,
            "death_screen_elsewhere": death_screen_elsewhere,
        })

    return explanations
