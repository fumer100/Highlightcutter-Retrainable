"""
COOP-Multicam-Cutter - Action-Signal und Director-Algorithmus (Regelwerk v2)
==============================================================================
Baut aus den YOLO-Erkennungen mehrerer (bereits synchronisierter, siehe
coop_sync.py) Perspektiven ein gewichtetes Action-Signal pro Perspektive und
entscheidet per Dynamischer Programmierung (Viterbi), welche Perspektive zu
welchem Zeitpunkt gezeigt wird.

Regelwerk v2 (siehe docs/coop-multicam-cutter-roadmap.md, Abschnitt 3 und
Entscheidungen #26-#32):

  R1  Ereignisse statt Einzelbilder: aufeinanderfolgende Erkennungen derselben
      Klasse (Luecke <= merge_gap) sind EIN Ereignis (Zeitpunkt = erste
      Erkennung). Starten mehrere Klassen innerhalb von merge_gap, ist das EIN
      Moment mit dem hoechsten Gewicht (Entscheidung #17). Damit ist der Wert
      unabhaengig von fps/Abtastrate/Anzeigedauer eines HUD-Symbols.
  R2  Wertverlauf: ein Moment mit Gewicht w zaehlt konstant w im Bereich
      [Zeitpunkt - Vorlauf, Zeitpunkt + Nachlauf]. Vorlauf nur fuer hoch
      bewertete Momente (w >= high_event_threshold), Nachlauf fuer alle.
      Ueberlappende Momente derselben Perspektive werden addiert.
      Death-Screen unveraendert (Entscheidung #11/#12).
  R3  Wechselkosten in Punkt-Sekunden (Wert x Dauer), unabhaengig von der Bin-Groesse.
  R4  Mindestdauer pro Einstellung: in den ersten min_shot_sec darf nur zu q
      gewechselt werden, wenn Wert(q) im aktuellen Moment >= STARTWERT der
      laufenden Einstellung (Wert der aktuellen Perspektive im ersten
      Zeitschritt dieser Einstellung).
  R5  Pflicht-Ereignisse: hoch bewertete Momente MUESSEN im Bereich
      [Zeitpunkt - 2s, Zeitpunkt + 1s] gezeigt werden (hat Vorrang vor R4/R6).
      Konfliktregeln siehe find_must_show().
  R6  Rueckkehr zum Anker: Flaute (alle verfuegbaren Perspektiven Wert <= 0)
      von mindestens idle_return_sec -> nach idle_grace_sec fest auf den Anker.
      Vor der ersten Action (Flaute ab Match-Beginn) sofort auf den Anker.
  R7  Kennzahlen zum Schnittrhythmus: compute_cut_metrics().

Vorrang bei Konflikten: Verfuegbarkeit (hart) > R5 > R6 > R4 > R3-Optimierung.

Alle Zeiten in diesem Modul sind GLOBALE Zeiten (Anker-Zeitachse) - die
Umrechnung auf die lokale Zeit jeder Perspektive passiert ausserhalb (siehe
coop_sync.to_local_time), z.B. beim finalen Export.
"""

import bisect
import math
import statistics
from dataclasses import dataclass

DEFAULT_BIN_SIZE_SEC = 0.25

# R1 - Erkennungen derselben Klasse mit hoechstens dieser Luecke = EIN Ereignis;
# Klassen, deren Ereignisse innerhalb dieser Spanne starten = EIN Moment.
DEFAULT_EVENT_MERGE_GAP_SEC = 0.5

# R2 - ab diesem Gewicht gilt ein Moment als "hoch bewertet" (Vorlauf + Pflicht-Ereignis R5).
# In der WebUI pro Export-Lauf per Regler verschiebbar (zum Ausprobieren).
DEFAULT_HIGH_EVENT_THRESHOLD = 7.0
DEFAULT_HIGH_EVENT_PRE_ROLL_SEC = 2.0
DEFAULT_EVENT_POST_ROLL_SEC = 2.0
DEFAULT_DEATH_SCREEN_COOLDOWN_SEC = 3.0
# Weiche, sehr negative Gewichtung (Entscheidung #11) - kein hartes Veto.
DEFAULT_DEATH_SCREEN_PENALTY = 1000.0

# R3 - Kosten eines Perspektivwechsels in Punkt-Sekunden (Wert x Dauer).
# Ein Kill (9) mit 4s Wirkung = 36 -> lohnt; ein Hitmarker (1) mit 2s = 2 -> lohnt nicht.
DEFAULT_SWITCH_PENALTY = 10.0

# R4 - Mindestdauer einer Einstellung (vorzeitiger Wechsel nur per Startwert-Regel).
DEFAULT_MIN_SHOT_SEC = 4.0

# R5 - Pflicht-Ereignisse.
# >>> ENTSCHEIDUNG-R5b (VORLAEUFIG, muss noch ausprobiert/ueberdacht werden) <<<
# "all":    JEDES hoch bewertete Ereignis ist Pflicht, auch wenn es allein steht (Option b).
# "chains": nur Ereignisse in Ketten ueber >= 2 Perspektiven mit <= chain_gap_sec
#           Abstand sind Pflicht (Option a). Umschalten: Config.coop_must_show_mode.
MUST_SHOW_MODE_ALL = "all"
MUST_SHOW_MODE_CHAINS = "chains"
DEFAULT_MUST_SHOW_MODE = MUST_SHOW_MODE_ALL  # ENTSCHEIDUNG-R5b (VORLAEUFIG)
DEFAULT_CHAIN_GAP_SEC = 5.0  # nur fuer MUST_SHOW_MODE_CHAINS relevant
DEFAULT_MUST_SHOW_PRE_SEC = 2.0
DEFAULT_MUST_SHOW_POST_SEC = 1.0
# Zwei Pflicht-Ereignisse auf VERSCHIEDENEN Perspektiven mit weniger Abstand
# lassen sich nicht beide sinnvoll zeigen -> nur das hoeher gewichtete ist
# Pflicht (Gleichstand: das fruehere). 1.5s = 1s Nachlauf des frueheren +
# mindestens 0.5s Vorlauf des spaeteren.
DEFAULT_MUST_SHOW_CONFLICT_GAP_SEC = 1.5

# R6 - Rueckkehr zum Anker nach einer Flaute.
DEFAULT_IDLE_RETURN_SEC = 8.0
DEFAULT_IDLE_GRACE_SEC = 2.0

# Wechselgruende (explain_segments / Entscheidungs-Log / Kennzahlen).
REASON_START = "start"
REASON_MUST_SHOW = "must_show"
REASON_ANCHOR_RETURN = "anchor_return"
REASON_PREVIOUS_UNAVAILABLE = "previous_unavailable"
REASON_EARLY_SWITCH = "early_switch"
REASON_REGULAR = "regular"

NEG_INF = float("-inf")
_EPS = 1e-9


@dataclass
class PerspectiveTimeline:
    """Eingabedaten einer einzelnen Perspektive fuer den Director - bereits
    auf die globale (Anker-)Zeitachse umgerechnet."""
    video_path: str
    detections: dict  # {globaler Zeitstempel (float): {Klassennamen}}
    availability_start: float  # erster global gueltiger Zeitpunkt (Aufnahme-Start)
    availability_end: float    # letzter global gueltiger Zeitpunkt (Aufnahme-Ende)


@dataclass(frozen=True)
class ClassEvent:
    """R1: ein Ereignis EINER Klasse (zusammengefasste Erkennungs-Serie)."""
    time: float   # erste Erkennung der Serie
    cls: str
    weight: float


@dataclass(frozen=True)
class Moment:
    """R1: alle Klassen-Ereignisse, die innerhalb von merge_gap starten -
    zaehlt mit dem HOECHSTEN Gewicht (Entscheidung #17)."""
    time: float
    weight: float
    classes: tuple


def generate_bin_times(start: float, end: float, bin_size_sec: float = DEFAULT_BIN_SIZE_SEC) -> list:
    """Erzeugt die diskreten Zeit-Bins [start, end] in Schritten von bin_size_sec."""
    if end <= start or bin_size_sec <= 0:
        return []
    n_bins = int((end - start) / bin_size_sec) + 1
    return [start + i * bin_size_sec for i in range(n_bins)]


def _bin_size(bin_times: list) -> float:
    return bin_times[1] - bin_times[0] if len(bin_times) > 1 else DEFAULT_BIN_SIZE_SEC


def _bin_range(bin_times: list, bin_size: float, start: float, end: float) -> tuple:
    """Indizes [i, j) aller Bins [bt, bt + bin_size), die [start, end) ueberlappen."""
    i = bisect.bisect_right(bin_times, start - bin_size + _EPS)
    j = bisect.bisect_left(bin_times, end - _EPS)
    return i, max(i, j)


def is_high_event(weight: float, high_event_threshold: float) -> bool:
    """R2/R5: 'hoch bewertet' = Gewicht >= Schwelle (Standard 7)."""
    return weight >= high_event_threshold


def influence_window(time: float, weight: float,
                     high_event_threshold: float = DEFAULT_HIGH_EVENT_THRESHOLD,
                     high_event_pre_roll_sec: float = DEFAULT_HIGH_EVENT_PRE_ROLL_SEC,
                     post_roll_sec: float = DEFAULT_EVENT_POST_ROLL_SEC) -> tuple:
    """R2: Zeitraum [start, end), in dem ein Moment/Ereignis den Wert seiner Perspektive erhoeht."""
    pre = high_event_pre_roll_sec if is_high_event(weight, high_event_threshold) else 0.0
    return time - pre, time + post_roll_sec


def extract_class_events(detections: dict, event_weights: dict, death_screen_class: str | None,
                         merge_gap_sec: float = DEFAULT_EVENT_MERGE_GAP_SEC) -> list:
    """R1: fasst Erkennungen pro Klasse zu Ereignissen zusammen.

    Nur gewichtete Klassen (Gewicht != 0, nicht die Death-Screen-Klasse) zaehlen.
    Eine neue Erkennung derselben Klasse beginnt ein NEUES Ereignis, wenn sie
    mehr als merge_gap_sec nach der vorherigen Erkennung dieser Klasse liegt.
    """
    times_by_class = {}
    for t in sorted(detections.keys()):
        for c in detections[t]:
            if c == death_screen_class or not event_weights.get(c, 0.0):
                continue
            times_by_class.setdefault(c, []).append(t)

    events = []
    for c, times in times_by_class.items():
        weight = float(event_weights[c])
        last_t = None
        for t in times:
            if last_t is None or t - last_t > merge_gap_sec + _EPS:
                events.append(ClassEvent(time=t, cls=c, weight=weight))
            last_t = t

    events.sort(key=lambda e: (e.time, -e.weight, e.cls))
    return events


def extract_moments(detections: dict, event_weights: dict, death_screen_class: str | None,
                    merge_gap_sec: float = DEFAULT_EVENT_MERGE_GAP_SEC) -> list:
    """R1: fasst Klassen-Ereignisse, die innerhalb von merge_gap_sec nach dem
    ersten Ereignis starten, zu EINEM Moment zusammen (Gewicht = Maximum)."""
    moments = []
    group = []
    for e in extract_class_events(detections, event_weights, death_screen_class, merge_gap_sec):
        if group and e.time - group[0].time <= merge_gap_sec + _EPS:
            group.append(e)
            continue
        if group:
            moments.append(_group_to_moment(group))
        group = [e]
    if group:
        moments.append(_group_to_moment(group))
    return moments


def _group_to_moment(group: list) -> Moment:
    return Moment(
        time=group[0].time,
        weight=max(e.weight for e in group),
        classes=tuple(sorted({e.cls for e in group})),
    )


def build_action_score(
    timeline: PerspectiveTimeline,
    event_weights: dict,
    death_screen_class: str | None,
    bin_times: list,
    merge_gap_sec: float = DEFAULT_EVENT_MERGE_GAP_SEC,
    high_event_threshold: float = DEFAULT_HIGH_EVENT_THRESHOLD,
    high_event_pre_roll_sec: float = DEFAULT_HIGH_EVENT_PRE_ROLL_SEC,
    post_roll_sec: float = DEFAULT_EVENT_POST_ROLL_SEC,
    death_screen_cooldown_sec: float = DEFAULT_DEATH_SCREEN_COOLDOWN_SEC,
    death_screen_penalty: float = DEFAULT_DEATH_SCREEN_PENALTY,
) -> tuple:
    """Baut (scores, available) fuer EINE Perspektive, je ein Wert pro Eintrag
    in bin_times.

    scores[i]:     Summe der Gewichte aller Momente (R1), deren Wirkungsbereich
                   (R2, influence_window) den Bin bin_times[i] ueberlappt.
                   Ist death_screen_class in einem Bin (zustandsbasiert) aktiv,
                   wird eine sehr grosse, aber ENDLICHE Strafe abgezogen
                   (weiche Sperre, Entscheidung #11/#12).
    available[i]:  False ausserhalb von [availability_start, availability_end]
                   dieser Perspektive (harte Sperre - hier existiert keine Aufnahme).
    """
    n_bins = len(bin_times)
    bin_size = _bin_size(bin_times)
    scores = [0.0] * n_bins

    for m in extract_moments(timeline.detections, event_weights, death_screen_class, merge_gap_sec):
        start, end = influence_window(m.time, m.weight, high_event_threshold,
                                      high_event_pre_roll_sec, post_roll_sec)
        i, j = _bin_range(bin_times, bin_size, start, end)
        for b in range(i, j):
            scores[b] += m.weight

    death_screen_times = sorted(
        t for t, classes in timeline.detections.items()
        if death_screen_class and death_screen_class in classes
    )

    available = []
    for b, bt in enumerate(bin_times):
        # Zustandsbasierte Death-Screen-Sperre: solange die letzte Erkennung
        # <= death_screen_cooldown_sec zurueckliegt, bleibt die Strafe aktiv.
        ds_pos = bisect.bisect_right(death_screen_times, bt) - 1
        if ds_pos >= 0 and (bt - death_screen_times[ds_pos]) <= death_screen_cooldown_sec:
            scores[b] -= death_screen_penalty
        available.append(timeline.availability_start <= bt <= timeline.availability_end)

    return scores, available


def _filter_chains(high: list, chain_gap_sec: float) -> list:
    """Option (a) von R5: nur Ketten (aufeinanderfolgende hohe Momente mit
    <= chain_gap_sec Abstand) ueber mindestens 2 verschiedene Perspektiven."""
    result = []
    group = []
    for item in high:
        if group and item[0] - group[-1][0] > chain_gap_sec + _EPS:
            if len({g[1] for g in group}) >= 2:
                result.extend(group)
            group = []
        group.append(item)
    if group and len({g[1] for g in group}) >= 2:
        result.extend(group)
    return result


def find_must_show(
    perspective_ids: list,
    moments_by_perspective: dict,
    available: dict,
    bin_times: list,
    high_event_threshold: float = DEFAULT_HIGH_EVENT_THRESHOLD,
    mode: str = DEFAULT_MUST_SHOW_MODE,
    chain_gap_sec: float = DEFAULT_CHAIN_GAP_SEC,
    pre_sec: float = DEFAULT_MUST_SHOW_PRE_SEC,
    post_sec: float = DEFAULT_MUST_SHOW_POST_SEC,
    conflict_gap_sec: float = DEFAULT_MUST_SHOW_CONFLICT_GAP_SEC,
) -> tuple:
    """R5: bestimmt, welche Perspektive in welchem Bin gezeigt werden MUSS.

    Gibt (forced, events) zurueck:
      forced: [perspective_id | None] pro Bin.
      events: [{"perspective", "time", "weight", "classes", "start", "end"}] -
              die tatsaechlich erzwungenen Pflicht-Ereignisse (nach Konfliktloesung).

    Regeln:
      - Kandidaten: Momente mit Gewicht >= high_event_threshold.
        >>> ENTSCHEIDUNG-R5b (VORLAEUFIG): mode="all" -> JEDER Kandidat ist Pflicht.
            mode="chains" -> nur Kandidaten in Ketten ueber >= 2 Perspektiven. <<<
      - Pflicht-Bereich: [Zeitpunkt - pre_sec, Zeitpunkt + post_sec].
      - Zwei Kandidaten auf verschiedenen Perspektiven mit Abstand < conflict_gap_sec:
        nur der hoeher gewichtete bleibt Pflicht, bei Gleichstand der fruehere.
      - Ueberlappende Bereiche verschiedener Perspektiven: der spaetere beginnt bei
        max(spaeterer Zeitpunkt - pre_sec, frueherer Zeitpunkt + post_sec) - das
        fruehere Ereignis bleibt also bis 1s nach seinem Zeitpunkt sichtbar, der
        Vorlauf des spaeteren schrumpft entsprechend.
    """
    n_bins = len(bin_times)
    forced = [None] * n_bins
    if n_bins == 0:
        return forced, []
    if mode not in (MUST_SHOW_MODE_ALL, MUST_SHOW_MODE_CHAINS):
        raise ValueError(f"Unbekannter Pflicht-Ereignis-Modus: {mode!r} (erlaubt: 'all', 'chains').")

    bin_size = _bin_size(bin_times)
    order = {pid: k for k, pid in enumerate(perspective_ids)}

    high = [
        (m.time, pid, m)
        for pid in perspective_ids
        for m in moments_by_perspective.get(pid, [])
        if is_high_event(m.weight, high_event_threshold)
    ]
    high.sort(key=lambda x: (x[0], order[x[1]]))

    # ENTSCHEIDUNG-R5b (VORLAEUFIG): Standard ist "all" (Option b).
    if mode == MUST_SHOW_MODE_CHAINS:
        high = _filter_chains(high, chain_gap_sec)

    kept = []
    for item in high:
        t, pid, m = item
        dropped = False
        while kept and kept[-1][1] != pid and t - kept[-1][0] < conflict_gap_sec - _EPS:
            if m.weight > kept[-1][2].weight:
                kept.pop()
            else:
                dropped = True
                break
        if not dropped:
            kept.append(item)

    events = []
    last_time_by_pid = {}
    for t, pid, m in kept:
        start = t - pre_sec
        protect = [lt + post_sec for q, lt in last_time_by_pid.items() if q != pid]
        if protect:
            start = max(start, max(protect))
        end = t + post_sec
        i, j = _bin_range(bin_times, bin_size, start, end)
        for b in range(i, j):
            if available[pid][b]:
                forced[b] = pid  # spaeter gemalte Ereignisse ueberschreiben fruehere
        last_time_by_pid[pid] = t
        events.append({
            "perspective": pid, "time": t, "weight": m.weight, "classes": list(m.classes),
            "start": start, "end": end,
        })

    return forced, events


def find_anchor_return(
    perspective_ids: list,
    scores: dict,
    available: dict,
    bin_times: list,
    anchor_id: str,
    idle_return_sec: float = DEFAULT_IDLE_RETURN_SEC,
    grace_sec: float = DEFAULT_IDLE_GRACE_SEC,
) -> tuple:
    """R6: Rueckkehr zum Anker in Flauten.

    Flaute-Bin: alle in diesem Bin verfuegbaren Perspektiven haben Wert <= 0
    (Death-Screen-Abwertung zaehlt also ebenfalls als Flaute).

    - Flaute ab Match-Beginn (vor der ersten Action): sofort Anker (Start-Default).
    - Sonst: Flaute von mindestens idle_return_sec -> ab Flaute-Beginn + grace_sec
      bis Flaute-Ende fest der Anker. Kuerzere Flauten: keine Vorgabe.

    Gibt (forced, regions) zurueck: forced = [anchor_id | None] pro Bin,
    regions = [{"start", "end", "forced_from"}] der Flauten mit Anker-Rueckkehr.
    """
    n_bins = len(bin_times)
    forced = [None] * n_bins
    regions = []
    if n_bins == 0:
        return forced, regions

    bin_size = _bin_size(bin_times)
    grace_bins = max(0, int(math.ceil(grace_sec / bin_size - _EPS)))

    idle = [
        all(scores[p][b] <= 0 for p in perspective_ids if available[p][b])
        for b in range(n_bins)
    ]

    b = 0
    while b < n_bins:
        if not idle[b]:
            b += 1
            continue
        run_start = b
        while b < n_bins and idle[b]:
            b += 1
        run_end = b  # exklusiv
        run_len_sec = (run_end - run_start) * bin_size
        if run_start == 0:
            from_idx = 0
        elif run_len_sec >= idle_return_sec - _EPS:
            from_idx = run_start + grace_bins
        else:
            continue
        if from_idx >= run_end:
            continue
        for k in range(from_idx, run_end):
            if available[anchor_id][k]:
                forced[k] = anchor_id
        regions.append({
            "start": bin_times[run_start],
            "end": bin_times[run_end - 1] + bin_size,
            "forced_from": bin_times[from_idx],
        })

    return forced, regions


def combine_forced(must_show_forced: list, anchor_forced: list) -> list:
    """Vorrang R5 (Pflicht-Ereignis) vor R6 (Anker-Rueckkehr)."""
    return [m if m is not None else a for m, a in zip(must_show_forced, anchor_forced)]


def run_director(
    perspective_ids: list,
    scores: dict,
    available: dict,
    switch_penalty: float = DEFAULT_SWITCH_PENALTY,
    anchor_id: str | None = None,
    bin_size_sec: float = DEFAULT_BIN_SIZE_SEC,
    min_shot_sec: float = DEFAULT_MIN_SHOT_SEC,
    forced: list | None = None,
) -> list:
    """Waehlt per Viterbi/DP fuer jeden Zeit-Bin die zu zeigende Perspektive.

    Maximiert Σ_t score[p(t)][t] * bin_size_sec - switch_penalty * Anzahl(Wechsel)
    (R3: Punkt-Sekunden) unter den Nebenbedingungen:
      - Verfuegbarkeit (hart): nicht verfuegbare Perspektiven nie waehlen.
      - forced[t] (R5/R6): ist gesetzt, MUSS diese Perspektive gezeigt werden;
        ein solcher Wechsel ist auch waehrend der Mindestdauer erlaubt.
      - R4: laeuft die aktuelle Einstellung noch keine min_shot_sec, ist ein
        Wechsel zu q nur erlaubt, wenn scores[q][t] >= Startwert der laufenden
        Einstellung (scores der aktuellen Perspektive in ihrem ersten Bin) -
        oder wenn die aktuelle Perspektive in t nicht weiterlaufen kann.

    Zustand der DP: (Perspektive, Dauer der laufenden Einstellung in Bins,
    gekappt bei der Mindestdauer) - der Startwert ergibt sich daraus direkt.

    Tie-Breaks: Bleiben vor Wechseln; bei gleichwertigen Wechsel-Quellen und
    gleichwertigen Endzustaenden wird der Anker bevorzugt.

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

    lock_bins = max(1, int(math.ceil(min_shot_sec / bin_size_sec - _EPS)))  # L
    raw = [scores[pid] for pid in perspective_ids]

    eff = []
    for i, pid in enumerate(perspective_ids):
        row = []
        for t in range(n_bins):
            if not available[pid][t] or (forced is not None and forced[t] is not None and forced[t] != pid):
                row.append(NEG_INF)
            else:
                row.append(raw[i][t] * bin_size_sec)
        eff.append(row)

    # dp[i][d]: bester Pfadwert mit Perspektive i, laufende Einstellung d+1 Bins lang
    # (d = lock_bins-1 heisst ">= Mindestdauer").
    dp = [[NEG_INF] * lock_bins for _ in range(n_p)]
    for i in range(n_p):
        dp[i][0] = eff[i][0]
    backs = [None]

    def column(t: int, ignore_lock: bool):
        new = [[NEG_INF] * lock_bins for _ in range(n_p)]
        bk = [[-1] * lock_bins for _ in range(n_p)]
        is_forced = forced is not None and forced[t] is not None
        for i in range(n_p):
            e = eff[i][t]
            if e == NEG_INF:
                continue
            # Bleiben (kein Wechsel).
            for d_new in range(lock_bins):
                best, bp = NEG_INF, -1
                for d_old in ((d_new - 1,) if d_new >= 1 else ()) + ((lock_bins - 1,) if d_new == lock_bins - 1 else ()):
                    v = dp[i][d_old]
                    if v > best:
                        best, bp = v, i * lock_bins + d_old
                if best > NEG_INF:
                    new[i][d_new] = best + e
                    bk[i][d_new] = bp
            # Wechseln zu i (neue Einstellung, Dauer 1 Bin).
            best_sw, bp_sw, src_sw = NEG_INF, -1, -1
            for j in range(n_p):
                if j == i:
                    continue
                j_can_continue = eff[j][t] != NEG_INF
                for d_old in range(lock_bins):
                    v = dp[j][d_old]
                    if v == NEG_INF:
                        continue
                    dwell = d_old + 1
                    allowed = (
                        ignore_lock or is_forced or not j_can_continue or dwell >= lock_bins
                        # R4: Wert(neu) >= Startwert der laufenden Einstellung
                        or raw[i][t] >= raw[j][t - dwell]
                    )
                    if not allowed:
                        continue
                    cand = v - switch_penalty
                    if cand > best_sw or (cand == best_sw and j == anchor_idx and src_sw != anchor_idx):
                        best_sw, bp_sw, src_sw = cand, j * lock_bins + d_old, j
            if best_sw > NEG_INF and best_sw + e > new[i][0]:
                new[i][0] = best_sw + e
                bk[i][0] = bp_sw
        return new, bk

    for t in range(1, n_bins):
        new, bk = column(t, ignore_lock=False)
        if all(v == NEG_INF for row in new for v in row):
            # Sicherheitsnetz: sollte nie greifen (Anker ist immer verfuegbar) -
            # lieber Mindestdauer brechen als gar keinen Pfad zu haben.
            new, bk = column(t, ignore_lock=True)
            if all(v == NEG_INF for row in new for v in row):
                raise ValueError(f"Keine Perspektive im Bin {t} verfuegbar.")
        dp = new
        backs.append(bk)

    best_val, best_state = NEG_INF, None
    for i in range(n_p):
        for d in range(lock_bins):
            v = dp[i][d]
            if v > best_val or (v == best_val and v > NEG_INF and i == anchor_idx
                                and best_state is not None and best_state[0] != anchor_idx):
                best_val, best_state = v, (i, d)
    if best_state is None:
        raise ValueError("Keine Perspektive im letzten Bin verfuegbar.")

    path_idx = [anchor_idx] * n_bins
    i, d = best_state
    path_idx[n_bins - 1] = i
    for t in range(n_bins - 1, 0, -1):
        code = backs[t][i][d]
        i, d = divmod(code, lock_bins)
        path_idx[t - 1] = i

    return [perspective_ids[k] for k in path_idx]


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
    merge_gap_sec: float = DEFAULT_EVENT_MERGE_GAP_SEC,
    high_event_threshold: float = DEFAULT_HIGH_EVENT_THRESHOLD,
    high_event_pre_roll_sec: float = DEFAULT_HIGH_EVENT_PRE_ROLL_SEC,
    post_roll_sec: float = DEFAULT_EVENT_POST_ROLL_SEC,
    min_shot_sec: float = DEFAULT_MIN_SHOT_SEC,
    must_show_forced: list | None = None,
    anchor_forced: list | None = None,
    must_show_events: list | None = None,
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
        "peak_score":            hoechster Wert der gezeigten Perspektive im Segment,
        "is_idle":                kein nennenswerter Wert im ganzen Segment,
        "is_anchor_default":      is_idle UND es ist die Anker-Perspektive,
        "triggering_classes":     [{"class", "weight", "count"}, ...] - Klassen-Ereignisse
                                   (R1, nicht Einzelbilder), deren Wirkungsbereich (R2)
                                   das Segment ueberlappt (absteigend nach Gewicht),
        "runner_up":              {"perspective", "score"} | None - beste verfuegbare
                                   Alternative am Segment-Start,
        "switch_reason":          REASON_* - warum an dieser Stelle gewechselt wurde,
        "early_switch":           {"previous", "shot_sec", "new_value", "start_value"} | None
                                   (nur bei REASON_EARLY_SWITCH, R4),
        "must_show_events":       Pflicht-Ereignisse (R5) dieser Perspektive im Segment,
        "death_screen_on_chosen", "unavailable_elsewhere", "death_screen_elsewhere",
      }
    """
    perspective_ids = list(scores.keys())
    explanations = []
    events_by_video = {
        pid: extract_class_events(detections_by_video.get(pid, {}), event_weights,
                                  death_screen_class, merge_gap_sec)
        for pid in perspective_ids
    }

    for idx, seg in enumerate(segments):
        chosen = seg["perspective"]
        g_start, g_end = seg["global_start"], seg["global_end"]

        start_idx = bisect.bisect_left(bin_times, g_start - _EPS)
        end_idx = max(bisect.bisect_left(bin_times, g_end - _EPS), start_idx + 1)

        chosen_scores = scores[chosen][start_idx:end_idx]
        peak_score = max(chosen_scores) if chosen_scores else 0.0
        is_idle = peak_score <= idle_score_threshold
        is_anchor_default = is_idle and chosen == anchor_id

        class_counts = {}
        for e in events_by_video.get(chosen, []):
            w_start, w_end = influence_window(e.time, e.weight, high_event_threshold,
                                              high_event_pre_roll_sec, post_roll_sec)
            if w_start >= g_end or w_end <= g_start:
                continue
            entry = class_counts.setdefault(e.cls, {"class": e.cls, "weight": e.weight, "count": 0})
            entry["count"] += 1
        triggering_classes = sorted(class_counts.values(), key=lambda c: (-abs(c["weight"]), -c["count"]))

        death_screen_on_chosen = False
        if death_screen_class:
            for t, classes in detections_by_video.get(chosen, {}).items():
                if death_screen_class in classes and (g_start - death_screen_cooldown_sec) <= t < g_end:
                    death_screen_on_chosen = True
                    break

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

        # Wechselgrund (R4/R5/R6) - Reihenfolge entspricht dem Vorrang der Regeln.
        early_switch = None
        if idx == 0:
            switch_reason = REASON_START
        elif must_show_forced is not None and start_idx < len(must_show_forced) \
                and must_show_forced[start_idx] == chosen:
            switch_reason = REASON_MUST_SHOW
        elif anchor_forced is not None and start_idx < len(anchor_forced) \
                and anchor_forced[start_idx] == chosen:
            switch_reason = REASON_ANCHOR_RETURN
        else:
            prev = segments[idx - 1]
            prev_pid = prev["perspective"]
            prev_shot_sec = prev["global_end"] - prev["global_start"]
            if start_idx < len(available[prev_pid]) and not available[prev_pid][start_idx]:
                switch_reason = REASON_PREVIOUS_UNAVAILABLE
            elif prev_shot_sec < min_shot_sec - _EPS:
                switch_reason = REASON_EARLY_SWITCH
                prev_start_idx = bisect.bisect_left(bin_times, prev["global_start"] - _EPS)
                early_switch = {
                    "previous": prev_pid,
                    "shot_sec": prev_shot_sec,
                    "new_value": scores[chosen][start_idx],
                    "start_value": scores[prev_pid][prev_start_idx],
                }
            else:
                switch_reason = REASON_REGULAR

        seg_must_show = [
            ev for ev in (must_show_events or [])
            if ev["perspective"] == chosen and g_start - _EPS <= ev["time"] < g_end
        ]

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
            "switch_reason": switch_reason,
            "early_switch": early_switch,
            "must_show_events": seg_must_show,
            "death_screen_on_chosen": death_screen_on_chosen,
            "unavailable_elsewhere": unavailable_elsewhere,
            "death_screen_elsewhere": death_screen_elsewhere,
        })

    return explanations


def compute_cut_metrics(explanations: list, total_duration_sec: float,
                        min_shot_sec: float = DEFAULT_MIN_SHOT_SEC,
                        must_show_event_count: int = 0) -> dict:
    """R7: Kennzahlen zum Schnittrhythmus eines Director-Laufs.

    explanations: Rueckgabe von explain_segments() (braucht Zeiten + switch_reason).
    """
    durations = [e["global_end"] - e["global_start"] for e in explanations]
    n = len(durations)
    switches = max(0, n - 1)
    minutes = total_duration_sec / 60.0 if total_duration_sec > 0 else 0.0
    short = sum(1 for d in durations if d < min_shot_sec - _EPS)

    def count(reason):
        return sum(1 for e in explanations if e.get("switch_reason") == reason)

    return {
        "segment_count": n,
        "switch_count": switches,
        "switches_per_minute": (switches / minutes) if minutes > 0 else 0.0,
        "mean_shot_sec": statistics.fmean(durations) if durations else 0.0,
        "median_shot_sec": statistics.median(durations) if durations else 0.0,
        "min_shot_sec": min(durations) if durations else 0.0,
        "short_shot_count": short,
        "short_shot_share": (short / n) if n else 0.0,
        "min_shot_threshold_sec": min_shot_sec,
        "early_switch_count": count(REASON_EARLY_SWITCH),
        "must_show_switch_count": count(REASON_MUST_SHOW),
        "must_show_event_count": must_show_event_count,
        "anchor_return_count": count(REASON_ANCHOR_RETURN),
    }
