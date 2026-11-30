import unittest

from app.cutter.coop_director import (
    MUST_SHOW_MODE_ALL,
    MUST_SHOW_MODE_CHAINS,
    REASON_ANCHOR_RETURN,
    REASON_EARLY_SWITCH,
    REASON_MUST_SHOW,
    REASON_REGULAR,
    REASON_START,
    PerspectiveTimeline,
    build_action_score,
    combine_forced,
    compute_cut_metrics,
    explain_segments,
    extract_class_events,
    extract_moments,
    extract_segments,
    find_anchor_return,
    find_must_show,
    generate_bin_times,
    influence_window,
    run_director,
)

BIN = 0.25
# Gewichte wie im Spielprofil "The Finals" (Ausschnitt).
WEIGHTS = {"Kill": 9.0, "Assist": 3.0, "Hitmarker": 1.0, "Steal Finished": 10.0}


def hud(cls: str, start: float, duration: float, rate_hz: float = 12.0) -> dict:
    """Simuliert ein HUD-Symbol, das `duration` Sekunden sichtbar ist und mit
    `rate_hz` YOLO-Abtastungen pro Sekunde erkannt wird (60 fps / jeder 5. Frame = 12 Hz)."""
    n = max(1, int(round(duration * rate_hz)))
    return {round(start + k / rate_hz, 6): {cls} for k in range(n)}


def merge(*dicts) -> dict:
    out = {}
    for d in dicts:
        for t, classes in d.items():
            out.setdefault(t, set()).update(classes)
    return out


def direct(detections: dict, duration: float, anchor: str, weights=None, death_screen_class=None,
           availability=None, **params):
    """Baut die komplette Director-Kette wie coop_multicam.analyze_coop_match()
    (ohne Video/YOLO): Scores -> R5 -> R6 -> DP -> Segmente."""
    weights = weights or WEIGHTS
    availability = availability or {}
    pids = list(detections.keys())
    bins = generate_bin_times(0.0, duration, BIN)
    scores, available, moments = {}, {}, {}
    for pid in pids:
        a_start, a_end = availability.get(pid, (0.0, duration))
        tl = PerspectiveTimeline(pid, detections[pid], a_start, a_end)
        scores[pid], available[pid] = build_action_score(
            tl, weights, death_screen_class, bins,
            high_event_threshold=params.get("high_event_threshold", 7.0))
        moments[pid] = extract_moments(detections[pid], weights, death_screen_class)
    must_forced, must_events = find_must_show(
        pids, moments, available, bins,
        high_event_threshold=params.get("high_event_threshold", 7.0),
        mode=params.get("mode", MUST_SHOW_MODE_ALL))
    anchor_forced, _ = find_anchor_return(pids, scores, available, bins, anchor)
    forced = combine_forced(must_forced, anchor_forced)
    path = run_director(pids, scores, available, anchor_id=anchor, bin_size_sec=BIN,
                        switch_penalty=params.get("switch_penalty", 10.0),
                        min_shot_sec=params.get("min_shot_sec", 4.0), forced=forced)
    raw = extract_segments(bins, path)
    segments = [{"perspective": s["perspective"], "global_start": s["start"], "global_end": s["end"]}
                for s in raw]
    return {
        "bins": bins, "scores": scores, "available": available, "path": path, "segments": segments,
        "must_forced": must_forced, "must_events": must_events, "anchor_forced": anchor_forced,
    }


def perspective_at(result: dict, t: float) -> str:
    return result["path"][result["bins"].index(t)]


class GenerateBinTimesTest(unittest.TestCase):

    def test_basic_range(self):
        bins = generate_bin_times(0.0, 1.0, bin_size_sec=0.25)
        self.assertEqual(bins, [0.0, 0.25, 0.5, 0.75, 1.0])

    def test_end_before_start_returns_empty(self):
        self.assertEqual(generate_bin_times(5.0, 1.0), [])


class ExtractEventsTest(unittest.TestCase):
    """R1: Ereignisse statt Einzelbilder."""

    def test_continuous_detections_of_one_class_are_one_event(self):
        events = extract_class_events(hud("Kill", 10.0, 3.0), WEIGHTS, None)
        self.assertEqual(len(events), 1)
        self.assertAlmostEqual(events[0].time, 10.0)

    def test_gap_above_merge_gap_starts_new_event(self):
        detections = merge(hud("Kill", 10.0, 1.0), hud("Kill", 11.6, 1.0))  # Luecke ~0.68s
        events = extract_class_events(detections, WEIGHTS, None, merge_gap_sec=0.5)
        self.assertEqual([round(e.time, 2) for e in events], [10.0, 11.6])

    def test_classes_starting_together_form_one_moment_with_max_weight(self):
        # Entscheidung #17: ein Moment zaehlt mit seinem hoechsten Gewicht.
        detections = merge(hud("Kill", 10.0, 1.0), hud("Hitmarker", 10.2, 0.3))
        moments = extract_moments(detections, WEIGHTS, None)
        self.assertEqual(len(moments), 1)
        self.assertEqual(moments[0].weight, 9.0)
        self.assertEqual(moments[0].classes, ("Hitmarker", "Kill"))

    def test_unweighted_and_death_screen_classes_are_ignored(self):
        detections = merge(hud("Unranked", 5.0, 1.0), hud("Death Screen", 8.0, 1.0))
        weights = dict(WEIGHTS, **{"Death Screen": 50.0})
        self.assertEqual(extract_class_events(detections, weights, "Death Screen"), [])


class BuildActionScoreTest(unittest.TestCase):

    def setUp(self):
        self.bins = generate_bin_times(0.0, 30.0, BIN)

    def _scores(self, detections, **kwargs):
        tl = PerspectiveTimeline("p.mp4", detections, 0.0, 30.0)
        return build_action_score(tl, WEIGHTS, kwargs.pop("death_screen_class", None), self.bins, **kwargs)

    def _value(self, scores, t):
        return scores[self.bins.index(t)]

    def test_score_is_independent_of_sampling_rate_and_hud_duration(self):
        # R1: 30 fps vs. 60 fps und 1s vs. 4s sichtbares Symbol -> identischer Wert.
        a, _ = self._scores(hud("Kill", 10.0, 1.0, rate_hz=6.0))
        b, _ = self._scores(hud("Kill", 10.0, 4.0, rate_hz=12.0))
        self.assertEqual(a, b)

    def test_high_event_has_pre_roll_and_post_roll(self):
        # R2: Kill (9 >= 7) -> Wert 9 in [8s, 12s).
        scores, _ = self._scores(hud("Kill", 10.0, 1.0))
        self.assertEqual(self._value(scores, 7.75), 0.0)
        self.assertEqual(self._value(scores, 8.0), 9.0)
        self.assertEqual(self._value(scores, 11.75), 9.0)
        self.assertEqual(self._value(scores, 12.0), 0.0)

    def test_low_event_has_no_pre_roll(self):
        # R2: Assist (3 < 7) -> Wert 3 nur in [10s, 12s).
        scores, _ = self._scores(hud("Assist", 10.0, 1.0))
        self.assertEqual(self._value(scores, 9.75), 0.0)
        self.assertEqual(self._value(scores, 10.0), 3.0)
        self.assertEqual(self._value(scores, 12.0), 0.0)

    def test_threshold_controls_pre_roll(self):
        # Regler-Schwelle 3 -> auch Assist bekommt Vorlauf.
        scores, _ = self._scores(hud("Assist", 10.0, 1.0), high_event_threshold=3.0)
        self.assertEqual(self._value(scores, 8.0), 3.0)

    def test_overlapping_moments_on_same_perspective_are_summed(self):
        scores, _ = self._scores(merge(hud("Kill", 10.0, 0.5), hud("Kill", 11.0, 0.5)))
        self.assertEqual(self._value(scores, 10.0), 18.0)

    def test_death_screen_suppresses_during_and_for_cooldown_after(self):
        detections = merge(hud("Kill", 5.0, 0.5), {12.0: {"Death Screen"}, 13.0: {"Death Screen"}})
        scores, _ = self._scores(detections, death_screen_class="Death Screen",
                                 death_screen_cooldown_sec=3.0, death_screen_penalty=1000.0)
        self.assertLess(self._value(scores, 12.0), -500)
        self.assertLess(self._value(scores, 16.0), -500)   # 13 + 3s Cooldown -> noch gesperrt
        self.assertGreaterEqual(self._value(scores, 16.25), 0)

    def test_availability_mask_respects_recording_bounds(self):
        tl = PerspectiveTimeline("p.mp4", {}, 5.0, 15.0)
        _, available = build_action_score(tl, WEIGHTS, None, self.bins)
        self.assertFalse(available[self.bins.index(0.0)])
        self.assertTrue(available[self.bins.index(5.0)])
        self.assertTrue(available[self.bins.index(15.0)])
        self.assertFalse(available[self.bins.index(19.0)])


class FindMustShowTest(unittest.TestCase):
    """R5: Pflicht-Ereignisse (ENTSCHEIDUNG-R5b VORLAEUFIG: Modus 'all')."""

    def setUp(self):
        self.pids = ["A", "B", "C"]
        self.bins = generate_bin_times(0.0, 30.0, BIN)
        self.available = {p: [True] * len(self.bins) for p in self.pids}

    def _run(self, detections, **kwargs):
        moments = {p: extract_moments(detections.get(p, {}), WEIGHTS, None) for p in self.pids}
        return find_must_show(self.pids, moments, self.available, self.bins, **kwargs)

    def _forced_at(self, forced, t):
        return forced[self.bins.index(t)]

    def test_single_high_event_is_mandatory_in_mode_all(self):
        forced, events = self._run({"B": hud("Kill", 10.0, 1.0)}, mode=MUST_SHOW_MODE_ALL)
        self.assertEqual(len(events), 1)
        self.assertIsNone(self._forced_at(forced, 7.75))
        self.assertEqual(self._forced_at(forced, 8.0), "B")
        self.assertEqual(self._forced_at(forced, 10.75), "B")
        self.assertIsNone(self._forced_at(forced, 11.0))

    def test_single_high_event_is_not_mandatory_in_mode_chains(self):
        forced, events = self._run({"B": hud("Kill", 10.0, 1.0)}, mode=MUST_SHOW_MODE_CHAINS)
        self.assertEqual(events, [])
        self.assertTrue(all(f is None for f in forced))

    def test_chain_over_two_perspectives_is_mandatory_in_mode_chains(self):
        forced, events = self._run({"A": hud("Kill", 10.0, 1.0), "B": hud("Kill", 14.0, 1.0)},
                                   mode=MUST_SHOW_MODE_CHAINS)
        self.assertEqual([e["perspective"] for e in events], ["A", "B"])

    def test_low_events_are_never_mandatory(self):
        forced, events = self._run({"B": hud("Assist", 10.0, 1.0)})
        self.assertEqual(events, [])

    def test_threshold_slider_makes_lower_events_mandatory(self):
        _, events = self._run({"B": hud("Assist", 10.0, 1.0)}, high_event_threshold=3.0)
        self.assertEqual(len(events), 1)

    def test_three_kills_three_seconds_apart_each_get_their_window(self):
        # Beispiel aus dem Zuschauer-Feedback: A, B, C toeten nacheinander im 3s-Abstand.
        forced, _ = self._run({"A": hud("Kill", 10.0, 1.0), "B": hud("Kill", 13.0, 1.0),
                               "C": hud("Kill", 16.0, 1.0)})
        self.assertEqual(self._forced_at(forced, 8.0), "A")
        self.assertEqual(self._forced_at(forced, 10.75), "A")
        self.assertEqual(self._forced_at(forced, 11.0), "B")
        self.assertEqual(self._forced_at(forced, 13.75), "B")
        self.assertEqual(self._forced_at(forced, 14.0), "C")
        self.assertEqual(self._forced_at(forced, 16.75), "C")
        self.assertIsNone(self._forced_at(forced, 17.0))

    def test_close_events_keep_one_second_after_earlier_event(self):
        # Abstand 2s (< 3s): spaeteres Ereignis beginnt erst bei frueher + 1s.
        forced, events = self._run({"A": hud("Kill", 10.0, 1.0), "B": hud("Kill", 12.0, 1.0)})
        self.assertEqual(self._forced_at(forced, 10.75), "A")
        self.assertEqual(self._forced_at(forced, 11.0), "B")
        self.assertAlmostEqual(events[1]["start"], 11.0)

    def test_conflict_below_gap_keeps_higher_weight(self):
        forced, events = self._run({"A": hud("Kill", 10.0, 1.0), "B": hud("Steal Finished", 11.0, 1.0)})
        self.assertEqual([e["perspective"] for e in events], ["B"])

    def test_conflict_below_gap_with_equal_weight_keeps_earlier(self):
        forced, events = self._run({"A": hud("Kill", 10.0, 1.0), "B": hud("Kill", 11.0, 1.0)})
        self.assertEqual([e["perspective"] for e in events], ["A"])

    def test_same_perspective_events_never_conflict(self):
        _, events = self._run({"A": merge(hud("Kill", 10.0, 0.3), hud("Kill", 11.0, 0.3))})
        self.assertEqual(len(events), 2)

    def test_unknown_mode_raises(self):
        with self.assertRaises(ValueError):
            self._run({}, mode="unknown")


class FindAnchorReturnTest(unittest.TestCase):
    """R6: Rueckkehr zum Anker."""

    def setUp(self):
        self.bins = generate_bin_times(0.0, 40.0, BIN)
        self.n = len(self.bins)

    def _scores_with_action(self, ranges):
        row = [0.0] * self.n
        for start, end in ranges:
            for i, bt in enumerate(self.bins):
                if start <= bt < end:
                    row[i] = 5.0
        return {"anchor": [0.0] * self.n, "p2": row}

    def _run(self, scores):
        available = {p: [True] * self.n for p in scores}
        return find_anchor_return(["anchor", "p2"], scores, available, self.bins, "anchor",
                                  idle_return_sec=8.0, grace_sec=2.0)

    def test_leading_idle_goes_to_anchor_immediately(self):
        forced, _ = self._run(self._scores_with_action([(3.0, 6.0)]))
        self.assertEqual(forced[self.bins.index(0.0)], "anchor")
        self.assertEqual(forced[self.bins.index(2.75)], "anchor")
        self.assertIsNone(forced[self.bins.index(3.0)])

    def test_short_idle_does_not_return(self):
        forced, _ = self._run(self._scores_with_action([(0.0, 10.0), (17.0, 40.25)]))  # 7s Flaute
        self.assertTrue(all(f is None for f in forced[self.bins.index(10.0):self.bins.index(17.0)]))

    def test_long_idle_returns_after_grace(self):
        forced, regions = self._run(self._scores_with_action([(0.0, 10.0), (18.0, 40.25)]))  # 8s Flaute
        self.assertIsNone(forced[self.bins.index(11.75)])
        self.assertEqual(forced[self.bins.index(12.0)], "anchor")
        self.assertEqual(forced[self.bins.index(17.75)], "anchor")
        self.assertIsNone(forced[self.bins.index(18.0)])
        self.assertEqual(len(regions), 1)

    def test_death_screen_counts_as_idle(self):
        scores = self._scores_with_action([(0.0, 10.0)])
        for i, bt in enumerate(self.bins):
            if bt >= 10.0:
                scores["p2"][i] = -1000.0
        forced, _ = self._run(scores)
        self.assertEqual(forced[self.bins.index(12.0)], "anchor")


class RunDirectorTest(unittest.TestCase):

    def _run(self, scores, available=None, forced=None, **kwargs):
        pids = list(scores.keys())
        n = len(scores[pids[0]])
        available = available or {p: [True] * n for p in pids}
        kwargs.setdefault("bin_size_sec", 1.0)
        return run_director(pids, scores, available, anchor_id=pids[0], forced=forced, **kwargs)

    def test_single_hitmarker_does_not_justify_a_switch(self):
        # R3: Hitmarker 1 x 2s = 2 Punkt-Sekunden < 10 Wechselkosten.
        # Match-Beginn auf dem Anker (in der Pipeline per R6-Start-Default vorgegeben).
        scores = {"anchor": [0.0] * 8, "p2": [0, 0, 1, 1, 0, 0, 0, 0]}
        forced = ["anchor"] + [None] * 7
        self.assertEqual(self._run(scores, forced=forced, switch_penalty=10.0, min_shot_sec=0.0),
                         ["anchor"] * 8)

    def test_kill_justifies_a_switch(self):
        scores = {"anchor": [0.0] * 8, "p2": [0, 0, 9, 9, 9, 9, 0, 0]}
        path = self._run(scores, switch_penalty=10.0, min_shot_sec=0.0)
        self.assertEqual(path[2:6], ["p2"] * 4)

    def test_min_shot_blocks_switch_to_lower_value(self):
        # R4: Einstellung auf p2 beginnt mit Startwert 9 (Bin 0); p3 hat nur 3 ->
        # innerhalb der ersten 4 Bins kein Wechsel, auch wenn er sich lohnen wuerde.
        scores = {"anchor": [0.0] * 8,
                  "p2": [9, 9, 0, 0, 0, 0, 0, 0],
                  "p3": [0, 0, 3, 3, 3, 3, 3, 3]}
        path = self._run(scores, switch_penalty=1.0, min_shot_sec=4.0)
        self.assertEqual(path[:4], ["p2"] * 4)
        self.assertEqual(path[4:], ["p3"] * 4)

    def test_min_shot_allows_switch_when_value_reaches_start_value(self):
        # R4: Wert(p3) = 9 >= Startwert 9 -> vorzeitiger Wechsel erlaubt.
        scores = {"anchor": [0.0] * 8,
                  "p2": [9, 9, 0, 0, 0, 0, 0, 0],
                  "p3": [0, 0, 9, 9, 9, 9, 0, 0]}
        path = self._run(scores, switch_penalty=1.0, min_shot_sec=4.0)
        self.assertEqual(path[2:6], ["p3"] * 4)

    def test_forced_bins_override_min_shot(self):
        scores = {"anchor": [0.0] * 6, "p2": [9, 9, 9, 9, 9, 9], "p3": [0.0] * 6}
        forced = [None, None, "p3", None, None, None]
        path = self._run(scores, forced=forced, switch_penalty=1.0, min_shot_sec=4.0)
        self.assertEqual(path[2], "p3")

    def test_switch_away_from_unavailable_perspective_ignores_min_shot(self):
        scores = {"anchor": [0.0] * 4, "p2": [9, 9, 9, 9]}
        available = {"anchor": [True] * 4, "p2": [True, True, False, False]}
        path = self._run(scores, available=available, switch_penalty=1.0, min_shot_sec=4.0)
        self.assertEqual(path, ["p2", "p2", "anchor", "anchor"])

    def test_unavailable_perspective_is_never_chosen(self):
        scores = {"anchor": [0, 0, 0], "p2": [100, 100, 100]}
        available = {"anchor": [True, True, True], "p2": [False, True, False]}
        path = self._run(scores, available=available, switch_penalty=1.0, min_shot_sec=0.0)
        self.assertEqual(path, ["anchor", "p2", "anchor"])

    def test_exact_tie_prefers_anchor(self):
        scores = {"anchor": [5.0], "p2": [5.0]}
        self.assertEqual(self._run(scores, switch_penalty=1.0), ["anchor"])

    def test_empty_perspectives_returns_empty_path(self):
        self.assertEqual(run_director([], {}, {}), [])


class DirectorScenarioTest(unittest.TestCase):
    """Komplette Kette R1-R6 an konkreten Match-Situationen."""

    def test_three_kills_three_seconds_apart_are_all_shown(self):
        # Zuschauer-Wunsch: A, B, C toeten nacheinander im 3s-Abstand -> alle 3 Kills sehen.
        # Erwartet: A [8s, 11s), B [11s, 14s), C [14s, 17s) - jeder Kill mit 2s Vorlauf
        # (beim ersten) bzw. ab 1s nach dem vorherigen Kill, und jeweils 1s danach.
        result = direct({"A": hud("Kill", 10.0, 2.0), "B": hud("Kill", 13.0, 2.0),
                         "C": hud("Kill", 16.0, 2.0)}, duration=30.0, anchor="A")
        for pid, first, last in (("A", 8.0, 10.75), ("B", 11.0, 13.75), ("C", 14.0, 16.75)):
            t = first
            while t <= last:
                self.assertEqual(perspective_at(result, t), pid, f"bei {t}s")
                t += BIN

    def test_higher_weighted_shot_does_not_swallow_following_kill(self):
        # Steal Finished (10) auf A, 3s spaeter Kill (9) auf B: R4 allein wuerde B
        # blockieren (9 < 10) - R5 erzwingt den Kill trotzdem.
        result = direct({"A": hud("Steal Finished", 10.0, 2.0), "B": hud("Kill", 13.0, 2.0)},
                        duration=30.0, anchor="A")
        self.assertEqual(perspective_at(result, 13.0), "B")

    def test_hitmarkers_on_other_perspective_do_not_cause_switches(self):
        # Ursprung des Zuschauer-Feedbacks: vereinzelte Hitmarker loesten frueher Wechsel aus.
        p2 = merge(*(hud("Hitmarker", t, 0.25) for t in (5.0, 9.0, 13.0, 17.0)))
        result = direct({"A": {}, "B": p2}, duration=25.0, anchor="A")
        self.assertEqual(set(result["path"]), {"A"})

    def test_no_shot_shorter_than_min_without_reason(self):
        # Dichte Abfolge aus Assists/Kills auf zwei Perspektiven: jede Einstellung
        # unter 4s muss durch R5 (Pflicht) oder R4 (Startwert-Regel) begruendet sein.
        a = merge(hud("Assist", 5.0, 0.5), hud("Kill", 9.0, 0.5), hud("Assist", 15.0, 0.5))
        b = merge(hud("Assist", 6.0, 0.5), hud("Assist", 8.0, 0.5), hud("Kill", 20.0, 0.5))
        result = direct({"A": a, "B": b}, duration=40.0, anchor="A")
        explanations = explain_segments(
            result["segments"], result["bins"], result["scores"], result["available"],
            {"A": a, "B": b}, WEIGHTS, None, 3.0, "A",
            must_show_forced=result["must_forced"], anchor_forced=result["anchor_forced"],
            must_show_events=result["must_events"])
        for prev, cur in zip(explanations, explanations[1:]):
            if prev["global_end"] - prev["global_start"] < 4.0 - 1e-9 and prev["index"] != 0:
                self.assertIn(cur["switch_reason"], (REASON_MUST_SHOW, REASON_EARLY_SWITCH, REASON_ANCHOR_RETURN))

    def test_match_starts_on_anchor_and_returns_after_long_idle(self):
        result = direct({"A": {}, "B": hud("Kill", 10.0, 1.0)}, duration=40.0, anchor="A")
        self.assertEqual(perspective_at(result, 0.0), "A")
        self.assertEqual(perspective_at(result, 10.0), "B")
        # Flaute ab 12s (Nachlauf-Ende) -> ab 14s fest Anker.
        self.assertEqual(perspective_at(result, 14.0), "A")
        self.assertEqual(perspective_at(result, 39.0), "A")


class ExtractSegmentsTest(unittest.TestCase):

    def test_groups_consecutive_identical_perspectives(self):
        bins = [0, 1, 2, 3, 4]
        path = ["anchor", "anchor", "p2", "p2", "anchor"]
        segments = extract_segments(bins, path)
        self.assertEqual(segments, [
            {"perspective": "anchor", "start": 0, "end": 2},
            {"perspective": "p2", "start": 2, "end": 4},
            {"perspective": "anchor", "start": 4, "end": 5},
        ])

    def test_empty_path_returns_empty_list(self):
        self.assertEqual(extract_segments([], []), [])


class ExplainSegmentsTest(unittest.TestCase):
    """Entscheidungs-Log: Ausloeser (Ereignisse, nicht Einzelbilder), Wechselgrund,
    Ausnahmefaelle Death-Screen/Leerlauf/Nichtverfuegbarkeit."""

    def _explain(self, result, detections, death_screen_class=None):
        return explain_segments(
            result["segments"], result["bins"], result["scores"], result["available"], detections,
            WEIGHTS, death_screen_class, 3.0, "A",
            must_show_forced=result["must_forced"], anchor_forced=result["anchor_forced"],
            must_show_events=result["must_events"])

    def test_triggering_classes_count_events_not_frames(self):
        # 12 + 6 Einzelbilder, aber zwei Ereignisse (Luecke 10.92s -> 11.5s > 0.5s).
        detections = {"A": {}, "B": merge(hud("Kill", 10.0, 1.0), hud("Kill", 11.5, 0.5))}
        result = direct(detections, duration=30.0, anchor="A")
        b_seg = next(e for e in self._explain(result, detections) if e["perspective"] == "B")
        kill = next(c for c in b_seg["triggering_classes"] if c["class"] == "Kill")
        self.assertEqual(kill["count"], 2)
        self.assertEqual(kill["weight"], 9.0)

    def test_switch_reasons_start_must_show_and_anchor_return(self):
        detections = {"A": {}, "B": hud("Kill", 10.0, 1.0)}
        result = direct(detections, duration=40.0, anchor="A")
        reasons = [e["switch_reason"] for e in self._explain(result, detections)]
        self.assertEqual(reasons, [REASON_START, REASON_MUST_SHOW, REASON_ANCHOR_RETURN])
        b_seg = self._explain(result, detections)[1]
        self.assertEqual(len(b_seg["must_show_events"]), 1)

    def test_early_switch_reports_start_value(self):
        # Ohne Pflicht-Ereignisse (Schwelle 100): P beginnt bei 10s mit Startwert 9.
        # Q hat ab 11s ebenfalls 9 - solange beide gleich sind, bleibt der Director
        # auf P; sobald P bei 12s abfaellt, wechselt er nach nur 2s (< 4s) zu Q,
        # erlaubt durch R4 (Wert 9 >= Startwert 9).
        detections = {"A": {}, "P": hud("Kill", 10.0, 0.5),
                      "Q": merge(hud("Kill", 11.0, 0.5), hud("Kill", 13.0, 0.5))}
        result = direct(detections, duration=30.0, anchor="A", high_event_threshold=100.0,
                        switch_penalty=1.0)
        exps = self._explain(result, detections)
        self.assertEqual([(e["perspective"], e["global_start"]) for e in exps[:3]],
                         [("A", 0.0), ("P", 10.0), ("Q", 12.0)])
        self.assertEqual(exps[2]["switch_reason"], REASON_EARLY_SWITCH)
        self.assertEqual(exps[2]["early_switch"]["previous"], "P")
        self.assertEqual(exps[2]["early_switch"]["start_value"], 9.0)
        self.assertEqual(exps[2]["early_switch"]["new_value"], 9.0)

    def test_death_screen_elsewhere_and_anchor_default_flagged(self):
        detections = {"A": {}, "B": merge(hud("Kill", 5.0, 0.5), {12.0: {"Death Screen"}, 13.0: {"Death Screen"}})}
        result = direct(detections, duration=30.0, anchor="A", death_screen_class="Death Screen")
        exps = self._explain(result, detections, death_screen_class="Death Screen")
        last = exps[-1]
        self.assertEqual(last["perspective"], "A")
        self.assertTrue(last["is_anchor_default"])
        self.assertIn("B", last["death_screen_elsewhere"])

    def test_runner_up_and_unavailable_elsewhere(self):
        detections = {"A": hud("Assist", 5.0, 0.5), "B": {}}
        result = direct(detections, duration=20.0, anchor="A", availability={"B": (10.0, 20.0)})
        exps = self._explain(result, detections)
        self.assertIn("B", exps[0]["unavailable_elsewhere"])
        self.assertIsNone(exps[0]["runner_up"])  # B am Segment-Start (0s) nicht verfuegbar


class ComputeCutMetricsTest(unittest.TestCase):

    def test_metrics(self):
        explanations = [
            {"global_start": 0.0, "global_end": 10.0, "switch_reason": REASON_START},
            {"global_start": 10.0, "global_end": 13.0, "switch_reason": REASON_MUST_SHOW},
            {"global_start": 13.0, "global_end": 15.0, "switch_reason": REASON_EARLY_SWITCH},
            {"global_start": 15.0, "global_end": 60.0, "switch_reason": REASON_REGULAR},
        ]
        m = compute_cut_metrics(explanations, 60.0, min_shot_sec=4.0, must_show_event_count=2)
        self.assertEqual(m["segment_count"], 4)
        self.assertEqual(m["switch_count"], 3)
        self.assertAlmostEqual(m["switches_per_minute"], 3.0)
        self.assertAlmostEqual(m["mean_shot_sec"], 15.0)
        self.assertAlmostEqual(m["median_shot_sec"], 6.5)
        self.assertAlmostEqual(m["min_shot_sec"], 2.0)
        self.assertEqual(m["short_shot_count"], 2)
        self.assertAlmostEqual(m["short_shot_share"], 0.5)
        self.assertEqual(m["early_switch_count"], 1)
        self.assertEqual(m["must_show_switch_count"], 1)
        self.assertEqual(m["must_show_event_count"], 2)
        self.assertEqual(m["anchor_return_count"], 0)

    def test_empty(self):
        m = compute_cut_metrics([], 0.0)
        self.assertEqual(m["segment_count"], 0)
        self.assertEqual(m["switches_per_minute"], 0.0)


class InfluenceWindowTest(unittest.TestCase):

    def test_windows(self):
        self.assertEqual(influence_window(10.0, 9.0), (8.0, 12.0))
        self.assertEqual(influence_window(10.0, 3.0), (10.0, 12.0))


if __name__ == "__main__":
    unittest.main()
