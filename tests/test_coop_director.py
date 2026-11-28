import unittest

from app.cutter.coop_director import (
    PerspectiveTimeline,
    build_action_score,
    explain_segments,
    extract_segments,
    generate_bin_times,
    run_director,
)


class GenerateBinTimesTest(unittest.TestCase):

    def test_basic_range(self):
        bins = generate_bin_times(0.0, 1.0, bin_size_sec=0.25)
        self.assertEqual(bins, [0.0, 0.25, 0.5, 0.75, 1.0])

    def test_end_before_start_returns_empty(self):
        self.assertEqual(generate_bin_times(5.0, 1.0), [])


class BuildActionScoreTest(unittest.TestCase):

    def setUp(self):
        self.weights = {"Kill": 100.0, "Hitmarker": 20.0}
        self.bins = generate_bin_times(0.0, 20.0, bin_size_sec=1.0)

    def test_multiple_classes_same_timestamp_use_maximum_not_sum(self):
        # Entscheidung #17: ein Zeitpunkt zaehlt nur mit seinem hoechsten Klassen-Gewicht.
        timeline = PerspectiveTimeline(
            video_path="p.mp4", detections={10.0: {"Kill", "Hitmarker"}},
            availability_start=0.0, availability_end=20.0,
        )
        scores, _ = build_action_score(
            timeline, self.weights, death_screen_class=None, bin_times=self.bins,
            smoothing_window_sec=2.0,
        )
        self.assertEqual(scores[self.bins.index(10.0)], 100.0)

    def test_separate_timestamps_in_window_are_summed(self):
        # Entscheidung #17: ueber die Zeit (innerhalb des Glaettungsfensters) wird summiert.
        timeline = PerspectiveTimeline(
            video_path="p.mp4", detections={10.0: {"Kill"}, 10.5: {"Hitmarker"}},
            availability_start=0.0, availability_end=20.0,
        )
        scores, _ = build_action_score(
            timeline, self.weights, death_screen_class=None, bin_times=self.bins,
            smoothing_window_sec=2.0,
        )
        self.assertEqual(scores[self.bins.index(10.0)], 120.0)

    def test_unranked_class_contributes_zero(self):
        timeline = PerspectiveTimeline(
            video_path="p.mp4", detections={10.0: {"Unranked Class"}},
            availability_start=0.0, availability_end=20.0,
        )
        scores, _ = build_action_score(
            timeline, self.weights, death_screen_class=None, bin_times=self.bins,
        )
        self.assertEqual(scores[self.bins.index(10.0)], 0.0)

    def test_death_screen_suppresses_during_and_for_cooldown_after(self):
        # Entscheidung #12: Sperre bleibt aktiv bis 3s NACH der letzten Erkennung.
        timeline = PerspectiveTimeline(
            video_path="p.mp4",
            detections={10.0: {"Kill"}, 12.0: {"Death Screen"}, 13.0: {"Death Screen"}},
            availability_start=0.0, availability_end=20.0,
        )
        scores, _ = build_action_score(
            timeline, self.weights, death_screen_class="Death Screen", bin_times=self.bins,
            smoothing_window_sec=2.0, death_screen_cooldown_sec=3.0, death_screen_penalty=1000.0,
        )
        idx = lambda t: self.bins.index(float(t))
        self.assertLess(scores[idx(12)], -500)   # waehrend Death Screen -> stark bestraft
        self.assertLess(scores[idx(16)], -500)   # 3s nach letzter Erkennung (13+3) -> noch gesperrt
        self.assertGreaterEqual(scores[idx(17)], 0)  # danach wieder normal verfuegbar

    def test_death_screen_class_itself_never_contributes_a_positive_weight(self):
        weights_with_death = dict(self.weights)
        timeline = PerspectiveTimeline(
            video_path="p.mp4", detections={10.0: {"Death Screen"}},
            availability_start=0.0, availability_end=20.0,
        )
        scores, _ = build_action_score(
            timeline, weights_with_death, death_screen_class="Death Screen", bin_times=self.bins,
            death_screen_penalty=1000.0,
        )
        self.assertLess(scores[self.bins.index(10.0)], 0)

    def test_availability_mask_respects_recording_bounds(self):
        timeline = PerspectiveTimeline(
            video_path="p.mp4", detections={}, availability_start=5.0, availability_end=15.0,
        )
        _, available = build_action_score(
            timeline, self.weights, death_screen_class=None, bin_times=self.bins,
        )
        self.assertFalse(available[self.bins.index(0.0)])
        self.assertTrue(available[self.bins.index(5.0)])
        self.assertTrue(available[self.bins.index(15.0)])
        self.assertFalse(available[self.bins.index(19.0)])


class RunDirectorTest(unittest.TestCase):

    def test_sustained_high_score_perspective_wins_despite_switch_cost(self):
        scores = {"anchor": [0, 0, 0, 0, 0], "p2": [0, 0, 20, 20, 0]}
        available = {"anchor": [True] * 5, "p2": [True] * 5}
        path = run_director(["anchor", "p2"], scores, available,
                             switch_penalty=1.0, anchor_idle_bonus=0.0)
        # Globales Optimum: ganz auf p2 bleiben (40 Punkte, 0 Wechsel) schlaegt
        # zwischendurch zum Anker zu wechseln (40 Punkte, aber 2 Wechsel-Strafen),
        # weil der Anker hier (ohne Idle-Bonus) keinen eigenen Mehrwert liefert.
        self.assertEqual(path, ["p2", "p2", "p2", "p2", "p2"])

    def test_anchor_idle_bonus_eventually_wins_back_long_quiet_tail(self):
        tail = 20
        scores = {"anchor": [0.0] * (4 + tail), "p2": [0, 0, 20, 20] + [0.0] * tail}
        available = {"anchor": [True] * (4 + tail), "p2": [True] * (4 + tail)}
        path = run_director(["anchor", "p2"], scores, available,
                             switch_penalty=1.0, anchor_idle_bonus=0.1)
        # Nach der Action-Burst-Phase (Bin 0-3) ist die Flaute lang genug, dass
        # sich der Anker-Idle-Bonus gegen die Wechsel-Strafe durchsetzt (#10).
        self.assertEqual(path[4:], ["anchor"] * tail)

    def test_short_quiet_gap_does_not_trigger_unnecessary_switch_back(self):
        # Kurze Flaute zwischen zwei Action-Bursts auf p2: kein sinnloses
        # Zurueck-und-wieder-hin-Springen zum Anker (ruhiger Schnitt).
        scores = {"anchor": [0.0] * 7, "p2": [20, 20, 0, 0, 0, 20, 20]}
        available = {"anchor": [True] * 7, "p2": [True] * 7}
        path = run_director(["anchor", "p2"], scores, available,
                             switch_penalty=5.0, anchor_idle_bonus=0.01)
        self.assertEqual(path, ["p2"] * 7)

    def test_exact_tie_prefers_anchor(self):
        scores = {"anchor": [5.0], "p2": [5.0]}
        available = {"anchor": [True], "p2": [True]}
        path = run_director(["anchor", "p2"], scores, available,
                             switch_penalty=1.0, anchor_idle_bonus=0.0)
        self.assertEqual(path, ["anchor"])

    def test_unavailable_perspective_is_never_chosen(self):
        # p2 hat zwar den hoechsten Rohscore, ist an den Raendern aber nicht
        # verfuegbar (z.B. Aufnahme noch nicht gestartet) - harte Sperre.
        scores = {"anchor": [0, 0, 0], "p2": [100, 100, 100]}
        available = {"anchor": [True, True, True], "p2": [False, True, False]}
        path = run_director(["anchor", "p2"], scores, available,
                             switch_penalty=1.0, anchor_idle_bonus=0.0)
        self.assertEqual(path, ["anchor", "p2", "anchor"])

    def test_empty_perspectives_returns_empty_path(self):
        self.assertEqual(run_director([], {}, {}), [])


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
    """Deckt das Entscheidungs-Log ab (YOLO-Klasse+Score und Ausnahmefaelle
    Death-Screen/Leerlauf), das neben der FCPXML geschrieben wird."""

    def setUp(self):
        self.weights = {"Kill": 100.0, "Hitmarker": 20.0}
        self.bins = generate_bin_times(0.0, 20.0, bin_size_sec=1.0)

    def _scores_and_availability(self, anchor_detections, p2_detections):
        anchor_tl = PerspectiveTimeline("anchor.mp4", detections=anchor_detections,
                                         availability_start=0.0, availability_end=20.0)
        p2_tl = PerspectiveTimeline("p2.mp4", detections=p2_detections,
                                     availability_start=0.0, availability_end=20.0)
        scores, available = {}, {}
        scores["anchor.mp4"], available["anchor.mp4"] = build_action_score(
            anchor_tl, self.weights, "Death Screen", self.bins, death_screen_cooldown_sec=3.0)
        scores["p2.mp4"], available["p2.mp4"] = build_action_score(
            p2_tl, self.weights, "Death Screen", self.bins, death_screen_cooldown_sec=3.0)
        detections = {"anchor.mp4": anchor_detections, "p2.mp4": p2_detections}
        return scores, available, detections

    def test_triggering_classes_report_weight_and_count(self):
        scores, available, detections = self._scores_and_availability(
            anchor_detections={}, p2_detections={5.0: {"Kill"}, 5.5: {"Kill"}, 6.0: {"Hitmarker"}})
        segments = [{"perspective": "p2.mp4", "global_start": 0.0, "global_end": 10.0}]

        explanations = explain_segments(segments, self.bins, scores, available, detections,
                                         self.weights, "Death Screen", death_screen_cooldown_sec=3.0,
                                         anchor_id="anchor.mp4")

        triggers = {c["class"]: c for c in explanations[0]["triggering_classes"]}
        self.assertEqual(triggers["Kill"]["count"], 2)
        self.assertEqual(triggers["Kill"]["weight"], 100.0)
        self.assertEqual(triggers["Hitmarker"]["count"], 1)
        # Hoechstes Gewicht zuerst.
        self.assertEqual(explanations[0]["triggering_classes"][0]["class"], "Kill")

    def test_death_screen_elsewhere_and_anchor_default_flagged(self):
        # p2 hat einen fruehen Kill, wird danach aber per Death-Screen gesperrt -
        # der Anker uebernimmt per Idle-Default, das Log muss beides erklaeren.
        scores, available, detections = self._scores_and_availability(
            anchor_detections={},
            p2_detections={5.0: {"Kill"}, 12.0: {"Death Screen"}, 13.0: {"Death Screen"}},
        )
        path = run_director(["anchor.mp4", "p2.mp4"], scores, available,
                             switch_penalty=1.0, anchor_id="anchor.mp4", anchor_idle_bonus=0.01)
        raw_segments = extract_segments(self.bins, path)
        segments = [{"perspective": s["perspective"], "global_start": s["start"], "global_end": s["end"]}
                    for s in raw_segments]

        explanations = explain_segments(segments, self.bins, scores, available, detections,
                                         self.weights, "Death Screen", death_screen_cooldown_sec=3.0,
                                         anchor_id="anchor.mp4")

        anchor_segment = next(e for e in explanations if e["perspective"] == "anchor.mp4")
        self.assertTrue(anchor_segment["is_idle"])
        self.assertTrue(anchor_segment["is_anchor_default"])
        self.assertIn("p2.mp4", anchor_segment["death_screen_elsewhere"])

    def test_death_screen_on_chosen_when_shown_despite_penalty(self):
        # Beide Perspektiven sind durch Death-Screen gesperrt - der Director MUSS
        # trotzdem eine zeigen (weiche Abwertung, kein hartes Veto, Entscheidung #11).
        scores, available, detections = self._scores_and_availability(
            anchor_detections={5.0: {"Death Screen"}},
            p2_detections={5.0: {"Death Screen"}},
        )
        segments = [{"perspective": "anchor.mp4", "global_start": 4.0, "global_end": 8.0}]
        explanations = explain_segments(segments, self.bins, scores, available, detections,
                                         self.weights, "Death Screen", death_screen_cooldown_sec=3.0,
                                         anchor_id="anchor.mp4")
        self.assertTrue(explanations[0]["death_screen_on_chosen"])

    def test_runner_up_reports_best_available_alternative_score(self):
        scores, available, detections = self._scores_and_availability(
            anchor_detections={5.0: {"Hitmarker"}}, p2_detections={5.0: {"Kill"}})
        segments = [{"perspective": "p2.mp4", "global_start": 4.0, "global_end": 7.0}]
        explanations = explain_segments(segments, self.bins, scores, available, detections,
                                         self.weights, "Death Screen", death_screen_cooldown_sec=3.0,
                                         anchor_id="anchor.mp4")
        self.assertEqual(explanations[0]["runner_up"]["perspective"], "anchor.mp4")
        self.assertEqual(explanations[0]["runner_up"]["score"], 20.0)

    def test_unavailable_elsewhere_flagged_when_perspective_not_fully_available(self):
        anchor_tl = PerspectiveTimeline("anchor.mp4", detections={},
                                         availability_start=0.0, availability_end=20.0)
        # p2 ist erst ab global t=10 verfuegbar (z.B. spaeter aufgezeichnet).
        p2_tl = PerspectiveTimeline("p2.mp4", detections={},
                                     availability_start=10.0, availability_end=20.0)
        scores, available = {}, {}
        scores["anchor.mp4"], available["anchor.mp4"] = build_action_score(
            anchor_tl, self.weights, "Death Screen", self.bins)
        scores["p2.mp4"], available["p2.mp4"] = build_action_score(
            p2_tl, self.weights, "Death Screen", self.bins)
        detections = {"anchor.mp4": {}, "p2.mp4": {}}

        segments = [{"perspective": "anchor.mp4", "global_start": 0.0, "global_end": 15.0}]
        explanations = explain_segments(segments, self.bins, scores, available, detections,
                                         self.weights, "Death Screen", death_screen_cooldown_sec=3.0,
                                         anchor_id="anchor.mp4")
        self.assertIn("p2.mp4", explanations[0]["unavailable_elsewhere"])


if __name__ == "__main__":
    unittest.main()
