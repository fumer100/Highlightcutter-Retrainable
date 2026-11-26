import unittest

from app.cutter.coop_sync import (
    PerspectiveSyncSpec,
    SyncError,
    cluster_sync_timestamps,
    compute_perspective_offsets,
    resolve_sync_time,
    to_global_time,
    to_local_time,
)


class ClusterSyncTimestampsTest(unittest.TestCase):

    def test_empty_input(self):
        self.assertEqual(cluster_sync_timestamps([], 1.0), [])

    def test_close_timestamps_form_one_cluster(self):
        # Mehrere Sample-Frame-Treffer kurz hintereinander (Flackern) zaehlen als EIN Vorkommen.
        clusters = cluster_sync_timestamps([10.0, 10.2, 10.4], group_gap_sec=1.0)
        self.assertEqual(clusters, [[10.0, 10.2, 10.4]])

    def test_far_apart_timestamps_form_separate_clusters(self):
        clusters = cluster_sync_timestamps([10.0, 600.0, 1200.0], group_gap_sec=1.0)
        self.assertEqual(clusters, [[10.0], [600.0], [1200.0]])

    def test_unsorted_input_is_sorted_first(self):
        clusters = cluster_sync_timestamps([5.0, 1.0, 1.2], group_gap_sec=1.0)
        self.assertEqual(clusters, [[1.0, 1.2], [5.0]])


class ResolveSyncTimeTest(unittest.TestCase):

    def test_manual_timecode_returns_direct_value(self):
        spec = PerspectiveSyncSpec(video_path="p1.mp4", sync_mode="manual_timecode",
                                    manual_timecode_sec=42.5)
        self.assertEqual(resolve_sync_time(spec, detections=None, sync_class="Round Start"), 42.5)

    def test_manual_timecode_without_value_raises(self):
        spec = PerspectiveSyncSpec(video_path="p1.mp4", sync_mode="manual_timecode")
        with self.assertRaises(SyncError):
            resolve_sync_time(spec, detections=None, sync_class="Round Start")

    def test_yolo_class_first_occurrence(self):
        spec = PerspectiveSyncSpec(video_path="p1.mp4")
        detections = {
            10.0: {"Round Start"}, 10.2: {"Round Start"},  # ein Vorkommen (Flackern)
            600.0: {"Round Start"},  # zweites Vorkommen
        }
        t = resolve_sync_time(spec, detections, sync_class="Round Start", group_gap_sec=1.0)
        self.assertEqual(t, 10.0)

    def test_yolo_class_second_occurrence_via_index(self):
        spec = PerspectiveSyncSpec(video_path="p1.mp4", sync_occurrence_index=1)
        detections = {10.0: {"Round Start"}, 600.0: {"Round Start"}}
        t = resolve_sync_time(spec, detections, sync_class="Round Start", group_gap_sec=1.0)
        self.assertEqual(t, 600.0)

    def test_yolo_class_ignores_other_classes(self):
        spec = PerspectiveSyncSpec(video_path="p1.mp4")
        detections = {5.0: {"Kill"}, 10.0: {"Round Start"}}
        t = resolve_sync_time(spec, detections, sync_class="Round Start", group_gap_sec=1.0)
        self.assertEqual(t, 10.0)

    def test_yolo_class_not_enough_occurrences_raises(self):
        spec = PerspectiveSyncSpec(video_path="p1.mp4", sync_occurrence_index=2)
        detections = {10.0: {"Round Start"}, 600.0: {"Round Start"}}
        with self.assertRaises(SyncError):
            resolve_sync_time(spec, detections, sync_class="Round Start", group_gap_sec=1.0)

    def test_missing_sync_class_config_raises(self):
        spec = PerspectiveSyncSpec(video_path="p1.mp4")
        with self.assertRaises(SyncError):
            resolve_sync_time(spec, detections={10.0: {"Round Start"}}, sync_class=None)

    def test_unknown_sync_mode_raises(self):
        spec = PerspectiveSyncSpec(video_path="p1.mp4", sync_mode="telepathy")
        with self.assertRaises(SyncError):
            resolve_sync_time(spec, detections={}, sync_class="Round Start")


class ComputePerspectiveOffsetsTest(unittest.TestCase):

    def test_anchor_always_gets_zero_offset(self):
        perspectives = [
            PerspectiveSyncSpec(video_path="anchor.mp4"),
            PerspectiveSyncSpec(video_path="p2.mp4"),
        ]
        detections = {
            "anchor.mp4": {100.0: {"Round Start"}},
            "p2.mp4": {103.4: {"Round Start"}},
        }
        offsets = compute_perspective_offsets(perspectives, detections, sync_class="Round Start")
        self.assertEqual(offsets["anchor.mp4"], 0.0)
        self.assertAlmostEqual(offsets["p2.mp4"], 3.4)

    def test_global_local_time_roundtrip_matches_offset_definition(self):
        perspectives = [
            PerspectiveSyncSpec(video_path="anchor.mp4"),
            PerspectiveSyncSpec(video_path="p2.mp4"),
        ]
        detections = {
            "anchor.mp4": {50.0: {"Round Start"}},
            "p2.mp4": {55.0: {"Round Start"}},  # p2 ist 5s "spaeter dran"
        }
        offsets = compute_perspective_offsets(perspectives, detections, sync_class="Round Start")

        # Der Sync-Moment muss auf beiden Perspektiven auf dieselbe globale Zeit fallen.
        global_anchor = to_global_time(50.0, offsets["anchor.mp4"])
        global_p2 = to_global_time(55.0, offsets["p2.mp4"])
        self.assertAlmostEqual(global_anchor, global_p2)

        # Roundtrip: lokale Zeit -> global -> lokal muss identisch sein.
        local_again = to_local_time(global_p2, offsets["p2.mp4"])
        self.assertAlmostEqual(local_again, 55.0)

    def test_mixed_manual_and_yolo_sync_modes(self):
        perspectives = [
            PerspectiveSyncSpec(video_path="anchor.mp4"),
            PerspectiveSyncSpec(video_path="p2.mp4", sync_mode="manual_timecode", manual_timecode_sec=107.0),
        ]
        detections = {"anchor.mp4": {100.0: {"Round Start"}}}
        offsets = compute_perspective_offsets(perspectives, detections, sync_class="Round Start")
        self.assertEqual(offsets["anchor.mp4"], 0.0)
        self.assertAlmostEqual(offsets["p2.mp4"], 7.0)

    def test_invalid_anchor_index_raises(self):
        perspectives = [PerspectiveSyncSpec(video_path="anchor.mp4")]
        with self.assertRaises(SyncError):
            compute_perspective_offsets(perspectives, {}, sync_class="Round Start", anchor_index=5)

    def test_empty_perspectives_returns_empty_dict(self):
        self.assertEqual(compute_perspective_offsets([], {}, sync_class="Round Start"), {})


if __name__ == "__main__":
    unittest.main()
