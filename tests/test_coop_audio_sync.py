import unittest
from unittest.mock import patch

import numpy as np

from app.cutter import coop_audio_sync as cas
from app.cutter.coop_sync import SyncError


class NormalizeTest(unittest.TestCase):

    def test_zero_variance_returns_zeros(self):
        result = cas._normalize(np.array([5.0, 5.0, 5.0]))
        self.assertTrue(np.all(result == 0.0))

    def test_normalizes_to_zero_mean_unit_std(self):
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = cas._normalize(x)
        self.assertAlmostEqual(result.mean(), 0.0, places=9)
        self.assertAlmostEqual(result.std(), 1.0, places=9)


class FindBestLagTest(unittest.TestCase):

    def _signal_with_spike(self, length, spike_idx, rng, amplitude=5.0):
        x = rng.normal(0, 0.1, length)
        x[spike_idx:spike_idx + 5] += amplitude
        return x

    def test_detects_positive_lag_when_other_event_is_later(self):
        # "other" hat dasselbe Ereignis 20 Frames SPAETER in ihrem eigenen
        # Index -> andere Perspektive hat frueher aufgenommen -> offset > 0
        # (gleiche Konvention wie coop_sync.compute_perspective_offsets).
        rng = np.random.default_rng(0)
        anchor = self._signal_with_spike(300, 100, rng)
        other = self._signal_with_spike(300, 120, rng)

        lag, confidence = cas.find_best_lag(anchor, other, max_lag_frames=50)

        self.assertEqual(lag, 20)
        self.assertGreater(confidence, 0.9)

    def test_detects_negative_lag_when_other_event_is_earlier(self):
        rng = np.random.default_rng(1)
        anchor = self._signal_with_spike(300, 150, rng)
        other = self._signal_with_spike(300, 130, rng)

        lag, confidence = cas.find_best_lag(anchor, other, max_lag_frames=50)

        self.assertEqual(lag, -20)
        self.assertGreater(confidence, 0.9)

    def test_uncorrelated_noise_yields_low_confidence(self):
        rng = np.random.default_rng(2)
        anchor = rng.normal(0, 1.0, 300)
        other = rng.normal(0, 1.0, 300)

        _, confidence = cas.find_best_lag(anchor, other, max_lag_frames=50)

        self.assertLess(confidence, 0.3)

    def test_empty_overlap_returns_zero_confidence(self):
        lag, confidence = cas.find_best_lag(np.array([1.0, 2.0]), np.array([1.0, 2.0]),
                                             max_lag_frames=1, min_overlap_frames=10)
        self.assertEqual(lag, 0)
        self.assertEqual(confidence, 0.0)


class ComputeAudioCorrelationOffsetTest(unittest.TestCase):
    """Testet Retry-bei-niedriger-Konfidenz-Logik, ohne echte Audiodateien -
    load_calibration_rms wird mit synthetischen Huellkurven gemockt."""

    def _spike_signal(self, length, spike_idx, rng, amplitude=5.0):
        x = rng.normal(0, 0.1, length)
        x[spike_idx:spike_idx + 5] += amplitude
        return x

    def test_returns_offset_when_first_window_is_confident(self):
        rng = np.random.default_rng(3)
        rms_by_call = {
            ("anchor.mp4", 15.0): self._spike_signal(600, 100, rng),
            ("p2.mp4", 15.0): self._spike_signal(600, 120, rng),
        }

        def fake_load(video_path, window_sec, sr=cas.AUDIO_SR, hop_length=cas.AUDIO_HOP_LENGTH):
            return rms_by_call[(video_path, window_sec)]

        with patch.object(cas, "load_calibration_rms", fake_load):
            result = cas.compute_audio_correlation_offset("anchor.mp4", "p2.mp4", window_sec=15.0,
                                                            retry_window_sec=45.0, max_lag_sec=5.0)

        frame_duration = cas.AUDIO_HOP_LENGTH / cas.AUDIO_SR
        self.assertAlmostEqual(result["offset"], 20 * frame_duration)
        self.assertGreater(result["confidence"], 0.9)
        self.assertEqual(result["window_used_sec"], 15.0)

    def test_retries_with_larger_window_when_first_attempt_is_unsure(self):
        rng = np.random.default_rng(4)
        noise_anchor = rng.normal(0, 1.0, 600)
        noise_other = rng.normal(0, 1.0, 600)
        rng2 = np.random.default_rng(5)
        clear_anchor = self._spike_signal(1800, 500, rng2)
        clear_other = self._spike_signal(1800, 510, rng2)

        rms_by_call = {
            ("anchor.mp4", 15.0): noise_anchor,
            ("p2.mp4", 15.0): noise_other,
            ("anchor.mp4", 45.0): clear_anchor,
            ("p2.mp4", 45.0): clear_other,
        }

        def fake_load(video_path, window_sec, sr=cas.AUDIO_SR, hop_length=cas.AUDIO_HOP_LENGTH):
            return rms_by_call[(video_path, window_sec)]

        with patch.object(cas, "load_calibration_rms", fake_load):
            result = cas.compute_audio_correlation_offset("anchor.mp4", "p2.mp4", window_sec=15.0,
                                                            retry_window_sec=45.0, max_lag_sec=5.0)

        self.assertEqual(result["window_used_sec"], 45.0)

    def test_raises_sync_error_when_even_retry_is_unsure(self):
        rng = np.random.default_rng(6)

        def fake_load(video_path, window_sec, sr=cas.AUDIO_SR, hop_length=cas.AUDIO_HOP_LENGTH):
            return rng.normal(0, 1.0, 600)

        with patch.object(cas, "load_calibration_rms", fake_load):
            with self.assertRaises(SyncError):
                cas.compute_audio_correlation_offset("anchor.mp4", "p2.mp4", window_sec=15.0,
                                                      retry_window_sec=45.0, max_lag_sec=5.0)


if __name__ == "__main__":
    unittest.main()
