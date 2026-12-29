import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from app.scoring import transcriber


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg/ffprobe nicht installiert")
class AudioTrackTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.two_tracks = os.path.join(cls.tmp.name, "two.mkv")
        cls.one_track = os.path.join(cls.tmp.name, "one.mkv")
        base = ["ffmpeg", "-hide_banner", "-v", "error", "-y", "-f", "lavfi", "-i", "color=size=64x64:rate=5:duration=2",
                "-f", "lavfi", "-i", "sine=frequency=300:duration=2"]
        subprocess.run(base + ["-f", "lavfi", "-i", "sine=frequency=900:duration=2", "-map", "0:v", "-map", "1:a",
                               "-map", "2:a", cls.two_tracks], check=True)
        subprocess.run(base + ["-map", "0:v", "-map", "1:a", cls.one_track], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_counts_audio_streams(self):
        self.assertEqual(transcriber.count_audio_streams(self.two_tracks), 2)
        self.assertEqual(transcriber.count_audio_streams(self.one_track), 1)

    def test_selected_track_is_extracted_to_temp_wav_and_removed_afterwards(self):
        with transcriber._audio_source(self.two_tracks, 2) as path:
            extracted = path
            self.assertTrue(path.endswith(".wav") and os.path.getsize(path) > 0)
        self.assertFalse(os.path.exists(extracted))

    def test_default_and_unavailable_tracks_use_the_video_itself(self):
        for track in (0, 3):  # 0 = Standard, 3 = gibt es nicht -> Fallback auf Spur 1
            with transcriber._audio_source(self.two_tracks, track) as path:
                self.assertEqual(path, self.two_tracks)
        with transcriber._audio_source(self.one_track, 1) as path:
            self.assertEqual(path, self.one_track)

    def test_transcribe_passes_track_audio_and_prompt_to_whisper_and_caches_per_setting(self):
        seen = {}

        class FakeModel:
            def transcribe(self, audio, **kwargs):
                seen.update(audio=audio, exists=os.path.exists(audio), **kwargs)
                word = types.SimpleNamespace(start=0.0, end=0.5)
                seg = types.SimpleNamespace(start=0.0, end=1.0, text=" Hallo ", words=[word])
                return iter([seg]), types.SimpleNamespace(duration=2.0)

        with tempfile.TemporaryDirectory() as cache_dir, \
                mock.patch.object(transcriber, "_TRANSCRIPT_CACHE_DIR", Path(cache_dir)), \
                mock.patch.object(transcriber, "_get_model", return_value=FakeModel()):
            segments = transcriber.transcribe_audio(self.two_tracks, audio_track=2, initial_prompt="  Arquator, BF6 ")
            self.assertEqual([s.text for s in segments], ["Hallo"])
            self.assertTrue(seen["audio"].endswith(".wav") and seen["exists"])
            self.assertEqual(seen["initial_prompt"], "Arquator, BF6")
            self.assertFalse(os.path.exists(seen["audio"]))

            # identische Einstellungen -> Cache, andere Spur/Prompt -> neue Transkription
            seen.clear()
            transcriber.transcribe_audio(self.two_tracks, audio_track=2, initial_prompt="Arquator, BF6")
            self.assertEqual(seen, {})
            transcriber.transcribe_audio(self.two_tracks, audio_track=1, initial_prompt="Arquator, BF6")
            self.assertTrue(seen)


if __name__ == "__main__":
    unittest.main()
