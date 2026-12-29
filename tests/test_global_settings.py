import tempfile
import unittest
from pathlib import Path
from unittest import mock

import config.global_settings as global_settings
from app.webui.server import Core


class GlobalSettingsPersistenceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        patcher = mock.patch.object(global_settings, "SETTINGS_FILE", Path(self.tmp.name) / "global_settings.json")
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_llm_and_whisper_settings_survive_a_restart(self):
        core = Core()
        core.cfg.llm_model = "qwen3:14b"
        core.cfg.whisper_model_size = "large-v3"
        core.cfg.whisper_audio_track = 2
        core._persist_global_cfg()

        restarted = Core()
        self.assertEqual(
            (restarted.cfg.llm_model, restarted.cfg.whisper_model_size, restarted.cfg.whisper_audio_track),
            ("qwen3:14b", "large-v3", 2))

    def test_only_deviations_are_stored_and_defaults_remove_the_file(self):
        core = Core()
        core.cfg.llm_model = "qwen3:14b"
        core._persist_global_cfg()
        self.assertEqual(global_settings.get_global_settings(), {"llm_model": "qwen3:14b"})

        core.cfg.llm_model = type(core.cfg)().llm_model
        core._persist_global_cfg()
        self.assertFalse(global_settings.SETTINGS_FILE.exists())

    def test_reset_keeps_global_settings(self):
        core = Core()
        core.cfg.llm_model = "qwen3:14b"
        core.cfg.cluster_max_gap_sec = 9.0
        with mock.patch("app.webui.server.save_game_settings"):  # nicht die echte game_settings.json ueberschreiben
            core.reset_settings()
        self.assertEqual(core.cfg.llm_model, "qwen3:14b")
        self.assertNotEqual(core.cfg.cluster_max_gap_sec, 9.0)


if __name__ == "__main__":
    unittest.main()
