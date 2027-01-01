import json
import unittest

from core.services.tts.doubao import DoubaoTTS


class DoubaoPlaybackTests(unittest.TestCase):
    def test_mixed_agents(self):
        config = {"app_id": "app", "access_key": "old", "api_key": "new"}
        voice = "multi_female_tuanzi_v3_uranus_bigtts"
        args = DoubaoTTS.for_playback(config, voice).playback_args()
        self.assertEqual(args["v3"][0], "new")
        self.assertEqual(args["access_key"], "")
        for speaker, model in [
            ("S_test", "seed-icl-2.0"),
            ("zh_female_vv_uranus_bigtts", "seed-tts-2.0"),
            ("zh_female_shuangkuaisisi_moon_bigtts", "seed-tts-1.0"),
        ]:
            args = DoubaoTTS.for_playback(config, speaker).playback_args()
            self.assertNotIn("v3", args)
            self.assertEqual(args["resource_id"], model)

    def test_clone(self):
        options = {"voice_settings": {"similarity_boost": True, "fidelity_boost": False}}
        config = {"version": "3.0", "api_key": "new", "v3_options": options}
        args = DoubaoTTS.for_playback(config, "S_test").playback_args()
        self.assertEqual(json.loads(args["v3"][1]), options)
        self.assertEqual(args["speaker"], "S_test")

    def test_missing_key_does_not_downgrade(self):
        with self.assertRaisesRegex(ValueError, "api_key"):
            DoubaoTTS.for_playback({"version": "3.0", "app_id": "app", "access_key": "old"}, "S_test")
