import unittest
from unittest.mock import AsyncMock, Mock, patch

from core.services.speaker import SpeakerManager
from core.t3_code import DEFAULT_RULE_PROMPT, rule_prompt
from core.t3_code_conversation import T3CodeConversationController, play_reply


class T3PlaybackTests(unittest.IsolatedAsyncioTestCase):
    async def test_empty_shell_result_is_a_failure_not_a_crash(self):
        xiaoai = Mock(run_shell=AsyncMock(return_value=""))
        with patch("core.services.speaker.get_xiaoai", return_value=xiaoai):
            self.assertFalse(await SpeakerManager().play(text="你好"))

    async def test_long_reply_is_not_cut_off_after_30_seconds(self):
        xiaoai = Mock(run_shell=AsyncMock(return_value='{"exit_code": 0}'))
        controller = T3CodeConversationController.__new__(T3CodeConversationController)
        with patch("core.services.speaker.get_xiaoai", return_value=xiaoai), patch(
            "core.ref.get_speaker", return_value=SpeakerManager()
        ):
            await controller._play_tts("很长的回复" * 100)
        self.assertGreaterEqual(xiaoai.run_shell.await_args.kwargs["timeout"], 5 * 60 * 1000)

    async def test_reply_uses_xiaoai_voice_unless_configured(self):
        cases = [
            ({}, ("xiaoai", None)),
            ({"tts_provider": "doubao"}, ("doubao", None)),
            ({"tts_speaker": "S_voice"}, ("", "S_voice")),
        ]
        for config, expected in cases:
            manager = Mock(get_app_config=Mock(return_value=config))
            with patch("core.t3_code_conversation.ConfigManager.instance", return_value=manager), patch(
                "core.t3_code_conversation.TTSRouter.play", new=AsyncMock()
            ) as play:
                await play_reply("你好")
            kwargs = play.await_args.kwargs
            self.assertEqual((kwargs["configured_provider"], kwargs["tts_speaker"]), expected)

    async def test_single_command_reply_uses_configured_provider(self):
        from core.app import MainApp

        app = MainApp.__new__(MainApp)
        speaker = Mock(play=AsyncMock())
        with patch("core.t3_code.run_voice_task", new=AsyncMock(return_value="完成了")), patch(
            "core.t3_code_conversation.play_reply", new=AsyncMock()
        ) as play:
            await app._run_t3_voice_task("检查测试", speaker)
        play.assert_awaited_once_with("完成了")


class T3RulePromptTests(unittest.TestCase):
    def test_default_custom_and_disabled(self):
        for config, expected in [({}, DEFAULT_RULE_PROMPT), ({"rule_prompt": "简短点"}, "简短点"), ({"rule_prompt": ""}, "")]:
            module = Mock(APP_CONFIG={"t3_code": config})
            with patch("core.t3_code.ensure_config_module_loaded", return_value=module):
                self.assertEqual(rule_prompt(), expected)


if __name__ == "__main__":
    unittest.main()
