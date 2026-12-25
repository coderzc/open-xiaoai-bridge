import unittest
from unittest.mock import AsyncMock, Mock, patch

from core.services.speaker import SpeakerManager
from core.t3_code_conversation import T3CodeConversationController


class T3PlaybackTests(unittest.IsolatedAsyncioTestCase):
    async def test_empty_shell_result_is_a_failure_not_a_crash(self):
        xiaoai = Mock(run_shell=AsyncMock(return_value=""))
        with patch("core.services.speaker.get_xiaoai", return_value=xiaoai):
            self.assertFalse(await SpeakerManager().play(text="你好"))

    async def test_long_reply_is_not_cut_off_after_30_seconds(self):
        xiaoai = Mock(run_shell=AsyncMock(return_value='{"exit_code": 0}'))
        controller = T3CodeConversationController.__new__(T3CodeConversationController)
        with patch("core.services.speaker.get_xiaoai", return_value=xiaoai), patch(
            "core.t3_code_conversation.get_speaker", return_value=SpeakerManager()
        ):
            await controller._play_tts("很长的回复" * 100)
        self.assertGreaterEqual(xiaoai.run_shell.await_args.kwargs["timeout"], 5 * 60 * 1000)


if __name__ == "__main__":
    unittest.main()
