import asyncio
import json
import sys
import types
import unittest
from unittest.mock import AsyncMock, patch

from aiohttp.test_utils import TestClient, TestServer

from core.services.playlist import PlaylistManager

sys.modules.setdefault("open_xiaoai_server", types.SimpleNamespace())


class FakeSpeaker:
    def __init__(self, play_ok=True, resume_ok=True, status="idle"):
        self.play_calls: list[dict] = []
        self.set_playing_calls: list[bool] = []
        self.stop_calls: int = 0
        self.play_ok = play_ok
        self.resume_ok = resume_ok
        self.status = status

    async def get_playing(self, sync=False):
        return self.status

    async def play(self, text=None, url=None, blocking=True, timeout=10000):
        await asyncio.sleep(0)
        self.play_calls.append({"text": text, "url": url, "blocking": blocking})
        if callable(self.play_ok):
            return self.play_ok(url)
        return self.play_ok

    async def set_playing(self, playing=True):
        self.set_playing_calls.append(playing)
        return self.resume_ok

    async def stop_device_audio(self):
        self.stop_calls += 1


class FakeRequest:
    def __init__(self, body):
        self._body = body
        self.can_read_body = body is not None

    async def json(self):
        return self._body


class PlaylistManagerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.manager = PlaylistManager()
        self.manager.ADVANCE_DEBOUNCE_SECONDS = 0.02
        self.manager.STARTUP_TIMEOUT_SECONDS = 0.05
        self.speaker = FakeSpeaker()

        speaker_patch = patch("core.services.playlist.get_speaker", return_value=self.speaker)
        exit_patch = patch.object(
            self.manager, "_exit_external_conversations", new=AsyncMock()
        )
        speaker_patch.start()
        exit_patch.start()
        self.addCleanup(speaker_patch.stop)
        self.addCleanup(exit_patch.stop)

    def tearDown(self):
        self.manager.clear()

    async def _finish_current_track(self):
        self.manager.on_playing_status("playing")
        self.manager.on_playing_status("idle")
        await asyncio.sleep(0.06)

    async def test_auto_advances_on_natural_playing_to_idle(self):
        status = await self.manager.play_urls(
            [
                {"url": "http://example/1", "title": "Song 1", "artist": "A"},
                {"url": "http://example/2", "title": "Song 2", "artist": "B"},
            ],
            announce="Playing first track",
        )
        self.assertTrue(status["started"])
        self.assertEqual(status["index"], 0)
        self.assertEqual(status["total"], 2)
        self.assertEqual(self.speaker.play_calls[0]["text"], "Playing first track")
        self.assertEqual(self.speaker.play_calls[1]["url"], "http://example/1")

        await self._finish_current_track()
        self.assertEqual(self.manager.index, 1)
        self.assertEqual(self.speaker.play_calls[-1]["url"], "http://example/2")

        # Stops after the final track when loop_mode is "none".
        await self._finish_current_track()
        self.assertFalse(self.manager.active)
        self.assertEqual(self.manager.state, "idle")
        self.assertEqual(len(self.speaker.play_calls), 3)

    async def test_paused_and_debounce_do_not_auto_advance(self):
        await self.manager.play_urls(["http://example/1", "http://example/2"])
        self.manager.on_playing_status("playing")
        # Brief idle -> playing within debounce must not advance.
        self.manager.on_playing_status("idle")
        self.manager.on_playing_status("playing")
        await asyncio.sleep(0.06)
        self.assertEqual(self.manager.index, 0)

        # Paused -> idle must not advance.
        self.manager.on_playing_status("paused")
        self.manager.on_playing_status("idle")
        await asyncio.sleep(0.06)
        self.assertEqual(self.manager.index, 0)
        self.assertEqual(self.manager.state, "paused")
        self.assertEqual(len(self.speaker.play_calls), 1)

    async def test_interrupt_resume_and_manual_step(self):
        await self.manager.play_urls(["http://example/1", "http://example/2"])
        self.manager.on_playing_status("playing")
        self.manager.on_interrupt("wakeup_interrupt")
        # XiaoAI native TTS reply emits playing/idle while interrupted; queue must stay intact.
        self.manager.on_playing_status("playing")
        self.manager.on_playing_status("idle")
        await asyncio.sleep(0.06)

        self.assertFalse(self.manager.active)
        self.assertEqual(self.manager.state, "interrupted")
        self.assertEqual(len(self.manager.items), 2)

        # Resume from paused uses speaker.set_playing(True).
        self.speaker.status = "paused"
        resumed = await self.manager.resume()
        self.assertTrue(resumed["started"])
        self.assertTrue(self.manager.active)
        self.assertEqual(self.speaker.set_playing_calls, [True])

        # Resume while already playing is a no-op.
        self.manager.on_playing_status("playing")
        self.speaker.status = "playing"
        self.assertTrue((await self.manager.resume())["started"])
        self.assertEqual(len(self.speaker.play_calls), 1)

        # Resume from idle replays the current queued item.
        self.manager.on_interrupt("api_interrupt")
        self.speaker.status = "idle"
        replayed = await self.manager.resume()
        self.assertTrue(replayed["started"])
        self.assertEqual(self.speaker.play_calls[-1]["url"], "http://example/1")

        await self.manager.next_track()
        self.assertEqual(self.manager.index, 1)
        await self.manager.prev_track()
        self.assertEqual(self.manager.index, 0)

    async def test_cleared_queue_is_not_rearmed_by_resume(self):
        await self.manager.play_urls(["http://old/1", "http://old/2"])
        self.manager.on_playing_status("playing")
        self.manager.on_interrupt("wakeup_interrupt")

        # XiaoAI's own AudioPlayer.Play clears the suspended playlist.
        self.manager.dispatch_clear()
        self.assertEqual(self.manager.items, [])

        self.speaker.status = "paused"
        resumed = await self.manager.resume()
        self.assertTrue(resumed["started"])
        self.assertFalse(self.manager.active)

    async def test_interrupt_serializes_after_inflight_play_rpc(self):
        rpc_started = asyncio.Event()
        release_rpc = asyncio.Event()
        commands = []

        async def play(**kwargs):
            rpc_started.set()
            await release_rpc.wait()
            commands.append("play")
            return True

        async def stop_device():
            commands.append("stop")

        self.speaker.play = play
        playback = asyncio.create_task(self.manager.play_urls(["http://example/1"]))
        await rpc_started.wait()
        interrupt = asyncio.create_task(self.manager.interrupt("api_interrupt", stop_device))
        await asyncio.sleep(0)
        release_rpc.set()

        result, _ = await asyncio.gather(playback, interrupt)
        self.assertFalse(result["started"])
        self.assertEqual(commands, ["play", "stop"])

    async def test_cross_loop_calls_forward_to_main_loop(self):
        main_loop = asyncio.get_running_loop()
        fake_app = types.SimpleNamespace(loop=main_loop)
        with patch("core.services.playlist.get_app", return_value=fake_app):
            await self.manager.play_urls(["http://example/1", "http://example/2"])

            def call_from_other_loop():
                async def runner():
                    res = await self.manager.next_track()
                    self.assertTrue(res["started"])
                    await self.manager.interrupt("xiaoai_pause", self.speaker.stop_device_audio)

                asyncio.run(runner())

            await asyncio.to_thread(call_from_other_loop)
            self.assertEqual(self.manager.index, 1)
            self.assertEqual(self.manager.state, "interrupted")
            self.assertEqual(self.speaker.stop_calls, 1)

    async def test_loop_list_and_single_modes(self):
        await self.manager.play_urls(
            ["http://example/1", "http://example/2"],
            start_index=1,
            loop_mode="list",
        )
        await self._finish_current_track()
        self.assertEqual(self.manager.index, 0)

        self.manager.loop_mode = "single"
        await self._finish_current_track()
        self.assertEqual(self.manager.index, 0)
        self.assertEqual(self.speaker.play_calls[-1]["url"], "http://example/1")

    async def test_loop_random_mode_and_history(self):
        urls = [f"http://example/{i}" for i in range(4)]
        status = await self.manager.play_urls(urls, loop_mode="random")
        self.assertTrue(status["started"])
        seen = [self.manager.index]

        for _ in range(3):
            prev_idx = self.manager.index
            await self._finish_current_track()
            self.assertNotEqual(self.manager.index, prev_idx)
            seen.append(self.manager.index)

        self.assertEqual(sorted(seen), [0, 1, 2, 3])

        # Crossing reshuffle boundary must not immediately repeat, and prev steps back.
        last_idx = self.manager.index
        await self.manager.next_track()
        self.assertNotEqual(self.manager.index, last_idx)
        await self.manager.prev_track()
        self.assertEqual(self.manager.index, last_idx)

        # 2-track random queue prev then next must not repeat track 1.
        await self.manager.play_urls(
            ["http://example/0", "http://example/1"],
            start_index=0,
            loop_mode="random",
        )
        await self.manager.prev_track()
        self.assertEqual(self.manager.index, 1)
        await self.manager.next_track()
        self.assertEqual(self.manager.index, 0)

    async def test_startup_watchdog_and_failure_cap(self):
        # Watchdog promotes starting -> playing when speaker is already playing.
        self.speaker.status = "playing"
        await self.manager.play_urls(["http://example/1", "http://example/2"])
        await asyncio.sleep(0.08)
        self.assertEqual(self.manager.state, "playing")
        self.assertEqual(self.manager.index, 0)

        # Startup timeout skips failed URLs and stops at MAX_CONSECUTIVE_FAILURES.
        self.speaker.status = "idle"
        self.speaker.play_calls.clear()
        self.manager.MAX_CONSECUTIVE_FAILURES = 2
        await self.manager.play_urls(["http://bad/1", "http://bad/2", "http://bad/3"])
        await asyncio.sleep(0.18)
        self.assertFalse(self.manager.active)
        self.assertEqual(self.manager.state, "idle")
        self.assertEqual(len(self.speaker.play_calls), 2)

    async def test_reply_tts_skips_while_playlist_active(self):
        with patch("core.utils.config.ConfigManager.instance", return_value=object()):
            from core.services.tts.router import TTSRouter

        with (
            patch("core.services.playlist.PlaylistManager.instance", return_value=self.manager),
            patch("core.ref.get_speaker", return_value=self.speaker),
        ):
            await self.manager.play_urls(["http://example/1"])
            calls_before = len(self.speaker.play_calls)
            await TTSRouter.play("Now playing", configured_provider="xiaoai", tts_speaker="xiaoai")
            self.assertEqual(len(self.speaker.play_calls), calls_before)

            self.manager.on_interrupt("wakeup_interrupt")
            await TTSRouter.play("Sunny today", configured_provider="xiaoai", tts_speaker="xiaoai")
            self.assertEqual(self.speaker.play_calls[-1]["text"], "Sunny today")

    async def test_http_native_takeover_and_resume(self):
        from core.services.api_server import APIServer
        from core.services.speaker import CommandResult, SpeakerManager

        self.enterContext(patch("core.ref.GLOBAL_STATES", {}))
        from core.xiaoai import XiaoAI

        speaker = SpeakerManager()
        commands = []
        spoken = asyncio.Event()

        async def run_shell(script, timeout=10000):
            commands.append((script, timeout))
            if "text_to_speech" in script:
                spoken.set()
            return CommandResult('{"code": 0}', "", 0)

        with (
            patch.object(PlaylistManager, "_instance", self.manager),
            patch("core.services.playlist.get_speaker", return_value=speaker),
            patch.object(SpeakerManager, "run_shell", side_effect=run_shell),
            patch("core.services.speaker.open_xiaoai_server.stop_playing", create=True, new=AsyncMock()),
        ):
            async with TestClient(TestServer(APIServer().app)) as client:
                async def post(path, **data):
                    response = await client.post("/api/play/" + path, json=data)
                    self.assertEqual(response.status, 200)
                    self.assertTrue((await response.json())["success"])

                async def status(value):
                    await XiaoAI.on_event(json.dumps({"event": "playing", "data": value}))

                await post("urls", urls=["a", "b", "c"], start_index=1)
                for blocking in (False, True):
                    await status("playing")
                    await post("text", text="hello", blocking=blocking)
                    if not blocking:
                        await asyncio.wait_for(spoken.wait(), timeout=2)
                    self.assertIn("mphelper pause", commands[-2][0])
                    self.assertIn("tts_play.sh" if blocking else "text_to_speech", commands[-1][0])
                    await status("playing")
                    await status("idle")
                    queue = await (await client.get("/api/play/queue")).json()
                    self.assertEqual(queue["data"]["state"], "interrupted")
                    self.assertEqual(queue["data"]["index"], 1)
                    self.assertIsNone(self.manager._advance_task)
                    await post("resume")
                    self.assertIn('"b"', commands[-1][0])

                await post("url", url="solo", blocking=True, timeout=65432)
                self.assertIn("mphelper pause", commands[-2][0])
                self.assertEqual(commands[-1], ("miplayer -f solo", 65432))
                self.assertEqual(self.manager.items, [])

                await post("urls", urls=["last"])
                count = len(commands)
                response = await client.delete("/api/play/queue")
                self.assertEqual(response.status, 200)
                self.assertEqual(len(commands), count)

    async def test_background_text_is_disarmed_before_ack_and_can_be_superseded(self):
        from core.services.api_server import APIServer

        await self.manager.play_urls(["old"])
        with (
            patch.object(PlaylistManager, "_instance", self.manager),
            patch("core.services.api_server.get_speaker", return_value=self.speaker),
        ):
            response = await APIServer().handle_play_text(FakeRequest({"text": "hello"}))
            self.assertEqual(response.status, 200)
            self.assertEqual(self.manager.state, "interrupted")
            replacement = self.manager.play_url_in_background("new")
            self.assertTrue((await replacement)["started"])
            self.assertEqual([call["url"] for call in self.speaker.play_calls], ["old", "new"])

    async def test_replacement_during_stop_cannot_start_stale_blocking_url(self):
        from core.services.api_server import APIServer

        await self.manager.play_urls(["old"])
        stopping, release = asyncio.Event(), asyncio.Event()

        async def stop():
            stopping.set()
            await release.wait()

        self.speaker.stop_device_audio = stop
        with (
            patch.object(PlaylistManager, "_instance", self.manager),
            patch("core.services.api_server.get_speaker", return_value=self.speaker),
        ):
            request = FakeRequest({"url": "solo", "blocking": True})
            task = asyncio.create_task(APIServer().handle_play_url(request))
            await asyncio.wait_for(stopping.wait(), timeout=2)
            replacement = self.manager.play_url_in_background("new")
            release.set()
            response = await task
            self.assertIn(b'"success": false', response.body)
            self.assertTrue((await replacement)["started"])
            self.assertEqual([call["url"] for call in self.speaker.play_calls], ["old", "new"])

    async def test_blocking_url_does_not_hold_lock_until_playback_ends(self):
        from core.services.api_server import APIServer

        started, release = asyncio.Event(), asyncio.Event()

        async def play(**kwargs):
            started.set()
            await release.wait()
            return False

        self.speaker.play = play
        with (
            patch.object(PlaylistManager, "_instance", self.manager),
            patch("core.services.api_server.get_speaker", return_value=self.speaker),
        ):
            server = APIServer()
            request = FakeRequest({"url": "long", "blocking": True})
            task = asyncio.create_task(server.handle_play_url(request))
            await asyncio.wait_for(started.wait(), timeout=2)
            self.assertIsNone(self.manager.response_tts_generation())
            response = await asyncio.wait_for(server.handle_stop(FakeRequest(None)), timeout=2)
            self.assertEqual(response.status, 200)
            self.assertEqual(self.speaker.stop_calls, 1)
            self.assertIsNotNone(self.manager.response_tts_generation())
            release.set()
            await task

    async def test_announcement_and_interrupt_are_serialized(self):
        entered, release = asyncio.Event(), asyncio.Event()
        commands = []

        async def play(**kwargs):
            entered.set()
            await release.wait()
            commands.append(kwargs.get("text") or kwargs["url"])
            return True

        async def stop():
            commands.append("stop")

        self.speaker.play = play
        task = asyncio.create_task(self.manager.play_urls(["old"], announce="intro"))
        await asyncio.wait_for(entered.wait(), timeout=2)
        self.assertIsNone(self.manager.response_tts_generation())
        interrupted = asyncio.Event()
        original = self.manager.on_interrupt

        def interrupt(reason):
            original(reason)
            interrupted.set()

        with patch.object(self.manager, "on_interrupt", interrupt):
            stopping = asyncio.create_task(self.manager.interrupt("test", stop))
            await asyncio.wait_for(interrupted.wait(), timeout=2)
            self.assertEqual(commands, [])
            self.assertFalse(self.manager.active)
            release.set()
            self.assertFalse((await task)["started"])
            await stopping
        self.assertEqual(commands, ["intro", "stop"])

    async def test_superseded_announcement_is_skipped_after_lock_wait(self):
        entered = asyncio.Event()
        original = self.manager._load_queue

        def load(*args):
            result = original(*args)
            entered.set()
            return result

        with patch.object(self.manager, "_load_queue", load):
            async with self.manager._device_lock:
                old = asyncio.create_task(self.manager.play_urls(
                    ["old"], announce="intro", exit_conversation=False
                ))
                await asyncio.wait_for(entered.wait(), timeout=2)
                new = self.manager.play_url_in_background("new")
            self.assertFalse((await old)["started"])
            self.assertTrue((await new)["started"])
        self.assertEqual([call["url"] for call in self.speaker.play_calls], ["new"])

    async def test_response_tts_loses_ownership_during_synthesis(self):
        from core.services.tts.router import OpenAITTS, TTSRouter

        for provider, fail in (("openai", False), ("mlx_audio", True)):
            with self.subTest(provider=provider):
                self.manager.clear()
                entered, release = asyncio.Event(), asyncio.Event()

                async def synthesize(text):
                    entered.set()
                    await release.wait()
                    if fail:
                        raise RuntimeError("provider failed")
                    return b"audio"

                speaker = AsyncMock()
                with (
                    patch.object(PlaylistManager, "_instance", self.manager),
                    patch("core.ref.get_speaker", return_value=speaker),
                    patch("core.utils.config.ConfigManager.get_app_config", return_value={}),
                    patch.object(OpenAITTS, "synthesize", side_effect=synthesize),
                ):
                    task = asyncio.create_task(TTSRouter.play(
                        "old reply", configured_provider=provider, tts_speaker="alloy"
                    ))
                    await asyncio.wait_for(entered.wait(), timeout=2)
                    await self.manager.play_urls(["music"])
                    if fail:
                        self.manager.on_interrupt()
                    release.set()
                    await task
                    speaker.play_server_file.assert_not_awaited()
                    speaker.play.assert_not_awaited()

    async def test_api_endpoints(self):
        failing_speaker = FakeSpeaker(play_ok=False)

        # Patch ConfigManager.instance before importing APIServer so tests never touch config.py.
        with patch("core.utils.config.ConfigManager.instance", return_value=object()):
            from core.services.api_server import APIServer

            server = APIServer(host="127.0.0.1", port=0)
            with (
                patch("core.services.api_server.PlaylistManager.instance", return_value=self.manager),
                patch("core.services.api_server.get_speaker", return_value=failing_speaker),
                patch("core.services.playlist.get_speaker", return_value=failing_speaker),
            ):
                resp = await server.handle_play_urls(
                    FakeRequest({"urls": ["http://bad/1", "http://bad/2"]})
                )
                self.assertEqual(resp.status, 502)
                self.assertIn(b'"success": false', resp.body)

                resp = await server.handle_play_urls(FakeRequest({"urls": "http://bad/1"}))
                self.assertEqual(resp.status, 400)

            # Non-blocking /api/play/url responds immediately and caps RPC timeout.
            self.speaker.play = AsyncMock(return_value=True)
            with (
                patch("core.services.api_server.PlaylistManager.instance", return_value=self.manager),
                patch("core.services.api_server.get_speaker", return_value=self.speaker),
            ):
                resp = await server.handle_play_url(
                    FakeRequest({"url": "http://example/1", "timeout": 65432})
                )
                self.assertEqual(resp.status, 200)
                await asyncio.sleep(0.02)
                self.speaker.play.assert_awaited_once_with(
                    url="http://example/1",
                    blocking=False,
                    timeout=int(self.manager.PLAY_RPC_TIMEOUT_SECONDS * 1000),
                )

            self.manager.clear()
            with (
                patch("core.services.api_server.PlaylistManager.instance", return_value=self.manager),
                patch("core.services.api_server.get_speaker", return_value=self.speaker),
                patch("core.services.playlist.get_speaker", return_value=None),
            ):
                resp = await server.handle_play_next(FakeRequest(None))
                self.assertEqual(resp.status, 400)
                resp = await server.handle_play_resume(FakeRequest(None))
                self.assertEqual(resp.status, 503)


if __name__ == "__main__":
    unittest.main()
