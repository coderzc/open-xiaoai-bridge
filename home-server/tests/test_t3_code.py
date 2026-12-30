import asyncio
from base64 import urlsafe_b64encode
import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, Mock, call, patch

from aiohttp import web

from config import APP_CONFIG
from core import t3_code
from core.t3_code import T3AuthError, T3CodeError, check_connection, mcp_url, run_voice_task
from core.t3_code_conversation import T3CodeConversationController, T3ConversationBackend
from core.wakeup_session import WakeupSessionManager


class T3CodeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls = []
        self.reject_from = None  # RPC method from which the server answers 401
        self.enterContext(patch.object(t3_code, "_last_expiry_notice", None))
        self.send_run_id = "run-1"
        self.next_wait = [
            {"runId": "run-1", "status": "running", "timedOut": True},
            {"runId": "run-1", "status": "completed", "output": {"summary": "测试通过"}},
        ]
        app = web.Application()
        app.router.add_post("/mcp", self.handle_rpc)
        server = web.AppRunner(app)
        await server.setup()
        self.addAsyncCleanup(server.cleanup)
        await web.TCPSite(server, "127.0.0.1", 0).start()
        url = f"http://127.0.0.1:{server.addresses[0][1]}/mcp"
        directory = self.enterContext(TemporaryDirectory())
        path = Path(directory) / "t3.json"
        path.write_text(json.dumps({"url": url, "access_token": "test-token"}))
        self.settings = {
            "mcp_url": url,
            "project_id": "project-1",
            "auth_file": str(path),
            "worktree_base": "origin/main",
        }
        self.enterContext(patch.dict(APP_CONFIG, {"t3_code": self.settings}))

    async def handle_rpc(self, request):
        self.assertEqual(request.headers["Authorization"], "Bearer test-token")
        rpc = await request.json()
        if self.reject_from == rpc["method"]:
            return web.Response(status=401)
        if rpc["method"] == "initialize":
            result = {
                "protocolVersion": rpc["params"]["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "test-t3", "version": "1"},
            }
        elif rpc["method"] == "notifications/initialized":
            return web.Response(status=202)
        elif rpc["method"] == "tools/list":
            result = {"tools": [
                {"name": name, "inputSchema": {"type": "object"}}
                for name in ("t3_thread_launch", "t3_thread_send", "t3_thread_wait", "t3_thread_interrupt")
            ]}
        else:
            self.assertEqual(rpc["method"], "tools/call")
            name = rpc["params"]["name"]
            self.calls.append((name, rpc["params"]["arguments"]))
            if name == "t3_thread_launch":
                data = {"threadId": "thread-1", "runId": "run-1"}
            elif name == "t3_thread_interrupt":
                data = {"threadId": rpc["params"]["arguments"]["threadId"], "status": "idle"}
            elif name == "t3_thread_send":
                data = {"threadId": rpc["params"]["arguments"]["threadId"], "runId": self.send_run_id, "delivery": "queued"}
            else:
                self.assertEqual(name, "t3_thread_wait")
                data = self.next_wait.pop(0)
            result = {"content": [], "structuredContent": data}
        return web.json_response({"jsonrpc": "2.0", "id": rpc["id"], "result": result})

    async def test_launch_and_wait_for_exact_run(self):
        accepted = AsyncMock()
        self.assertEqual(await run_voice_task("检查测试", accepted), "测试通过")
        accepted.assert_awaited_once()
        launch, *waits = self.calls
        self.assertEqual(launch[1]["projectId"], "project-1")
        self.assertEqual(launch[1]["runtimeMode"], "approval-required")
        self.assertEqual(launch[1]["workspaceStrategy"]["baseRef"], "origin/main")
        self.assertEqual([args["runId"] for _, args in waits], ["run-1", "run-1"])

    async def test_waiting_for_approval(self):
        self.next_wait = [{"runId": "run-1", "status": "waiting", "timedOut": True}]
        self.assertIn("等待你确认", await run_voice_task("检查测试", AsyncMock()))
        self.assertEqual(len(self.calls), 2)

    async def test_fixed_thread_interrupts_then_sends_without_project(self):
        self.next_wait = [
            {"runId": "run-1", "status": "completed", "output": {"summary": "测试通过"}},
        ]
        with patch.dict(self.settings, {"thread_id": "fixed-thread", "project_id": ""}):
            self.assertEqual(await run_voice_task("继续检查", AsyncMock()), "测试通过")
        (interrupt, interrupted), (send, arguments), (wait, target) = self.calls
        self.assertEqual(interrupt, "t3_thread_interrupt")
        self.assertEqual(interrupted, {"threadId": "fixed-thread"})
        self.assertEqual(send, "t3_thread_send")
        self.assertEqual(arguments["threadId"], "fixed-thread")
        self.assertEqual(arguments["mode"], "queue")
        self.assertNotIn("workspaceStrategy", arguments)
        self.assertEqual(wait, "t3_thread_wait")
        self.assertEqual(target["threadId"], "fixed-thread")
        self.assertEqual(target["runId"], "run-1")

    async def test_run_interrupted_by_a_newer_command_stays_silent(self):
        async def newer_command():
            t3_code._latest_command += 1

        self.next_wait = [{"runId": "run-1", "status": "interrupted"}]
        self.assertIsNone(await run_voice_task("检查测试", newer_command))

        # Interrupted from T3 Code itself: still report it
        self.next_wait = [{"runId": "run-1", "status": "interrupted"}]
        self.assertIn("未完成", await run_voice_task("检查测试", AsyncMock()))

    async def test_automatic_thread_is_persisted_and_reused(self):
        self.next_wait = [{"runId": "run-1", "status": "completed"}]
        await run_voice_task("检查测试", AsyncMock())

        state_path = Path(self.settings["auth_file"] + ".threads.json")
        self.assertEqual(list(json.loads(state_path.read_text()).values()), ["thread-1"])

        self.send_run_id = "run-2"
        self.next_wait = [{"runId": "run-2", "status": "completed", "output": {"summary": "继续检查"}}]
        self.assertEqual(await run_voice_task("接着检查", AsyncMock()), "继续检查")
        self.assertEqual([name for name, _ in self.calls], [
            "t3_thread_launch", "t3_thread_wait", "t3_thread_interrupt", "t3_thread_send", "t3_thread_wait",
        ])
        self.assertEqual(self.calls[3][1]["threadId"], "thread-1")
        self.assertEqual(self.calls[4][1]["runId"], "run-2")

    async def test_runtime_mode_change_launches_separate_thread(self):
        self.next_wait = [{"runId": "run-1", "status": "completed"}]
        await run_voice_task("检查测试", AsyncMock())

        self.next_wait = [{"runId": "run-1", "status": "completed"}]
        with patch.dict(self.settings, {"runtime_mode": "auto"}):
            await run_voice_task("再检查", AsyncMock())
        launches = [args for name, args in self.calls if name == "t3_thread_launch"]
        self.assertEqual([args["runtimeMode"] for args in launches], ["approval-required", "auto"])

        state_path = Path(self.settings["auth_file"] + ".threads.json")
        keys = [json.loads(key) for key in json.loads(state_path.read_text())]
        # The default mode keeps the pre-existing key shape.
        self.assertEqual([len(key) for key in keys], [3, 4])

    async def test_invalid_runtime_mode_is_rejected_before_submitting(self):
        with patch.dict(self.settings, {"runtime_mode": "yolo"}):
            with self.assertRaisesRegex(T3CodeError, "runtime_mode"):
                await run_voice_task("检查测试", AsyncMock())
            with self.assertRaisesRegex(T3CodeError, "runtime_mode"):
                await check_connection()
        self.assertEqual(self.calls, [])

    async def test_unrelated_run_is_rejected(self):
        self.next_wait = [{"runId": "run-other", "status": "completed"}]
        with self.assertRaises(ExceptionGroup) as raised:
            await run_voice_task("检查测试", AsyncMock())
        self.assertIsNotNone(raised.exception.subgroup(T3CodeError))

    async def test_startup_check_lists_tools_without_submitting(self):
        endpoint = await check_connection()
        self.assertEqual(endpoint, self.settings["mcp_url"].removesuffix("/mcp"))
        self.assertEqual(self.calls, [])

    async def test_startup_check_reports_missing_authorization(self):
        Path(self.settings["auth_file"]).unlink()
        with self.assertRaisesRegex(T3CodeError, "Authorize this"):
            await check_connection()

    async def test_credentials_bound_to_server(self):
        with patch.dict(self.settings, {"mcp_url": "https://other.example/mcp"}):
            with self.assertRaisesRegex(T3CodeError, "Authorize this"):
                await run_voice_task("检查测试", AsyncMock())
        self.assertEqual(self.calls, [])

    async def test_rejected_token_is_reported_as_an_authorization_problem(self):
        for method in ("initialize", "tools/list"):
            with self.subTest(method=method):
                self.reject_from = method
                with self.assertRaises(T3AuthError):
                    await asyncio.wait_for(check_connection(), 5)
        for method in ("initialize", "tools/call"):
            with self.subTest(method=method):
                self.reject_from = method
                with self.assertRaises(T3AuthError):
                    await asyncio.wait_for(run_voice_task("检查测试", timeout=None), 5)
                reply = await asyncio.wait_for(T3ConversationBackend.send("检查测试", wait_response=True), 5)
                self.assertIn("请重新授权", reply)

    def save_token(self, **fields):
        path = Path(self.settings["auth_file"])
        path.write_text(json.dumps({**json.loads(path.read_text()), **fields}))

    async def test_expiry_reminder_is_added_once_a_day(self):
        self.save_token(expires_at=time.time() + 2.5 * 86400)
        done = {"runId": "run-1", "status": "completed", "output": {"summary": "测试通过"}}
        self.next_wait = [done, done]
        self.assertRegex(await run_voice_task("检查测试"), "^测试通过.*还有2天到期")
        self.assertEqual(await run_voice_task("检查测试"), "测试通过")

    async def test_expiry_reminder_only_shortly_before_expiry(self):
        for days, expected in ((10, ""), (0.5, "一天内到期"), (-1, "")):
            with self.subTest(days=days), patch.object(t3_code, "_last_expiry_notice", None):
                self.save_token(expires_at=time.time() + days * 86400)
                notice = t3_code.expiry_notice()
                self.assertIn(expected, notice)
                self.assertEqual(bool(notice), bool(expected))

    async def test_expiry_is_read_from_tokens_saved_without_it(self):
        self.assertIsNone(t3_code.seconds_until_expiry())  # opaque token
        claims = json.dumps({"exp": (time.time() + 86400) * 1000}).encode()
        self.save_token(access_token=urlsafe_b64encode(claims).decode().rstrip("=") + ".signature")
        self.assertAlmostEqual(t3_code.seconds_until_expiry(), 86400, delta=5)

    async def test_deadline_does_not_submit_again(self):
        async def slow_playback():
            await asyncio.sleep(10)

        with self.assertRaises(TimeoutError):
            await run_voice_task("检查测试", slow_playback, timeout=0.5)
        self.assertEqual([name for name, _ in self.calls], ["t3_thread_launch"])


class T3McpUrlTests(unittest.TestCase):
    def resolve(self, url):
        with patch.dict(APP_CONFIG, {"t3_code": {"mcp_url": url}}):
            return mcp_url()

    def test_accepts_https_loopback_and_lan_http(self):
        for url in (
            "https://t3.example/mcp",
            "http://127.0.0.1:3773/mcp",
            "http://localhost:3773/mcp",
            "http://192.168.1.20:3773/mcp",
            "http://10.0.0.8:3773/mcp/",
            "http://172.20.1.5:3773/mcp",
            "http://100.64.0.10:3773/mcp",
            "http://[fd00::10]:3773/mcp",
        ):
            with self.subTest(url=url):
                self.assertEqual(self.resolve(url), url.rstrip("/"))

    def test_rejects_plain_http_to_public_or_named_hosts(self):
        for url in (
            "http://8.8.8.8:3773/mcp",
            "http://t3.example/mcp",
            "http://192.168.1.20:3773/other",
            "ftp://192.168.1.20/mcp",
        ):
            with self.subTest(url=url), self.assertRaises(T3CodeError):
                self.resolve(url)


class T3VoiceRoutingTests(unittest.IsolatedAsyncioTestCase):
    def use_input_mode(self, mode):
        settings = {**APP_CONFIG.get("t3_code", {}), "input_mode": mode}
        self.enterContext(patch.dict(APP_CONFIG, {"t3_code": settings}))

    async def test_native_voice_command_dispatches_only_when_enabled(self):
        speaker = AsyncMock()
        app = Mock()
        app.is_t3_enabled.return_value = False
        manager = WakeupSessionManager()
        hook = AsyncMock(return_value=None)
        settings = {"wakeup.before_wakeup": hook}

        def get_config(key, default=None):
            return settings.get(key, default)

        with (
            patch.object(manager.config, "get_app_config", side_effect=get_config),
            patch("core.wakeup_session.get_app", return_value=app),
            patch("core.wakeup_session.get_speaker", return_value=speaker),
        ):
            await manager.wakeup("让 T3 Code，检查测试", "xiaoai")
            app.submit_t3_voice_task.assert_not_called()
            hook.assert_awaited_once()

            app.is_t3_enabled.return_value = True
            await manager.wakeup("让 T3 Code，检查测试", "xiaoai")
            hook.assert_awaited_once()
        speaker.abort_xiaoai.assert_awaited_once()
        app.submit_t3_voice_task.assert_called_once_with("检查测试", speaker)

    async def test_second_return_value_selects_single_turn(self):
        manager = WakeupSessionManager()
        app = Mock()
        app.is_t3_enabled.return_value = True
        for result, single_turn in [("t3_code", False), (("t3_code", "once"), True)]:
            app.reset_mock()
            settings = {"wakeup.before_wakeup": AsyncMock(return_value=result)}
            with patch.object(manager.config, "get_app_config", side_effect=lambda key, default=None: settings.get(key, default)), patch.object(
                manager, "reset_all_sessions", new_callable=AsyncMock
            ), patch("core.wakeup_session.get_app", return_value=app), patch(
                "core.wakeup_session.get_speaker", return_value=AsyncMock()
            ):
                await manager.wakeup("小白", "kws")
            app.start_t3_conversation.assert_called_once_with(single_turn=single_turn)

    async def test_continuous_wake_starts_t3_session(self):
        speaker = AsyncMock()
        app = Mock()
        manager = WakeupSessionManager()
        get_config = manager.config.get_app_config

        def configured(key, default=None):
            if key == "t3_code.mcp_url":
                return "https://remote.example/mcp"
            return get_config(key, default)

        with (
            patch.object(manager.config, "get_app_config", side_effect=configured),
            patch.object(manager, "reset_all_sessions", new_callable=AsyncMock) as reset_sessions,
            patch("core.wakeup_session.get_app", return_value=app),
            patch("core.wakeup_session.get_speaker", return_value=speaker),
        ):
            await manager.wakeup("召唤 T3 Code", "xiaoai")
        speaker.abort_xiaoai.assert_awaited_once()
        reset_sessions.assert_awaited_once()
        app.start_t3_conversation.assert_called_once_with(single_turn=False)
        app.submit_t3_voice_task.assert_not_called()

    async def test_continuous_turns_use_local_asr_by_default(self):
        self.use_input_mode("local_asr")
        manager = WakeupSessionManager()
        speaker = AsyncMock()
        controller = T3CodeConversationController()
        texts = iter(["检查测试", "解释结果", "再见"])
        asr_module = Mock()
        asr_module.ASRService.asr.side_effect = lambda *_, **__: next(texts)

        with (
            patch("core.t3_code_conversation.T3CodeConversationController", return_value=controller),
            patch("core.ref.get_speaker", return_value=speaker),
            patch("core.external_conversation.get_speaker", return_value=speaker),
            patch("core.external_conversation.get_vad", return_value=Mock()),
            patch.dict(sys.modules, {"core.services.audio.asr": asr_module}),
            patch("core.t3_code_conversation.run_voice_task", new_callable=AsyncMock) as run,
            patch.object(controller, "_wait_for_speech", AsyncMock(return_value=b"pcm")),
            patch.object(controller, "_wait_for_silence", new_callable=AsyncMock),
            patch.object(controller, "_stop_recording", new_callable=AsyncMock),
            patch.object(controller, "_start_recording", new_callable=AsyncMock),
            patch.object(controller, "_play_notify", new_callable=AsyncMock),
            patch.object(controller, "_play_send_sound", new_callable=AsyncMock),
            patch.object(controller, "_call_after_wakeup", new_callable=AsyncMock) as exit_hook,
        ):
            run.side_effect = ["测试通过", "没有失败项"]
            await asyncio.wait_for(manager.start_t3_conversation(), timeout=2)
        self.assertFalse(controller.uses_xiaoai_asr())
        self.assertEqual(run.await_args_list, [call("检查测试"), call("解释结果")])
        self.assertEqual(speaker.play.await_args_list, [
            call(text="测试通过", blocking=True),
            call(text="没有失败项", blocking=True),
        ])
        speaker.wake_up.assert_not_awaited()
        exit_hook.assert_awaited_once()
        self.assertFalse(controller.is_active())

    async def test_continuous_turns_use_native_asr_until_exit(self):
        self.use_input_mode("xiaoai_asr")
        manager = WakeupSessionManager()
        speaker = AsyncMock()
        controller = T3CodeConversationController()
        messages = iter(["检查测试", "解释结果", "再见"])

        async def wake_up(*, awake, silent=False):
            if awake:
                self.assertTrue(silent)
                self.assertTrue(manager.consume_xiaoai_asr_result("dialog", next(messages), True, False))

        speaker.wake_up.side_effect = wake_up
        with (
            patch("core.t3_code_conversation.T3CodeConversationController", return_value=controller),
            patch("core.ref.get_speaker", return_value=speaker),
            patch("core.external_conversation.get_speaker", return_value=speaker),
            patch("core.t3_code_conversation.run_voice_task", new_callable=AsyncMock) as run,
            patch.object(controller, "_stop_recording", new_callable=AsyncMock),
            patch.object(controller, "_start_recording", new_callable=AsyncMock),
            patch.object(controller, "_play_notify", new_callable=AsyncMock),
            patch.object(controller, "_call_after_wakeup", new_callable=AsyncMock) as exit_hook,
        ):
            run.side_effect = ["测试通过", "没有失败项"]
            await asyncio.wait_for(manager.start_t3_conversation(), timeout=2)
        self.assertEqual(run.await_args_list, [call("检查测试"), call("解释结果")])
        self.assertEqual(speaker.play.await_args_list, [
            call(text="测试通过", blocking=True),
            call(text="没有失败项", blocking=True),
        ])
        exit_hook.assert_awaited_once()
        self.assertFalse(controller.is_active())
        self.assertIsNone(manager._t3_conversation_task)

    async def test_interrupt_cancels_pending_t3_reply(self):
        self.use_input_mode("xiaoai_asr")
        manager = WakeupSessionManager()
        controller = T3CodeConversationController()
        awaiting_reply = asyncio.Event()

        async def wait_for_reply(_):
            awaiting_reply.set()
            await asyncio.Future()

        with (
            patch("core.t3_code_conversation.T3CodeConversationController", return_value=controller),
            patch.object(controller, "_wait_for_xiaoai_asr_text", AsyncMock(return_value="检查测试")),
            patch.object(controller, "_stop_recording", new_callable=AsyncMock),
            patch.object(controller, "_start_recording", new_callable=AsyncMock),
            patch.object(controller, "_play_notify", new_callable=AsyncMock),
            patch.object(controller, "_play_tts", new_callable=AsyncMock) as play,
            patch("core.t3_code_conversation.run_voice_task", side_effect=wait_for_reply),
        ):
            conversation = asyncio.create_task(manager.start_t3_conversation())
            await asyncio.wait_for(awaiting_reply.wait(), timeout=2)
            manager._stop_t3_conversation()
            with self.assertRaises(asyncio.CancelledError):
                await conversation
        self.assertFalse(controller.is_active())
        self.assertIsNone(manager._t3_conversation_task)
        play.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
