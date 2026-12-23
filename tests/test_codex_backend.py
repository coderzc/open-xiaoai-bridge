import asyncio
import json
import os
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from websockets.asyncio.server import serve

from core.codex import CodexClient, CodexManager


class CodexBackendTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.requests = []
        self.turn_started = asyncio.Event()
        self.interrupted = asyncio.Event()
        self.thread_count = 0
        self.turn_count = 0
        self.headers = []

        async def authenticate(conn, request):
            self.headers.append(request.headers.get("Authorization"))
            if self.headers[-1] != "Bearer test-token":
                return conn.respond(401, "unauthorized")

        server = await serve(self.handle, "127.0.0.1", 0, process_request=authenticate)
        self.addAsyncCleanup(server.wait_closed)
        self.addCleanup(server.close)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "sessions.json"
        self.config = {
            "url": f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}",
            "token": "test-token",
            "cwd": "/workspace",
        }
        self.client = CodexClient(self.config, self.path)
        self.addAsyncCleanup(self.client.close)

    async def handle(self, ws):
        async for raw in ws:
            request = json.loads(raw)
            self.requests.append(request)
            method = request["method"]
            params = request.get("params", {})

            async def reply(result, request=request):
                await ws.send(json.dumps({"id": request["id"], "result": result}))

            if method == "initialize":
                await reply({})
            elif method == "thread/start":
                self.thread_count += 1
                await reply({"thread": {"id": f"thread-{self.thread_count}"}})
            elif method == "thread/resume":
                if params["threadId"] == "deleted":
                    await ws.send(
                        json.dumps(
                            {
                                "id": request["id"],
                                "error": {
                                    "code": -32600,
                                    "message": "no rollout found for thread id deleted",
                                },
                            }
                        )
                    )
                else:
                    await reply({"thread": {"id": params["threadId"]}})
            elif method == "turn/interrupt":
                self.interrupted.set()
                await reply({})
            elif method == "turn/start":
                self.turn_count += 1
                turn_id = f"turn-{self.turn_count}"
                text = params["input"][0]["text"]
                thread_id = params["threadId"]
                self.turn_started.set()
                if text == "race":
                    await asyncio.sleep(0.05)
                await reply({"turn": {"id": turn_id}})
                if text in ("wait", "race"):
                    continue
                for target, phase, value in [
                    (turn_id, "final_answer", "最终回复"),
                    (turn_id, "commentary", "进度"),
                    ("stale", "final_answer", "上一轮"),
                ]:
                    await ws.send(
                        json.dumps(
                            {
                                "method": "item/completed",
                                "params": {
                                    "threadId": thread_id,
                                    "turnId": target,
                                    "item": {
                                        "type": "agentMessage",
                                        "text": value,
                                        "phase": phase,
                                    },
                                },
                            }
                        )
                    )
                await ws.send(
                    json.dumps(
                        {
                            "method": "turn/completed",
                            "params": {
                                "threadId": thread_id,
                                "turn": {
                                    "id": turn_id,
                                    "status": "failed"
                                    if text == "fail"
                                    else "completed",
                                },
                            },
                        }
                    )
                )

    async def test_authenticated_multi_turn_resume_and_isolation(self):
        for key in ("a", "a", "b"):
            self.assertEqual(await self.client.run(key, "你好"), "最终回复")
        self.assertEqual(self.headers, ["Bearer test-token"])
        self.assertEqual(self.thread_count, 2)
        self.assertEqual(self.requests[1], {"method": "initialized"})
        self.assertEqual(
            self.requests[2]["params"],
            {
                "cwd": "/workspace",
                "sandbox": "read-only",
                "approvalPolicy": "never",
            },
        )
        await self.client.close()
        resumed = CodexClient(self.config, self.path)
        self.addAsyncCleanup(resumed.close)
        self.assertEqual(await resumed.run("a", "继续"), "最终回复")
        self.assertEqual(self.requests[-2]["method"], "thread/resume")
        self.assertEqual(self.requests[-2]["params"]["threadId"], "thread-1")
        self.assertNotIn("test-token", self.path.read_text())

    async def test_sandbox_applies_on_start_and_resume(self):
        for mode, method in (
            ("workspace-write", "thread/start"),
            ("danger-full-access", "thread/resume"),
            ("read-only", "thread/resume"),
        ):
            with self.subTest(mode=mode):
                client = CodexClient({**self.config, "sandbox": mode}, self.path)
                try:
                    self.assertEqual(await client.run("a", "你好"), "最终回复")
                    request = self.requests[-2]
                    self.assertEqual(request["method"], method)
                    self.assertEqual(request["params"]["sandbox"], mode)
                    self.assertEqual(request["params"]["approvalPolicy"], "never")
                finally:
                    await client.close()

    def test_invalid_sandbox_rejected(self):
        with self.assertRaisesRegex(ValueError, "codex[.]sandbox"):
            CodexClient({**self.config, "sandbox": "write-all"})

    async def test_bad_credentials(self):
        with self.assertRaises(ValueError):
            CodexClient({**self.config, "token": ""})
        self.client.token = "wrong"
        self.assertIsNone(await self.client.run("a", "你好"))
        self.assertFalse(self.requests)

    async def test_cancel_while_waiting_for_turn_id(self):
        task = asyncio.create_task(self.client.run("a", "race"))
        await asyncio.wait_for(self.turn_started.wait(), 2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(self.interrupted.is_set())
        self.assertEqual(
            self.requests[-1]["params"], {"threadId": "thread-1", "turnId": "turn-1"}
        )

    async def test_timeout_reconnect_and_failed_turn(self):
        self.client.timeout = 0.3
        self.assertIsNone(await self.client.run("a", "wait"))
        self.assertTrue(self.interrupted.is_set())
        self.client.timeout = 3
        self.assertIsNone(await self.client.run("a", "fail"))
        self.assertEqual(await self.client.run("a", "继续"), "最终回复")
        self.assertEqual(self.thread_count, 1)

    async def test_cancel_during_send_sound(self):
        with patch.object(CodexManager, "_client", self.client):
            task = await CodexManager._send_and_track("wait")
            await asyncio.wait_for(self.turn_started.wait(), 2)
            CodexManager.interrupt()
            with self.assertRaises(asyncio.CancelledError):
                await CodexManager._wait_response(task)
            self.assertTrue(self.interrupted.is_set())

    async def test_one_shot_tts_and_token(self):
        with (
            patch.object(CodexManager, "_client", self.client),
            patch.object(
                CodexManager, "get_tts_speaker_for_session_key", return_value="voice"
            ),
            patch.object(
                CodexManager, "_play_response_with_tts", new_callable=AsyncMock
            ) as play,
            patch(
                "open_xiaoai_server.begin_playback_session",
                return_value=42,
                create=True,
            ),
        ):
            self.assertEqual(
                await CodexManager.send("你好", True, play=True), "最终回复"
            )
            play.assert_awaited_once_with("最终回复", "voice", 42)

    async def test_deleted_thread_starts_fresh(self):
        key = json.dumps([self.config["url"], "/workspace", "a"])
        self.path.write_text(json.dumps({key: "deleted"}))
        self.assertEqual(await self.client.run("a", "继续"), "最终回复")
        self.assertEqual(json.loads(self.path.read_text())[key], "thread-1")

    async def test_wakeup_and_one_shot_routes_are_opt_in(self):
        config_path = Path(__file__).resolve().parents[1] / "config.py"
        speaker = AsyncMock()
        app = AsyncMock()
        for enabled in ("0", "1"):
            with patch.dict(os.environ, CODEX_ENABLE=enabled):
                config = runpy.run_path(str(config_path))
            hook = config["before_wakeup"]
            keywords = config["APP_CONFIG"]["wakeup"]["keywords"]
            self.assertEqual("你好小科" in keywords, enabled == "1")
            expected = "codex" if enabled == "1" else None
            self.assertEqual(await hook(speaker, "你好小科", "kws", app), expected)
            self.assertEqual(await hook(speaker, "召唤小科", "xiaoai", app), expected)
            await hook(speaker, "让小科介绍项目", "xiaoai", app)
        app.send_to_codex_and_play_reply.assert_awaited_once_with("介绍项目")
