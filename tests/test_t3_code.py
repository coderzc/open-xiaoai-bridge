import asyncio
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, Mock, patch

from aiohttp import web

from config import APP_CONFIG, before_wakeup
from core.t3_code import T3CodeError, run_voice_task


class T3CodeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls = []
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
        self.enterContext(patch.dict(os.environ, {
            "T3_CODE_MCP_URL": url,
            "T3_CODE_PROJECT_ID": "project-1",
            "T3_CODE_THREAD_ID": "",
            "T3_CODE_AUTH_FILE": str(path),
            "T3_CODE_WORKTREE_BASE": "origin/main",
        }))

    async def handle_rpc(self, request):
        self.assertEqual(request.headers["Authorization"], "Bearer test-token")
        rpc = await request.json()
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
                for name in ("t3_thread_launch", "t3_thread_send", "t3_thread_wait")
            ]}
        else:
            self.assertEqual(rpc["method"], "tools/call")
            name = rpc["params"]["name"]
            self.calls.append((name, rpc["params"]["arguments"]))
            if name == "t3_thread_launch":
                data = {"threadId": "thread-1", "runId": "run-1"}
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

    async def test_config_file_values_take_precedence(self):
        settings = {
            "mcp_url": os.environ["T3_CODE_MCP_URL"],
            "auth_file": os.environ["T3_CODE_AUTH_FILE"],
            "project_id": "configured-project",
        }
        with (
            patch.dict(APP_CONFIG, {"t3_code": settings}),
            patch.dict(os.environ, {"T3_CODE_MCP_URL": "https://other.example/mcp", "T3_CODE_AUTH_FILE": ""}),
        ):
            self.assertEqual(await run_voice_task("检查测试", AsyncMock()), "测试通过")
        self.assertEqual(self.calls[0][1]["projectId"], "configured-project")

    async def test_fixed_thread_queues_new_turn_without_project(self):
        self.next_wait = [
            {"runId": "run-1", "status": "completed", "output": {"summary": "测试通过"}},
        ]
        with patch.dict(os.environ, {"T3_CODE_THREAD_ID": "fixed-thread", "T3_CODE_PROJECT_ID": ""}):
            self.assertEqual(await run_voice_task("继续检查", AsyncMock()), "测试通过")
        (send, arguments), (wait, target) = self.calls
        self.assertEqual(send, "t3_thread_send")
        self.assertEqual(arguments["threadId"], "fixed-thread")
        self.assertEqual(arguments["mode"], "queue")
        self.assertNotIn("workspaceStrategy", arguments)
        self.assertEqual(wait, "t3_thread_wait")
        self.assertEqual(target["threadId"], "fixed-thread")
        self.assertEqual(target["runId"], "run-1")

    async def test_automatic_thread_is_persisted_and_reused(self):
        self.next_wait = [{"runId": "run-1", "status": "completed"}]
        await run_voice_task("检查测试", AsyncMock())

        state_path = Path(os.environ["T3_CODE_AUTH_FILE"] + ".threads.json")
        self.assertEqual(list(json.loads(state_path.read_text()).values()), ["thread-1"])

        self.send_run_id = "run-2"
        self.next_wait = [{"runId": "run-2", "status": "completed", "output": {"summary": "继续检查"}}]
        self.assertEqual(await run_voice_task("接着检查", AsyncMock()), "继续检查")
        self.assertEqual([name for name, _ in self.calls], [
            "t3_thread_launch", "t3_thread_wait", "t3_thread_send", "t3_thread_wait",
        ])
        self.assertEqual(self.calls[2][1]["threadId"], "thread-1")
        self.assertEqual(self.calls[3][1]["runId"], "run-2")

    async def test_unrelated_run_is_rejected(self):
        self.next_wait = [{"runId": "run-other", "status": "completed"}]
        with self.assertRaises(ExceptionGroup) as raised:
            await run_voice_task("检查测试", AsyncMock())
        self.assertIsNotNone(raised.exception.subgroup(T3CodeError))

    async def test_credentials_bound_to_server(self):
        with patch.dict(os.environ, {"T3_CODE_MCP_URL": "https://other.example/mcp"}):
            with self.assertRaisesRegex(T3CodeError, "Authorize this"):
                await run_voice_task("检查测试", AsyncMock())
        self.assertEqual(self.calls, [])

    async def test_deadline_does_not_submit_again(self):
        async def slow_playback():
            await asyncio.sleep(10)

        with self.assertRaises(TimeoutError):
            await run_voice_task("检查测试", slow_playback, timeout=0.5)
        self.assertEqual([name for name, _ in self.calls], ["t3_thread_launch"])


class T3VoiceRoutingTests(unittest.IsolatedAsyncioTestCase):
    async def test_native_voice_command_dispatches_only_when_enabled(self):
        speaker = AsyncMock()
        app = Mock()
        with patch.dict(os.environ, {"T3_CODE_MCP_URL": ""}):
            await before_wakeup(speaker, "让 T3 Code，检查测试", "xiaoai", app)
        app.submit_t3_voice_task.assert_not_called()

        with (
            patch.dict(APP_CONFIG, {"t3_code": {"mcp_url": "https://remote.example/mcp"}}),
            patch.dict(os.environ, {"T3_CODE_MCP_URL": ""}),
        ):
            await before_wakeup(speaker, "让 T3 Code，检查测试", "xiaoai", app)
        speaker.abort_xiaoai.assert_awaited_once()
        app.submit_t3_voice_task.assert_called_once_with("检查测试", speaker)


if __name__ == "__main__":
    unittest.main()
