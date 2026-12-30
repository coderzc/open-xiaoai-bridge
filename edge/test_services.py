"""Run local MCP, OpenClaw and speech fixtures against the built daemon."""
import asyncio
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import wave

from aiohttp import web, ClientSession
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

events = []
binary = Path(__file__).resolve().parent / "target/debug/xiaoai-bridge-edge"


async def mcp(request):
    if request.headers["Authorization"] != "Bearer test-t3":
        return web.Response(status=401)
    data = await request.json()
    if data["method"] == "initialize":
        return web.json_response(dict(jsonrpc="2.0", id=data["id"], result={"protocolVersion": "2025-06-18"}),
                                 headers={"Mcp-Session-Id": "session"})
    assert request.headers["Mcp-Session-Id"] == "session"
    if data["method"] == "notifications/initialized":
        return web.Response(status=202)
    name = data["params"]["name"]
    args = data["params"]["arguments"]
    events.append(name)
    if name == "t3_thread_launch":
        assert args["projectId"] == "project" and args["runtimeMode"] == "approval-required"
    else:
        assert args["threadId"] == "thread"
    result = {"threadId": "thread", "runId": "run"}
    if name == "t3_thread_wait":
        assert args["runId"] == "run"
        result.update(status="completed", output={"summary": "任务完成"})
    if name in ("t3_thread_launch", "t3_thread_send"):
        assert args["message"].startswith("测试")
    reply = dict(jsonrpc="2.0", id=data["id"], result={"structuredContent": result})
    return web.Response(text="event: message\r\ndata: " + json.dumps(reply) + "\r\n\r\n",
                        content_type="text/event-stream")


async def gateway(request):
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    await ws.send_json(dict(type="event", event="connect.challenge", payload={"nonce": "fresh"}))
    auth = await ws.receive_json()
    p = auth["params"]
    d = p["device"]
    assert auth["method"] == "connect" and p["auth"]["token"] == "test-claw"
    pub = base64.urlsafe_b64decode(d["publicKey"] + "==")
    assert hashlib.sha256(pub).hexdigest() == d["id"]
    msg = f'v3|{d["id"]}|gateway-client|backend|operator|operator.read,operator.write|{d["signedAt"]}|test-claw|fresh|linux|'
    Ed25519PublicKey.from_public_bytes(pub).verify(
        base64.urlsafe_b64decode(d["signature"] + "=="), msg.encode())
    await ws.send_json(dict(type="res", id=auth["id"], ok=True))
    job = await ws.receive()
    if job.type != web.WSMsgType.TEXT:
        return ws  # a connection test closes after authenticating
    job = job.json()
    assert job["method"] == "agent" and job["params"]["sessionKey"] == "agent:main:main"
    assert job["params"]["message"] == "测试"
    await ws.send_json(dict(type="res", id=job["id"], ok=True, payload={"runId": "a"}))
    for stream, value in [("assistant", {"text": "龙虾"}), ("assistant", {"delta": "回复"}),
                          ("lifecycle", {"phase": "end"})]:
        await ws.send_json(dict(type="event", event="agent", payload=dict(runId="a", stream=stream, data=value)))
    events.append("signed-agent")
    return ws


async def speech(request):
    body = await request.json()
    fmt = body["response_format"]
    assert request.headers["Authorization"] == ("Bearer test-mlx" if fmt == "wav" else "Bearer test-speech")
    if body["input"] == "语音合成正常":
        pass
    elif body["input"] == "API test":
        assert body["voice"] == "custom" and body["speed"] == 1.25
        if fmt == "wav":
            assert body["instruct"] == "缓慢" and body["lang_code"] == "en"
    elif fmt == "wav":
        assert body["input"] == "任务完成" and body["instruct"] == "轻快" and body["lang_code"] == "zh"
        assert body["voice"] == "T3-voice" and body["speed"] == 1.25
    else:
        assert fmt == "mp3" and body["input"] == "龙虾回复" and body["voice"] == "claw-voice" and body["speed"] == 0.75
    events.append(fmt)
    if os.getenv("SPEECH_FIXTURES"):
        return web.FileResponse(Path(os.environ["SPEECH_FIXTURES"]) / ("reply." + fmt))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(bytes(3200))
    return web.Response(body=buf.getvalue() if fmt == "wav" else b"ID3-mock")


def app():
    server = web.Application()
    server.router.add_post("/mcp", mcp)
    server.router.add_get("/ws", gateway)
    server.router.add_post("/v1/audio/speech", speech)
    return server


def configure(config, base):
    settings = config["settings"]
    settings["enabled"] = True
    settings["kws"]["enabled"] = False
    settings["routing"] = dict(scripts=[], rules=[
        dict(trigger="once", keyword="让龙虾", target="claw"),
        dict(trigger="once", keyword="让小白", target="t3"),
    ])
    s = settings["services"]
    s.update(mcp_url=base + "/mcp", project_id="project", gateway=base.replace("http:", "ws:") + "/ws",
             speech_url=base + "/v1", mlx_url=base + "/v1", instruct="轻快", voice_design=True)
    s["t3"].update(enabled=True, tts="mlx_audio", speaker="T3-voice", speed=1.25)
    s["claw"].update(enabled=True, tts="openai", speaker="claw-voice", speed=0.75)
    return dict(revision=config["revision"], settings=settings, keys=dict(t3="test-t3", claw="test-claw"))


async def test():
    runner = web.AppRunner(app())
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    base = f"http://127.0.0.1:{runner.addresses[0][1]}"
    url = "http://127.0.0.1:9093/api/v1/admin/config"
    with tempfile.TemporaryDirectory() as tmp:
        client = ClientSession()
        root = Path(tmp)
        for name, command in [("ubus", "exit 0"), ("miplayer", 'test -s "$2" && echo played >> plays')]:
            path = root / name
            path.write_text("#!/bin/sh\n" + command + "\n")
            path.chmod(0o700)
        log = root / "instruction.log"
        log.touch()
        proc = await asyncio.create_subprocess_exec(binary, "--local-admin", cwd=tmp, stdin=asyncio.subprocess.DEVNULL, env=dict(
            os.environ, PATH=tmp + ":" + os.environ["PATH"], XIAOAI_LOG=str(log)))
        try:
            for _ in range(80):
                await asyncio.sleep(.05)
                assert proc.returncode is None
                try:
                    cfg = await (await client.get(url)).json()
                    break
                except OSError:
                    pass
            update = configure(cfg, base)
            response = await client.put(url, json=update)
            assert response.status == 200, await response.text()
            assert "test-t3" not in await response.text()
            variables_url = url.replace("/config", "/variables")
            refs = dict(t3="T3_TOKEN", claw="CLAW_TOKEN", speech="SPEECH", mlx="MLX", doubao="DOUBAO")
            update["settings"]["services"].update(tts="doubao", app_id="fixture", speaker="fixture")
            for revision, name in enumerate(refs.values()):
                result = await client.put(variables_url, json=dict(
                    revision=revision, name=name, secret=True, value="initial-token"))
                assert result.status == 200 and "initial-token" not in await result.text()
            update.update(revision=1, keys={}, key_refs=refs)
            response = await client.put(url, json=update)
            assert response.status == 200, await response.text()
            view = await response.json()
            assert view["key_refs"] == refs and not view["keys_set"]
            for index, (key, name) in enumerate(refs.items()):
                revision = len(refs) + 2 * index
                # A secret in use can be deleted. The service keeps its choice.
                deleted = await client.put(variables_url, json=dict(
                    revision=revision, name=name, secret=True, delete=True))
                assert deleted.status == 200
                assert (await (await client.get(url)).json())["key_refs"] == refs
                rotated = await client.put(variables_url, json=dict(
                    revision=revision + 1, name=name, secret=True, value="test-" + key))
                assert rotated.status == 200
                assert "test-" not in await rotated.text()
            view = await (await client.get(url)).json()
            assert view["key_refs"] == refs
            for i, prefix in enumerate(["让小白", "让小白", "让龙虾，"]):
                with log.open("a") as f:
                    f.write(json.dumps(dict(header=dict(name="RecognizeResult", namespace="SpeechRecognizer",
                                                        dialog_id=str(i)),
                                            payload=dict(is_final=True, results=[prefix + "测试"]))) + "\n")
                for _ in range(80):
                    await asyncio.sleep(.05)
                    plays = root / "plays"
                    if plays.exists() and len(plays.read_text().splitlines()) > i:
                        break
                else:
                    raise AssertionError(events)
            for i, text in enumerate(["让龙虾", "继续说"], start=3):
                with log.open("a") as f:
                    f.write(json.dumps(dict(header=dict(name="RecognizeResult", namespace="SpeechRecognizer",
                                                        dialog_id=str(i)),
                                            payload=dict(is_final=True, results=[text]))) + "\n")
            await asyncio.sleep(.5)
            assert len(plays.read_text().splitlines()) == 3
            assert events == ["t3_thread_launch", "t3_thread_wait", "wav", "t3_thread_interrupt",
                              "t3_thread_send", "t3_thread_wait", "wav", "signed-agent", "mp3"], events
            assert (root / "openclaw-device.pk8").stat().st_mode & 0o777 == 0o600
            assert (root / "edge-config.json").stat().st_mode & 0o777 == 0o600
            issue = await client.put(url.replace("/config", "/tokens"),
                                     json=dict(revision=0, role="user", revoke=False))
            headers = {"Authorization": "Bearer " + (await issue.json())["token"]}
            tts = url.replace("/admin/config", "/user/tts")
            for provider in ("openai", "mlx_audio"):
                body = dict(provider=provider, text="API test", speaker="custom", speed=1.25, blocking=True)
                if provider == "mlx_audio":
                    body.update(instruct="缓慢", lang_code="en")
                response = await client.post(tts, json=body, headers=headers)
                assert response.status == 200, await response.text()
                result = await response.json()
                assert result["provider"] == provider and result["speaker"] == "custom" and "voice" not in result
            assert events[-2:] == ["mp3", "wav"]

            async def probe(path):
                response = await client.post(url.replace("/config", f"/{path}/test"))
                assert response.status == 200, await response.text()
                return await response.json()

            done = len(events)
            for path in ("agents/t3", "agents/claw", "tts/speech", "tts/mlx"):
                result = await probe(path)
                assert result["ok"], (path, result)
            assert events[done:] == ["mp3", "wav"], events  # no task was started
            bad = await client.put(variables_url, json=dict(
                revision=(await (await client.get(variables_url)).json())["revision"],
                name="T3_TOKEN", secret=True, value="wrong"))
            assert bad.status == 200, await bad.text()
            assert await probe("agents/t3") == dict(ok=False, message="T3 Code 的令牌无效或已过期，请重新获取并更换")
            status_url = url.replace("/config", "/status")
            assert (await (await client.get(status_url)).json())["t3_expires_at"] is None
            claims = base64.urlsafe_b64encode(b'{"exp":1800000000000}').decode().rstrip("=")
            renewed = await client.put(variables_url, json=dict(
                revision=(await bad.json())["revision"], name="T3_TOKEN", secret=True, value=claims + ".sig"))
            assert renewed.status == 200, await renewed.text()
            assert (await (await client.get(status_url)).json())["t3_expires_at"] == 1800000000000
            assert (await (await client.get(url)).json()) == view
            update.update(revision=2, keys={}, key_refs={})
            services = update["settings"]["services"]
            for key in ("speech_url", "mlx_url", "app_id"):
                old = services[key]
                services[key] += "/changed"
                assert (await client.put(url, json=update)).status == 422
                services[key] = old
            update["settings"]["services"]["gateway"] += "/other"
            assert (await client.put(url, json=update)).status == 422
            update.update(key_refs={"claw":"MISSING"})
            assert (await client.put(url, json=update)).status == 422
        finally:
            proc.terminate()
            await proc.wait()
            await client.close()
            await runner.cleanup()


if __name__ == "__main__":
    asyncio.run(test())
