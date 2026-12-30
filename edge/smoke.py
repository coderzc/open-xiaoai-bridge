"""Exercise the built daemon against local substitutes for ASR, chat and ubus."""
import json
import shutil
import socket
import os
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

BINARY = Path(__file__).resolve().parent / "target/debug/xiaoai-bridge-edge"
API = "http://127.0.0.1:9093/api/v1/admin/config"
requests = []
session_keys = []
session_ids = []
chats = []


class Chat(BaseHTTPRequestHandler):
    def do_HEAD(self):
        assert not self.headers.get("Authorization")
        self.send_response(405)
        self.end_headers()

    def do_GET(self):
        if self.path == "/private":
            assert self.headers.get("Authorization") == "Bearer test-secret"
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"ok":true}')
            return
        assert self.path == "/status?room=1"
        assert not self.headers.get("Authorization")
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"ok":true}')

    def do_POST(self):
        if self.path == "/private":
            assert self.headers.get("X-API-Key") == "test-secret"
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"ok":true}')
            return
        if self.path == "/sensor":
            assert not self.headers.get("Authorization")
            assert json.loads(self.rfile.read(int(self.headers["Content-Length"]))) == {"room": "客厅"}
            requests.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"temperature":23.6}')
            return
        assert self.path == "/v1/chat/completions"
        assert self.headers["Authorization"] == "Bearer test-secret"
        session_keys.append(self.headers.get("X-Hermes-Session-Key"))
        session_ids.append(self.headers.get("X-Hermes-Session-Id"))
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if session_ids[-1]:
            chats.append([m["content"] for m in body["messages"][1:]])
        if body["messages"][-1]["content"] == "第二问":
            assert [m["content"] for m in body["messages"][1:]] == ["第一问", "ok", "第二问"]
        if body["messages"][-1]["content"] == "重启追问":
            assert [m["content"] for m in body["messages"][1:]] == ["第三问", "ok", "重启追问"]
        if body["messages"][-1]["content"] == "清空追问":
            assert [m["content"] for m in body["messages"][1:]] == ["清空追问"]
        if body["messages"][-1]["content"] == "第三问":
            assert [m["content"] for m in body["messages"][1:]] == ["第二问", "ok", "第三问"]
        requests.append(body["messages"][-1]["content"])
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"choices":[{"message":{"content":"ok"}}]}')


def config(data=None, expected=200, endpoint=API):
    req = Request(endpoint, None if data is None else json.dumps(data).encode(),
                  {"Content-Type": "application/json"}, method="GET" if data is None else "PUT")
    try:
        with urlopen(req, timeout=2) as response:
            assert response.status == expected
            raw = response.read()
            assert b"test-secret" not in raw
            return json.loads(raw)
    except HTTPError as exc:
        assert exc.code == expected, (exc.code, exc.read())


@contextmanager
def daemon(root):
    env = dict(os.environ, PATH=f"{root}:{os.environ['PATH']}", XIAOAI_LOG="instruction.log",
               XIAOAI_SPEECH_SOCK="speech.sock")
    with subprocess.Popen([BINARY,"--local-admin"], cwd=root, env=env, stdin=subprocess.DEVNULL) as proc:
        try:
            for _ in range(100):
                time.sleep(0.05)
                assert proc.poll() is None
                try:
                    config()
                    break
                except URLError:
                    continue
            else:
                raise TimeoutError("Daemon did not start")
            yield
        finally:
            proc.terminate()


def instruction(namespace, name, dialog):
    with log.open("a") as stream:
        stream.write(json.dumps({"header": {"namespace": namespace, "name": name,
                                            "dialog_id": dialog}, "payload": {}}) + "\n")


def filtered(root):
    """A stand-in for the firmware socket, collecting the on and off requests."""
    server = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    server.bind(str(root / "speech.sock"))
    states = []

    def collect():
        while True:
            try:
                states.append(server.recv(64)[-1])
            except OSError:
                return

    threading.Thread(target=collect, daemon=True).start()
    return server, states


def emit(text, dialog, final=True):
    with log.open("a") as stream:
        event = {"header": {"namespace": "SpeechRecognizer", "name": "RecognizeResult",
                            "dialog_id": dialog},
                 "payload": {"is_final": final, "results": [{"text": text}]}}
        stream.write(json.dumps(event) + "\n")


with tempfile.TemporaryDirectory() as tmp, HTTPServer(("127.0.0.1", 0), Chat) as server:
    threading.Thread(target=server.serve_forever, daemon=True).start()
    root = Path(tmp)
    log = root / "instruction.log"
    emit("问小白，旧记录", "old")
    stub = root / "ubus"
    stub.write_text('#!/bin/sh\nif [ "$2" = pnshelper ]; then echo "$4" >> cancel; else echo "$4" >> playback; fi\n')
    stub.chmod(0o700)
    player = root / "aplay"
    player.write_text('#!/bin/sh\nbasename "$2" .wav >> cues\n')
    player.chmod(0o700)
    with daemon(root):
        initial = config()
        assert not initial["settings"]["enabled"]
        settings = initial["settings"]
        settings.update(enabled=True, base_url=f"http://127.0.0.1:{server.server_port}/v1")
        update = dict(settings=settings, revision=0, api_key="test-secret")
        assert config(update)["key_set"]
        config(update, 409)
        assert (root / "edge-config.json").stat().st_mode & 0o777 == 0o600
        for change in [dict(prefix=""), dict(timeout_secs=0), dict(base_url="https://example.org")]:
            config(dict(settings={**settings, **change}, revision=1), 422)
        var_api = API.replace("/config", "/variables")
        config(dict(revision=0, name="CHAT", secret=True, value="test-secret"), endpoint=var_api)
        ref = dict(openai="CHAT")
        config(dict(settings=settings, revision=1, api_key="test-secret", key_refs=ref), 422)
        saved = config(dict(settings=settings, revision=1, key_refs=ref))
        assert saved["key_refs"] == ref and not saved["key_set"]
        config(dict(settings={**settings, "base_url":"https://example.org"}, revision=2), 422)
    path = root / "edge-config.json"
    saved = path.read_bytes()
    path.write_bytes(b"XAE1old")
    assert subprocess.run([BINARY,"--local-admin"], cwd=root, stdin=subprocess.DEVNULL, timeout=3,
                          capture_output=True).returncode != 0
    assert path.read_bytes() == b"XAE1old"
    path.write_bytes(saved)
    path.chmod(0o644)
    with daemon(root):
        assert path.stat().st_mode & 0o777 == 0o600
        assert config()["revision"] == 2
        emit("播放音乐", "1")
        emit("问小白，未说完", "2", False)
        emit("问小白，测试", "2")
        emit("问小白，测试", "2")
        time.sleep(1)
        assert requests == ["问小白，测试"], requests
        assert [json.loads(line)["event"] for line in (root / "cancel").read_text().splitlines()] == [7, 8]
        assert json.loads((root / "playback").read_text()) == {"text": "ok", "save": 0}
        cleared = config(dict(settings=settings, revision=2, api_key=""))
        assert not cleared["key_set"] and not cleared["key_refs"]
        config(dict(revision=1, name="CHAT", secret=True, delete=True), endpoint=var_api)
        origin = f"http://127.0.0.1:{server.server_port}"
        source = """
        if (!text.includes("温度")) return null;
        const data = http.post("/sensor", {room: text.replace("问小白，", "").replace("温度", "")});
        return Math.round(data.temperature) + "度";
        """
        script = dict(enabled=True, origin=origin, source=source)
        settings.update(script=script)
        config(dict(settings={**settings, "script": {**script, "source": "return ("}}, revision=3), 422)
        assert config(dict(settings=settings, revision=3))["revision"] == 4

        def run_script(code, expected=200, **extra):
            data = {"script": dict(enabled=True, source=code), "text": "客厅温度", **extra}
            req = Request(API.replace("/config", "/script/test"), json.dumps(data).encode(),
                          {"Content-Type": "application/json"})
            try:
                with urlopen(req, timeout=6) as response:
                    assert response.status == expected
                    return json.load(response)["reply"]
            except HTTPError as exc:
                assert exc.code == expected, exc.read()

        assert run_script('return text.slice(0, 2) + Math.round(23.6)') == "客厅24"
        assert run_script("return String(arguments.length) + typeof globalThis.http.get") == "1function"
        assert run_script("return null") is None
        assert run_script("return String(sleep(20))") == "true"
        assert run_script("return String(sleep(60000))") == "false"
        run_script("return null",422,script=dict(enabled=True,source="return null",http_timeout_secs=21))
        def with_env(source, env, expected=200):
            return run_script(source, expected, script=dict(enabled=True, source=source, env=env))
        assert with_env("return env.ROOM + Number(env.N)", {"ROOM":"卧室", "N":"2"}) == "卧室2"
        assert run_script("return typeof env.ROOM + typeof env.PATH") == "undefinedundefined"
        with_env("env.ROOM = 'x'; return env.ROOM", {"ROOM":"客厅"}, 422)
        with_env("return null", {"1BAD":"x"}, 422)
        with_env("return null", {"N":"x"*4097}, 422)
        assert run_script(f'return String(http.get("{origin}/status?room=1").ok)') == "true"
        assert with_env('return String(http.get(env.URL).ok)', {"URL":origin+"/status?room=1"}) == "true"
        assert with_env('return String(http.get("/status?room=1").ok)', {"BASE_URL":origin}) == "true"
        for bad in ("file:///etc/hosts", "http://me:pass@localhost/", "//invalid", "ftp://localhost"):
            with_env("return http.get(env.URL)", {"URL":bad}, 422)
        run_script("const x = 3;", 422)
        run_script("while (true) {}", 422)
        run_script("return http.get('//example.org')", 422)
        run_script("return Promise.resolve('ok')", 422)
        run_script(source, 422)
        run_script(source, 422, script=script, mock={})
        assert requests == ["问小白，测试"]
        assert run_script(source, script=script) == "24度"
        assert requests == ["问小白，测试", "/sensor"]
        assert config()["revision"] == 4
        requests.pop()
        assert with_env(source.replace('"/sensor"', 'env.URL'), {"URL":origin+"/sensor"}) == "24度"
        assert requests.pop() == "/sensor"
    with daemon(root):
        assert config()["settings"]["script"] == script
        emit("问小白，客厅温度", "3")
        time.sleep(0.7)
        assert requests == ["问小白，测试", "/sensor"], requests
        assert json.loads((root / "playback").read_text().splitlines()[-1])["text"] == "24度"
        settings["script"]["source"] = "throw new Error('fail')"
        config(dict(settings=settings, revision=4))
        emit("问小白，失败", "4")
        time.sleep(0.6)
        assert requests == ["问小白，测试", "/sensor"]
        assert "脚本执行失败" in (root / "playback").read_text()
    # Optionally exercise the complete bundled detector using a real PCM fixture.
    if len(sys.argv) == 2:
        (root / "sample").write_bytes(Path(sys.argv[1]).read_bytes() + bytes(16000))
        recorder = root / "arecord"
        recorder.write_text("#!/bin/sh\nwhile :; do\n [ -f quiet-mic ] || cat sample\n n=0\n"
                            " while [ $n -lt 40 ]; do head -c 3200 /dev/zero; sleep 0.1; n=$((n+1)); done\ndone\n")
        recorder.chmod(0o700)
        stub.write_text("""#!/bin/sh
if [ "$2" = pnshelper ]; then
  echo "$4" >> cancel
  echo '{"code":0}'
else
  echo "$4" >> playback
fi
""")
        with daemon(root):
            settings["script"]["source"] = "return '识别到' + text"
            settings["kws"].update(enabled=True, detect_only=False, words=["小云小云"])
            config(dict(settings=settings, revision=5))
            for _ in range(60):
                with urlopen(API.replace("/config", "/kws"), timeout=2) as resp:
                    status = json.load(resp)
                if status["status"] == "等待提问":
                    break
                time.sleep(0.05)
            assert status["last"]["word"] == "小云小云", status
            emit("查询温度", "5")
            for _ in range(60):
                replies = (root / "playback").read_text().splitlines()
                if json.loads(replies[-1])["text"] == "识别到查询温度":
                    break
                time.sleep(0.05)
            else:
                raise AssertionError(replies)
            assert "xiaoai-cue-listen" in (root / "cues").read_text()
            emit("不带前缀的第二句", "6")
            time.sleep(0.3)
            replies = (root / "playback").read_text().splitlines()
            assert json.loads(replies[-1])["text"] == "识别到查询温度", replies
            assert any(json.loads(line)["event"] == 0 for line in (root / "cancel").read_text().splitlines())
            # A custom wake greets first, then says goodbye after silence.
            current = config()
            agent_rules = current["settings"]
            saved_rules = agent_rules.get("routing")
            agent_rules["routing"] = dict(scripts=[], rules=[
                dict(trigger="wake", keyword="小云小云", target="openai", continuous=True)])
            agent_rules["services"]["openai"].update(greeting="龙虾来了", farewell="龙虾回头见", wait_secs=7)
            (root / "playback").write_text("")
            current = config(dict(settings=agent_rules, revision=current["revision"]))
            def said():
                return [json.loads(v)["text"] for v in (root / "playback").read_text().splitlines()]
            for text, dialog in [("龙虾来了", None), ("龙虾回头见", "quiet")]:
                if dialog:
                    # Stop repeating the wake word while the wait runs out.
                    (root / "quiet-mic").touch()
                    # Past the wait, silence ends the conversation.
                    time.sleep(4.5)
                    emit("", dialog)
                # The wake may wait out reply protection and a capture restart.
                for _ in range(300):
                    if text in said():
                        break
                    time.sleep(0.05)
                else:
                    raise AssertionError((text, said()))
            settings = current["settings"]
            settings.pop("routing") if saved_rules is None else settings.update(routing=saved_rules)
            settings["services"]["openai"].pop("greeting")
            settings["services"]["openai"].pop("farewell")
            settings["services"]["openai"].pop("wait_secs")
            (root / "quiet-mic").unlink()
            settings["kws"]["enabled"] = False
            settings["kws"]["barge_in"] = True
            assert config(dict(settings=settings, revision=config()["revision"]))["settings"]["kws"]["barge_in"] is True
            for _ in range(60):
                with urlopen(API.replace("/config", "/kws"), timeout=2) as resp:
                    barge = json.load(resp)["barge"]
                if barge["status"] == "此音箱固件不支持":
                    break
                time.sleep(0.05)
            else:
                raise AssertionError(barge)
            # Omitted while off, so an earlier version can still read the file.
            settings["kws"]["silent_start"] = True
            assert config(dict(settings=settings, revision=config()["revision"]))["settings"]["kws"]["silent_start"] is True
            del settings["kws"]["silent_start"]
            del settings["kws"]["barge_in"]
            assert "barge_in" not in config(dict(settings=settings, revision=config()["revision"]))["settings"]["kws"]
            time.sleep(0.35)
    # Confirm preview, persisted routes and real dispatch use the same matching rules.
    with daemon(root):
        cfg = config()
        settings = cfg["settings"]
        routes = settings["routing"] = {
            "rules": [dict(trigger="contains", keyword="室温", target="script:温度"),
                      dict(trigger="prefix", keyword="问", target="script:回声"),
                      dict(trigger="regex", keyword="^(打开|关闭)(客厅|卧室)灯$", target="script:回声")],
            "scripts": [dict(name=name, script=dict(enabled=True, origin="", source=src))
                        for name, src in [("温度", "return '温度脚本' + text"), ("回声", "return text")]],
        }
        routes["scripts"][0]["script"].update(env={"LABEL":"温度脚本"},source="return env.LABEL + text")
        routes["scripts"][1].update(fallback=True, error_reply="暂时无法处理")
        routes["scripts"][1]["script"]["source"] = """
            if (text === "问忽略") return null;
            if (text === "问异常") throw new Error("private");
            return text;
        """
        saved = config(dict(settings=settings, revision=cfg["revision"], api_key="test-secret"))
        assert "fallback" not in saved["settings"]["routing"]["scripts"][1]
        req = Request(API.replace("/config", "/routes/test"),
                      json.dumps(dict(routing=routes, text="问室温")).encode(),
                      {"Content-Type": "application/json"})
        with urlopen(req, timeout=2) as response:
            assert json.load(response)["hit"]["rule"]["target"] == "script:温度"
    with daemon(root):
        for utterance, reply in [("问室温", "温度脚本问室温"), ("问，测试回声", "问，测试回声"), ("问", "问"), ("关闭卧室灯", "关闭卧室灯"), ("问异常", "暂时无法处理")]:
            emit(utterance, utterance)
            for _ in range(60):
                if json.loads((root / "playback").read_text().splitlines()[-1])["text"] == reply:
                    break
                time.sleep(0.05)
            else:
                raise AssertionError(reply)
        before = (root / "playback").read_bytes()
        emit("问忽略", "silent-null")
        time.sleep(.6)
        cfg = config()
        cfg["settings"]["routing"]["scripts"][1]["error_reply"] = ""
        config(dict(settings=cfg["settings"], revision=cfg["revision"]))
        emit("问异常", "silent-error")
        time.sleep(.6)
        assert (root / "playback").read_bytes() == before
        assert requests == ["问小白，测试", "/sensor"]
        status = config(endpoint=API.replace("/config","/status"))
        assert sum(x["count"] for x in status["hits"]) == 7
        assert status["last_error"]["message"] == "脚本执行失败"
        assert "问，测试回声" not in json.dumps(status, ensure_ascii=False)
    helper = root / "mphelper"
    helper.write_text("""#!/bin/sh
if [ -f playing ]; then rm playing; echo 1; else echo 3; fi
""")
    helper.chmod(0o700)
    stub.write_text("""#!/bin/sh
if [ "$2" = pnshelper ]; then
  echo "$4" >> events
  echo '{"code":0}'
elif [ "$2" = mediaplayer ]; then
  echo "$4" >> player
else
  touch playing
  echo "$4" >> playback
fi
""")
    def wakes():
        return sum(json.loads(v)["event"] == 0 for v in (root / "events").read_text().splitlines())

    (root / "events").touch()
    with daemon(root):
        cfg = config()
        settings = cfg["settings"]
        routes = settings["routing"]
        assert settings["services"]["history_turns"] == 4
        settings["services"]["history_turns"] = 1
        routes["native_continuous"] = True
        routes["rules"][0]["continuous"] = True
        routes["rules"].append(dict(trigger="once", keyword="问模型", target="openai", continuous=True))
        saved = config(dict(settings=settings, revision=cfg["revision"], api_key="test-secret"))
        assert not saved["settings"]["routing"]["rules"][0]["continuous"]
        emit("查室温", "script-only")
        for _ in range(60):
            if (root / "playing").exists():
                break
            time.sleep(.05)
        assert (root / "playing").exists()
        time.sleep(.45)
        assert wakes() == 0
        for i, phrase in enumerate(["问模型，第一问", "第二问", "第三问", "原生问题"], 1):
            if i == 4:
                emit("退出", f"exit-{i}")
                time.sleep(.15)
            if i == 4:
                (root / "playing").touch()
            emit(phrase, f"turn-{i}")
            for _ in range(80):
                if wakes() == i:
                    break
                time.sleep(.05)
            assert wakes() == i, phrase
        emit("", "silence")
        time.sleep(.3)
        assert wakes() == 4
        assert requests[-3:] == ["第一问", "第二问", "第三问"]
        assert session_keys[-3:] == session_ids[-3:] == [None] * 3
        history = root / "openai-history.json"
        assert history.stat().st_mode & 0o777 == 0o600
        assert json.loads(history.read_text())["turns"] == [["第三问","ok"]]
        assert "第三问" not in json.dumps(config(),ensure_ascii=False)
    with daemon(root):
        time.sleep(.25)
        agent=API.replace("/config","/agents/openai")
        for key in ["长", "a b", "a\nb", "a"*257]:
            config(dict(revision=config()["revision"],fields={"openai_session_key":key}),422,endpoint=agent)
        config(dict(revision=config()["revision"],fields={"openai_session_key":"xiaoai-speaker"}),endpoint=agent)
        assert config(endpoint=agent)["fields"]["openai_session_key"] == "xiaoai-speaker"
        for i, question in enumerate(["重启追问","清空追问"],5):
            emit("问模型，"+question if i == 5 else question, "memory-"+str(i))
            for _ in range(100):
                if wakes() == i:
                    break
                time.sleep(.05)
            assert wakes() == i and requests[-1] == question
            assert session_keys[-1] == "xiaoai-speaker"
            assert json.loads(history.read_text())["turns"] == [[question,"ok"]]
            if i == 5:
                req=Request(API.replace("/config","/agents/openai/history"),method="DELETE")
                with urlopen(req,timeout=3) as response:
                    assert response.status == 204
                assert not history.exists()
        # Per-agent exit words and farewell.
        agent=API.replace("/config","/agents/openai")
        fields={"openai.farewell":"回头见","openai.exit_words":"拜拜，先这样"}
        config(dict(revision=config()["revision"],fields=fields),endpoint=agent)
        assert config(endpoint=agent)["fields"]["openai.greeting"] == ""
        config(dict(revision=config()["revision"],fields={"openai.greeting":"长"*101}),422,endpoint=agent)
        emit("问模型，告别测试", "bye-1")
        for _ in range(100):
            if wakes() == 7:
                break
            time.sleep(.05)
        assert wakes() == 7
        emit("拜拜。", "bye-2")
        for _ in range(100):
            if any(json.loads(v)["text"] == "回头见" for v in (root / "playback").read_text().splitlines()):
                break
            time.sleep(.05)
        else:
            raise AssertionError((root / "playback").read_text())
        time.sleep(.3)
        assert wakes() == 7 and requests[-1] == "告别测试"
    # With a fixed conversation ID the server keeps the history.
    with daemon(root):
        time.sleep(.25)
        assert history.exists()
        for value in ["长", "a b", "a/b", "a..b", "C:x", "a"*257]:
            config(dict(revision=config()["revision"],fields={"openai_session_id":value}),422,endpoint=agent)
        config(dict(revision=config()["revision"],fields={"openai_session_id":"xiaoai-chat"}),endpoint=agent)
        assert not history.exists()
        for i, phrase in enumerate(["问模型，服务端一","服务端二"],8):
            emit(phrase, "server-"+str(i))
            for _ in range(100):
                if wakes() == i:
                    break
                time.sleep(.05)
            assert wakes() == i, phrase
        assert chats == [["服务端一"],["服务端二"]], chats
        assert session_ids[-2:] == ["xiaoai-chat"]*2 and session_keys[-1] == "xiaoai-speaker"
        assert not history.exists()
        config(dict(revision=config()["revision"],fields={"openai_session_id":""}),endpoint=agent)
    # A taken-over turn is filtered until its dialog ends.
    speech, states = filtered(root)
    with daemon(root):
        time.sleep(.25)
        current = config()
        current["settings"]["routing"]["native_continuous"] = False
        config(dict(settings=current["settings"], revision=current["revision"]))
        time.sleep(.1)
        (root / "playback").write_text("")
        (root / "events").write_text("")
        states.clear()
        emit("与我无关的话", "other")
        time.sleep(.3)
        assert not states or set(states) == {0}, states
        emit("问模型，过滤测试", "filtered")
        time.sleep(.1)
        assert states[-1] == 1, states
        # Dropped instructions are still logged and must not stop the task.
        instruction("AudioPlayer", "Play", "filtered")
        instruction("Dialog", "Finish", "filtered")
        for _ in range(100):
            if (root / "playback").read_text():
                break
            time.sleep(.05)
        assert json.loads((root / "playback").read_text().splitlines()[-1])["text"] == "ok"
        assert requests[-1] == "过滤测试" and states[-1] == 0, states[-5:]
        sent = [json.loads(v)["event"] for v in (root / "events").read_text().splitlines()]
        assert 7 not in sent, sent
        # Silence within the wait restarts listening without ending.
        for _ in range(60):
            if 0 in [json.loads(v)["event"] for v in (root / "events").read_text().splitlines()]:
                break
            time.sleep(.05)
        time.sleep(.3)
        before = (root / "events").read_text().count('"event":0')
        (root / "cues").write_text("")
        emit("", "quiet-1")
        for _ in range(60):
            if (root / "events").read_text().count('"event":0') > before:
                break
            time.sleep(.05)
        assert (root / "events").read_text().count('"event":0') == before + 1
        assert (root / "cues").read_text() == ""
        config(dict(revision=config()["revision"], fields={"openai.wait_secs": 6}), 422,
               endpoint=API.replace("/config", "/agents/openai"))
        assert '"action":"stop"' in (root / "player").read_text()
        # A failed request ends a conversation with the end sound.
        cfg = config()
        reachable = cfg["settings"]["base_url"]
        cfg["settings"]["base_url"] = "http://127.0.0.1:1/v1"
        config(dict(settings=cfg["settings"], revision=cfg["revision"], api_key="test-secret"))
        time.sleep(.1)
        (root / "cues").write_text("")
        (root / "events").write_text("")
        emit("问模型，失败测试", "broken")
        time.sleep(.1)
        instruction("Dialog", "Finish", "broken")
        for _ in range(100):
            if "xiaoai-cue-end" in (root / "cues").read_text():
                break
            time.sleep(.05)
        assert "xiaoai-cue-end" in (root / "cues").read_text()
        assert not any(json.loads(v)["event"] == 0 for v in (root / "events").read_text().splitlines())
        cfg = config()
        cfg["settings"]["base_url"] = reachable
        config(dict(settings=cfg["settings"], revision=cfg["revision"], api_key="test-secret"))
    speech.close()
    (root / "speech.sock").unlink()
    with daemon(root):
        current=config()
        current["settings"]["model"]="changed"
        config(dict(settings=current["settings"],revision=current["revision"]))
        assert not history.exists()
    with daemon(root):
        cfg = config()
        settings = cfg["settings"]
        script = settings["routing"]["scripts"][0]["script"]
        script["secrets"] = [dict(name=name, url=origin+"/private", header=kind, value="test-secret")
                             for name, kind in [("GET_KEY","bearer"), ("POST_KEY","api_key")]]
        script["secrets"].append(dict(name="TOKEN", value="test-secret"))
        saved = config(dict(settings=settings,revision=cfg["revision"]))
        keys = saved["settings"]["routing"]["scripts"][0]["script"]["secrets"]
        assert all(k["configured"] and "value" not in k for k in keys)
        config(dict(settings=saved["settings"],revision=saved["revision"]))
    with daemon(root):
        cfg = config()
        item = cfg["settings"]["routing"]["scripts"][0]
        script = item["script"]
        def authenticated(src, status=200, name=item["name"]):
            return run_script(src, status, name=name, script={**script, "source":src})
        assert authenticated(f'return String(http.get("{origin}/private", "GET_KEY").ok)') == "true"
        assert authenticated(f'return String(http.post("{origin}/private", {{}}, "POST_KEY").ok)') == "true"
        assert authenticated('return typeof secrets.GET_KEY') == "undefined"
        assert authenticated('return typeof secrets.TOKEN') == "string"
        assert authenticated(f'return String(http.get("{origin}/private", {{Authorization:"Bearer "+secrets.TOKEN}}).ok)') == "true"
        assert authenticated(f'return String(http.post("{origin}/private", {{}}, {{"X-API-Key":secrets.TOKEN}}).ok)') == "true"
        authenticated("return secrets.TOKEN",422)
        assert authenticated('return typeof env.GET_KEY') == "undefined"
        authenticated(f'return http.get("{origin}/other", "GET_KEY")',422)
        authenticated("return null",422,"other-script")
        script["secrets"][0]["url"] = origin+"/other"
        config(dict(settings=cfg["settings"],revision=cfg["revision"]),422)
        script["secrets"] = []
        config(dict(settings=cfg["settings"],revision=cfg["revision"]))
        assert "GET_KEY" not in (root / "edge-config.json").read_text()
    def variables(data=None, expected=200):
        return config(data, expected, API.replace("/config", "/variables"))

    with daemon(root):
        before = config()
        rev = variables()["revision"]
        variables(dict(revision=rev, name="ROOM", secret=False), 422)
        variables(dict(revision=rev, name="ROOM", secret=False, value="卧室"))
        variables(dict(revision=rev, name="ROOM", secret=False, value="厨房"), 409)
        saved = variables(dict(revision=rev+1, name="GLOBAL", secret=True, value="test-secret"))
        assert saved["secrets"] == ["GLOBAL"] and saved["env"]["ROOM"] == "卧室"
        assert config() == before
        config(dict(settings=before["settings"],revision=before["revision"]))
        assert variables() == saved
        for name in ("new", "another"):
            assert run_script('return env.ROOM + typeof secrets.GLOBAL', name=name) == "卧室string"
        run_script("return secrets.GLOBAL",422)
    with daemon(root):
        assert saved == variables()
        variables(dict(revision=rev+2, name="GLOBAL", secret=True, value="test-secret-new"))
        variables(dict(revision=rev+3, name="GLOBAL", secret=True, delete=True))
        assert run_script("return typeof secrets.GLOBAL") == "undefined"
    # Exercise an upgrade from script-local settings without changing a real device.
    path = root / "edge-config.json"
    legacy = json.loads(path.read_text())
    legacy.pop("variables")
    item = legacy["settings"]["routing"]["scripts"][0]["script"]
    item.update(env={"MIGRATED":"ok"},secrets=[dict(name="OLD",value="test-secret")])
    path.write_text(json.dumps(legacy))
    with daemon(root):
        assert variables()["secrets"] == ["OLD"]
        assert run_script("return env.MIGRATED + typeof secrets.OLD") == "okstring"
        assert not config()["settings"]["routing"]["scripts"][0]["script"].get("secrets")
    with daemon(root):
        def section(name, body=None, expected=200):
            return config(body, expected, API.replace("/config", "/" + name))

        initial = config()
        revision = initial["revision"]
        assert section("status")["revision"] == revision
        for name in "ABCDE":
            item = dict(name=name, script=dict(enabled=True, source=(
                "return env.MIGRATED + typeof secrets['OLD']; //" + "a" * 14000
            )))
            current = section("scripts", dict(revision=revision, item=item))
            revision += 1
            assert current["revision"] == revision
        refs = variables()
        assert refs["references"]["secrets.OLD"] == list("ABCDE")
        assert refs["references"]["env.MIGRATED"] == list("ABCDE")
        # A secret in use can be deleted, and added again.
        gone = variables(dict(revision=refs["revision"], name="OLD", secret=True, delete=True))
        assert gone["secrets"] == []
        variables(dict(revision=gone["revision"], name="OLD", secret=True, value="test-secret"))
        # Deleting a secret a service uses keeps the choice, and the program
        # still starts.
        config(dict(revision=config()["revision"], fields={}, key_ref="OLD"),
               endpoint=API.replace("/config", "/agents/openai"))
        used = variables()
        assert used["services"] == {"openai": "OLD"}, used["services"]
        variables(dict(revision=used["revision"], name="OLD", secret=True, delete=True))
        saved = json.loads((root / "edge-config.json").read_text())
        assert saved["key_refs"] == {"openai": "OLD"}
        shutil.copy(root / "edge-config.json", root / "dangling.json")
        bad = dict(revision=config()["revision"], fields={}, key_ref="NOT_THERE")
        config(bad, 422, endpoint=API.replace("/config", "/agents/openai"))
        config(dict(revision=config()["revision"], fields={}, key_ref=""),
               endpoint=API.replace("/config", "/agents/openai"))
        variables(dict(revision=variables()["revision"], name="OLD", secret=True, value="test-secret"))
        revision = config()["revision"]
        assert len(json.dumps(current["settings"])) > 65536
        config(dict(revision=revision, settings=current["settings"]))
        revision += 1
        rules = [dict(trigger="exact", keyword="测试", target="script:E")]
        body = dict(revision=revision, enabled=False, kws=current["settings"]["kws"],
                    routing=dict(rules=rules))
        section("routing", body)
        section("routing", body, 409)
        revision += 1
        section("scripts", dict(revision=revision, previous="E"), 422)
        item["name"] = "renamed"
        saved = section("scripts", dict(revision=revision, previous="E", item=item))
        assert saved["settings"]["routing"]["rules"][0]["target"] == "script:renamed"
        revision += 1
        section("scripts", dict(revision=revision, previous="D"))
        revision += 1
        section("agents/openai", dict(revision=revision, fields={"model":"smoke"}))
        assert {x["id"] for x in section("agents")["items"]} == {"openai","t3","claw"}
        assert {x["id"] for x in section("tts")["items"]} == {"general","speech","mlx","doubao","reply-script"}
        section("agents/speech", expected=404)
        section("tts/t3", expected=404)
        section("agents/t3",dict(revision=revision+1,fields={"speech_model":"invalid"}),422)
        section("tts/reply-t3",expected=404)
        section("tts/speech",dict(revision=revision+1,fields={"t3.tts":"openai"}),422)
        section("tts/reply-script",dict(revision=revision+1,fields={},key_ref="OLD"),422)
        section("agents/t3",dict(revision=revision+1,fields={"claw_timeout":15}),422)
        section("agents/claw",dict(revision=revision+1,fields={"claw_timeout":1801}),422)
        for name, seconds in [("t3",37),("claw",76)]:
            section("agents/"+name, dict(revision=config()["revision"], fields={name+"_timeout": seconds}))
        section("agents/openai",dict(revision=config()["revision"],fields={"history_turns":21}),422)
        # Plain HTTP is for the local network only.
        original = section("agents/openai")["fields"]["base_url"]
        for url, code in [("http://8.8.8.8/v1",422),("http://example.org/v1",422),("https://user@example.org/v1",422),
                          ("http://192.168.1.2:8642/v1",200),("http://100.64.1.2/v1",200),(original,200)]:
            section("agents/openai",dict(revision=config()["revision"],fields={"base_url":url}),code)
        section("agents/openai",dict(revision=config()["revision"],fields={"history_turns":0}))
        before = section("agents/openai")
    restart = root / "restart"
    restart.mkdir(mode=0o700)
    shutil.copy(root / "dangling.json", restart / "edge-config.json")
    (restart / "edge-config.json").chmod(0o600)
    with daemon(restart):
        assert config()["key_refs"] == {"openai": "OLD"}
    with daemon(root):
        assert config()["settings"]["model"] == "smoke"
        assert section("agents/openai")["fields"]["history_turns"] == 0
        assert section("agents/t3")["fields"]["t3_timeout"] == 37
        assert section("agents/claw")["fields"]["claw_timeout"] == 76
        assert variables()["references"]["secrets.OLD"] == ["A","B","C","renamed"]
        req = Request(API.replace("/config","/agents/openai/test"), method="POST")
        with urlopen(req, timeout=3) as response:
            result = json.load(response)
            assert set(result) == {"ok", "message"} and not result["ok"], result
        for group in ["openai","t3","claw","script"]:
            resource = "tts/reply-script" if group == "script" else "agents/" + group
            item = section(resource)
            edit = dict(revision=item["revision"], fields={
                group + ".tts": "openai", group + ".speaker": group + "-test", group + ".speed": 1.1
            })
            section(resource, edit)
            assert section(resource)["fields"][group + ".speaker"] == group + "-test"
            section(resource, dict(revision=config()["revision"], fields={group + ".speed":2.5}),422)
        assert section("agents/openai")["version"] > before["version"]
        section("agents/openai", dict(revision=before["revision"],if_version=before["version"],fields={"model":"stale"}),409)
        # Separate clients can edit different resources without clobbering each other.
        initial = config()
        rev = initial["revision"]
        group = section("agents/openai")
        general = section("tts/general")
        assert "model" in group["fields"] and "speed" not in group["fields"]
        edit = dict(revision=rev, if_version=group["version"], fields={"model":"independent"})
        section("agents/openai", edit)
        section("tts/general", dict(revision=rev, if_version=general["version"], fields={"speed":1.25}))
        section("agents/openai", edit, 409)
        assert section("agents/openai")["fields"]["model"] == "independent"
        assert section("tts/general")["fields"]["speed"] == 1.25
        section("tts/general", dict(revision=config()["revision"], fields={"gateway":"invalid"}), 422)
        scripts = section("scripts")["scripts"]
        item_id = next(s["id"] for s in scripts if s["name"] == "renamed")
        one = section("scripts/" + item_id)
        one["item"]["name"] = "new-name"
        edit = dict(revision=one["revision"], if_version=one["version"], item=one["item"])
        section("scripts/" + item_id, edit)
        section("scripts/" + item_id, edit, 409)
        assert section("scripts/" + item_id)["item"]["name"] == "new-name"
        routes = section("routing")
        assert routes["routing"]["rules"][0]["target"] == "script:new-name"
        rules = [dict(trigger="wake", keyword="小白小白", target="t3", disabled=True),
                 dict(trigger="contains",keyword="灯",target="claw",disabled=True),
                 dict(trigger="contains",keyword="灯",target="script:new-name")]
        routes["routing"]["rules"] = rules
        routes["if_version"] = routes.pop("version")
        routes["kws"]["enabled"] = False
        current = section("routing", routes)
        assert current["settings"]["kws"]["words"] == []
        assert not current["settings"]["services"]["claw"]["enabled"]
        assert not current["settings"]["services"]["t3"]["enabled"]
        def preview(text, **options):
            req = Request(API.replace("/config", "/routes/test"),
                          json.dumps(dict(routing=routes["routing"], names=["new-name"], text=text, **options)).encode(),
                          {"Content-Type":"application/json"})
            with urlopen(req, timeout=3) as response:
                return json.load(response)
        assert preview("开灯")["hit"]["rule"]["target"] == "script:new-name"
        assert preview("开灯",follow_up="claw")["follow_up"] == "claw"
        assert preview("退出。",follow_up="claw")["exit"]
        assert preview("开灯",wake="小白小白")["hit"] is None
    with daemon(root):
        assert section("scripts/" + item_id)["item"]["name"] == "new-name"
        assert section("tts/general")["fields"]["speed"] == 1.25
        assert section("routing")["routing"]["rules"][0]["disabled"]
        for group in ["openai","t3","claw","script"]:
            fields = section("tts/reply-script" if group == "script" else "agents/" + group)["fields"]
            assert fields[group + ".speaker"] == group + "-test" and fields[group + ".speed"] == 1.1
    server.shutdown()
