#!/usr/bin/env python3
"""Offline tests for 4-tier LX06 VAD silence endpointing.

Verifies:
- exact speech-time boundaries: 2.99/3.0/7.99/8.0/14.99/15.0 s
- silence time is not counted as speech
- pause / session reset restores base 0.9 s and first tier
- long sentence pauses below the active tier threshold are not cut
- switch/recovery logs include the current tier
"""
import importlib.util
import sys
import types
from pathlib import Path

FRAME_SAMPLES = 512
SAMPLE_RATE = 16000
FRAME_MS = 32.0

CFG = {
    "vad": {
        "threshold": 0.10,
        "min_speech_duration": 250,
        "min_silence_duration": 900,
        "silence_tiers": [[0, 900], [3000, 1500], [8000, 2500], [15000, 4000]],
    }
}


def install_stubs(config):
    logs = []

    class FakeConfigManager:
        _instance = None

        def __init__(self):
            self.config = config
            self.listeners = []

        @classmethod
        def instance(cls):
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

        def get_app_config(self, key, default=None):
            if key == "vad":
                return dict(self.config.get("vad", {}))
            return self.config.get(key, default)

        def add_reload_listener(self, cb):
            self.listeners.append(cb)

    class FakeLogger:
        @staticmethod
        def vad_event(event, details="", module="VAD"):
            logs.append((event, details, module))

        @staticmethod
        def debug(message, module=None):
            logs.append(("DEBUG", message, module))

        @staticmethod
        def info(message, module=None):
            logs.append(("INFO", message, module))

        @staticmethod
        def warning(message, module=None):
            logs.append(("WARNING", message, module))

    def add_module(name, path=None):
        m = types.ModuleType(name)
        if path is not None:
            m.__path__ = path
        sys.modules[name] = m
        return m

    add_module("core", [])
    ref = add_module("core.ref")
    ref.set_vad = lambda v: None
    add_module("core.services", [])
    add_module("core.services.audio", [])
    stream = add_module("core.services.audio.stream")

    class FakeStream:
        def __init__(self):
            self.stopped = 0
            self.started = 0
            self.cleared = 0

        def clear_input(self):
            self.cleared += 1

        def start_stream(self):
            self.started += 1

        def stop_stream(self):
            self.stopped += 1

    class FakeMyAudio:
        @staticmethod
        def create():
            raise RuntimeError("audio not used in offline test")

    stream.MyAudio = FakeMyAudio
    stream.FakeStream = FakeStream
    add_module("core.services.audio.vad", [])
    silero = add_module("core.services.audio.vad.silero")

    class FakeSilero:
        @staticmethod
        def vad(frames, rate):
            raise RuntimeError("Silero not used in direct-handler test")

    silero.Silero = FakeSilero
    add_module("core.services.protocols", [])
    typing_mod = add_module("core.services.protocols.typing")

    class FakeAudioConfig:
        FORMAT = 1

    typing_mod.AudioConfig = FakeAudioConfig
    add_module("core.utils", [])
    config_mod = add_module("core.utils.config")
    config_mod.ConfigManager = FakeConfigManager
    logger_mod = add_module("core.utils.logger")
    logger_mod.logger = FakeLogger
    wakeup = add_module("core.wakeup_session")

    class FakeEventManager:
        on_speech = staticmethod(lambda *_a, **_k: None)
        on_silence = staticmethod(lambda *_a, **_k: None)

    wakeup.EventManager = FakeEventManager
    return FakeConfigManager, FakeStream, logs


def load_vad(path: Path, config):
    cm_cls, stream_cls, logs = install_stubs(config)
    spec = importlib.util.spec_from_file_location("vad_tiers_under_test", str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["vad_tiers_under_test"] = mod
    spec.loader.exec_module(mod)
    return mod, cm_cls.instance(), stream_cls, logs


def frame():
    return b"\x00\x00" * FRAME_SAMPLES


def make_runner(vad, stream_cls):
    vad.stream = stream_cls()
    owner = object()
    state = {"speech_prefix": None, "done": 0}

    def on_silence():
        state["done"] += 1

    def on_speech(prefix):
        state["speech_prefix"] = len(prefix)
        vad.resume("silence", owner=owner, on_silence=on_silence)

    vad.resume("speech", owner=owner, on_speech=on_speech)
    return state, owner


def feed_speech(vad, n):
    f = frame()
    for _ in range(n):
        vad._handle_speech_frame(f)


def feed_silence(vad, n, state=None):
    f = frame()
    for _ in range(n):
        if state is not None and state["done"]:
            break
        vad._handle_silence_frame(f)


def eq(actual, expected, msg):
    if actual != expected:
        raise AssertionError(f"{msg}: expected {expected!r}, got {actual!r}")


def switch_logs(logs):
    return [x for x in logs if x[0] == "静音判停切换长句阈值"]


def recovery_logs(logs):
    return [x for x in logs if x[0] == "静音判停恢复基础值"]


def test_boundaries_and_switch_logs(path):
    mod, cm, stream_cls, logs = load_vad(path, CFG)
    vad = mod._VAD()
    eq(vad.silence_tiers, [(0.0, 900.0), (3000.0, 1500.0), (8000.0, 2500.0), (15000.0, 4000.0)], "tiers parsed")
    eq(vad.min_silence_duration, 900, "base silence")

    vad._reset_state()
    cases = [
        ("2.99s", 2.99, 900, 0),
        ("3.00s", 3.00, 1500, 1),
        ("7.99s", 7.99, 1500, 1),
        ("8.00s", 8.00, 2500, 2),
        ("14.99s", 14.99, 2500, 2),
        ("15.00s", 15.00, 4000, 3),
    ]
    for label, sec, expected_ms, expected_idx in cases:
        vad._reset_state()
        vad.utterance_speech_samples = int(round(sec * SAMPLE_RATE))
        got = vad._effective_silence_duration_ms()
        eq(got, float(expected_ms), f"boundary {label} effective ms")
        eq(vad._active_tier_index, expected_idx, f"boundary {label} tier index")
        eq(vad._adaptive_threshold_active, expected_idx != 0, f"boundary {label} active flag")

    # Continuous ascent should log each tier transition with current tier names.
    logs.clear()
    vad._reset_state()
    for sec in [2.99, 3.00, 7.99, 8.00, 14.99, 15.00]:
        vad.utterance_speech_samples = int(round(sec * SAMPLE_RATE))
        vad._effective_silence_duration_ms()
    sw = switch_logs(logs)
    eq(len(sw), 3, "three tier transitions logged")
    eq("第1/4档(<3.0s)" in sw[0][1] and "第2/4档(3.0s-8.0s)" in sw[0][1] and "900ms -> 第2/4档(3.0s-8.0s) 1500ms" in sw[0][1], True, f"log 1 content: {sw[0][1]}")
    eq("第2/4档(3.0s-8.0s)" in sw[1][1] and "第3/4档(8.0s-15.0s)" in sw[1][1] and "1500ms -> 第3/4档(8.0s-15.0s) 2500ms" in sw[1][1], True, f"log 2 content: {sw[1][1]}")
    eq("第3/4档(8.0s-15.0s)" in sw[2][1] and "第4/4档(>=15.0s)" in sw[2][1] and "2500ms -> 第4/4档(>=15.0s) 4000ms" in sw[2][1], True, f"log 3 content: {sw[2][1]}")
    print("PASS test_boundaries_and_switch_logs")


def test_actual_turn_3s_tier_pause_and_reset(path):
    mod, cm, stream_cls, logs = load_vad(path, CFG)
    vad = mod._VAD()
    state, owner = make_runner(vad, stream_cls)

    # Opening speech confirmation: 8 frames = 256 ms.
    feed_speech(vad, 8)
    eq(vad.target, "silence", "confirmed -> silence")
    eq(vad.utterance_speech_samples, 4096, "initial speech carried")
    eq(vad._effective_silence_duration_ms(), 900.0, "initial tier 1")

    # Silence time must NOT count as utterance speech.
    before = vad.utterance_speech_samples
    feed_silence(vad, 20, state)
    eq(vad.utterance_speech_samples, before, "silence not added to speech total")
    eq(state["done"], 0, "640ms silence must not cut short turn")

    # Continue to 94 total speech frames = 3008 ms >= 3000ms -> tier 2.
    feed_speech(vad, 86)
    eq(vad.utterance_speech_samples, 94 * FRAME_SAMPLES, "speech samples at 3s tier")
    eq(vad._effective_silence_duration_ms(), 1500.0, "tier 2 effective 1500ms")
    eq(vad._active_tier_index, 1, "tier index 2")

    # 46 silence frames = 1472ms <= 1500ms: no cut.
    feed_silence(vad, 46, state)
    eq(state["done"], 0, "1472ms pause under 1500ms must not cut")
    # 47th frame = 1504ms > 1500ms: cut, reset to base 900ms/tier 1.
    feed_silence(vad, 1, state)
    eq(state["done"], 1, "1504ms pause triggers endpoint")
    eq(vad.utterance_speech_samples, 0, "speech total reset after endpoint")
    eq(vad._active_tier_index, 0, "tier index reset after endpoint")
    eq(vad._adaptive_threshold_active, False, "adaptive flag reset")
    eq(vad._effective_silence_duration_ms(), 900.0, "effective back to 900ms")
    rec = recovery_logs(logs)
    eq(len(rec), 1, "recovery log emitted once")
    eq("第2/4档(3.0s-8.0s)" in rec[0][1] and "第1/4档(<3.0s)" in rec[0][1] and "1500ms -> 第1/4档(<3.0s) 900ms" in rec[0][1], True, f"recovery log: {rec[0][1]}")

    # Next short turn uses 0.9s again: 28 silence frames no cut, 29th cuts.
    state2, owner2 = make_runner(vad, stream_cls)
    feed_speech(vad, 8)
    feed_silence(vad, 28, state2)
    eq(state2["done"], 0, "new turn short pause no cut")
    feed_silence(vad, 1, state2)
    eq(state2["done"], 1, "new turn ends at base 900ms")
    print("PASS test_actual_turn_3s_tier_pause_and_reset")


def test_long_multi_pause_and_15s_tier(path):
    mod, cm, stream_cls, logs = load_vad(path, CFG)
    vad = mod._VAD()
    state, owner = make_runner(vad, stream_cls)

    feed_speech(vad, 8)  # 256ms
    feed_speech(vad, 86)  # total 3008ms -> tier 2
    eq(vad._effective_silence_duration_ms(), 1500.0, "tier2 at 3.008s")
    feed_silence(vad, 40, state)  # 1280ms < 1500ms
    eq(state["done"], 0, "pause 1280ms not cut in tier2")
    feed_speech(vad, 10)  # total 3328ms
    feed_silence(vad, 44, state)  # 1408ms < 1500ms
    eq(state["done"], 0, "pause 1408ms not cut in tier2")

    # Continue to 250 frames = 8000ms exactly -> tier 3 (2500ms).
    feed_speech(vad, 250 - (8 + 86 + 10))
    eq(vad.utterance_speech_samples, 250 * FRAME_SAMPLES, "speech samples at 8.0s")
    eq(vad._effective_silence_duration_ms(), 2500.0, "tier3 at exactly 8.0s")
    eq(vad._active_tier_index, 2, "tier index 3")
    feed_silence(vad, 70, state)  # 2240ms < 2500ms
    eq(state["done"], 0, "pause 2240ms not cut in tier3")

    # Continue to 468 frames = 14976ms (14.976s, still tier 3), then 469 frames = 15008ms (tier 4).
    feed_speech(vad, 468 - 250)
    eq(vad.utterance_speech_samples, 468 * FRAME_SAMPLES, "speech samples at 14.976s")
    eq(vad._effective_silence_duration_ms(), 2500.0, "14.976s remains tier3")
    feed_speech(vad, 1)
    eq(vad.utterance_speech_samples, 469 * FRAME_SAMPLES, "speech samples at 15.008s")
    eq(vad._effective_silence_duration_ms(), 4000.0, "tier4 at >=15s")
    eq(vad._active_tier_index, 3, "tier index 4")
    sw = switch_logs(logs)
    eq(len(sw), 3, "tier switches logged at 3/8/15s")
    eq("第4/4档(>=15.0s)" in sw[-1][1] and "2500ms -> 第4/4档(>=15.0s) 4000ms" in sw[-1][1], True, f"tier4 log: {sw[-1][1]}")

    # 120 frames = 3840ms < 4000ms does not cut; adding 6 frames reaches 4032ms > 4000ms -> ends.
    feed_silence(vad, 120, state)
    eq(state["done"], 0, "3840ms pause not cut in tier4")
    feed_silence(vad, 6, state)
    eq(state["done"], 1, "4032ms pause cuts in tier4")
    eq(vad._effective_silence_duration_ms(), 900.0, "reset to 900ms after long turn")
    eq(vad._active_tier_index, 0, "reset to tier1 after long turn")
    rec = recovery_logs(logs)
    eq(len(rec), 1, "recovery log for long turn")
    eq("第4/4档(>=15.0s)" in rec[0][1] and "4000ms -> 第1/4档(<3.0s) 900ms" in rec[0][1], True, f"long recovery log: {rec[0][1]}")
    print("PASS test_long_multi_pause_and_15s_tier")


def test_pause_reset_and_config_guard(path):
    mod, cm, stream_cls, logs = load_vad(path, CFG)
    vad = mod._VAD()
    state, owner = make_runner(vad, stream_cls)
    feed_speech(vad, 8)
    feed_speech(vad, 461)  # total 469 frames = 15008ms, tier 4 active
    eq(vad._effective_silence_duration_ms(), 4000.0, "tier4 active")
    vad.pause(owner=owner)
    eq(vad.paused, True, "paused")
    eq(vad.utterance_speech_samples, 0, "pause resets speech total")
    eq(vad._effective_silence_duration_ms(), 900.0, "pause restores 900ms")
    rec = recovery_logs(logs)
    eq(len(rec), 1, "pause emits recovery log")
    eq("第4/4档(>=15.0s)" in rec[0][1] and "第1/4档(<3.0s)" in rec[0][1], True, f"pause recovery log: {rec[0][1]}")

    # Old two-key config remains readable as fallback (900 -> long tier only).
    old_cfg = {"vad": {"threshold": 0.10, "min_speech_duration": 250,
                       "min_silence_duration": 900, "long_speech_duration": 3000,
                       "long_silence_duration": 5000}}
    mod2, cm2, stream_cls2, logs2 = load_vad(path, old_cfg)
    vad2 = mod2._VAD()
    eq(vad2.silence_tiers, [(0.0, 900.0), (3000.0, 5000.0)], "legacy fallback")
    print("PASS test_pause_reset_and_config_guard")


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "core" / "services" / "audio" / "vad" / "__init__.py"
    test_boundaries_and_switch_logs(path)
    test_actual_turn_3s_tier_pause_and_reset(path)
    test_long_multi_pause_and_15s_tier(path)
    test_pause_reset_and_config_guard(path)
    print("ALL_TESTS_PASS")


if __name__ == "__main__":
    main()


