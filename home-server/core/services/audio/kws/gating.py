"""Pure KWS gating/pause helpers (importable without onnx/models for tests)."""


def should_run_kws(
    *,
    paused: bool,
    barge_watch: bool,
    barge_ready: bool,
    listening: bool,
    speaking: bool,
    echo_active: bool = True,
    remote_suppressed: bool = False,
) -> bool:
    """Decide whether the KWS loop may process the current frame.

    Normal mode keeps the original gating (paused in LISTENING, and in
    SPEAKING unless loopback/AEC is live). During a barge-watch window
    (OpenClaw TTS playback) the conversation's base pause is overridden, but
    only while loopback/AEC is healthy; if the reference drops we fall back
    immediately to the legacy paused behaviour.
    """
    if remote_suppressed:
        # Another LX06 unit owns the active Wake Lease: hard-gate KWS,
        # even during barge-watch, so nearby rooms cannot cross-wake.
        return False
    if barge_watch:
        # Only during actual playback (echo reference active), not while the
        # backend/TTS request is still pending before sound starts.
        return bool(barge_ready and echo_active)
    if paused:
        return False
    if listening:
        return False
    if speaking and not barge_ready:
        return False
    return True


def pause_for(owners: set, owner) -> bool:
    owners.add(owner)
    return True


def resume_for(owners: set, owner) -> bool:
    """Release one owner; returns whether KWS remains paused."""
    owners.discard(owner)
    return bool(owners)
