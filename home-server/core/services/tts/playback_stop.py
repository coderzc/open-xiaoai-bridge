"""Track playback tokens explicitly stopped by barge-in.

Native TTS cancellation can raise (e.g. no PCM bytes were written yet) or
return success depending on timing. The router must never treat an
intentional barge-in stop as a TTS failure and fall back to another voice
(which would replay the answer over the user's new utterance).
"""

import time

_STOPPED: dict[int, float] = {}
_TTL_S = 900.0


def mark_playback_stopped(token: int | None) -> None:
    if token is None:
        return
    now = time.monotonic()
    # Periodic prune keeps the map bounded in long-running services.
    if len(_STOPPED) > 128:
        for key, ts in list(_STOPPED.items()):
            if now - ts > _TTL_S:
                _STOPPED.pop(key, None)
    _STOPPED[int(token)] = now


def is_playback_stopped(token: int | None) -> bool:
    if token is None:
        return False
    now = time.monotonic()
    ts = _STOPPED.get(int(token))
    if ts is None:
        return False
    if now - ts > _TTL_S:
        _STOPPED.pop(int(token), None)
        return False
    return True


def clear_stopped_tokens() -> None:
    """Test helper."""
    _STOPPED.clear()
