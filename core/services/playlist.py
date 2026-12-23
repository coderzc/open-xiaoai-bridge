"""事件驱动的音频 URL 播放列表。

依据音箱 playing / paused / idle 状态事件与中断信号推进曲目：
- 只有 playing → idle 才视为自然播放结束，防抖后自动切到下一首
- paused / 中断会挂起自动推进，但保留队列位置，便于 resume

所有状态都只在 MainApp.loop 上修改；跨线程的异步调用会自动转发到 MainApp.loop，
事件通过 ``dispatch_*`` 投递。
每次状态切换都会递增 generation，异步回调据此判断自己是否已经过期。
"""

import asyncio
import functools
import random
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import asdict, dataclass
from typing import Any, Literal, get_args

from core.ref import get_app, get_speaker
from core.utils.logger import logger

LoopMode = Literal["none", "list", "single", "random"]
PlaylistState = Literal["idle", "starting", "playing", "paused", "interrupted"]
LOOP_MODES: tuple[str, ...] = get_args(LoopMode)

LOG_MODULE = "Playlist"


class SpeakerUnavailableError(RuntimeError):
    """音箱尚未初始化，无法播放。"""


def _on_main_loop(method):
    """确保异步方法始终在 MainApp.loop 上执行，支持从其他线程的事件循环直接 await。"""
    @functools.wraps(method)
    async def wrapper(self, *args, **kwargs):
        target_loop = self._other_running_app_loop()
        if target_loop is not None:
            return await asyncio.wrap_future(
                asyncio.run_coroutine_threadsafe(
                    method(self, *args, **kwargs),
                    target_loop,
                )
            )
        return await method(self, *args, **kwargs)

    return wrapper


@dataclass
class PlaylistItem:
    """播放列表中的单个音频条目。"""

    url: str
    title: str = ""
    artist: str = ""

    def to_dict(self) -> dict[str, str]:
        return asdict(self)

    def label(self) -> str:
        if self.title and self.artist:
            return f"{self.title} - {self.artist}"
        return self.title or self.url


class PlaylistManager:
    """播放列表状态机（单例，运行在 MainApp.loop 上）。"""

    _instance: "PlaylistManager | None" = None

    STARTUP_TIMEOUT_SECONDS = 12.0
    STARTUP_PROBE_SECONDS = 2.0
    ADVANCE_DEBOUNCE_SECONDS = 0.6
    PLAY_RPC_TIMEOUT_SECONDS = 12.0
    ANNOUNCE_TIMEOUT_MS = 15000
    MAX_CONSECUTIVE_FAILURES = 5
    MAX_HISTORY = 100

    @classmethod
    def instance(cls) -> "PlaylistManager":
        """获取单例。"""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        self.items: list[PlaylistItem] = []
        self.index: int = -1
        self.loop_mode: LoopMode = "none"
        self.active: bool = False
        self.state: PlaylistState = "idle"
        self._generation: int = 0
        self._pending_url_generation: int | None = None
        self._blocking_generation: int | None = None
        self._device_lock = asyncio.Lock()
        self._tasks: set[asyncio.Task] = set()
        self._consecutive_failures: int = 0
        self._startup_task: asyncio.Task | None = None
        self._advance_task: asyncio.Task | None = None
        self._random_pool: list[int] = []
        self._history: list[int] = []

    # ---- 查询 ----

    @staticmethod
    def parse_items(raw_urls: Any) -> list[PlaylistItem]:
        """把 URL 字符串或 {url,title,artist} 字典规范化为 PlaylistItem 列表。"""
        if not isinstance(raw_urls, list):
            raise ValueError("urls must be a list")

        items: list[PlaylistItem] = []
        for entry in raw_urls:
            if isinstance(entry, str):
                entry = {"url": entry}
            if not isinstance(entry, dict):
                continue
            url = str(entry.get("url") or "").strip()
            if url:
                items.append(
                    PlaylistItem(
                        url=url,
                        title=str(entry.get("title") or "").strip(),
                        artist=str(entry.get("artist") or "").strip(),
                    )
                )
        return items

    def is_playing_active(self) -> bool:
        """已接受后台播放请求，或播放列表正在起播或播放中。"""
        return self._pending_url_generation == self._generation or (
            self.active and self.state in ("starting", "playing")
        )

    def response_tts_generation(self) -> int | None:
        """回复仅在设备空闲且播放请求未变更时有效，准备和播报阶段也需避让。"""
        if (
            self.is_playing_active()
            or self._device_lock.locked()
            or self._blocking_generation is not None
        ):
            return None
        return self._generation

    def get_status(self) -> dict[str, Any]:
        """返回当前播放列表状态快照。"""
        current = self._current_item()
        return {
            "active": self.active,
            "state": self.state,
            "index": self.index,
            "total": len(self.items),
            "loop_mode": self.loop_mode,
            "current": current.to_dict() if current else None,
        }

    def _current_item(self) -> PlaylistItem | None:
        if 0 <= self.index < len(self.items):
            return self.items[self.index]
        return None

    def _position(self) -> str:
        return f"{self.index + 1}/{len(self.items)}"

    def _result(self, started: bool) -> dict[str, Any]:
        return {**self.get_status(), "started": started}

    # ---- generation / 定时器 ----

    def _is_stale(self, gen: int) -> bool:
        return gen != self._generation

    def _cancel_timers(self):
        """取消起播看门狗 / 自动切歌定时器（不会取消正在执行的当前任务）。"""
        try:
            current_task = asyncio.current_task()
        except RuntimeError:
            current_task = None

        for task in (self._startup_task, self._advance_task):
            if task and not task.done() and task is not current_task:
                task.cancel()
        self._startup_task = None
        self._advance_task = None

    def _bump_generation(self) -> int:
        """进入新状态：取消定时器并递增 generation，让旧的异步回调失效。"""
        self._cancel_timers()
        self._generation += 1
        return self._generation

    def _disarm(self) -> int:
        """停止自动推进（保留队列），返回新的 generation。"""
        gen = self._bump_generation()
        self.active = False
        self.state = "idle"
        return gen

    def _spawn(self, coro: Coroutine[Any, Any, Any]) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        task.add_done_callback(self._log_task_error)
        return task

    @staticmethod
    def _log_task_error(task: asyncio.Task):
        if task.cancelled():
            return
        exc = task.exception()
        if exc:
            logger.error(
                f"Background task failed: {type(exc).__name__}: {exc}",
                module=LOG_MODULE,
            )

    # ---- 公共操作 ----

    @_on_main_loop
    async def play_urls(
        self,
        raw_urls: Any,
        start_index: int | None = None,
        loop_mode: LoopMode = "none",
        announce: str | None = None,
        exit_conversation: bool = True,
    ) -> dict[str, Any]:
        """加载播放列表并从 start_index 开始播放（random 模式下缺省为随机起点）。"""
        gen, speaker = self._load_queue(raw_urls, start_index, loop_mode)
        return await self._play_loaded_queue(gen, speaker, exit_conversation, announce)

    @_on_main_loop
    async def play_native(
        self,
        *,
        timeout: int | float,
        text: str | None = None,
        url: str | None = None,
        blocking: bool = True,
    ) -> bool:
        """显式文字播报挂起队列，阻塞单曲替换队列。后台任务也要在应答前登记。"""
        speaker = self._require_speaker()
        self.on_interrupt("api_url" if url else "api_text")
        gen = self._generation

        async def play() -> bool:
            async with self._device_lock:
                if self._is_stale(gen):
                    return False
                if self.items or self._blocking_generation is not None:
                    await self._stop_playback(speaker.stop_device_audio)
                    if self._is_stale(gen):
                        return False
                if not blocking:
                    return await speaker.play(text=text, blocking=False, timeout=timeout)
                if url:
                    self.clear()
                owner = self._generation
                self._blocking_generation = owner

            # 阻塞 RPC 直到整段音频播完才返回，不能让中断或替换也等到播完。
            try:
                if url:
                    return await speaker.play(url=url, blocking=True, timeout=timeout)
                return await speaker.play(text=text, blocking=True, timeout=timeout)
            finally:
                if self._blocking_generation == owner:
                    self._blocking_generation = None

        if blocking:
            return await play()
        self._spawn(play())
        return True

    def play_url_in_background(
        self,
        url: str,
        timeout: int | float | None = None,
        exit_conversation: bool = True,
    ) -> asyncio.Task:
        """立即登记单曲请求，以便起播任务运行前也能被打断或替换。"""
        rpc_timeout_ms = self._resolve_play_rpc_timeout_ms(timeout)
        gen, speaker = self._load_queue([url], None, "none")
        self._pending_url_generation = gen
        return self._spawn(
            self._play_loaded_queue(gen, speaker, exit_conversation, timeout=rpc_timeout_ms)
        )

    def _resolve_play_rpc_timeout_ms(self, timeout: int | float | None) -> int:
        """限制非阻塞起播控制 RPC 的最长等待时间，避免长时间占用 _device_lock。"""
        max_ms = int(self.PLAY_RPC_TIMEOUT_SECONDS * 1000)
        if timeout is None:
            return max_ms
        return max(1, min(int(timeout), max_ms))

    def _load_queue(
        self,
        raw_urls: Any,
        start_index: int | None,
        loop_mode: LoopMode,
    ):
        items = self.parse_items(raw_urls)
        if not items:
            raise ValueError("urls must not be empty")
        if loop_mode not in LOOP_MODES:
            raise ValueError(f"Unsupported loop_mode: {loop_mode}")
        speaker = self._require_speaker()

        if start_index is None:
            target = random.randrange(len(items)) if loop_mode == "random" else 0
        else:
            target = max(0, min(int(start_index), len(items) - 1))

        # 立即解除旧队列的自动推进，避免退出对话 / 播报期间旧曲目的 idle 事件触发切歌
        gen = self._disarm()
        self.items = items
        self.index = target
        self.loop_mode = loop_mode
        self._history = []
        self._reset_random_pool(exclude_index=target)
        return gen, speaker

    async def _play_loaded_queue(
        self,
        gen: int,
        speaker,
        exit_conversation: bool,
        announce: str | None = None,
        timeout: int | float | None = None,
    ) -> dict[str, Any]:
        try:
            if not await self._prepare(gen, speaker, exit_conversation, announce):
                return self._result(False)
            self._consecutive_failures = 0
            return self._result(await self._start_track(self.index, timeout=timeout))
        finally:
            if self._pending_url_generation == gen:
                self._pending_url_generation = None

    async def next_track(
        self,
        announce: str | None = None,
        exit_conversation: bool = True,
    ) -> dict[str, Any]:
        """切到下一首并重新启用自动推进。"""
        return await self._step_track(1, announce, exit_conversation)

    async def prev_track(
        self,
        announce: str | None = None,
        exit_conversation: bool = True,
    ) -> dict[str, Any]:
        """切到上一首并重新启用自动推进。"""
        return await self._step_track(-1, announce, exit_conversation)

    @_on_main_loop
    async def resume(self, exit_conversation: bool = True) -> dict[str, Any]:
        """恢复暂停 / 被中断的播放；有队列时重新启用自动推进。"""
        speaker = self._require_speaker()
        if self.is_playing_active():
            return self._result(True)

        gen = self._bump_generation()
        if not await self._prepare(gen, speaker, exit_conversation):
            return self._result(False)
        if self.is_playing_active():
            return self._result(True)

        async with self._device_lock:
            if self._is_stale(gen):
                return self._result(False)
            if self.is_playing_active():
                return self._result(True)
            try:
                status = await speaker.get_playing(sync=True)
            except Exception as exc:
                logger.debug(
                    f"Failed to sync speaker status before resume, replaying instead: {exc}",
                    module=LOG_MODULE,
                )
                status = "idle"
            if self._is_stale(gen):
                return self._result(False)
            if self.is_playing_active():
                return self._result(True)

            if status == "paused":
                if await self._resume_paused(gen, speaker):
                    return self._result(True)
                if self._is_stale(gen):
                    return self._result(False)

        # 设备已回到 idle（例如被中断后），重新播放当前曲目
        if self._current_item():
            self._consecutive_failures = 0
            return self._result(await self._start_track(self.index))
        return self._result(False)

    def clear(self):
        """清空播放列表并停止自动推进。"""
        self._disarm()
        self.items = []
        self.index = -1
        self._consecutive_failures = 0
        self._random_pool = []
        self._history = []

    # ---- 事件处理（必须在 MainApp.loop 上调用） ----

    def on_playing_status(self, status: str):
        """处理音箱 playing / paused / idle 状态切换。"""
        if not self.active:
            return

        normalized = (status or "").strip().lower()
        if normalized == "playing":
            self._cancel_timers()
            self._consecutive_failures = 0
            self.state = "playing"
        elif normalized == "paused":
            self._cancel_timers()
            self.state = "paused"
            logger.info("Playback paused, suspending auto-advance", module=LOG_MODULE)
        elif normalized == "idle" and self.state == "playing":
            # 只有播放中进入 idle 才算自然播完；paused / starting 时的 idle 一律忽略
            self._cancel_timers()
            self._advance_task = self._spawn(self._debounced_advance(self._generation))

    def on_interrupt(self, reason: str = "interrupt"):
        """唤醒 / 打断时挂起自动推进，保留队列位置。"""
        was_active = self.active
        self._bump_generation()
        self.active = False
        self.state = "interrupted" if self.items else "idle"
        if was_active:
            logger.info(
                f"Interrupted ({reason}), suspending playlist auto-advance",
                module=LOG_MODULE,
            )

    @_on_main_loop
    async def interrupt(self, reason: str, stop_device: Callable[[], Awaitable[None]]):
        """立即挂起队列，等待在途设备命令完成后执行停播。"""
        self.on_interrupt(reason)
        async with self._device_lock:
            await self._stop_playback(stop_device)

    async def _stop_playback(self, stop_device: Callable[[], Awaitable[None]]):
        """在设备锁内停播；旧阻塞 RPC 的返回可能晚于停播确认。"""
        await stop_device()
        self._blocking_generation = None

    def dispatch_playing_status(self, status: str):
        """从任意线程投递播放状态事件。"""
        self._dispatch(self.on_playing_status, status)

    def dispatch_clear(self):
        """从任意线程清空播放列表。"""
        self._dispatch(self.clear)

    @staticmethod
    def _other_running_app_loop() -> asyncio.AbstractEventLoop | None:
        """若当前不在运行中的 MainApp.loop 上，返回该目标 loop。"""
        target_loop = getattr(get_app(), "loop", None)
        if target_loop is None or not target_loop.is_running():
            return None
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        return None if running_loop is target_loop else target_loop

    @classmethod
    def _dispatch(cls, callback: Callable[..., None], *args: Any):
        """在 MainApp.loop 上执行回调；同步投递，保证跨线程事件按到达顺序处理。"""
        target_loop = cls._other_running_app_loop()
        if target_loop is not None:
            target_loop.call_soon_threadsafe(callback, *args)
        else:
            callback(*args)

    # ---- 内部流程 ----

    @staticmethod
    def _require_speaker():
        speaker = get_speaker()
        if not speaker:
            raise SpeakerUnavailableError("Speaker not initialized")
        return speaker

    async def _prepare(
        self,
        gen: int,
        speaker,
        exit_conversation: bool,
        announce: str | None = None,
    ) -> bool:
        """起播前退出外部对话、播报提示语；期间被中断或被新请求取代时返回 False。"""
        async with self._device_lock:
            if self._is_stale(gen):
                return False
            if self._blocking_generation is not None:
                await self._stop_playback(speaker.stop_device_audio)
                if self._is_stale(gen):
                    return False
            if exit_conversation:
                await self._exit_external_conversations()
                if self._is_stale(gen):
                    return False
            if announce:
                await speaker.play(text=announce, blocking=True, timeout=self.ANNOUNCE_TIMEOUT_MS)
            return not self._is_stale(gen)

    async def _exit_external_conversations(self):
        """停止外部连续对话，避免音乐被 VAD/ASR 误识别为新一轮对话。"""
        try:
            from core.wakeup_session import EventManager

            await EventManager.stop_external_conversations()
        except Exception as exc:
            logger.debug(
                f"Failed to stop external conversations before playback: {exc}",
                module=LOG_MODULE,
            )

    @_on_main_loop
    async def _step_track(
        self,
        delta: int,
        announce: str | None,
        exit_conversation: bool,
    ) -> dict[str, Any]:
        if not self.items:
            raise ValueError("Playlist is empty")
        speaker = self._require_speaker()

        gen = self._disarm()
        if not await self._prepare(gen, speaker, exit_conversation, announce):
            return self._result(False)
        self._consecutive_failures = 0
        return self._result(await self._start_track(self._manual_target(delta)))

    async def _start_track(self, index: int, timeout: int | float | None = None) -> bool:
        """向音箱发送曲目 URL，并挂上起播看门狗。"""
        speaker = get_speaker()
        if not speaker or not self.items:
            self._disarm()
            return False

        rpc_timeout_ms = self._resolve_play_rpc_timeout_ms(timeout)
        gen = self._generation
        async with self._device_lock:
            if self._is_stale(gen):
                return False
            gen = self._bump_generation()
            self.index = index % len(self.items)
            self.active = True
            self.state = "starting"
            item = self.items[self.index]
            logger.info(f"Starting track ({self._position()}): {item.label()}", module=LOG_MODULE)
            try:
                ok = await asyncio.wait_for(
                    speaker.play(url=item.url, blocking=False, timeout=rpc_timeout_ms),
                    timeout=rpc_timeout_ms / 1000.0 + 1.0,
                )
            except asyncio.TimeoutError:
                logger.warning(f"Play command timed out ({self._position()})", module=LOG_MODULE)
                ok = False
            except asyncio.CancelledError:
                if not self._is_stale(gen):
                    self._disarm()
                raise
            except Exception as exc:
                logger.warning(
                    f"Play command error ({self._position()}): {type(exc).__name__}: {exc}",
                    module=LOG_MODULE,
                )
                ok = False

        if self._is_stale(gen):
            return False

        if not ok:
            logger.warning(f"Play command failed ({self._position()})", module=LOG_MODULE)
            return await self._handle_track_failure(gen)

        if self.state == "starting":
            self._startup_task = self._spawn(self._startup_watchdog(gen))
        return True

    async def _resume_paused(self, gen: int, speaker) -> bool:
        """对暂停中的媒体调用 set_playing(True)。"""
        has_queue = self._current_item() is not None
        previous = (self.active, self.state)
        if has_queue:
            # 先挂上状态：RPC 返回前就到达的 playing 事件应视为本次恢复
            self.active, self.state = True, "starting"

        resumed = False
        try:
            resumed = await speaker.set_playing(True)
        finally:
            if has_queue and not resumed and not self._is_stale(gen):
                self.active, self.state = previous

        if self._is_stale(gen) or not resumed:
            return False

        if has_queue:
            if self.state == "starting":
                self._startup_task = self._spawn(self._startup_watchdog(gen))
            logger.info(
                f"Resumed track ({self._position()}): {self._current_item().label()}",
                module=LOG_MODULE,
            )
        return True

    def _is_starting(self, gen: int) -> bool:
        return not self._is_stale(gen) and self.active and self.state == "starting"

    async def _try_promote_playing(self, gen: int) -> bool:
        """主动同步一次设备状态；已在播放则 starting → playing。"""
        speaker = get_speaker()
        if not speaker:
            return False
        try:
            status = await speaker.get_playing(sync=True)
        except Exception as exc:
            logger.debug(f"Failed to sync speaker status: {exc}", module=LOG_MODULE)
            return False

        if status == "playing" and self._is_starting(gen):
            self._consecutive_failures = 0
            self.state = "playing"
            return True
        return False

    async def _startup_watchdog(self, gen: int):
        """起播看门狗：未收到 playing 事件时主动探测设备状态，超时则跳过该曲目。"""
        # 连续切歌时设备可能一直处于 playing，不会再发事件，所以先短延迟探测一次
        probe_delay = min(self.STARTUP_PROBE_SECONDS, self.STARTUP_TIMEOUT_SECONDS * 0.4)
        for delay in (probe_delay, max(0.0, self.STARTUP_TIMEOUT_SECONDS - probe_delay)):
            await asyncio.sleep(delay)
            if not self._is_starting(gen):
                return
            if await self._try_promote_playing(gen):
                return

        if not self._is_starting(gen):
            return

        logger.warning(
            f"Startup timed out ({self.STARTUP_TIMEOUT_SECONDS}s), skipping to next track",
            module=LOG_MODULE,
        )
        await self._handle_track_failure(gen)

    async def _handle_track_failure(self, gen: int) -> bool:
        """跳过失败曲目；连续失败达到上限后停止自动推进。"""
        if self._is_stale(gen) or not self.active:
            return False

        self._consecutive_failures += 1
        if self._consecutive_failures >= self.MAX_CONSECUTIVE_FAILURES:
            logger.error(
                f"Stopped auto-advance after {self._consecutive_failures} consecutive track failures",
                module=LOG_MODULE,
            )
            self._disarm()
            return False

        next_index = self._compute_next_index()
        if next_index is None:
            self._disarm()
            return False
        return await self._start_track(next_index)

    async def _debounced_advance(self, gen: int):
        """防抖后切到下一首；期间收到 playing / paused / 中断则放弃。"""
        await asyncio.sleep(self.ADVANCE_DEBOUNCE_SECONDS)
        if self._is_stale(gen) or not self.active or self.state != "playing":
            return

        next_index = self._advance_index()
        if next_index is None:
            logger.info("Playlist playback completed", module=LOG_MODULE)
            self._disarm()
            return
        await self._start_track(next_index)

    # ---- 曲目选择 ----

    def _reset_random_pool(self, exclude_index: int | None = None):
        """重新洗牌随机播放池，避免紧接着重复同一首。"""
        if len(self.items) <= 1:
            self._random_pool = []
            return
        pool = [i for i in range(len(self.items)) if i != exclude_index]
        random.shuffle(pool)
        self._random_pool = pool

    def _compute_next_index(self) -> int | None:
        if not self.items:
            return None
        if self.loop_mode == "single":
            return self.index
        if self.loop_mode == "random":
            if len(self.items) == 1:
                return 0
            if self.index in self._random_pool:
                self._random_pool.remove(self.index)
            if not self._random_pool:
                self._reset_random_pool(exclude_index=self.index)
            return self._random_pool.pop()
        if self.index + 1 < len(self.items):
            return self.index + 1
        if self.loop_mode == "list":
            return 0
        return None

    def _advance_index(self) -> int | None:
        """计算下一首；random 模式下记录历史，供 prev 回退。"""
        next_index = self._compute_next_index()
        if next_index is not None and self.loop_mode == "random" and self._current_item():
            self._history.append(self.index)
            del self._history[: -self.MAX_HISTORY]
        return next_index

    def _manual_target(self, delta: int) -> int:
        """手动上一首 / 下一首的目标位置（非 random 模式总是首尾循环）。"""
        if self.loop_mode == "random":
            if delta > 0:
                next_index = self._advance_index()
                if next_index is not None:
                    return next_index
            elif self._history:
                return self._history.pop()
        return (self.index + delta) % len(self.items)
