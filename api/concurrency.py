"""Bounded async inference admission & queue controller.

Protects expensive ML endpoints without blocking the FastAPI event loop:
- Caps active in-flight inference calls (default 1 for shared singleton safety).
- Caps queued waiters (default 16) so memory/latency never grow unbounded.
- Returns explicit retryable overload errors (HTTP 503 + Retry-After) when full
  or when queue wait times out.
- Guarantees capacity recovery on normal exit, exceptions, timeout, client
  disconnect / task cancellation, and graceful shutdown.
"""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import asynccontextmanager
import logging
import os
import threading
import time
from typing import Any, AsyncIterator, Callable, Deque, Dict, List, Optional

logger = logging.getLogger(__name__)

OVERLOAD_ERROR_CODES = frozenset({
    "inference_overloaded",
    "inference_queue_timeout",
    "inference_shutting_down",
})


class ClientDisconnectedError(Exception):
    """Raised inside an acquired slot before work starts when the client disconnected."""


class _Waiter:
    """Explicit waiter state independent of asyncio.Event scheduling."""

    __slots__ = ("loop", "event", "state", "released")

    def __init__(self, loop: asyncio.AbstractEventLoop, event: asyncio.Event) -> None:
        self.loop = loop
        self.event = event
        # waiting | granted | rejected_shutdown | timed_out | cancelled
        self.state = "waiting"
        self.released = False


class InferenceOverloadError(Exception):
    """Raised when admission rejects a request due to saturation, timeout, or shutdown."""

    def __init__(
        self,
        message: str,
        code: str = "inference_overloaded",
        retry_after_seconds: int = 1,
        status_code: int = 503,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.retry_after_seconds = max(1, int(retry_after_seconds))
        self.status_code = status_code


class BoundedAdmissionController:
    """Async-safe, thread-safe admission gate with bounded queue and clean recovery."""

    def __init__(
        self,
        max_concurrency: Optional[int] = None,
        max_queue: Optional[int] = None,
        queue_timeout_seconds: Optional[float] = None,
        retry_after_seconds: Optional[int] = None,
    ) -> None:
        if max_concurrency is None:
            max_concurrency = int(os.environ.get("MAX_CONCURRENT_INFERENCE", "1"))
        if max_queue is None:
            max_queue = int(os.environ.get("MAX_INFERENCE_QUEUE", "16"))
        if queue_timeout_seconds is None:
            queue_timeout_seconds = float(os.environ.get("INFERENCE_QUEUE_TIMEOUT_SECONDS", "30.0"))
        if retry_after_seconds is None:
            retry_after_seconds = int(os.environ.get("INFERENCE_RETRY_AFTER_SECONDS", "1"))

        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        if max_queue < 0:
            raise ValueError("max_queue must be >= 0")
        if queue_timeout_seconds <= 0:
            raise ValueError("queue_timeout_seconds must be > 0")

        self.max_concurrency = int(max_concurrency)
        self.max_queue = int(max_queue)
        self.queue_timeout_seconds = float(queue_timeout_seconds)
        self.retry_after_seconds = max(1, int(retry_after_seconds))

        # Wait/state accounting protected by threading.Lock so snapshot() works from any thread.
        self._state_lock = threading.Lock()
        self._active = 0
        self._queued = 0
        self._shutting_down = False
        self._peak_active = 0
        self._peak_queued = 0

        self._accepted_total = 0
        self._completed_total = 0
        self._rejected_full_total = 0
        self._rejected_shutdown_total = 0
        self._queue_timeout_total = 0
        self._cancelled_total = 0
        self._error_total = 0

        # Waiters are tracked per-loop safely using asyncio.Event inside _waiters?
        # Even simpler: keep a FIFO deque of (asyncio.AbstractEventLoop, asyncio.Event)
        # protected by _state_lock so multiple sequential TestClient loops never clash
        # with a stale loop-bound asyncio.Semaphore!
        self._waiters: Deque[_Waiter] = deque()

    @property
    def is_shutting_down(self) -> bool:
        with self._state_lock:
            return self._shutting_down

    def _safe_callback(
        self,
        callback: Optional[Callable[[float, str], None]],
        wait_ms: float,
        outcome: str,
    ) -> None:
        if callback is None:
            return
        try:
            callback(wait_ms, outcome)
        except Exception:
            logger.exception("Admission wait callback failed (outcome=%s)", outcome)

    def _wake_next_waiter_locked(self) -> List[_Waiter]:
        to_wake: List[_Waiter] = []
        while self._waiters and self._active < self.max_concurrency and not self._shutting_down:
            waiter = self._waiters.popleft()
            self._queued = max(0, self._queued - 1)
            if waiter.state != "waiting":
                continue
            if waiter.loop.is_closed():
                waiter.state = "cancelled"
                waiter.released = True
                self._cancelled_total += 1
                continue
            waiter.state = "granted"
            self._active += 1
            if self._active > self._peak_active:
                self._peak_active = self._active
            to_wake.append(waiter)
        return to_wake

    def _notify_waiters(self, waiters: List[_Waiter]) -> None:
        """Schedule event notifications strictly outside _state_lock."""
        pending = deque(waiters)
        while pending:
            waiter = pending.popleft()
            try:
                if waiter.loop.is_closed():
                    raise RuntimeError("Event loop is closed")
                waiter.loop.call_soon_threadsafe(waiter.event.set)
            except RuntimeError:
                with self._state_lock:
                    if waiter.state == "granted" and not waiter.released:
                        waiter.state = "cancelled"
                        waiter.released = True
                        self._active = max(0, self._active - 1)
                        self._cancelled_total += 1
                        pending.extend(self._wake_next_waiter_locked())

    def _notify_rejected_waiters(self, waiters: List[_Waiter]) -> None:
        """Wake shutdown-rejected waiters outside _state_lock (no active slot held)."""
        for waiter in waiters:
            if waiter.loop.is_closed():
                continue
            try:
                waiter.loop.call_soon_threadsafe(waiter.event.set)
            except RuntimeError:
                pass

    def _release_slot(
        self,
        *,
        waiter: Optional[_Waiter] = None,
        failed: bool = False,
        cancelled: bool = False,
    ) -> None:
        with self._state_lock:
            if waiter is not None:
                if waiter.released:
                    return
                waiter.released = True
            self._active = max(0, self._active - 1)
            if failed:
                self._error_total += 1
            elif cancelled:
                self._cancelled_total += 1
            else:
                self._completed_total += 1
            to_wake = self._wake_next_waiter_locked()
        self._notify_waiters(to_wake)

    def begin_shutdown(self) -> None:
        """Stop accepting new work and reject all queued waiters permanently."""
        rejected: List[_Waiter] = []
        with self._state_lock:
            self._shutting_down = True
            while self._waiters:
                waiter = self._waiters.popleft()
                self._queued = max(0, self._queued - 1)
                if waiter.state != "waiting":
                    continue
                waiter.state = "rejected_shutdown"
                waiter.released = True
                self._rejected_shutdown_total += 1
                rejected.append(waiter)
        self._notify_rejected_waiters(rejected)

    def reset_for_startup(self) -> None:
        """Reopen admission for a real restart without clearing active slots or reviving rejected waiters."""
        with self._state_lock:
            self._shutting_down = False
            to_wake = self._wake_next_waiter_locked() if self._waiters else []
        self._notify_waiters(to_wake)

    def snapshot(self) -> Dict[str, Any]:
        with self._state_lock:
            return {
                "max_concurrency": self.max_concurrency,
                "max_queue": self.max_queue,
                "queue_timeout_seconds": self.queue_timeout_seconds,
                "retry_after_seconds": self.retry_after_seconds,
                "active": self._active,
                "queued": self._queued,
                "shutting_down": self._shutting_down,
                "peak_active": self._peak_active,
                "peak_queued": self._peak_queued,
                "accepted_total": self._accepted_total,
                "completed_total": self._completed_total,
                "rejected_full_total": self._rejected_full_total,
                "rejected_shutdown_total": self._rejected_shutdown_total,
                "queue_timeout_total": self._queue_timeout_total,
                "cancelled_total": self._cancelled_total,
                "error_total": self._error_total,
            }

    @asynccontextmanager
    async def slot(
        self,
        on_wait_complete: Optional[Callable[[float, str], None]] = None,
    ) -> AsyncIterator[float]:
        """Acquire one bounded inference slot without blocking the event loop."""
        t_enter = time.perf_counter()
        loop = asyncio.get_running_loop()
        waiter: Optional[_Waiter] = None
        acquired = False
        immediate_error: Optional[InferenceOverloadError] = None
        immediate_outcome = "overloaded"

        with self._state_lock:
            if self._shutting_down:
                self._rejected_shutdown_total += 1
                immediate_error = InferenceOverloadError(
                    "Inference service is shutting down. Retry shortly.",
                    code="inference_shutting_down",
                    retry_after_seconds=self.retry_after_seconds,
                )
            elif self._active < self.max_concurrency and not self._waiters:
                self._active += 1
                if self._active > self._peak_active:
                    self._peak_active = self._active
                self._accepted_total += 1
                acquired = True
            elif self._queued < self.max_queue:
                waiter = _Waiter(loop, asyncio.Event())
                self._waiters.append(waiter)
                self._queued += 1
                if self._queued > self._peak_queued:
                    self._peak_queued = self._queued
            else:
                self._rejected_full_total += 1
                immediate_error = InferenceOverloadError(
                    f"Inference queue is full (active={self.max_concurrency}, max_queue={self.max_queue}). Retry later.",
                    code="inference_overloaded",
                    retry_after_seconds=self.retry_after_seconds,
                )

        if immediate_error is not None:
            self._safe_callback(on_wait_complete, (time.perf_counter() - t_enter) * 1000.0, immediate_outcome)
            raise immediate_error

        if not acquired and waiter is not None:
            try:
                await asyncio.wait_for(waiter.event.wait(), timeout=self.queue_timeout_seconds)
            except asyncio.TimeoutError as exc:
                to_wake: List[_Waiter] = []
                shutdown_rejected = False
                with self._state_lock:
                    if waiter.state == "waiting":
                        try:
                            self._waiters.remove(waiter)
                        except ValueError:
                            pass
                        self._queued = max(0, self._queued - 1)
                        waiter.state = "timed_out"
                        waiter.released = True
                        self._queue_timeout_total += 1
                    elif waiter.state == "granted" and not waiter.released:
                        # Slot was granted under lock before event.set ran or was observed.
                        waiter.state = "timed_out"
                        waiter.released = True
                        self._active = max(0, self._active - 1)
                        self._queue_timeout_total += 1
                        to_wake = self._wake_next_waiter_locked()
                    elif waiter.state == "rejected_shutdown":
                        shutdown_rejected = True
                self._notify_waiters(to_wake)
                wait_ms = (time.perf_counter() - t_enter) * 1000.0
                if shutdown_rejected:
                    self._safe_callback(on_wait_complete, wait_ms, "overloaded")
                    raise InferenceOverloadError(
                        "Inference service is shutting down. Retry shortly.",
                        code="inference_shutting_down",
                        retry_after_seconds=self.retry_after_seconds,
                    ) from exc
                self._safe_callback(on_wait_complete, wait_ms, "timeout")
                raise InferenceOverloadError(
                    f"Timed out waiting in inference queue after {self.queue_timeout_seconds:.1f}s. Retry later.",
                    code="inference_queue_timeout",
                    retry_after_seconds=self.retry_after_seconds,
                ) from exc
            except asyncio.CancelledError:
                to_wake = []
                cb_outcome = "cancelled"
                with self._state_lock:
                    if waiter.state == "waiting":
                        try:
                            self._waiters.remove(waiter)
                        except ValueError:
                            pass
                        self._queued = max(0, self._queued - 1)
                        waiter.state = "cancelled"
                        waiter.released = True
                        self._cancelled_total += 1
                    elif waiter.state == "granted" and not waiter.released:
                        # Slot was granted under lock before cancellation observed event.set.
                        waiter.state = "cancelled"
                        waiter.released = True
                        self._active = max(0, self._active - 1)
                        self._cancelled_total += 1
                        to_wake = self._wake_next_waiter_locked()
                    elif waiter.state == "rejected_shutdown":
                        cb_outcome = "overloaded"
                self._notify_waiters(to_wake)
                self._safe_callback(on_wait_complete, (time.perf_counter() - t_enter) * 1000.0, cb_outcome)
                raise

            wake_error: Optional[InferenceOverloadError] = None
            with self._state_lock:
                if waiter.state == "granted" and not waiter.released:
                    self._accepted_total += 1
                    acquired = True
                elif waiter.state == "rejected_shutdown":
                    wake_error = InferenceOverloadError(
                        "Inference service is shutting down. Retry shortly.",
                        code="inference_shutting_down",
                        retry_after_seconds=self.retry_after_seconds,
                    )
                else:
                    wake_error = InferenceOverloadError(
                        "Inference slot grant was revoked before execution. Retry later.",
                        code="inference_overloaded",
                        retry_after_seconds=self.retry_after_seconds,
                    )
            if wake_error is not None:
                self._safe_callback(on_wait_complete, (time.perf_counter() - t_enter) * 1000.0, "overloaded")
                raise wake_error

        wait_ms = (time.perf_counter() - t_enter) * 1000.0
        failed = False
        cancelled = False
        try:
            self._safe_callback(on_wait_complete, wait_ms, "ok")
            yield wait_ms
        except (asyncio.CancelledError, ClientDisconnectedError):
            cancelled = True
            raise
        except BaseException:
            failed = True
            raise
        finally:
            if acquired:
                self._release_slot(waiter=waiter, failed=failed, cancelled=cancelled)
