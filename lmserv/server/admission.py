"""Bounded, fair admission for a shared inference engine.

One controller belongs to one asyncio event loop/process. Hold ``acquire`` for
an entire response, including streaming: releasing on response headers would
allow the backend to exceed its concurrency budget.
"""

from __future__ import annotations

import asyncio
import math
from collections import Counter, deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from time import monotonic
from typing import AsyncIterator

from .chat_budget import ChatTokenBudget


class AdmissionQueueFull(Exception):
    """The bounded waiting queue cannot accept another request."""


class AdmissionTimeout(Exception):
    """The request did not receive a slot before its queue deadline."""


@dataclass(frozen=True)
class AdmissionLease:
    app_id: str
    workload: str
    queued_seconds: float
    output_tokens: int | None = None


@dataclass(eq=False)
class _Waiter:
    app_id: str
    workload: str
    future: asyncio.Future[AdmissionLease]
    created: float
    estimated_tokens: int
    prompt_tokens: int
    requested_output: int | None
    reserved_tokens: int = 0
    granted: bool = False


class AdmissionController:
    """Per-app FIFO, with fixed quotas or work-conserving adaptive admission.

    Queue capacity counts waiting requests, not running requests. Workload is
    metadata only: text and vision share the same engine capacity. This class
    stores identifiers and counters, never prompts or response content.
    """

    def __init__(
        self,
        max_inflight: int = 4,
        max_queue: int = 32,
        per_app_inflight: int = 2,
        queue_timeout: float = 60.0,
        policy: str = "fixed",
        token_budget: ChatTokenBudget | None = None,
    ) -> None:
        for name, value, minimum in (
            ("max_inflight", max_inflight, 1),
            ("max_queue", max_queue, 0),
            ("per_app_inflight", per_app_inflight, 1),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if not math.isfinite(queue_timeout) or queue_timeout <= 0:
            raise ValueError("queue_timeout must be finite and positive")
        if policy not in {"fixed", "adaptive"}:
            raise ValueError("Admission policy must be fixed or adaptive")
        if token_budget is not None and policy != "adaptive":
            raise ValueError("A shared token pool requires adaptive scheduling")
        self.token_budget = token_budget
        self._reserved_tokens = 0
        self.policy = policy
        self.max_inflight = max_inflight
        self.max_queue = max_queue
        self.per_app_inflight = per_app_inflight
        self.queue_timeout = queue_timeout
        self._queues: dict[str, deque[_Waiter]] = {}
        self._round_robin: deque[str] = deque()
        self._active: Counter[str] = Counter()
        self._workloads: Counter[str] = Counter()
        self._active_cost: Counter[str] = Counter()
        self._last_turn: dict[str, int] = {}
        self._mean_output: dict[str, int] = {}
        self._inflight = 0
        self._queued = 0
        self._totals: Counter[str] = Counter(
            admitted=0, completed=0, rejected=0, timed_out=0, cancelled=0
        )

    def _next_grant(self) -> tuple[str, int | None] | None:
        if self.policy == "fixed":
            for _ in range(len(self._round_robin)):
                app = self._round_robin[0]
                if self._active[app] < self.per_app_inflight:
                    return app, None
                self._round_robin.rotate(-1)
            return None

        # Force the least recently served waiting app after bounded bypasses.
        # Age per app, so a large batch of same-age requests cannot take over.
        oldest = min(self._round_robin, key=self._last_turn.__getitem__)
        turns = self._totals["admitted"] - self._last_turn[oldest]
        if turns >= max(2 * self.max_inflight, len(self._round_robin)):
            # Drain existing work if necessary for this front request to fit.
            candidates = [oldest]
        else:
            candidates = sorted(self._round_robin, key=lambda app: (
                self._active[app],
                self._active_cost[app] + self._queues[app][0].estimated_tokens,
            ))
        if self.token_budget is None:
            return candidates[0], None
        demanding_apps = len(self._active.keys() | self._queues.keys())
        for app in candidates:
            waiter = self._queues[app][0]
            output = self.token_budget.grant(
                prompt_tokens=waiter.prompt_tokens, requested_output=waiter.requested_output,
                reserved_tokens=self._reserved_tokens, demanding_apps=demanding_apps,
            )
            if output:
                return app, output
        return None

    def _dispatch(self) -> None:
        while self._inflight < self.max_inflight and self._round_robin:
            grant = self._next_grant()
            if grant is None:
                break
            app_id, output = grant
            self._round_robin.remove(app_id)
            queue = self._queues[app_id]
            waiter = queue.popleft()
            if queue:
                self._round_robin.append(app_id)
            else:
                del self._queues[app_id]
            self._queued -= 1
            self._inflight += 1
            self._active[app_id] += 1
            self._workloads[waiter.workload] += 1
            self._totals["admitted"] += 1
            if self.policy == "adaptive":
                self._active_cost[app_id] += waiter.estimated_tokens
                if queue:
                    self._last_turn[app_id] = self._totals["admitted"]
                else:
                    del self._last_turn[app_id]
            if self.token_budget is not None:
                waiter.reserved_tokens = min(self.token_budget.pool_tokens, waiter.prompt_tokens + output)
                self._reserved_tokens += waiter.reserved_tokens
            waiter.granted = True
            waiter.future.set_result(
                AdmissionLease(app_id, waiter.workload, monotonic() - waiter.created, output)
            )

    def observe_output(self, app_id: str, tokens: int) -> None:
        """Learn typical output length from successful requests with reported usage."""
        if self.policy == "adaptive" and type(tokens) is int and tokens >= 0:
            previous = self._mean_output.get(app_id, tokens)
            self._mean_output[app_id] = (3 * previous + tokens + 2) // 4
            self._totals["measured_outputs"] += 1

    def _release(self, waiter: _Waiter) -> None:
        self._inflight -= 1
        self._reserved_tokens -= waiter.reserved_tokens
        self._active[waiter.app_id] -= 1
        self._workloads[waiter.workload] -= 1
        if self.policy == "adaptive":
            self._active_cost[waiter.app_id] -= waiter.estimated_tokens
            if not self._active[waiter.app_id]:
                del self._active_cost[waiter.app_id]
        if not self._active[waiter.app_id]:
            del self._active[waiter.app_id]
        if not self._workloads[waiter.workload]:
            del self._workloads[waiter.workload]
        self._totals["completed"] += 1
        self._dispatch()

    def _abandon(self, waiter: _Waiter) -> None:
        # A grant can race with timeout/cancellation. Return its slot even if
        # the caller never observed the successfully completed future.
        if waiter.granted:
            self._release(waiter)
            return
        queue = self._queues[waiter.app_id]
        queue.remove(waiter)
        self._queued -= 1
        if not queue:
            del self._queues[waiter.app_id]
            self._round_robin.remove(waiter.app_id)
            self._last_turn.pop(waiter.app_id, None)
        waiter.future.cancel()
        self._dispatch()

    @asynccontextmanager
    async def acquire(
        self, app_id: str, workload: str = "text", *,
        estimated_prompt_tokens: int = 0, requested_output_tokens: int | None = None,
    ) -> AsyncIterator[AdmissionLease]:
        if not app_id:
            raise ValueError("app_id is required")
        if workload not in {"text", "vision", "embeddings"}:
            raise ValueError("workload must be text, vision or embeddings")
        if type(estimated_prompt_tokens) is not int or estimated_prompt_tokens < 0:
            raise ValueError("Estimated prompt tokens must be a nonnegative integer")
        if requested_output_tokens is not None and (
            type(requested_output_tokens) is not int or requested_output_tokens < 1
        ):
            raise ValueError("Requested output tokens must be a positive integer")
        expected = self._mean_output.get(app_id, 256)
        if requested_output_tokens is not None:
            expected = min(expected, requested_output_tokens)
        waiter = _Waiter(app_id, workload, asyncio.get_running_loop().create_future(), monotonic(),
                         max(1, estimated_prompt_tokens + expected), estimated_prompt_tokens,
                         requested_output_tokens)
        if app_id not in self._queues:
            self._queues[app_id] = deque()
            if self.policy == "adaptive":
                self._last_turn[app_id] = self._totals["admitted"]
            self._round_robin.append(app_id)
        self._queues[app_id].append(waiter)
        self._queued += 1
        self._dispatch()
        if not waiter.granted:
            # A single app may borrow every slot; keep one waiting place for a
            # peer when the queue has multiple places. An immediate grant uses
            # no waiting place even when another job is blocked on the KV pool.
            app_queue_full = (self.policy == "adaptive" and self.max_queue > 1
                              and len(self._queues[app_id]) >= self.max_queue)
            if self._queued > self.max_queue or app_queue_full:
                self._totals["rejected"] += 1
                self._abandon(waiter)
                raise AdmissionQueueFull("Inference queue is full")
        try:
            # Shield the future so dispatch cannot set_result on a future
            # cancelled by wait_for; explicit cleanup owns all state changes.
            lease = await asyncio.wait_for(asyncio.shield(waiter.future), self.queue_timeout)
        except asyncio.TimeoutError as exc:
            self._totals["timed_out"] += 1
            self._abandon(waiter)
            raise AdmissionTimeout("Timed out waiting for inference capacity") from exc
        except asyncio.CancelledError:
            self._totals["cancelled"] += 1
            self._abandon(waiter)
            raise
        try:
            yield lease
        except asyncio.CancelledError:
            self._totals["cancelled"] += 1
            raise
        finally:
            self._release(waiter)

    def snapshot(self) -> dict:
        """Return current occupancy and lifetime counters without request data."""
        apps = self._active.keys() | self._queues.keys()
        return {
            "policy": self.policy,
            **({"estimated_active_tokens": sum(self._active_cost.values()),
                "reserved_tokens": self._reserved_tokens,
                "pool_tokens": self.token_budget.pool_tokens if self.token_budget else 0}
               if self.policy == "adaptive" else {}),
            "max_inflight": self.max_inflight,
            "max_queue": self.max_queue,
            "per_app_inflight": self.per_app_inflight,
            "inflight": self._inflight,
            "queued": self._queued,
            "workloads": dict(self._workloads),
            "apps": {
                app: {"inflight": self._active[app], "queued": len(self._queues.get(app, ())) }
                for app in sorted(apps)
            },
            "totals": dict(self._totals),
        }
