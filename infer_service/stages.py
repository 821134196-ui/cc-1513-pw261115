"""Stage runtime: a pool of worker threads draining a shared input queue.

Each worker pops :class:`~infer_service.model.Chunk`, asks the
:class:`~infer_service.router.ConversionRouter` for a plan (which prices any
format conversion), runs the entry conversion, acquires the stage concurrency
slot and memory reservation, executes the chosen executor with cancellation
checkpoints, records a :class:`HopRecord`, and forwards a new-generation chunk
to the downstream queue.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable

from .delivery import PointwiseSink  # noqa: F401  (type context only)
from .errors import ExecutorError, StageCancelled
from .executors import ExecContext
from .formats import ConversionService
from .model import Chunk, HopRecord, ConversionInfo, RequestState, StageWork
from .queues import QueueFull, SharedQueue
from .resources import CancelToken, ConcurrencyGate, MemoryBudget, StageGate
from .router import ConversionRouter, Signals, SwitchGovernor

logger = logging.getLogger("infer_service.stage")


class Stage:
    def __init__(
        self,
        *,
        stage_id: str,
        input_queue: SharedQueue,
        output_queue: SharedQueue,
        router: ConversionRouter,
        conversion: ConversionService,
        concurrency: int,
        memory_bytes: int,
        state_getter: Callable[[str], RequestState | None],
        registry,
        governor: SwitchGovernor | None = None,
        gate: StageGate | None = None,
        stop_event: threading.Event,
        name: str | None = None,
    ):
        self.stage_id = stage_id
        self.input_queue = input_queue
        self.output_queue = output_queue
        self.router = router
        self.conversion = conversion
        self.state_getter = state_getter
        self.registry = registry
        self.governor = governor
        self.gate = gate
        self.stop_event = stop_event
        self.name = name or f"stage:{stage_id}"

        self.concurrency_gate = ConcurrencyGate(self.name + ":concurrency", concurrency)
        self.memory_budget = MemoryBudget(self.name + ":memory", memory_bytes)

        self._inflight: set[Chunk] = set()
        self._inflight_lock = threading.Lock()
        self._threads: list[threading.Thread] = []
        self.worker_errors: list[str] = []
        self.processed = 0
        self.aborted = 0

    # ------------------------------------------------------------------ #
    def start(self) -> None:
        for i in range(self.concurrency_gate.max_concurrency):
            t = threading.Thread(
                target=self._worker_loop,
                name=f"{self.name}-worker-{i}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)

    def stop(self, timeout: float = 5.0) -> None:
        self.stop_event.set()
        for t in self._threads:
            t.join(timeout=timeout)

    def snapshot_inflight(self, request_id: str | None = None) -> list[Chunk]:
        with self._inflight_lock:
            items = list(self._inflight)
        if request_id is not None:
            items = [c for c in items if c.request_id == request_id]
        return items

    def inflight_count(self, request_id: str | None = None) -> int:
        return len(self.snapshot_inflight(request_id))

    # ------------------------------------------------------------------ #
    def _signals(self) -> Signals:
        c = self.concurrency_gate.snapshot()
        m = self.memory_budget.snapshot()
        return Signals(
            queue_depth=self.input_queue.qsize(),
            concurrency_active=c["active"],
            concurrency_max=c["max"],
            memory_used=m["used_bytes"],
            memory_limit=m["limit_bytes"],
        )

    def _worker_loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                chunk = self.input_queue.get(timeout=0.05)
            except Exception as exc:  # pragma: no cover - defensive
                logger.exception("queue get failed: %r", exc)
                continue
            if chunk is None:
                continue
            with self._inflight_lock:
                self._inflight.add(chunk)
            try:
                self._handle_chunk(chunk)
            except StageCancelled as exc:
                self.aborted += 1
                state = self.state_getter(chunk.request_id)
                if state is not None:
                    state.mark_aborted(self.stage_id)
                    state.account_chunk(chunk.chunk_index, "aborted", stage=self.stage_id)
                logger.info("chunk %s/%s aborted at %s: %s",
                            chunk.request_id, chunk.chunk_index, self.stage_id, exc.reason)
            except Exception as exc:  # noqa: BLE001 - service must survive worker errors
                self.worker_errors.append(f"{self.stage_id}: {type(exc).__name__}: {exc}")
                logger.exception("stage %s failed on chunk %s", self.stage_id, chunk.key)
                state = self.state_getter(chunk.request_id)
                if state is not None:
                    state.error = f"{self.stage_id}: {exc}"
                    state.account_chunk(chunk.chunk_index, "failed", stage=self.stage_id)
            finally:
                with self._inflight_lock:
                    self._inflight.discard(chunk)
                # Release the chunk local promptly so the auditor sees no refs.
                del chunk

    # ------------------------------------------------------------------ #
    def _handle_chunk(self, chunk: Chunk) -> None:
        state = self.state_getter(chunk.request_id)
        token = state.token if state is not None else None
        if state is not None:
            state.mark_stage_entered(self.stage_id)
            if token is not None and token.cancelled:
                raise StageCancelled(chunk.request_id, self.stage_id, "cancelled before stage")

        queue_wait_ns = time.perf_counter_ns() - chunk.created_ns
        # Each stage sees different operation counts for the same rows.
        chunk.work = StageWork(self.stage_id, chunk.row_count, d=chunk.d, k=chunk.k)
        work = chunk.work
        signals = self._signals()
        pin = self.governor.pin_for(self.stage_id) if self.governor else None

        plan = self.router.plan(
            self.stage_id,
            chunk.chunk_index,
            chunk.format,
            work,
            signals=signals,
            pin_family=pin,
        )

        failed: set[str] = set()
        fallback_from: str | None = None
        hop: HopRecord | None = None
        out_bytes: bytes | None = None

        while True:
            if failed:
                plan = self.router.plan(
                    self.stage_id,
                    chunk.chunk_index,
                    chunk.format,
                    work,
                    signals=self._signals(),
                    pin_family=pin,
                    exclude=frozenset(failed),
                )
            chosen = plan.chosen
            executor = self.router.get(chosen.executor_name)
            ctx = self._make_context(chunk, state)

            conversion_info: ConversionInfo | None = None
            exec_payload = chunk.payload
            try:
                if chosen.needs_conversion:
                    conv = self.conversion.convert(
                        chunk.payload,
                        chunk.format,
                        chosen.executor_in_format,
                        n_elements=chunk.work.input_elements,
                    )
                    exec_payload = conv.data
                    conversion_info = ConversionInfo(
                        src=conv.src.value,
                        dst=conv.dst.value,
                        elements=conv.elements,
                        input_bytes=conv.input_bytes,
                        output_bytes=conv.output_bytes,
                        model_units=conv.model_units,
                        elapsed_ns=conv.elapsed_ns,
                        lossy=conv.lossy,
                    )

                res_bytes, exec_ns, resource_wait_ns = self._run_with_resources(
                    executor, chunk, exec_payload, ctx
                )

                hop = HopRecord(
                    stage=self.stage_id,
                    chunk_index=chunk.chunk_index,
                    executor=executor.name,
                    family=executor.family,
                    incoming_format=chunk.format.value,
                    output_format=executor.out_fmt.value,
                    conversion=conversion_info,
                    exec_units=chosen.exec_units,
                    exec_elapsed_ns=exec_ns,
                    queue_wait_ns=queue_wait_ns,
                    resource_wait_ns=resource_wait_ns,
                    total_units=chosen.total_units,
                    route_reason=plan.reason,
                    fallback_from=fallback_from,
                )
                out_bytes = res_bytes

                # Metrics + governor observation drive the slow-stage switch.
                self.router.metrics.observe(executor.name, exec_ns)
                if self.governor is not None and state is not None:
                    switch = self.governor.observe(
                        self.stage_id,
                        chunk.chunk_index,
                        executor.family,
                        executor.name,
                        self.router.metrics,
                    )
                    if switch is not None:
                        event = {
                            "stage": switch.stage,
                            "chunk_index": switch.chunk_index,
                            "released_family": switch.released_family,
                            "executor": switch.executor,
                            "factor": round(switch.factor, 2),
                            "ewma_ms": round(switch.ewma_ms, 3),
                            "baseline_ms": round(switch.baseline_ms, 4),
                            "threshold": switch.threshold,
                            "action": "pin released; next chunk re-routed via cost model",
                        }
                        state.record_switch(event)
                break

            except ExecutorError as exc:
                # Same-semantics fallback to another registered executor.
                failed.add(chosen.executor_name)
                error_hop = HopRecord(
                    stage=self.stage_id,
                    chunk_index=chunk.chunk_index,
                    executor=chosen.executor_name,
                    family=chosen.family,
                    incoming_format=chunk.format.value,
                    output_format=chosen.executor_in_format.value,
                    conversion=conversion_info,
                    exec_units=chosen.exec_units,
                    exec_elapsed_ns=0,
                    queue_wait_ns=queue_wait_ns,
                    total_units=chosen.total_units,
                    route_reason=plan.reason,
                    error=str(exc),
                )
                if state is not None:
                    state.record_trail(chunk.chunk_index, [error_hop])
                alternatives = self.router.evaluate_options(
                    self.stage_id,
                    chunk.format,
                    work,
                    signals=self._signals(),
                    exclude=frozenset(failed),
                )
                if not alternatives or (token is not None and token.cancelled):
                    raise
                fallback_from = chosen.executor_name
                if state is not None:
                    state.record_fallback(
                        {
                            "stage": self.stage_id,
                            "chunk_index": chunk.chunk_index,
                            "failed_executor": chosen.executor_name,
                            "next_executor": alternatives[0].executor_name,
                            "reason": str(exc),
                        }
                    )
                continue

        assert hop is not None and out_bytes is not None
        chunk.trail.append(hop)
        if state is not None:
            state.record_trail(chunk.chunk_index, [hop])
        self.processed += 1

        out_chunk = Chunk(
            request_id=chunk.request_id,
            chunk_index=chunk.chunk_index,
            seq_base=chunk.seq_base,
            row_count=chunk.row_count,
            format=hop_output_format(self.router, hop),
            payload=out_bytes,
            work=chunk.work,
            d=chunk.d,
            k=chunk.k,
            generation=chunk.generation + 1,
            trail=list(chunk.trail),
        )
        self.registry.register(out_chunk)

        # Forward with cancellation-aware blocking and shutdown awareness.
        while True:
            try:
                self.output_queue.put(out_chunk, timeout=0.1, abort_token=token)
                break
            except QueueFull:
                if self.stop_event.is_set():
                    raise StageCancelled(
                        chunk.request_id, self.stage_id, "service stopping while forwarding"
                    )
                if token is not None and token.cancelled:
                    raise StageCancelled(
                        chunk.request_id, self.stage_id, "cancelled while forwarding"
                    )
                time.sleep(0.01)

    # ------------------------------------------------------------------ #
    def _make_context(self, chunk: Chunk, state: RequestState | None):
        token = state.token if state is not None else None
        if token is None:
            token = CancelToken(chunk.request_id)
        hooks = [self.gate.checkpoint] if self.gate is not None else []
        return ExecContext(
            request_id=chunk.request_id,
            chunk_index=chunk.chunk_index,
            token=token,
            hooks=hooks,
        )

    def _run_with_resources(self, executor, chunk: Chunk, payload: bytes, ctx) -> tuple[bytes, int, int]:
        reservation = executor.resident_bytes(chunk)
        t_res0 = time.perf_counter_ns()
        with self.concurrency_gate.slot():
            with self.memory_budget.reserve(
                reservation, timeout=30.0, abort_token=ctx.token
            ):
                resource_wait_ns = time.perf_counter_ns() - t_res0
                t_exec0 = time.perf_counter_ns()
                result = executor.run(payload, ctx)
                exec_ns = time.perf_counter_ns() - t_exec0
        return result, exec_ns, resource_wait_ns


def hop_output_format(router: ConversionRouter, hop: HopRecord):
    """Resolve the output FormatId from the chosen executor contract."""
    executor = router.get(hop.executor)
    return executor.out_fmt
