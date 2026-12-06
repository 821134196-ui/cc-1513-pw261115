"""The assembled three-stage CPU inference service.

Topology::

    client --submit--> ingress --[preprocess workers]--> q_pre_model
             --[model workers]--> q_model_post --[postprocess workers]-->
             q_result --[delivery pump + PointwiseSink]--> outbox --> client

Every stage has its own concurrency gate and memory budget; every queue has
item/byte caps. Cancellation evicts a request from every shared queue, aborts
in-flight chunks at checkpoints, drops sink reorder state and then the auditor
proves no references remain.
"""

from __future__ import annotations

import gc
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .audit import AuditReport, ReferenceAuditor
from .delivery import PointwiseSink, PublishOutcome
from .errors import StageCancelled
from .executors import (
    ExecContext,
    Executor,
    ExecutorProxy,
    default_executors,
    make_raw_rows,
)
from .formats import ConversionService, FormatId, decode_result, encode_u8
from .model import (
    Chunk,
    ChunkRegistry,
    DeliveryItem,
    RequestHandle,
    RequestSpec,
    RequestState,
    StageWork,
    POSTPROCESS,
    PREPROCESS,
    MODEL,
    STAGE_ORDER,
)
from .queues import SharedQueue
from .resources import CancelToken, StageGate
from .router import ConversionRouter, MetricsRegistry, SwitchGovernor
from .stages import Stage

logger = logging.getLogger("infer_service.service")

# Queue name -> stage that consumes it (used for cancellation accounting).
QUEUE_CONSUMER_STAGE = {
    "ingress": PREPROCESS,
    "q_pre_model": MODEL,
    "q_model_post": POSTPROCESS,
    "q_result": "delivery",
    "outbox": "delivery",
}


@dataclass
class StageConfig:
    concurrency: int = 2
    memory_bytes: int = 32 * 1024 * 1024
    queue_max_items: int = 2048
    queue_max_bytes: int = 128 * 1024 * 1024


@dataclass
class ServiceConfig:
    chunk_rows: int = 4
    chunk_count: int = 6
    d: int = 8
    k: int = 4
    stages: dict[str, StageConfig] = field(default_factory=lambda: {
        PREPROCESS: StageConfig(),
        MODEL: StageConfig(),
        POSTPROCESS: StageConfig(),
    })
    pins: dict[str, str] = field(default_factory=dict)
    governor_threshold: float = 3.0
    governor_consecutive: int = 2
    outbox_max_items: int = 4096
    outbox_max_bytes: int = 16 * 1024 * 1024
    calibrate: bool = True

    def stage_config(self, stage: str) -> StageConfig:
        return self.stages.setdefault(stage, StageConfig())


class InferenceService:
    def __init__(
        self,
        config: ServiceConfig | None = None,
        executors: list[Executor] | None = None,
        conversion: ConversionService | None = None,
        metrics: MetricsRegistry | None = None,
        governor: SwitchGovernor | None = None,
    ):
        self.config = config or ServiceConfig()
        self.conversion = conversion or ConversionService()
        self.metrics = metrics or MetricsRegistry()
        self.router = ConversionRouter(self.conversion, self.metrics)
        self.governor = governor or SwitchGovernor(
            threshold_factor=self.config.governor_threshold,
            consecutive=self.config.governor_consecutive,
        )

        self.executors: list[Executor] = executors or default_executors(
            d=self.config.d, k=self.config.k
        )
        self._raw_by_name: dict[str, Executor] = {e.name: e for e in self.executors}
        for ex in self.executors:
            self.router.register(ex)

        for stage, family in self.config.pins.items():
            self.governor.set_pin(stage, family)

        # Shared queues.
        sc = {s: self.config.stage_config(s) for s in STAGE_ORDER}
        self.ingress = SharedQueue("ingress", sc[PREPROCESS].queue_max_items,
                                   sc[PREPROCESS].queue_max_bytes)
        self.q_pre_model = SharedQueue("q_pre_model", sc[MODEL].queue_max_items,
                                       sc[MODEL].queue_max_bytes)
        self.q_model_post = SharedQueue("q_model_post", sc[POSTPROCESS].queue_max_items,
                                        sc[POSTPROCESS].queue_max_bytes)
        self.q_result = SharedQueue("q_result", sc[POSTPROCESS].queue_max_items,
                                    sc[POSTPROCESS].queue_max_bytes)
        self.outbox = SharedQueue("outbox", self.config.outbox_max_items,
                                  self.config.outbox_max_bytes)
        self.all_queues: list[SharedQueue] = [
            self.ingress, self.q_pre_model, self.q_model_post, self.q_result, self.outbox
        ]

        self.sink = PointwiseSink(self.outbox)
        self.registry = ChunkRegistry()

        self.states: dict[str, RequestState] = {}
        self._states_lock = threading.Lock()

        self.gates: dict[str, StageGate] = {}
        self._stop = threading.Event()
        self._delivery_thread: threading.Thread | None = None
        self.delivery_inflight: Chunk | None = None
        self._delivery_lock = threading.Lock()

        self.stages: dict[str, Stage] = {
            PREPROCESS: Stage(
                stage_id=PREPROCESS,
                input_queue=self.ingress,
                output_queue=self.q_pre_model,
                router=self.router,
                conversion=self.conversion,
                concurrency=sc[PREPROCESS].concurrency,
                memory_bytes=sc[PREPROCESS].memory_bytes,
                state_getter=self.get_state,
                registry=self.registry,
                governor=self.governor,
                gate=None,
                stop_event=self._stop,
            ),
            MODEL: Stage(
                stage_id=MODEL,
                input_queue=self.q_pre_model,
                output_queue=self.q_model_post,
                router=self.router,
                conversion=self.conversion,
                concurrency=sc[MODEL].concurrency,
                memory_bytes=sc[MODEL].memory_bytes,
                state_getter=self.get_state,
                registry=self.registry,
                governor=self.governor,
                gate=None,
                stop_event=self._stop,
            ),
            POSTPROCESS: Stage(
                stage_id=POSTPROCESS,
                input_queue=self.q_model_post,
                output_queue=self.q_result,
                router=self.router,
                conversion=self.conversion,
                concurrency=sc[POSTPROCESS].concurrency,
                memory_bytes=sc[POSTPROCESS].memory_bytes,
                state_getter=self.get_state,
                registry=self.registry,
                governor=self.governor,
                gate=None,
                stop_event=self._stop,
            ),
        }
        self._started = False

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    def start(self, calibrate: bool | None = None) -> "InferenceService":
        if self._started:
            return self
        do_cal = self.config.calibrate if calibrate is None else calibrate
        if do_cal:
            self.calibrate_baselines()
        for stage in self.stages.values():
            stage.start()
        self._delivery_thread = threading.Thread(
            target=self._delivery_loop, name="delivery-pump", daemon=True
        )
        self._delivery_thread.start()
        self._started = True
        return self

    def close(self, timeout: float = 5.0) -> None:
        self._stop.set()
        for stage in self.stages.values():
            stage.stop(timeout=timeout)
        if self._delivery_thread is not None:
            self._delivery_thread.join(timeout=timeout)
        for q in self.all_queues:
            q.close()
        self._started = False

    def __enter__(self) -> "InferenceService":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # ------------------------------------------------------------------ #
    # Configuration hooks (scenarios / tests)
    # ------------------------------------------------------------------ #
    def install_gate(self, stage: str, poll_interval: float = 0.01) -> StageGate:
        gate = StageGate(stage, poll_interval=poll_interval)
        self.gates[stage] = gate
        self.stages[stage].gate = gate
        return gate

    def apply_delay(self, executor_name: str, delay_s: float) -> ExecutorProxy:
        inner = self._raw_by_name[executor_name]
        proxy = ExecutorProxy(inner, delay_s=delay_s)
        self.router.replace(proxy)
        return proxy

    def inject_fault(self, executor_name: str, times: int = 1) -> ExecutorProxy:
        inner = self._raw_by_name[executor_name]
        proxy = ExecutorProxy(inner, fail_times=times)
        self.router.replace(proxy)
        return proxy

    def calibrate_baselines(self, repeats: int = 3) -> None:
        """Measure raw (un-wrapped) executors on one representative chunk."""
        ctx = ExecContext("calibration", -1, CancelToken("calibration"))
        raw_frame = encode_u8(make_raw_rows(self.config.chunk_rows, self.config.d, seed=99))
        by_name = self._raw_by_name
        payloads: dict[str, bytes] = {
            "preprocess-f32-scalar": raw_frame,
            "preprocess-i8-bulk": raw_frame,
        }
        pre_f32 = by_name["preprocess-f32-scalar"].run(raw_frame, ctx)
        pre_i8 = by_name["preprocess-i8-bulk"].run(raw_frame, ctx)
        payloads["model-f32-scalar"] = pre_f32
        payloads["model-i8-quant"] = pre_i8
        model_f32_out = by_name["model-f32-scalar"].run(pre_f32, ctx)
        model_i8_out = by_name["model-i8-quant"].run(pre_i8, ctx)
        payloads["postprocess-f32-scalar"] = model_f32_out
        payloads["postprocess-i8-bulk"] = model_i8_out
        for name, payload in payloads.items():
            ex = by_name[name]
            samples = []
            for _ in range(repeats):
                t0 = time.perf_counter_ns()
                ex.run(payload, ctx)
                samples.append(time.perf_counter_ns() - t0)
            samples.sort()
            self.metrics.set_baseline(name, float(samples[len(samples) // 2]))

    # ------------------------------------------------------------------ #
    # Submit / delivery
    # ------------------------------------------------------------------ #
    def get_state(self, request_id: str) -> RequestState | None:
        with self._states_lock:
            return self.states.get(request_id)

    def submit(self, spec: RequestSpec) -> RequestHandle:
        token = CancelToken(spec.request_id)
        state = RequestState(
            spec=spec,
            token=token,
            total_chunks=spec.chunk_count,
        )
        with self._states_lock:
            self.states[spec.request_id] = state

        for i in range(spec.chunk_count):
            raw_frame = encode_u8(spec.chunk_raw(i))
            work = StageWork(PREPROCESS, spec.chunk_rows, d=spec.d, k=spec.k)
            chunk = Chunk(
                request_id=spec.request_id,
                chunk_index=i,
                seq_base=i * spec.chunk_rows,
                row_count=spec.chunk_rows,
                format=FormatId.U8_RAW,
                payload=raw_frame,
                work=work,
                d=spec.d,
                k=spec.k,
            )
            self.registry.register(chunk)
            self.ingress.put(chunk, timeout=10.0)
        return RequestHandle(state)

    def make_spec(
        self,
        request_id: str,
        rows: int | None = None,
        chunk_rows: int | None = None,
        seed: int | None = None,
    ) -> RequestSpec:
        cfg = self.config
        rows = rows or cfg.chunk_count * cfg.chunk_rows
        chunk_rows = chunk_rows or cfg.chunk_rows
        if seed is None:
            seed = threading.get_ident() % 100000 + hash(request_id) % 100000
        raw = make_raw_rows(rows, d=cfg.d, seed=seed)
        return RequestSpec(
            request_id=request_id,
            raw=raw,
            rows=rows,
            chunk_rows=chunk_rows,
            d=cfg.d,
            k=cfg.k,
        )

    def collect_frames(self, request_id: str, expected: int, timeout: float = 10.0) -> list[Any]:
        """Collect exactly ``expected`` ordered delivery frames for a request."""
        frames: list[Any] = []
        deadline = time.monotonic() + timeout
        while len(frames) < expected and time.monotonic() < deadline:
            item = self.outbox.get(timeout=0.2)
            if item is None:
                continue
            if getattr(item, "request_id", None) == request_id:
                frames.append(item)
        frames.sort(key=lambda f: f.seq)
        return frames

    # ------------------------------------------------------------------ #
    # Delivery pump
    # ------------------------------------------------------------------ #
    def _delivery_loop(self) -> None:
        while not self._stop.is_set():
            try:
                chunk = self.q_result.get(timeout=0.05)
            except Exception:  # pragma: no cover
                logger.exception("delivery queue get failed")
                continue
            if chunk is None:
                continue
            with self._delivery_lock:
                self.delivery_inflight = chunk
            try:
                state = self.get_state(chunk.request_id)
                if state is not None and state.token.cancelled:
                    raise StageCancelled(chunk.request_id, "delivery", "cancelled before delivery")
                records = decode_result(chunk.payload)
                if state is not None and state.token.cancelled:
                    raise StageCancelled(chunk.request_id, "delivery", "cancelled before publish")
                for row_index, (label, confidence) in enumerate(records):
                    item = DeliveryItem(
                        request_id=chunk.request_id,
                        seq=chunk.seq_base + row_index,
                        chunk_index=chunk.chunk_index,
                        row_index=row_index,
                        label=label,
                        confidence=confidence,
                    )
                    result = self.sink.publish(item)
                    if result.outcome == PublishOutcome.DUPLICATE and state is not None:
                        state.duplicate_rejections += 1
                    for frame in result.frames:
                        if state is not None:
                            state.add_delivered(frame.to_item())
                if state is not None:
                    state.account_chunk(chunk.chunk_index, "delivered", stage=POSTPROCESS)
            except StageCancelled as exc:
                logger.info("delivery chunk %s/%s aborted", chunk.request_id, chunk.chunk_index)
                state = self.get_state(chunk.request_id)
                if state is not None:
                    state.mark_aborted("delivery")
                    state.account_chunk(chunk.chunk_index, "aborted", stage="delivery")
            except Exception as exc:  # noqa: BLE001
                logger.exception("delivery pump failed on chunk %s", chunk.key)
                state = self.get_state(chunk.request_id)
                if state is not None:
                    state.error = f"delivery: {exc}"
                    state.account_chunk(chunk.chunk_index, "failed", stage="delivery")
            finally:
                with self._delivery_lock:
                    self.delivery_inflight = None
                del chunk

    # ------------------------------------------------------------------ #
    # Cancellation / purge / audit
    # ------------------------------------------------------------------ #
    def cancel(self, request_id: str, reason: str = "scenario cancellation",
               target_stage: str | None = None) -> bool:
        state = self.states.get(request_id)
        if state is None:
            return False
        state.cancel_target_stage = target_stage
        state.token.cancel(reason)
        self.purge_request(request_id)
        return True

    def purge_request(self, request_id: str) -> dict[str, int]:
        """Evict a request from every shared queue and drop sink reorder state."""
        counts: dict[str, int] = {}
        state = self.get_state(request_id)
        for q in self.all_queues:
            removed = q.remove_request(request_id)
            counts[q.name] = len(removed)
            if state is not None:
                stage = QUEUE_CONSUMER_STAGE.get(q.name)
                for ch in removed:
                    state.account_chunk(ch.chunk_index, "purged", stage=stage)
        counts["sink_pending_dropped"] = self.sink.abort_request(request_id)
        return counts

    def quiesce(self, request_id: str, timeout: float = 8.0) -> RequestState | None:
        """Wait for terminal accounting + in-flight drain, then final sweep."""
        state = self.get_state(request_id)
        if state is None:
            return None
        state.done.wait(timeout)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            inflight = sum(st.inflight_count(request_id) for st in self.stages.values())
            with self._delivery_lock:
                if self.delivery_inflight is not None and self.delivery_inflight.request_id == request_id:
                    inflight += 1
            if inflight == 0:
                break
            time.sleep(0.02)
        time.sleep(0.05)
        gc.collect()
        # Final sweep catches frames/chunks that reached a queue after the
        # first purge but before terminal accounting completed.
        self.purge_request(request_id)
        gc.collect()
        return state

    def audit(self, request_id: str, gc_rounds: int = 2) -> AuditReport:
        return ReferenceAuditor(self).audit(request_id, gc_rounds=gc_rounds)

    def request_summary(self, request_id: str) -> dict[str, Any]:
        state = self.get_state(request_id)
        if state is None:
            return {}
        return {
            "request_id": request_id,
            "status": state.status.value,
            "stop_stage": state.stop_stage,
            "cancel_target_stage": state.cancel_target_stage,
            "stages_entered": list(state.stages_entered),
            "aborted_stages": list(state.aborted_stages),
            "outcomes": dict(state.outcomes),
            "delivered_points": len(state.delivered_items),
            "duplicate_rejections": state.duplicate_rejections,
            "switch_events": list(state.switch_events),
            "fallback_events": list(state.fallback_events),
            "error": state.error,
        }
