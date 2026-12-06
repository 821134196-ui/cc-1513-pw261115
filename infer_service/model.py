"""Core domain objects: requests, pointwise chunks, route traces and delivery."""

from __future__ import annotations

import threading
import time
import weakref
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .formats import FormatId
from .resources import CancelToken

# Stage identifiers (stable string values used in reports/JSON).
PREPROCESS = "preprocess"
MODEL = "model"
POSTPROCESS = "postprocess"
STAGE_ORDER = (PREPROCESS, MODEL, POSTPROCESS)

# Default tensor shape for the tiny CPU model: each raw row has D bytes and
# the classifier emits K logits / classes per row.
DEFAULT_D = 8
DEFAULT_K = 4
DEFAULT_CHUNK_ROWS = 4  # rows (output points) per chunk
DEFAULT_CHUNKS = 6      # -> 24 delivered points per demo request


class RequestStatus(str, Enum):
    RUNNING = "running"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"


@dataclass(frozen=True)
class StageWork:
    """Deterministic operation counts for one chunk at one stage."""

    stage: str
    rows: int
    d: int = DEFAULT_D
    k: int = DEFAULT_K

    @property
    def input_elements(self) -> int:
        if self.stage == POSTPROCESS:
            return self.rows * self.k
        return self.rows * self.d  # preprocess (u8) and model (features)

    @property
    def output_elements(self) -> int:
        if self.stage == PREPROCESS:
            return self.rows * self.d
        if self.stage == MODEL:
            return self.rows * self.k
        return self.rows  # result records

    @property
    def macs(self) -> int:
        return self.rows * self.d * self.k if self.stage == MODEL else 0


@dataclass
class ConversionInfo:
    """Plain (reference-free) record of a conversion embedded in a hop."""

    src: str
    dst: str
    elements: int
    input_bytes: int
    output_bytes: int
    model_units: float
    elapsed_ns: int
    lossy: bool

    @property
    def elapsed_ms(self) -> float:
        return self.elapsed_ns / 1_000_000.0

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class HopRecord:
    """One executor invocation on one chunk, including any entry conversion."""

    stage: str
    chunk_index: int
    executor: str
    family: str
    incoming_format: str
    output_format: str
    conversion: ConversionInfo | None
    exec_units: float
    exec_elapsed_ns: int
    queue_wait_ns: int = 0
    resource_wait_ns: int = 0
    total_units: float = 0.0
    route_reason: str = ""
    fallback_from: str | None = None
    error: str | None = None

    @property
    def exec_ms(self) -> float:
        return self.exec_elapsed_ns / 1_000_000.0

    def to_dict(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        if isinstance(self.conversion, ConversionInfo):
            d["conversion"] = self.conversion.to_dict()
        return d


@dataclass(eq=False)
class Chunk:
    """A pointwise chunk moving through the shared queues.

    Identity semantics: chunks are mutable, named lifecycle objects and are
    tracked in sets/weakrefs, so equality/hash are object identity
    (``eq=False`` keeps the default ``__hash__``).

    Exactly one live generation exists per ``(request_id, chunk_index)`` at a
    time: a stage consumes one generation and produces the next-stage
    generation. ``Chunk`` instances are weak-referenceable so the auditor can
    prove they are gone after cancellation.

    ``work`` is rewritten by each stage to describe that stage's operation
    counts for the same ``row_count``.
    """

    request_id: str
    chunk_index: int
    seq_base: int
    row_count: int
    format: FormatId
    payload: bytes
    work: StageWork
    d: int = DEFAULT_D
    k: int = DEFAULT_K
    created_ns: int = field(default_factory=time.perf_counter_ns)
    trail: list[HopRecord] = field(default_factory=list)
    generation: int = 0

    @property
    def size_bytes(self) -> int:
        return len(self.payload)

    @property
    def key(self) -> tuple[str, int]:
        return (self.request_id, self.chunk_index)


@dataclass(frozen=True)
class DeliveryItem:
    """One output point (one classified row) with a request-wide monotonic seq."""

    request_id: str
    seq: int
    chunk_index: int
    row_index: int
    label: int
    confidence: float

    @property
    def dedup_key(self) -> tuple[str, int, int]:
        return (self.request_id, self.chunk_index, self.row_index)


@dataclass(frozen=True)
class DeliveryFrame:
    """Wire frame handed to the client outbox (same identity as a DeliveryItem)."""

    request_id: str
    seq: int
    chunk_index: int
    row_index: int
    label: int
    confidence: float
    emitted_ns: int = field(default_factory=time.perf_counter_ns)

    @property
    def size_bytes(self) -> int:
        return 32  # fixed envelope estimate for byte-budget accounting

    @property
    def dedup_key(self) -> tuple[str, int, int]:
        return (self.request_id, self.chunk_index, self.row_index)

    def to_item(self) -> DeliveryItem:
        return DeliveryItem(
            self.request_id,
            self.seq,
            self.chunk_index,
            self.row_index,
            self.label,
            self.confidence,
        )


@dataclass
class RequestSpec:
    request_id: str
    raw: bytes
    rows: int = DEFAULT_CHUNKS * DEFAULT_CHUNK_ROWS
    chunk_rows: int = DEFAULT_CHUNK_ROWS
    d: int = DEFAULT_D
    k: int = DEFAULT_K

    def __post_init__(self) -> None:
        expected = self.rows * self.d
        if len(self.raw) != expected:
            raise ValueError(
                f"raw length {len(self.raw)} != rows({self.rows}) * d({self.d}) = {expected}"
            )
        if self.rows % self.chunk_rows != 0:
            raise ValueError("rows must be divisible by chunk_rows")

    @property
    def chunk_count(self) -> int:
        return self.rows // self.chunk_rows

    def chunk_raw(self, index: int) -> bytes:
        start = index * self.chunk_rows * self.d
        end = start + self.chunk_rows * self.d
        return self.raw[start:end]


@dataclass
class RequestState:
    spec: RequestSpec
    token: CancelToken
    total_chunks: int
    lock: threading.Lock = field(default_factory=threading.Lock)
    done: threading.Event = field(default_factory=threading.Event)
    status: RequestStatus = RequestStatus.RUNNING
    stop_stage: str | None = None
    cancel_target_stage: str | None = None
    stages_entered: list[str] = field(default_factory=list)
    aborted_stages: list[str] = field(default_factory=list)
    accounted: set[int] = field(default_factory=set)
    outcomes: dict[int, str] = field(default_factory=dict)
    delivered_items: list[DeliveryItem] = field(default_factory=list)
    duplicate_rejections: int = 0
    route_trails: dict[int, list[HopRecord]] = field(default_factory=dict)
    switch_events: list[dict[str, Any]] = field(default_factory=list)
    fallback_events: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None

    # -- stage timeline ----------------------------------------------------- #
    def mark_stage_entered(self, stage: str) -> None:
        with self.lock:
            if stage not in self.stages_entered:
                self.stages_entered.append(stage)

    def mark_aborted(self, stage: str) -> None:
        with self.lock:
            if stage not in self.aborted_stages:
                self.aborted_stages.append(stage)
            if self.stop_stage is None:
                self.stop_stage = stage

    def record_trail(self, chunk_index: int, hops: list[HopRecord]) -> None:
        with self.lock:
            self.route_trails.setdefault(chunk_index, []).extend(hops)

    def record_switch(self, event: dict[str, Any]) -> None:
        with self.lock:
            self.switch_events.append(event)

    def record_fallback(self, event: dict[str, Any]) -> None:
        with self.lock:
            self.fallback_events.append(event)

    def add_delivered(self, item: DeliveryItem) -> None:
        with self.lock:
            self.delivered_items.append(item)

    # -- terminal accounting ------------------------------------------------ #
    def account_chunk(self, chunk_index: int, outcome: str, stage: str | None = None) -> bool:
        """Mark one chunk index terminal. Returns True if this call closed it."""
        with self.lock:
            if chunk_index in self.accounted:
                return False
            self.accounted.add(chunk_index)
            self.outcomes[chunk_index] = outcome
            if outcome == "aborted" and stage:
                if stage not in self.aborted_stages:
                    self.aborted_stages.append(stage)
                if self.stop_stage is None:
                    self.stop_stage = stage
            if len(self.accounted) >= self.total_chunks:
                if self.token.cancelled or outcome == "aborted":
                    self.status = RequestStatus.CANCELLED
                    if self.cancel_target_stage and self.stop_stage is None:
                        self.stop_stage = self.cancel_target_stage
                elif outcome == "failed":
                    self.status = RequestStatus.FAILED
                else:
                    self.status = RequestStatus.COMPLETED
                self.done.set()
                return True
            return False

    def fail(self, message: str) -> None:
        with self.lock:
            self.error = message
            self.status = RequestStatus.FAILED
            self.done.set()


@dataclass
class RequestHandle:
    state: RequestState

    @property
    def request_id(self) -> str:
        return self.state.spec.request_id

    def wait_done(self, timeout: float = 10.0) -> bool:
        return self.state.done.wait(timeout)


class ChunkRegistry:
    """Weak references to every live Chunk created by the service."""

    def __init__(self) -> None:
        self._refs: list[weakref.ref] = []
        self._lock = threading.Lock()

    def register(self, chunk: Chunk) -> weakref.ref:
        ref = weakref.ref(chunk)
        with self._lock:
            self._refs.append(ref)
        return ref

    def live_for_request(self, request_id: str) -> list[Chunk]:
        alive: list[Chunk] = []
        with self._lock:
            refs = list(self._refs)
        for ref in refs:
            obj = ref()
            if obj is not None and obj.request_id == request_id:
                alive.append(obj)
        return alive

    def prune(self) -> None:
        with self._lock:
            self._refs = [r for r in self._refs if r() is not None]

    def __len__(self) -> int:
        with self._lock:
            return len(self._refs)
