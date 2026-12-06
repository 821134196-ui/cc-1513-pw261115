"""Semantically-equivalent CPU executors for the three stages.

Each stage offers two executor *families* with identical task semantics but
different byte formats and implementation cost:

================  ====================================  ==========================
family            formats                                style
================  ====================================  ==========================
``f32-legacy``    u8 -> f32_tensor -> f32_logits ->      naive scalar Python loops,
                  f32_result                              per-element float work
``i8-quant``      u8 -> i8q_tensor -> i8q_logits ->     bulk comprehensions / integer
                  f32_result                              accumulators + quantised wire
================  ====================================  ==========================

The tiny model is a fixed D->K linear classifier followed by softmax, so the
whole service is a real (if small) CPU inference pipeline rather than a sleep
simulation.
"""

from __future__ import annotations

import math
import random
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

from .errors import ExecutorError
from .formats import (
    FormatId,
    TAG_F32_LOGITS,
    TAG_F32_TENSOR,
    TAG_I8_Q_LOGITS,
    TAG_I8_Q_TENSOR,
    decode_f32,
    decode_f32_logits,
    decode_i8q,
    decode_i8q_logits,
    decode_result,
    decode_u8,
    encode_f32,
    encode_f32_logits,
    encode_i8q,
    encode_i8q_logits,
    encode_result,
    encode_u8,
    quantize_to_i8q,
)
from .model import DEFAULT_D, DEFAULT_K, Chunk, StageWork
from .resources import CancelToken

FAMILY_F32 = "f32-legacy"
FAMILY_I8 = "i8-quant"


@dataclass
class ExecContext:
    """Per-chunk execution context with cooperative cancellation checkpoints."""

    request_id: str
    chunk_index: int
    token: CancelToken
    hooks: list[Callable[["ExecContext"], None]] = field(default_factory=list)

    def checkpoint(self, stage: str | None = None) -> None:
        self.token.raise_if_cancelled(stage)
        for hook in self.hooks:
            hook(self)
        self.token.raise_if_cancelled(stage)


class Executor:
    """Base class for a stage executor."""

    name: str = "executor"
    family: str = FAMILY_F32
    stage: str = ""
    in_fmt: FormatId = FormatId.U8_RAW
    out_fmt: FormatId = FormatId.F32_RESULT
    cost_fixed_units: float = 0.0

    def estimate_units(self, work: StageWork) -> float:
        """Deterministic cost-model estimate (abstract units)."""
        return self.cost_fixed_units

    def resident_bytes(self, chunk: Chunk) -> int:
        """Conservative resident-memory reservation while running."""
        w = chunk.work
        return (
            chunk.size_bytes
            + w.input_elements * 48
            + w.output_elements * 48
            + 2048
        )

    def run(self, payload: bytes, ctx: ExecContext) -> bytes:
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# Fixed model weights (deterministic, strong class separation)
# --------------------------------------------------------------------------- #
def build_weights(d: int = DEFAULT_D, k: int = DEFAULT_K, seed: int = 26111513) -> list[list[float]]:
    """Build a D x K weight matrix with small exact-half values.

    The pattern gives each class a distinct signature so quantisation noise
    never flips argmax on the generated workload.
    """
    rnd = random.Random(seed)
    w: list[list[float]] = [[0.0 for _ in range(k)] for _ in range(d)]
    for d_idx in range(d):
        for k_idx in range(k):
            # Values in {-1.0, -0.5, 0.0, 0.5, 1.0} with a class-dependent tilt.
            base = ((d_idx * 5 + k_idx * 7 + 3) % 5 - 2) * 0.5
            w[d_idx][k_idx] = base + (0.25 if k_idx == (d_idx % k) else 0.0)
            # rnd is kept to make the seed part of the construction contract;
            # the structural pattern above dominates and stays reproducible.
            _ = rnd.random()
    return w


def make_raw_rows(rows: int, d: int = DEFAULT_D, seed: int = 20261107) -> bytes:
    rnd = random.Random(seed)
    return bytes(rnd.randrange(256) for _ in range(rows * d))


def normalize_byte(b: int) -> float:
    """Preprocess semantic: map uint8 [0,255] to roughly [-1, 1]."""
    return (b / 255.0 - 0.5) * 2.0


def softmax_record(logits: Sequence[float], k_classes: int) -> tuple[int, float]:
    peak = max(logits)
    exps = [math.exp(v - peak) for v in logits]
    total = sum(exps)
    probs = [e / total for e in exps]
    label = max(range(k_classes), key=lambda i: probs[i])
    return label, probs[label]


# --------------------------------------------------------------------------- #
# Stage 1: preprocess
# --------------------------------------------------------------------------- #
class PreprocessF32Scalar(Executor):
    name = "preprocess-f32-scalar"
    family = FAMILY_F32
    stage = "preprocess"
    in_fmt = FormatId.U8_RAW
    out_fmt = FormatId.F32_TENSOR
    cost_fixed_units = 200.0
    PER_BYTE_UNITS = 40.0

    def estimate_units(self, work: StageWork) -> float:
        return self.cost_fixed_units + self.PER_BYTE_UNITS * work.input_elements

    def run(self, payload: bytes, ctx: ExecContext) -> bytes:
        raw = decode_u8(payload)
        out: list[float] = []
        for i, b in enumerate(raw):
            if i % 8 == 0:
                ctx.checkpoint(self.stage)
            out.append(normalize_byte(b))  # naive scalar path
        return encode_f32(out)


class PreprocessI8Bulk(Executor):
    name = "preprocess-i8-bulk"
    family = FAMILY_I8
    stage = "preprocess"
    in_fmt = FormatId.U8_RAW
    out_fmt = FormatId.I8_Q_TENSOR
    cost_fixed_units = 80.0
    PER_BYTE_UNITS = 12.0

    def estimate_units(self, work: StageWork) -> float:
        return self.cost_fixed_units + self.PER_BYTE_UNITS * work.input_elements

    def run(self, payload: bytes, ctx: ExecContext) -> bytes:
        raw = decode_u8(payload)
        ctx.checkpoint(self.stage)
        normalized = [normalize_byte(b) for b in raw]  # bulk comprehension
        return encode_i8q(normalized)  # quantised wire format


# --------------------------------------------------------------------------- #
# Stage 2: model
# --------------------------------------------------------------------------- #
class ModelF32Scalar(Executor):
    """Reference float32 linear classifier, naive indexed scalar matmul."""

    name = "model-f32-scalar"
    family = FAMILY_F32
    stage = "model"
    in_fmt = FormatId.F32_TENSOR
    out_fmt = FormatId.F32_LOGITS
    cost_fixed_units = 300.0
    PER_MAC_UNITS = 6.0

    def __init__(self, weights: list[list[float]] | None = None, d: int = DEFAULT_D, k: int = DEFAULT_K):
        self.W = weights or build_weights(d, k)
        self.d = d
        self.k = k

    def estimate_units(self, work: StageWork) -> float:
        return self.cost_fixed_units + self.PER_MAC_UNITS * work.macs

    def run(self, payload: bytes, ctx: ExecContext) -> bytes:
        x = decode_f32(payload, tag=TAG_F32_TENSOR)
        rows = len(x) // self.d
        logits: list[float] = []
        for r in range(rows):
            base = r * self.d
            for k_idx in range(self.k):
                acc = 0.0
                for d_idx in range(self.d):
                    acc += x[base + d_idx] * self.W[d_idx][k_idx]
                logits.append(acc)
            if r % 2 == 1:
                ctx.checkpoint(self.stage)
        return encode_f32_logits(logits)


class ModelI8Quant(Executor):
    """Quantised family: integer accumulators against quantised weights."""

    name = "model-i8-quant"
    family = FAMILY_I8
    stage = "model"
    in_fmt = FormatId.I8_Q_TENSOR
    out_fmt = FormatId.I8_Q_LOGITS
    cost_fixed_units = 120.0
    PER_MAC_UNITS = 1.6

    def __init__(self, weights: list[list[float]] | None = None, d: int = DEFAULT_D, k: int = DEFAULT_K):
        W = weights or build_weights(d, k)
        flat_w = [W[d_idx][k_idx] for d_idx in range(d) for k_idx in range(k)]
        wq_flat, self.weight_scale = quantize_to_i8q(flat_w)
        self.Wq = [wq_flat[d_idx * k + k_idx] for d_idx in range(d) for k_idx in range(k)]
        self.d = d
        self.k = k

    def estimate_units(self, work: StageWork) -> float:
        return self.cost_fixed_units + self.PER_MAC_UNITS * work.macs

    def run(self, payload: bytes, ctx: ExecContext) -> bytes:
        qx, act_scale = decode_i8q(payload, tag=TAG_I8_Q_TENSOR)
        rows = len(qx) // self.d
        logits_approx: list[float] = []
        scale_product = act_scale * self.weight_scale
        for r in range(rows):
            base = r * self.d
            for k_idx in range(self.k):
                acc = 0
                for d_idx in range(self.d):
                    acc += qx[base + d_idx] * self.Wq[d_idx * self.k + k_idx]
                # integer accumulator -> physical logit units
                logits_approx.append(acc * scale_product)
            if r % 2 == 1:
                ctx.checkpoint(self.stage)
        return encode_i8q_logits(logits_approx)


# --------------------------------------------------------------------------- #
# Stage 3: postprocess
# --------------------------------------------------------------------------- #
class PostprocessF32Scalar(Executor):
    name = "postprocess-f32-scalar"
    family = FAMILY_F32
    stage = "postprocess"
    in_fmt = FormatId.F32_LOGITS
    out_fmt = FormatId.F32_RESULT
    cost_fixed_units = 150.0
    PER_ROW_UNITS = 90.0

    def __init__(self, k: int = DEFAULT_K):
        self.k = k

    def estimate_units(self, work: StageWork) -> float:
        return self.cost_fixed_units + self.PER_ROW_UNITS * work.rows

    def run(self, payload: bytes, ctx: ExecContext) -> bytes:
        logits = decode_f32_logits(payload)
        rows = len(logits) // self.k
        records: list[tuple[int, float]] = []
        for r in range(rows):
            row = [logits[r * self.k + k_idx] for k_idx in range(self.k)]
            label, conf = softmax_record(row, self.k)
            records.append((label, conf))
            ctx.checkpoint(self.stage)
        return encode_result(records)


class PostprocessI8Bulk(Executor):
    name = "postprocess-i8-bulk"
    family = FAMILY_I8
    stage = "postprocess"
    in_fmt = FormatId.I8_Q_LOGITS
    out_fmt = FormatId.F32_RESULT
    cost_fixed_units = 60.0
    PER_ROW_UNITS = 30.0

    def __init__(self, k: int = DEFAULT_K):
        self.k = k

    def estimate_units(self, work: StageWork) -> float:
        return self.cost_fixed_units + self.PER_ROW_UNITS * work.rows

    def run(self, payload: bytes, ctx: ExecContext) -> bytes:
        q_logits, scale = decode_i8q_logits(payload)
        logits = [q * scale for q in q_logits]
        ctx.checkpoint(self.stage)
        records: list[tuple[int, float]] = []
        for r in range(len(logits) // self.k):
            row = logits[r * self.k : (r + 1) * self.k]
            peak = max(row)
            exps = [math.exp(v - peak) for v in row]
            total = sum(exps)
            probs = [e / total for e in exps]
            label = max(range(self.k), key=lambda i: probs[i])
            records.append((label, probs[label]))
        return encode_result(records)


# --------------------------------------------------------------------------- #
# Decorators / test doubles
# --------------------------------------------------------------------------- #
class ExecutorProxy:
    """Proxy that adds an injected delay and/or transient faults.

    It is a pure delegation wrapper (not a subclass of the concrete executor)
    so that ``name``/``family``/``stage``/format contracts and cost methods are
    all forwarded to the wrapped executor via :meth:`__getattr__`. The router
    therefore sees exactly the same executor identity and format contract,
    while ``run`` adds the injected behaviour.
    """

    def __init__(
        self,
        inner: Executor,
        delay_s: float = 0.0,
        fail_times: int = 0,
        fault_message: str = "injected transient fault",
    ):
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_delay_s", delay_s)
        object.__setattr__(self, "_fail_remaining", fail_times)
        object.__setattr__(self, "_fault_message", fault_message)
        object.__setattr__(self, "_fault_lock", threading.Lock())

    def __getattr__(self, item: str):
        # Only called when normal lookup fails, so ``run`` (defined below) and
        # the private ``_inner`` etc. resolve normally.
        return getattr(object.__getattribute__(self, "_inner"), item)

    def run(self, payload: bytes, ctx: ExecContext) -> bytes:
        delay = object.__getattribute__(self, "_delay_s")
        if delay > 0:
            # Cancellation-aware delay: a cancelled token wakes the wait early.
            if ctx.token.wait(delay):
                ctx.token.raise_if_cancelled()
        with object.__getattribute__(self, "_fault_lock"):
            remaining = object.__getattribute__(self, "_fail_remaining")
            if remaining > 0:
                object.__setattr__(self, "_fail_remaining", remaining - 1)
                name = object.__getattribute__(self, "_inner").name
                raise ExecutorError(name, object.__getattribute__(self, "_fault_message"))
        return object.__getattribute__(self, "_inner").run(payload, ctx)


def default_executors(
    weights: list[list[float]] | None = None,
    d: int = DEFAULT_D,
    k: int = DEFAULT_K,
) -> list[Executor]:
    W = weights if weights is not None else build_weights(d, k)
    return [
        PreprocessF32Scalar(),
        PreprocessI8Bulk(),
        ModelF32Scalar(W, d=d, k=k),
        ModelI8Quant(W, d=d, k=k),
        PostprocessF32Scalar(k=k),
        PostprocessI8Bulk(k=k),
    ]


def reference_predictions(raw: bytes, weights: list[list[float]] | None = None) -> list[tuple[int, float]]:
    """Oracle: run the canonical f32-legacy chain on raw uint8 bytes."""
    pre = PreprocessF32Scalar()
    model = ModelF32Scalar(weights)
    post = PostprocessF32Scalar()
    token = CancelToken("reference")
    ctx = ExecContext("reference", -1, token)
    t_pre = pre.run(encode_u8(raw), ctx)
    t_model = model.run(t_pre, ctx)
    t_post = post.run(t_model, ctx)
    return decode_result(t_post)
