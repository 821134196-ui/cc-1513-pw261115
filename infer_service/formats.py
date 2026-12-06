"""Byte-format contracts and conversions between executor wire formats.

Every payload that crosses a stage boundary is a self-describing binary frame::

    offset  size  field
    0       4     magic ``IFS1``
    4       1     format tag
    5       4     uint32 little-endian element count ``n``
    9       ...   format-specific body

The two same-semantics executor families use different byte formats:

* ``f32-legacy`` family carries little-endian float32 tensors/logits.
* ``i8-quant`` family carries symmetric per-tensor int8 quantized values with
  a float32 scale header (zero point is implicitly 0).

Conversions are explicit, costed and lossy only on the f32<->i8 edges.
"""

from __future__ import annotations

import array
import math
import struct
import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Sequence

from .errors import ConversionError

MAGIC = b"IFS1"

# Format tags stored at byte 4 of every frame.
TAG_U8_RAW = 1
TAG_F32_TENSOR = 2
TAG_I8_Q_TENSOR = 3
TAG_F32_LOGITS = 4
TAG_I8_Q_LOGITS = 5
TAG_F32_RESULT = 6

HEADER_SIZE = 9  # magic(4) + tag(1) + n(4)


class FormatId(str, Enum):
    """Logical wire formats. Values are stable strings used in reports."""

    U8_RAW = "u8_raw"
    F32_TENSOR = "f32_tensor"
    I8_Q_TENSOR = "i8q_tensor"
    F32_LOGITS = "f32_logits"
    I8_Q_LOGITS = "i8q_logits"
    F32_RESULT = "f32_result"


TAG_OF: dict[FormatId, int] = {
    FormatId.U8_RAW: TAG_U8_RAW,
    FormatId.F32_TENSOR: TAG_F32_TENSOR,
    FormatId.I8_Q_TENSOR: TAG_I8_Q_TENSOR,
    FormatId.F32_LOGITS: TAG_F32_LOGITS,
    FormatId.I8_Q_LOGITS: TAG_I8_Q_LOGITS,
    FormatId.F32_RESULT: TAG_F32_RESULT,
}

FORMAT_OF_TAG: dict[int, FormatId] = {v: k for k, v in TAG_OF.items()}

# Nominal bytes per logical element (result records are 8 bytes/row).
ELEM_BYTES: dict[FormatId, int] = {
    FormatId.U8_RAW: 1,
    FormatId.F32_TENSOR: 4,
    FormatId.I8_Q_TENSOR: 1,
    FormatId.F32_LOGITS: 4,
    FormatId.I8_Q_LOGITS: 1,
    FormatId.F32_RESULT: 8,
}

FORMAT_LABEL_ZH: dict[FormatId, str] = {
    FormatId.U8_RAW: "原始 uint8 字节",
    FormatId.F32_TENSOR: "float32 张量",
    FormatId.I8_Q_TENSOR: "int8 量化张量(带 scale)",
    FormatId.F32_LOGITS: "float32 logits",
    FormatId.I8_Q_LOGITS: "int8 量化 logits(带 scale)",
    FormatId.F32_RESULT: "float32 结果记录(label+conf)",
}


# --------------------------------------------------------------------------- #
# Frame helpers
# --------------------------------------------------------------------------- #
def _pack_header(tag: int, n: int) -> bytes:
    return MAGIC + bytes((tag,)) + struct.pack("<I", n)


def _unpack_header(data: bytes, expected_tag: int | None = None) -> int:
    if not isinstance(data, (bytes, bytearray)):
        raise ConversionError(f"payload must be bytes, got {type(data).__name__}")
    if len(data) < HEADER_SIZE or bytes(data[:4]) != MAGIC:
        raise ConversionError("bad frame magic or truncated header")
    tag = data[4]
    if expected_tag is not None and tag != expected_tag:
        raise ConversionError(
            f"format tag mismatch: frame tag={tag} ({FORMAT_OF_TAG.get(tag)}), "
            f"expected {expected_tag} ({FORMAT_OF_TAG.get(expected_tag)})"
        )
    (n,) = struct.unpack_from("<I", data, 5)
    return n


def _round_symmetric(value: float, scale: float) -> int:
    q = int(math.floor(value / scale + 0.5))
    if q > 127:
        return 127
    if q < -128:
        return -128
    return q


# --------------------------------------------------------------------------- #
# Codecs
# --------------------------------------------------------------------------- #
def encode_u8(values: Sequence[int] | bytes | bytearray) -> bytes:
    if isinstance(values, (bytes, bytearray)):
        body = bytes(values)
        n = len(body)
    else:
        body = bytes(int(v) & 0xFF for v in values)
        n = len(values)
    return _pack_header(TAG_U8_RAW, n) + body


def decode_u8(data: bytes) -> list[int]:
    n = _unpack_header(data, TAG_U8_RAW)
    body = data[HEADER_SIZE : HEADER_SIZE + n]
    if len(body) != n:
        raise ConversionError(f"u8 frame truncated: need {n} bytes, have {len(body)}")
    return list(body)


def encode_f32(values: Sequence[float]) -> bytes:
    vals = [float(v) for v in values]
    body = struct.pack(f"<{len(vals)}f", *vals) if vals else b""
    return _pack_header(TAG_F32_TENSOR, len(vals)) + body


def decode_f32(data: bytes, tag: int = TAG_F32_TENSOR) -> list[float]:
    n = _unpack_header(data, tag)
    start = HEADER_SIZE
    needed = n * 4
    if len(data) - start < needed:
        raise ConversionError(f"f32 frame truncated: need {needed} bytes")
    return list(struct.unpack_from(f"<{n}f", data, start)) if n else []


def encode_f32_logits(values: Sequence[float]) -> bytes:
    vals = [float(v) for v in values]
    body = struct.pack(f"<{len(vals)}f", *vals) if vals else b""
    return _pack_header(TAG_F32_LOGITS, len(vals)) + body


def decode_f32_logits(data: bytes) -> list[float]:
    return decode_f32(data, TAG_F32_LOGITS)


def quantize_to_i8q(values: Sequence[float], scale: float | None = None) -> tuple[list[int], float]:
    """Symmetric per-tensor quantisation. Returns (q values, scale)."""
    vals = [float(v) for v in values]
    if scale is None:
        peak = max((abs(v) for v in vals), default=0.0)
        scale = (peak / 127.0) if peak > 0.0 else 1.0
    qs = [_round_symmetric(v, scale) for v in vals]
    return qs, float(scale)


def encode_i8q(values: Sequence[float], scale: float | None = None) -> bytes:
    qs, used_scale = quantize_to_i8q(values, scale)
    body = array.array("b", qs).tobytes()
    return _pack_header(TAG_I8_Q_TENSOR, len(qs)) + struct.pack("<f", used_scale) + body


def encode_i8q_logits(values: Sequence[float], scale: float | None = None) -> bytes:
    qs, used_scale = quantize_to_i8q(values, scale)
    body = array.array("b", qs).tobytes()
    return _pack_header(TAG_I8_Q_LOGITS, len(qs)) + struct.pack("<f", used_scale) + body


def decode_i8q(data: bytes, tag: int = TAG_I8_Q_TENSOR) -> tuple[list[int], float]:
    n = _unpack_header(data, tag)
    scale_start = HEADER_SIZE
    if len(data) < scale_start + 4:
        raise ConversionError("i8q frame missing scale header")
    (scale,) = struct.unpack_from("<f", data, scale_start)
    q_start = scale_start + 4
    q_bytes = data[q_start : q_start + n]
    if len(q_bytes) != n:
        raise ConversionError(f"i8q frame truncated: need {n} q bytes")
    qs = list(array.array("b", q_bytes))
    return qs, float(scale)


def decode_i8q_logits(data: bytes) -> tuple[list[int], float]:
    return decode_i8q(data, TAG_I8_Q_LOGITS)


def dequantize_i8q(data: bytes, tag: int = TAG_I8_Q_TENSOR) -> list[float]:
    qs, scale = decode_i8q(data, tag)
    return [q * scale for q in qs]


def encode_result(records: Sequence[tuple[int, float]]) -> bytes:
    """records: (argmax label, softmax confidence) per output row."""
    parts = [_pack_header(TAG_F32_RESULT, len(records))]
    for label, conf in records:
        parts.append(struct.pack("<if", int(label), float(conf)))
    return b"".join(parts)


def decode_result(data: bytes) -> list[tuple[int, float]]:
    n = _unpack_header(data, TAG_F32_RESULT)
    out: list[tuple[int, float]] = []
    start = HEADER_SIZE
    for i in range(n):
        off = start + 8 * i
        if len(data) < off + 8:
            raise ConversionError(f"result frame truncated at record {i}")
        label, conf = struct.unpack_from("<if", data, off)
        out.append((label, float(conf)))
    return out


# --------------------------------------------------------------------------- #
# Cost model for conversions (deterministic units used by the router)
# --------------------------------------------------------------------------- #
# Abstract cost units ~= modeled CPU work; decision logic must not depend on
# wall-clock noise. Measured nanoseconds are recorded separately for reports.
CONV_FIXED_UNITS = 120.0
CONV_RATE_UNITS: dict[tuple[FormatId, FormatId], float] = {
    (FormatId.F32_TENSOR, FormatId.I8_Q_TENSOR): 10.0,  # decode f32 + quant + encode
    (FormatId.I8_Q_TENSOR, FormatId.F32_TENSOR): 8.0,    # decode q + dequant + encode f32
    (FormatId.F32_LOGITS, FormatId.I8_Q_LOGITS): 10.0,
    (FormatId.I8_Q_LOGITS, FormatId.F32_LOGITS): 8.0,
}


def conversion_units(src: FormatId, dst: FormatId, n_elements: int) -> float:
    if src == dst:
        return 0.0
    rate = CONV_RATE_UNITS.get((src, dst), 12.0)
    return CONV_FIXED_UNITS + rate * max(0, n_elements)


@dataclass
class ConversionResult:
    src: FormatId
    dst: FormatId
    data: bytes
    elements: int
    input_bytes: int
    output_bytes: int
    model_units: float
    elapsed_ns: int
    lossy: bool

    @property
    def elapsed_ms(self) -> float:
        return self.elapsed_ns / 1_000_000.0


# A converter maps encoded bytes in src format to encoded bytes in dst format.
ConverterFn = Callable[[bytes], bytes]


def _f32_tensor_to_i8q(data: bytes) -> bytes:
    values = decode_f32(data, TAG_F32_TENSOR)
    return encode_i8q(values)


def _i8q_tensor_to_f32(data: bytes) -> bytes:
    values = dequantize_i8q(data, TAG_I8_Q_TENSOR)
    return encode_f32(values)


def _f32_logits_to_i8q(data: bytes) -> bytes:
    values = decode_f32_logits(data)
    return encode_i8q_logits(values)


def _i8q_logits_to_f32(data: bytes) -> bytes:
    values = dequantize_i8q(data, TAG_I8_Q_LOGITS)
    return encode_f32_logits(values)


CONVERTERS: dict[tuple[FormatId, FormatId], ConverterFn] = {
    (FormatId.F32_TENSOR, FormatId.I8_Q_TENSOR): _f32_tensor_to_i8q,
    (FormatId.I8_Q_TENSOR, FormatId.F32_TENSOR): _i8q_tensor_to_f32,
    (FormatId.F32_LOGITS, FormatId.I8_Q_LOGITS): _f32_logits_to_i8q,
    (FormatId.I8_Q_LOGITS, FormatId.F32_LOGITS): _i8q_logits_to_f32,
}

# Which conversion edge is lossy (quantisation).
LOSSY_EDGES = {
    (FormatId.F32_TENSOR, FormatId.I8_Q_TENSOR),
    (FormatId.F32_LOGITS, FormatId.I8_Q_LOGITS),
}


class ConversionService:
    """Looks up and runs format converters, pricing every conversion."""

    def __init__(self, converters: dict[tuple[FormatId, FormatId], ConverterFn] | None = None):
        self._converters = dict(converters or CONVERTERS)
        self.total_conversions = 0
        self.total_conv_ns = 0

    def can_convert(self, src: FormatId, dst: FormatId) -> bool:
        return src == dst or (src, dst) in self._converters

    def estimate_units(self, src: FormatId, dst: FormatId, n_elements: int) -> float:
        if not self.can_convert(src, dst):
            raise ConversionError(f"no conversion route {src.value} -> {dst.value}")
        return conversion_units(src, dst, n_elements)

    def convert(
        self,
        data: bytes,
        src: FormatId,
        dst: FormatId,
        n_elements: int | None = None,
    ) -> ConversionResult:
        if src == dst:
            return ConversionResult(
                src=src,
                dst=dst,
                data=data,
                elements=n_elements or 0,
                input_bytes=len(data),
                output_bytes=len(data),
                model_units=0.0,
                elapsed_ns=0,
                lossy=False,
            )
        fn = self._converters.get((src, dst))
        if fn is None:
            raise ConversionError(f"no converter registered for {src.value} -> {dst.value}")
        if n_elements is None:
            n_elements = self._count_elements(data, src)
        t0 = time.perf_counter_ns()
        out = fn(data)
        elapsed = time.perf_counter_ns() - t0
        self.total_conversions += 1
        self.total_conv_ns += elapsed
        return ConversionResult(
            src=src,
            dst=dst,
            data=out,
            elements=n_elements,
            input_bytes=len(data),
            output_bytes=len(out),
            model_units=conversion_units(src, dst, n_elements),
            elapsed_ns=elapsed,
            lossy=(src, dst) in LOSSY_EDGES,
        )

    @staticmethod
    def _count_elements(data: bytes, fmt: FormatId) -> int:
        tag = TAG_OF[fmt]
        return _unpack_header(data, tag)
