"""Tests for byte-format codecs and the conversion service."""

import math
import unittest

from infer_service.errors import ConversionError
from infer_service.formats import (
    ConversionService,
    FormatId,
    decode_f32,
    decode_i8q,
    decode_result,
    decode_u8,
    dequantize_i8q,
    encode_f32,
    encode_i8q,
    encode_result,
    encode_u8,
    conversion_units,
)


class TestCodecs(unittest.TestCase):
    def test_u8_frame_roundtrip(self):
        raw = bytes(range(256))
        frame = encode_u8(raw)
        self.assertTrue(frame.startswith(b"IFS1"))
        self.assertEqual(decode_u8(frame), list(raw))

    def test_f32_frame_roundtrip(self):
        values = [0.0, 1.0, -1.5, 0.125, 3.14159]
        frame = encode_f32(values)
        decoded = decode_f32(frame)
        self.assertEqual(len(decoded), len(values))
        for a, b in zip(decoded, values):
            self.assertAlmostEqual(a, b, places=6)

    def test_result_frame_roundtrip(self):
        records = [(0, 0.91), (3, 0.04), (1, 0.001)]
        frame = encode_result(records)
        decoded = decode_result(frame)
        self.assertEqual([label for label, _ in decoded], [label for label, _ in records])
        for (_, expected_conf), (_, got_conf) in zip(records, decoded):
            self.assertAlmostEqual(got_conf, expected_conf, places=6)

    def test_i8q_quantization_is_bounded_and_close(self):
        values = [-1.0, -0.5, 0.0, 0.25, 0.99]
        frame = encode_i8q(values)
        qs, scale = decode_i8q(frame)
        self.assertEqual(len(qs), len(values))
        self.assertGreater(scale, 0.0)
        deq = dequantize_i8q(frame)
        for v, d in zip(values, deq):
            self.assertLessEqual(abs(v - d), scale * 1.5)

    def test_f32_to_i8_to_f32_conversion_roundtrip_tolerance(self):
        svc = ConversionService()
        values = [math.sin(i / 3.0) for i in range(64)]
        f32_frame = encode_f32(values)
        conv = svc.convert(f32_frame, FormatId.F32_TENSOR, FormatId.I8_Q_TENSOR)
        self.assertTrue(conv.lossy)
        back = svc.convert(conv.data, FormatId.I8_Q_TENSOR, FormatId.F32_TENSOR)
        decoded = decode_f32(back.data)
        for a, b in zip(values, decoded):
            self.assertLess(abs(a - b), 0.02)

    def test_same_format_conversion_is_free_passthrough(self):
        svc = ConversionService()
        frame = encode_f32([1.0, 2.0])
        result = svc.convert(frame, FormatId.F32_TENSOR, FormatId.F32_TENSOR)
        self.assertIs(result.data, frame)
        self.assertEqual(result.model_units, 0.0)
        self.assertEqual(result.elapsed_ns, 0)

    def test_unsupported_edge_raises(self):
        svc = ConversionService()
        with self.assertRaises(ConversionError):
            svc.convert(encode_u8(b"\x01"), FormatId.U8_RAW, FormatId.F32_LOGITS)

    def test_bad_magic_raises(self):
        with self.assertRaises(ConversionError):
            decode_f32(b"NOPE" + b"\x02" + b"\x00\x00\x00\x00")

    def test_conversion_cost_monotonic(self):
        self.assertEqual(conversion_units(FormatId.F32_TENSOR, FormatId.I8_Q_TENSOR, 0), 120.0)
        self.assertGreater(
            conversion_units(FormatId.F32_TENSOR, FormatId.I8_Q_TENSOR, 16),
            conversion_units(FormatId.F32_TENSOR, FormatId.I8_Q_TENSOR, 4),
        )


if __name__ == "__main__":
    unittest.main()
