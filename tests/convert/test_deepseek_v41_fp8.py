"""The DeepSeek-V4.1 converter's FP8_32X32 (GGML type 44) source: an E4M3FN codes plane plus a
ceil(rows/32) x ceil(cols/32) UE8M0 tile-scale grid decoded to the exact BF16 values the
reference's fp8_dequant produces before its linear. Host only."""

from __future__ import annotations

import numpy as np
import torch

from tools.convert.sources.gguf_logical import GGUF_FP8_32X32, fp8_block32, ggml_or_plain, integer_table

E4M3 = np.zeros(256, np.float32)
for _x in range(256):
    _mag = _x & 0x7F
    _sign = -1.0 if _x & 0x80 else 1.0
    if _mag == 0:
        _v = 0.0
    elif _mag == 0x7F:
        _v = float("nan")
    else:
        _e, _m = (_x >> 3) & 0xF, _x & 7
        _v = _m * 2.0**-9 if _e == 0 else (1.0 + _m / 8.0) * 2.0 ** (_e - 7)
    E4M3[_x] = _sign * _v


class _TensorInfo:
    def __init__(self, shape, ggml_type):
        self.shape = shape  # GgufTensor.shape: the row-major (rows, cols) shape
        self.ggml_type = ggml_type


class _FakeStore:
    """Just enough of GgufStore for the source factories."""

    path = "fake"

    def __init__(self, shape, ggml_type, raw):
        self.shape = shape
        self.ggml_type = ggml_type
        self._raw = raw

    def tensor(self, name):
        return _TensorInfo(self.shape, self.ggml_type)

    def raw(self, name):
        return np.array(self._raw, dtype=np.uint8).reshape(1, -1)

    def plain(self, name):
        raise AssertionError("an FP8_32X32 tensor is never read as a plain float tensor")


def _fixture(rows, cols, seed):
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, 256, rows * cols, dtype=np.uint8)
    codes[(codes & 0x7F) == 0x7F] = 0x3C
    sr, sc = (rows + 31) // 32, (cols + 31) // 32
    scales = rng.integers(100, 140, sr * sc, dtype=np.uint8)
    return codes.reshape(rows, cols), scales.reshape(sr, sc)


def test_fp8_block32_decodes_to_the_exact_bf16_values():
    rows, cols = 5, 70  # a partial 32-row and 32-col tile
    raw_codes, scales = _fixture(rows, cols, 7)
    store = _FakeStore((rows, cols), GGUF_FP8_32X32, np.concatenate([raw_codes.reshape(-1), scales.reshape(-1)]))
    src = fp8_block32(store, "w", (rows, cols))
    got = src.values(0, rows * cols).reshape(rows, cols).numpy()
    ref = E4M3[raw_codes].astype(np.float64) * np.repeat(np.repeat(
        np.ldexp(np.ones(scales.shape, np.float64), scales.astype(np.int32) - 127), 32, 0), 32, 1)[:rows, :cols]
    np.testing.assert_array_equal(got, ref)
    # every decoded value is a BF16 value (the reference's fp8_dequant output)
    b = torch.from_numpy(got.reshape(-1)).to(torch.bfloat16).to(torch.float64)
    assert torch.equal(b, torch.from_numpy(got.reshape(-1)))


def test_ggml_or_plain_dispatches_fp8_32x32():
    rows, cols = 2, 32
    raw_codes, scales = _fixture(rows, cols, 11)
    store = _FakeStore((rows, cols), GGUF_FP8_32X32, np.concatenate([raw_codes.reshape(-1), scales.reshape(-1)]))
    src = ggml_or_plain(store, "w", (rows, cols))
    assert src.shape == (rows, cols)
    assert src.read_encoded is None  # plain binding: exact values, no stored-format rows
    assert src.values(0, 1).numel() == 1


def test_integer_table_reads_exact_i32_and_i64_words():
    class _IntStore:
        path = "fake"

        def __init__(self, ggml_type, words, shape):
            self.ggml_type = ggml_type
            self.words = np.asarray(words)
            self.shape = shape

        def tensor(self, name):
            class T:
                pass
            t = T()
            t.ggml_type = self.ggml_type
            t.shape = self.shape
            return t

        def raw(self, name):
            return self.words.reshape(1, -1)

    i32 = _IntStore(26, np.array([0, 1, 99091], dtype="<i4"), (3,))
    got = integer_table(i32, "t", (3,)).values(0, 3)
    assert got.dtype == torch.int32 and got.tolist() == [0, 1, 99091]

    big = np.array([82619226485591, 4839876093313], dtype="<i8")
    i64 = _IntStore(27, big, (2,))
    got = integer_table(i64, "m", (2,)).values(0, 2)
    assert got.dtype == torch.int64 and got.tolist() == big.tolist()
    assert integer_table(i64, "m", (2,)).read_encoded is None  # plain integer direct binding
