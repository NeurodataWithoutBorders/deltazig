"""Tests of the reference decoder against the test files and against SPEC.md."""

import json
import math
import pathlib

import numpy as np
import pytest

import deltazig_reference as ref
import generate_conformance

CONFORMANCE = pathlib.Path(__file__).resolve().parent.parent / "conformance"
MANIFEST = json.loads((CONFORMANCE / "manifest.json").read_text())


def expected_array(entry):
    if isinstance(entry["array"], str):
        return np.load(CONFORMANCE / entry["array"])
    rule = entry["array"]
    assert rule["rule"] == "index_mod_251"
    k = np.arange(math.prod(rule["shape"]), dtype=np.uint64)
    return (k % 251).astype(rule["dtype"]).reshape(rule["shape"])


@pytest.mark.parametrize("entry", MANIFEST["valid"], ids=lambda e: e["name"])
def test_valid_file(entry):
    decoded = ref.decode((CONFORMANCE / entry["chunk"]).read_bytes())
    expected = expected_array(entry)
    assert decoded.dtype == expected.dtype
    assert decoded.shape == expected.shape
    assert np.array_equal(decoded, expected)


@pytest.mark.parametrize("entry", MANIFEST["invalid"], ids=lambda e: e["name"])
def test_invalid_file(entry):
    with pytest.raises(ref.DecodeError) as error:
        ref.decode((CONFORMANCE / entry["chunk"]).read_bytes())
    assert error.value.condition == entry["condition"]


# A second statement of section 5, written from the text of SPEC.md one value at
# a time with Python integers, to check the vectorized transform of the
# reference against.


def to_signed(v, w):
    return v - (1 << w) if v >> (w - 1) else v


def asr(v, s, w):
    return (to_signed(v, w) >> s) % (1 << w)


def scalar_haar_row(a, w):
    a = list(a)
    mask = (1 << w) - 1
    n = len(a)
    while n >= 2:
        m = n // 2
        new = a[:]
        for j in range(m):
            e, o = a[2 * j], a[2 * j + 1]
            h = (o - e) & mask
            l = (e + asr(h, 1, w)) & mask
            new[j] = l
            new[n - m + j] = h
        if n % 2:
            new[m] = a[n - 1]
        a = new
        n = m + n % 2
    return a


def scalar_transform(x, mode, w):
    mask = (1 << w) - 1
    rows, columns = len(x), len(x[0])
    out = []
    for r in range(rows):
        d = [(x[r][i] - (x[r - 1][i] if r > 0 else 0)) & mask for i in range(columns)]
        y = scalar_haar_row(d, w) if mode == 1 else d
        out.append([((v << 1) & mask) ^ asr(v, w - 1, w) for v in y])
    return out


@pytest.mark.parametrize("dtype", generate_conformance.DTYPES)
@pytest.mark.parametrize("columns", [1, 2, 3, 5, 6, 7, 8, 13, 33])
@pytest.mark.parametrize("mode", ref.MODES)
def test_transform_matches_scalar_statement(dtype, columns, mode):
    rng = np.random.default_rng(columns * 100 + mode)
    x = generate_conformance.extremes(rng, (6, columns), dtype)
    w = 8 * x.dtype.itemsize
    unsigned = x.view(ref.unsigned_of_width(x.dtype.itemsize))
    vectorized = ref.transform_tile(unsigned, mode)
    scalar = scalar_transform([[int(v) for v in row] for row in unsigned], mode, w)
    assert [[int(v) for v in row] for row in vectorized] == scalar
    assert np.array_equal(ref.inverse_transform_tile(vectorized, mode), unsigned)


def test_recommended_block_rows():
    """The examples given in section 8."""
    assert ref.recommended_block_rows((100_000, 384), 2) == 2000
    assert ref.recommended_block_rows((2500, 384), 2) == 1250
    assert ref.recommended_block_rows((30_175, 128), 2) == 1886
    assert ref.recommended_block_rows((2048 * 3, 16), 2) == 2048
    assert ref.recommended_block_rows((32_768 * 3,), 2) == 32_768
    assert ref.recommended_block_rows((1000, 512, 512), 2) == 63
    assert ref.recommended_block_rows((64 * 4, 512, 512), 2) == 64
    assert ref.recommended_block_rows((50, 384), 2) == 50
    assert ref.recommended_block_rows((30_000, 384), 2, 1) == 30_000
    assert ref.recommended_block_rows((100_000, 384), 2, 1) == 25_000
    assert ref.recommended_block_rows((30_000, 384), 2, 16) == 2000
    assert ref.recommended_block_rows((30_000, 384), 2, 64) == 2000


def test_recommended_block_rows_of_long_chunks():
    """B is exact for any n0: 2000 (T - 1) + 3 rows of 356 bytes are divided into T tiles of at most B0 = 2000 rows."""
    assert ref.recommended_block_rows((2000 * 23_361_978_598_778 + 3, 356), 1) == 2000


def test_recommended_block_rows_of_a_row_longer_than_a_tile():
    with pytest.raises(ValueError):
        ref.recommended_block_rows((1, 2**27 + 1), 1)


@pytest.mark.parametrize("block_rows", [0, 2**32])
def test_encode_rejects_block_rows_outside_its_header_field(block_rows):
    """B is a 32-bit field of at least 1, so other values are rejected before the header is written."""
    with pytest.raises(ValueError, match="between 1 and 2\\^32 - 1"):
        ref.encode(np.zeros((3, 2), dtype="<i2"), block_rows=block_rows)
