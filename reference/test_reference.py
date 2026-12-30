"""Tests of the reference decoder against the test files and against SPEC.md."""

import itertools
import json
import math
import pathlib
import struct

import numpy as np
import pytest

import deltazig_reference as ref
import generate_conformance

CONFORMANCE = pathlib.Path(__file__).resolve().parent.parent / "conformance"
MANIFEST = json.loads((CONFORMANCE / "manifest.json").read_text())
INVALID = {entry["name"]: entry for entry in MANIFEST["invalid"]}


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


def scalar_haar(a, shape, axes, w):
    """Section 5.1 on one row, a dictionary from the index along each axis of the row to the value."""
    a = dict(a)
    mask = (1 << w) - 1
    active = list(shape)
    while any(active[axis] >= 2 for axis in axes):
        for axis in sorted(axes):
            n = active[axis]
            if n < 2:
                continue
            m = n // 2
            others = [range(k) if other != axis else [0] for other, k in enumerate(active)]
            new = dict(a)
            for line in itertools.product(*others):

                def at(position):
                    return line[:axis] + (position,) + line[axis + 1 :]

                for j in range(m):
                    e, o = a[at(2 * j)], a[at(2 * j + 1)]
                    h = (o - e) & mask
                    new[at(j)] = (e + asr(h, 1, w)) & mask
                    new[at(n - m + j)] = h
                if n % 2:
                    new[at(m)] = a[at(n - 1)]
            a = new
        for axis in axes:
            active[axis] = (active[axis] + 1) // 2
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


@pytest.mark.parametrize("dtype", ["int8", "uint16", "int64"])
@pytest.mark.parametrize("shape", [(5,), (2, 3), (4, 4), (7, 1), (1, 6), (5, 9), (3, 2, 5), (2, 1, 7), (2, 3, 2, 3)])
def test_haar_along_axes_matches_scalar_statement(dtype, shape):
    rng = np.random.default_rng(sum(shape))
    x = generate_conformance.extremes(rng, (2,) + shape, dtype)
    w = 8 * x.dtype.itemsize
    x = x.view(ref.unsigned_of_width(x.dtype.itemsize))
    for count in range(len(shape) + 1):
        for axes in itertools.combinations(range(len(shape)), count):
            y = x.copy()
            ref.haar_forward(y, axes)
            for r in range(len(x)):
                scalar = scalar_haar({i: int(x[r][i]) for i in np.ndindex(shape)}, shape, axes, w)
                assert {i: int(y[r][i]) for i in np.ndindex(shape)} == scalar, axes
            ref.haar_inverse(y, axes)
            assert np.array_equal(y, x), axes


def test_haar_of_a_plane():
    """The example of section 5.1: a 2 x 3 row with both axes transformed."""
    a = np.array([[[10, 12, 7], [14, 20, 9]]], dtype=np.uint16)
    ref.haar_forward(a, (0, 1))
    assert a.view(np.int16).tolist() == [[[11, -6, 4], [6, 2, 4]]]


@pytest.mark.parametrize("delta_axis", [0, 1, 2, None])
def test_axes_move_the_rows_only(delta_axis):
    """A chunk holds the bytes of the chunk whose difference axis is first, or is an added axis of one element."""
    array = generate_conformance.recording(np.random.default_rng(1), (20, 6, 9), "int16")
    first = array[np.newaxis] if delta_axis is None else np.moveaxis(array, delta_axis, 0)
    chunk = ref.encode(array, delta_axis=delta_axis)
    expected = ref.encode(first)
    header, first_header = ref.parse_header(chunk), ref.parse_header(expected)
    assert chunk[header.size :] == expected[first_header.size :]
    assert (header.block_rows, header.columns) == (first_header.block_rows, first_header.columns)
    assert np.array_equal(ref.decode(chunk), array)


@pytest.mark.parametrize(
    "options",
    [dict(delta_axis=2), dict(delta_axis=-1), dict(delta_axis=255), dict(haar_axes=[0]), dict(haar_axes=[2]),
     dict(delta_axis=1, haar_axes=[0, 1]), dict(delta_axis=None, haar_axes=[2])],
    ids=str,
)
def test_encode_rejects_axes(options):
    """Axes that condition 3 rejects are not written."""
    with pytest.raises(ValueError, match="axes|axis"):
        ref.encode(np.zeros((3, 2), dtype="<i2"), **options)


@pytest.mark.parametrize("delta_axis", [0, 1, None])
@pytest.mark.parametrize("mode", [0, 1, "trial"])
def test_empty_haar_axes_give_mode_0(delta_axis, mode):
    """Section 9: an empty list of Haar axes gives the chunk of mode 0 with the default Haar axes in its header."""
    array = generate_conformance.recording(np.random.default_rng(1), (20, 6, 9), "int16")
    chunk = ref.encode(array, mode=mode, delta_axis=delta_axis, haar_axes=[])
    assert chunk == ref.encode(array, mode=0, delta_axis=delta_axis)
    assert np.array_equal(ref.decode(chunk), array)


@pytest.mark.parametrize(
    "options",
    [dict(haar_axes=[np.uint8(8)]), dict(haar_axes=[np.int8(7)]), dict(block_rows=np.uint32(4)), dict(split=np.uint8(4))],
    ids=str,
)
def test_options_of_numpy_types(options):
    """Options given as NumPy integers write the chunk of the same Python integers.

    NumPy 2 computes 1 << axis, -n // block_rows and size * split in the narrow type of the option, where they overflow.
    """
    array = np.arange(64, dtype="<i2").reshape((4,) + (1,) * 6 + (2, 8))
    plain = {name: [int(v) for v in value] if isinstance(value, list) else int(value) for name, value in options.items()}
    chunk = ref.encode(array, mode=1, **options)
    assert chunk == ref.encode(array, mode=1, **plain)
    assert np.array_equal(ref.decode(chunk), array)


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
    assert ref.recommended_block_rows((384, 100_000), 2, delta_axis=1) == 2000
    assert ref.recommended_block_rows((720, 1440), 2, delta_axis=None) == 1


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


@pytest.mark.parametrize("haar_axes", [None, []])
@pytest.mark.parametrize("mode", [2, [0, 2, 0]])
def test_encode_rejects_unknown_modes(mode, haar_axes):
    """A mode other than 0 and 1 is rejected, so that the encoder never writes a chunk that condition 8 rejects."""
    with pytest.raises(ValueError):
        ref.encode(np.zeros((3, 2), dtype="<i2"), block_rows=1, mode=mode, haar_axes=haar_axes)


@pytest.mark.parametrize(
    "name, limit, value",
    [
        ("ndim_33", "MAX_NDIM", 33),
        ("tile_2_27_plus_1_rows", "MAX_TILE_ELEMENTS", 2**28),
        ("tile_2_27_plus_2_columns", "MAX_TILE_ELEMENTS", 2**28),
        ("row_above_2_27", "MAX_TILE_ELEMENTS", 2**28),
    ],
)
def test_invalid_file_breaks_only_its_limit(monkeypatch, name, limit, value):
    """With the limit that a file breaks raised, its header and directory pass conditions 1 to 10."""
    monkeypatch.setattr(ref, limit, value)
    chunk = (CONFORMANCE / INVALID[name]["chunk"]).read_bytes()
    ref.parse_directory(chunk, ref.parse_header(chunk))


def test_columns_2_32_plus_16_is_valid_with_c_modulo_2_32():
    """A decoder that keeps C in 32 bits reads a shape of (1, 16), for which the file is a valid chunk of zeros."""
    chunk = bytearray((CONFORMANCE / INVALID["columns_2_32_plus_16"]["chunk"]).read_bytes())
    assert struct.unpack_from("<Q", chunk, 32)[0] == 2**32 + 16
    struct.pack_into("<Q", chunk, 32, 16)
    assert np.array_equal(ref.decode(bytes(chunk)), np.zeros((1, 16), dtype=np.uint8))
