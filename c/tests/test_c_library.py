"""Tests of the C library, through ctypes, against the test files and the reference decoder."""

import ctypes
import json
import math
import os
import pathlib

import numpy as np
import pytest

import deltazig_reference as ref
import generate_conformance

ROOT = pathlib.Path(__file__).resolve().parents[2]
CONFORMANCE = ROOT / "conformance"
MANIFEST = json.loads((CONFORMANCE / "manifest.json").read_text())
LIBRARY_NAME = "libdeltazig.dylib" if os.uname().sysname == "Darwin" else "libdeltazig.so"
LIBRARY = ctypes.CDLL(os.environ.get("DELTAZIG_LIBRARY", str(ROOT / "c" / "build" / LIBRARY_NAME)))


class Info(ctypes.Structure):
    _fields_ = [
        ("dtype", ctypes.c_uint8),
        ("ndim", ctypes.c_uint8),
        ("block_rows", ctypes.c_uint32),
        ("group_columns", ctypes.c_uint32),
        ("shape", ctypes.c_uint64 * 32),
        ("columns", ctypes.c_uint64),
        ("tiles", ctypes.c_uint64),
        ("decoded_size", ctypes.c_uint64),
    ]


class EncodeOptions(ctypes.Structure):
    _fields_ = [
        ("block_rows", ctypes.c_uint32),
        ("mode", ctypes.c_int),
        ("zstd_level", ctypes.c_int),
        ("zstd_checksum", ctypes.c_int),
        ("split", ctypes.c_int),
        ("group_columns", ctypes.c_uint32),
    ]


LIBRARY.dz_context_create.restype = ctypes.c_void_p
LIBRARY.dz_context_free.argtypes = [ctypes.c_void_p]
LIBRARY.dz_inspect.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(Info)]
LIBRARY.dz_decode.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(Info)]
LIBRARY.dz_decode_rows.argtypes = [
    ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint64,
    ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(Info),
]
LIBRARY.dz_decode_region.argtypes = [
    ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
    ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(Info),
]
LIBRARY.dz_encoded_size_bound_groups.restype = ctypes.c_size_t
LIBRARY.dz_encoded_size_bound_groups.argtypes = [ctypes.c_uint8, ctypes.c_uint8, ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint32, ctypes.c_uint32]
LIBRARY.dz_recommended_block_rows.restype = ctypes.c_uint32
LIBRARY.dz_recommended_block_rows.argtypes = [ctypes.c_uint8, ctypes.c_uint8, ctypes.POINTER(ctypes.c_uint64)]
LIBRARY.dz_recommended_block_rows_groups.restype = ctypes.c_uint32
LIBRARY.dz_recommended_block_rows_groups.argtypes = [ctypes.c_uint8, ctypes.c_uint8, ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint32]
LIBRARY.dz_encode.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint8, ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(EncodeOptions), ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t),
]


@pytest.fixture(scope="module")
def context():
    handle = LIBRARY.dz_context_create()
    assert handle
    yield handle
    LIBRARY.dz_context_free(handle)


def c_decode(context, chunk):
    """Returns (status, array or None)."""
    info = Info()
    status = LIBRARY.dz_inspect(chunk, len(chunk), ctypes.byref(info))
    if status != 0:
        decode_status = LIBRARY.dz_decode(context, chunk, len(chunk), None, 0, None)
        assert decode_status == status, "dz_inspect and dz_decode disagree"
        return status, None
    dtype = ref.dtype_from_code(info.dtype)
    out = np.empty(tuple(info.shape[: info.ndim]), dtype=dtype)
    status = LIBRARY.dz_decode(context, chunk, len(chunk), out.ctypes.data, out.nbytes, None)
    return status, (out if status == 0 else None)


def c_encode(context, array, block_rows=0, mode=-1, level=1, checksum=0, split=-1, group_columns=0):
    array = np.ascontiguousarray(array.astype(array.dtype.newbyteorder("<")))
    shape = (ctypes.c_uint64 * array.ndim)(*array.shape)
    dtype_code = ref.code_from_dtype(array.dtype)
    bound = LIBRARY.dz_encoded_size_bound_groups(dtype_code, array.ndim, shape, block_rows, group_columns)
    assert bound > 0
    out = ctypes.create_string_buffer(bound)
    size = ctypes.c_size_t()
    options = EncodeOptions(block_rows, mode, level, checksum, split, group_columns)
    status = LIBRARY.dz_encode(context, array.ctypes.data, dtype_code, array.ndim, shape, ctypes.byref(options), out, bound, ctypes.byref(size))
    assert status == 0, status
    return out.raw[: size.value]


def expected_array(entry):
    if isinstance(entry["array"], str):
        return np.load(CONFORMANCE / entry["array"])
    rule = entry["array"]
    assert rule["rule"] == "index_mod_251"
    k = np.arange(math.prod(rule["shape"]), dtype=np.uint64)
    return (k % 251).astype(rule["dtype"]).reshape(rule["shape"])


@pytest.mark.parametrize("entry", MANIFEST["valid"], ids=lambda e: e["name"])
def test_valid_file(context, entry):
    status, decoded = c_decode(context, (CONFORMANCE / entry["chunk"]).read_bytes())
    expected = expected_array(entry)
    assert status == 0
    assert decoded.dtype == expected.dtype and decoded.shape == expected.shape
    assert np.array_equal(decoded, expected)


@pytest.mark.parametrize("entry", MANIFEST["invalid"], ids=lambda e: e["name"])
def test_invalid_file(context, entry):
    chunk = (CONFORMANCE / entry["chunk"]).read_bytes()
    status, _ = c_decode(context, chunk)
    assert status == -entry["condition"]


@pytest.mark.parametrize("entry", [e for e in MANIFEST["valid"] if isinstance(e["array"], str)], ids=lambda e: e["name"])
def test_decode_rows(context, entry):
    chunk = (CONFORMANCE / entry["chunk"]).read_bytes()
    expected = np.load(CONFORMANCE / entry["array"])
    n0 = expected.shape[0]
    rng = np.random.default_rng(len(chunk))
    ranges = {(0, n0), (n0 - 1, 1), (0, 1)}
    for _ in range(10):
        first = int(rng.integers(0, n0))
        ranges.add((first, int(rng.integers(1, n0 - first + 1))))
    for first, count in sorted(ranges):
        out = np.empty((count,) + expected.shape[1:], dtype=expected.dtype)
        status = LIBRARY.dz_decode_rows(context, chunk, len(chunk), first, count, out.ctypes.data, out.nbytes, None)
        assert status == 0
        assert np.array_equal(out, expected[first : first + count]), (first, count)


@pytest.mark.parametrize("entry", [e for e in MANIFEST["valid"] if isinstance(e["array"], str) and e["name"] != "one_element"], ids=lambda e: e["name"])
def test_decode_region(context, entry):
    """Every region of rows and columns is decoded to the same values as the region of the whole chunk."""
    chunk = (CONFORMANCE / entry["chunk"]).read_bytes()
    expected = np.load(CONFORMANCE / entry["array"])
    n0 = expected.shape[0]
    rows = expected.reshape(n0, -1)
    columns = rows.shape[1]
    rng = np.random.default_rng(len(chunk) + 1)
    regions = {(0, n0, 0, columns), (n0 - 1, 1, columns - 1, 1), (0, n0, 0, 1)}
    for _ in range(12):
        first_row = int(rng.integers(0, n0))
        first_column = int(rng.integers(0, columns))
        regions.add((first_row, int(rng.integers(1, n0 - first_row + 1)), first_column, int(rng.integers(1, columns - first_column + 1))))
    for first_row, row_count, first_column, column_count in sorted(regions):
        out = np.empty((row_count, column_count), dtype=expected.dtype)
        status = LIBRARY.dz_decode_region(context, chunk, len(chunk), first_row, row_count, first_column, column_count, out.ctypes.data, out.nbytes, None)
        assert status == 0
        assert np.array_equal(out, rows[first_row : first_row + row_count, first_column : first_column + column_count]), (first_row, row_count, first_column, column_count)


def test_decode_region_checks_only_the_tiles_it_decodes(context):
    """Section 7: a decoder of some tiles checks the zstd frames of those tiles only, here the tile of column group 1."""
    array = generate_conformance.recording(np.random.default_rng(5), (100, 12), "int16")
    coder = generate_conformance.coder_with({2: lambda plane: (ref.CODING_ZSTD, b"\x28\xb5\x2f\xfd\x00")})
    chunk = ref.encode(array, block_rows=100, mode=0, group_columns=6, code_plane=coder)
    out = np.empty((100, 6), dtype="<i2")
    assert LIBRARY.dz_decode_region(context, chunk, len(chunk), 0, 100, 0, 6, out.ctypes.data, out.nbytes, None) == 0
    assert np.array_equal(out, array[:, :6])
    assert LIBRARY.dz_decode_region(context, chunk, len(chunk), 0, 100, 5, 2, out.ctypes.data, out.nbytes, None) == -11


def test_decode_region_arguments(context):
    chunk = (CONFORMANCE / "valid" / "groups_5_of_13_mode1.dzig").read_bytes()
    out = np.empty((300, 13), dtype="<i2")
    assert LIBRARY.dz_decode_region(context, chunk, len(chunk), 0, 1, 12, 2, out.ctypes.data, out.nbytes, None) == -102
    assert LIBRARY.dz_decode_region(context, chunk, len(chunk), 0, 300, 0, 13, out.ctypes.data, out.nbytes - 1, None) == -100
    assert LIBRARY.dz_decode_region(context, chunk, len(chunk), 5, 0, 3, 0, None, 0, None) == 0


def test_decode_rows_checks_only_the_tiles_it_decodes(context):
    """Section 7: a decoder of some tiles checks the zstd frames of those tiles only."""
    chunk = (CONFORMANCE / "invalid" / "zstd_last_tile.dzig").read_bytes()
    out = np.empty((5, 3), dtype="<i2")
    assert LIBRARY.dz_decode_rows(context, chunk, len(chunk), 0, 5, out.ctypes.data, out.nbytes, None) == 0
    assert LIBRARY.dz_decode_rows(context, chunk, len(chunk), 5, 5, out.ctypes.data, out.nbytes, None) == -11


def test_output_too_small(context):
    chunk = (CONFORMANCE / "valid" / "int16_mode0.dzig").read_bytes()
    out = np.empty(300 * 5 - 1, dtype="<i2")
    assert LIBRARY.dz_decode(context, chunk, len(chunk), out.ctypes.data, out.nbytes, None) == -100


def test_decode_rows_rejects_rows_outside_the_chunk(context):
    """first_row may equal n0 only with a count of 0, and nothing is written for a rejected or empty range."""
    chunk = (CONFORMANCE / "valid" / "int16_mode0.dzig").read_bytes()
    n0 = 300
    out = np.full((n0, 5), 7, dtype="<i2")
    for first, count in [(n0 + 1, 0), (n0, 1), (1, n0), (2, 2**64 - 1)]:
        status = LIBRARY.dz_decode_rows(context, chunk, len(chunk), first, count, out.ctypes.data, out.nbytes, None)
        assert status == -102, (first, count)
    for first in (0, n0):
        assert LIBRARY.dz_decode_rows(context, chunk, len(chunk), first, 0, out.ctypes.data, out.nbytes, None) == 0
    assert (out == 7).all()


def test_encode_output_too_small(context):
    """A buffer one byte shorter than the encoded chunk is reported, and options NULL gives the default options."""
    array = generate_conformance.recording(np.random.default_rng(5), (3000, 16), "int16")
    chunk = c_encode(context, array)
    shape = (ctypes.c_uint64 * 2)(*array.shape)
    code = ref.code_from_dtype(array.dtype)
    size = ctypes.c_size_t()
    for capacity in (0, 30, len(chunk) - 1):
        out = ctypes.create_string_buffer(len(chunk))
        status = LIBRARY.dz_encode(context, array.ctypes.data, code, 2, shape, None, out, capacity, ctypes.byref(size))
        assert status == -100, capacity
    out = ctypes.create_string_buffer(len(chunk))
    assert LIBRARY.dz_encode(context, array.ctypes.data, code, 2, shape, None, out, len(chunk), ctypes.byref(size)) == 0
    assert out.raw[: size.value] == chunk


def test_size_bound_is_0_for_tiles_that_dz_encode_rejects():
    """671 rows of 200,000 columns fit in a tile of 2^27 elements, and 672 rows do not."""
    code = ref.code_from_dtype(np.dtype("<i2"))
    dims = (ctypes.c_uint64 * 2)(1000, 200_000)
    assert LIBRARY.dz_encoded_size_bound(code, 2, dims, 671) > 0
    assert LIBRARY.dz_encoded_size_bound(code, 2, dims, 672) == 0
    wide = (ctypes.c_uint64 * 2)(3, 2**27 + 1)
    assert LIBRARY.dz_recommended_block_rows(code, 2, wide) == 0
    assert LIBRARY.dz_encoded_size_bound(code, 2, wide, 1) == 0


def test_fixed_mode_1_on_one_column(context):
    """In tiles of one column (C = 1 or G = 1), mode 1 changes no value, but an encoder told to use mode 1 still writes mode 1 in the directory."""
    rng = np.random.default_rng(6)
    for shape, group_columns in [((5000,), 0), ((5000, 4), 1)]:
        array = generate_conformance.recording(rng, shape, "int16")
        chunk = c_encode(context, array, 1000, 1, group_columns=group_columns)
        assert {entry.mode for entry in ref.parse_directory(chunk, ref.parse_header(chunk))} == {1}, shape


@pytest.mark.parametrize("dtype", ["<i2", "<u4", "<i8"])
def test_misaligned_values(context, dtype):
    """A buffer of values that starts half an element past an aligned address is rejected, and nothing is written to it."""
    array = np.arange(60, dtype=dtype).reshape(20, 3)
    chunk = c_encode(context, array)
    raw = np.zeros(array.nbytes + 16, dtype=np.uint8)
    address = raw.ctypes.data + (-raw.ctypes.data % 8) + array.itemsize // 2
    assert LIBRARY.dz_decode(context, chunk, len(chunk), address, array.nbytes, None) == -102
    assert LIBRARY.dz_decode_rows(context, chunk, len(chunk), 0, 1, address, array.nbytes, None) == -102
    assert not raw.any()
    shape = (ctypes.c_uint64 * 2)(*array.shape)
    out = ctypes.create_string_buffer(len(chunk) + 1000)
    size = ctypes.c_size_t()
    code = ref.code_from_dtype(array.dtype)
    assert LIBRARY.dz_encode(context, address, code, 2, shape, None, out, len(out), ctypes.byref(size)) == -102


@pytest.mark.parametrize("dtype", generate_conformance.DTYPES)
def test_encoder_round_trip(context, dtype):
    """Chunks written by the C encoder are decoded to their input by the reference decoder."""
    rng = np.random.default_rng(sum(map(ord, dtype)))
    cases = [((300, 5), 128), ((1000,), 0), ((77, 384), 0), ((40, 3, 7), 9), ((5, 1), 1), ((3000, 16), 0)]
    frames = 0
    for shape, block_rows in cases:
        for array in (generate_conformance.recording(rng, shape, dtype), generate_conformance.extremes(rng, shape, dtype)):
            for mode in (-1, 0, 1):
                for checksum in (0, 1):
                    chunk = c_encode(context, array, block_rows, mode, checksum=checksum)
                    assert np.array_equal(ref.decode(chunk), array), (shape, mode)
                    for frame in zstd_frames(chunk):
                        # Bit 2 of the Frame_Header_Descriptor is the Content_Checksum_flag.
                        assert (frame[4] >> 2) & 1 == checksum
                        frames += 1
    assert frames > 0


@pytest.mark.parametrize("dtype", generate_conformance.DTYPES)
def test_encoder_round_trip_with_column_groups(context, dtype):
    """
    Chunks of several column groups written by the C encoder are decoded to their input by the
    reference decoder, with the trial of the split and with the rule for every tile.
    """
    rng = np.random.default_rng(sum(map(ord, dtype)) + 1)
    cases = [((300, 16), 128, 8), ((300, 13), 100, 5), ((77, 384), 0, 64), ((40, 3, 7), 9, 4), ((50, 7), 0, 1), ((30, 7), 30, 6)]
    for shape, block_rows, group_columns in cases:
        for array in (generate_conformance.recording(rng, shape, dtype), generate_conformance.recording(rng, shape, dtype, step=400), generate_conformance.extremes(rng, shape, dtype)):
            for mode in (-1, 0, 1):
                for split in (-1, 1):
                    chunk = c_encode(context, array, block_rows, mode, split=split, group_columns=group_columns)
                    assert ref.parse_header(chunk).group_columns == group_columns
                    assert np.array_equal(ref.decode(chunk), array), (shape, group_columns, mode, split)


def test_encoder_follows_section_8_with_column_groups(context):
    """With G set and the other options by default, the C encoder writes the directory that the reference encoder writes."""
    rng = np.random.default_rng(9)
    first_tile_splits = set()
    for shape, group_columns in [((30_000, 384), 64), ((30_000, 384), 16), ((30_000, 384), 1), ((3000, 13), 5)]:
        for step in (40, 400):
            array = generate_conformance.recording(rng, shape, "int16", step=step)
            c_chunk = c_encode(context, array, group_columns=group_columns)
            r_chunk = ref.encode(array, group_columns=group_columns)
            c_header = ref.parse_header(c_chunk)
            assert c_chunk[: c_header.size] == r_chunk[: c_header.size]
            c_entries = ref.parse_directory(c_chunk, c_header)
            r_entries = ref.parse_directory(r_chunk, ref.parse_header(r_chunk))
            assert [e.mode for e in c_entries] == [e.mode for e in r_entries]
            assert [e.split for e in c_entries] == [e.split for e in r_entries]
            assert [e.codings for e in c_entries] == [e.codings for e in r_entries]
            first_tile_splits.add(c_entries[0].split)
    # The trials code the first tile, of G columns, apart from the other tiles.
    assert max(first_tile_splits) > 0, first_tile_splits


def grid(rng, shape, dtype, step=12.02):
    """Noise of a few codes, like the Neuropixels AP band, rescaled by a step that is not an integer and rounded."""
    codes = np.round(rng.normal(0, 3, size=shape))
    return np.round(codes * step).astype(np.int64).astype(dtype)


@pytest.mark.parametrize("c_mode, c_split, r_mode, r_split", [
    (-1, -1, "trial", "trial"),  # the default options
    (-1, 1, "trial", "rule"),  # the rule for every tile, after the trial of the mode on the first tile
])
def test_encoder_follows_section_8(context, c_mode, c_split, r_mode, r_split):
    """With the trial of the mode, the C encoder writes the directory that the reference encoder writes."""
    rng = np.random.default_rng(8)
    splits = set()
    first_tile_splits = set()
    for shape, dtype in [((5000, 384), "int16"), ((3000, 16), "int16"), ((100_000,), "int16"), ((200, 32), "int32"), ((300, 16), "uint64")]:
        array = generate_conformance.recording(rng, shape, dtype)
        noise = rng.integers(-(2**15), 2**15, size=shape).astype(dtype)
        wideband = generate_conformance.recording(rng, shape, dtype, step=400)
        for data in (array, noise, wideband, grid(rng, shape, dtype)):
            c_chunk = c_encode(context, data, mode=c_mode, split=c_split)
            r_chunk = ref.encode(data, mode=r_mode, split=r_split)
            c_header = ref.parse_header(c_chunk)
            r_header = ref.parse_header(r_chunk)
            assert c_chunk[: c_header.size] == r_chunk[: r_header.size]
            c_entries = ref.parse_directory(c_chunk, c_header)
            r_entries = ref.parse_directory(r_chunk, r_header)
            assert [e.mode for e in c_entries] == [e.mode for e in r_entries]
            assert [e.split for e in c_entries] == [e.split for e in r_entries]
            assert [e.codings for e in c_entries] == [e.codings for e in r_entries]
            splits |= {e.split for e in c_entries}
            first_tile_splits.add(c_entries[0].split)
    # The data give several splits, and a split of the first tile, which the trials code apart from the other tiles.
    assert len(splits) > 3, splits
    assert max(first_tile_splits) > 0, first_tile_splits


def test_split_trial_refuses_a_split_that_lengthens_the_first_tile(context):
    """
    On values on a grid, in mode 0, the rule splits the first tile, and the split makes it longer,
    so the trial of section 8 (DZ_SPLIT_TRIAL) encodes the chunk as DZ_SPLIT_NONE does, and
    DZ_SPLIT_RULE, which uses the rule without the trial, gives a longer chunk.
    """
    data = grid(np.random.default_rng(12), (6000, 64), "int16")
    trial = c_encode(context, data, mode=0, split=-1)
    rule = c_encode(context, data, mode=0, split=1)
    assert {e.split for e in ref.parse_directory(trial, ref.parse_header(trial))} == {0}
    assert ref.parse_directory(rule, ref.parse_header(rule))[0].split > 0
    assert len(rule) > len(trial)
    assert trial == c_encode(context, data, mode=0, split=0)


def test_encoder_uses_the_zstd_level(context):
    """Level -5, one of libzstd's fast levels, writes a longer chunk of a recording than level 1."""
    array = generate_conformance.recording(np.random.default_rng(19), (3000, 16), "int16")
    assert len(c_encode(context, array, level=-5)) > len(c_encode(context, array, level=1))


def test_plane_is_stored_when_zstd_does_not_make_it_shorter(context):
    """
    A plane whose zstd frame is as long as the plane is stored (section 8). Planes of 40 to
    380 bytes, of random bytes after a run of k repeated bytes, include planes for which
    libzstd at level 1 writes a frame of exactly the plane's length.
    """
    for n in range(40, 400, 20):
        wide = np.random.default_rng(n).integers(0, 256, n, dtype=np.uint8)
        for k in range(10, 30):
            plane = wide.copy()
            plane[:k] = 7
            # One column of uint8 in mode 0, whose plane is the zigzag of the differences.
            differences = (plane >> 1) ^ (0 - (plane & 1)).astype(np.uint8)
            array = np.cumsum(differences, dtype=np.uint8).reshape(n, 1)
            chunk = c_encode(context, array, mode=0)
            [entry] = ref.parse_directory(chunk, ref.parse_header(chunk))
            assert ref.byte_planes(ref.transform_tile(array, 0))[0] == plane.tobytes()
            if entry.codings[0] == ref.CODING_ZSTD:
                assert entry.lengths[0] < n, (n, k)


def test_encode_rejects_a_decoded_size_above_2_64(context):
    """A shape of 2^62 int32 values, whose decoded size is 2^64 bytes, is one that no chunk can have (condition 5)."""
    shape = (ctypes.c_uint64 * 1)(2**62)
    values = ctypes.create_string_buffer(16)
    out = ctypes.create_string_buffer(256)
    size = ctypes.c_size_t()
    assert LIBRARY.dz_encode(context, values, 0x12, 1, shape, None, out, len(out), ctypes.byref(size)) == -102


def test_recommended_block_rows():
    shapes = [((100_000, 384), 2), ((100_000, 16), 2), ((100_000,), 2), ((1000, 512, 512), 2), ((50, 384), 2), ((10, 2**27), 1), ((10**6, 3), 8)]
    if ctypes.sizeof(ctypes.c_size_t) == 8:
        # A chunk of 1.7 x 10^19 bytes, whose size fits in a 64-bit size_t only.
        shapes.append(((46_723_957_197_556_003, 356), 1))
    for shape, dtype in shapes:
        dims = (ctypes.c_uint64 * len(shape))(*shape)
        code = int(math.log2(dtype))
        assert LIBRARY.dz_recommended_block_rows(code, len(shape), dims) == ref.recommended_block_rows(shape, dtype)


def test_recommended_block_rows_with_column_groups():
    for shape, group_columns in [((30_000, 384), 1), ((30_000, 384), 16), ((30_000, 384), 64), ((30_000, 384), 384), ((2500, 384), 1), ((500_000,), 1)]:
        dims = (ctypes.c_uint64 * len(shape))(*shape)
        assert LIBRARY.dz_recommended_block_rows_groups(1, len(shape), dims, group_columns) == ref.recommended_block_rows(shape, 2, group_columns)
    dims = (ctypes.c_uint64 * 2)(100, 8)
    assert LIBRARY.dz_recommended_block_rows_groups(1, 2, dims, 9) == 0


def test_reference_chunks_decode(context):
    """Chunks written by the reference encoder, with any mode for each tile, are decoded by the C library."""
    rng = np.random.default_rng(3)
    for dtype in generate_conformance.DTYPES:
        array = generate_conformance.extremes(rng, (257, 13), dtype)
        chunk = ref.encode(array, block_rows=50, mode=list(rng.integers(0, 2, size=6)))
        status, decoded = c_decode(context, chunk)
        assert status == 0 and np.array_equal(decoded, array)


def mutations(rng, chunk, count):
    for _ in range(count):
        mutated = bytearray(chunk)
        kind = rng.integers(0, 4)
        if kind == 0:
            position = int(rng.integers(0, len(mutated)))
            mutated[position] ^= 1 << int(rng.integers(0, 8))
        elif kind == 1:
            position = int(rng.integers(0, min(len(mutated), 120)))
            mutated[position] = int(rng.integers(0, 256))
        elif kind == 2:
            mutated = mutated[: int(rng.integers(0, len(mutated)))]
        else:
            position = int(rng.integers(0, len(mutated)))
            mutated[position:position] = bytes(rng.integers(0, 256, size=int(rng.integers(1, 5)), dtype=np.uint8))
        yield bytes(mutated)


def zstd_frames(chunk):
    """The zstd frames of a chunk that the reference accepts, in the order of the directory."""
    header = ref.parse_header(chunk)
    frames = []
    for entry in ref.parse_directory(chunk, header):
        offset = entry.offset + entry.low_length
        for coding, length in zip(entry.codings, entry.lengths):
            if coding == ref.CODING_ZSTD:
                frames.append(chunk[offset : offset + length])
            offset += length
    return frames


def test_differential_with_reference(context):
    """
    On corrupted chunks, the C library and the reference agree on conditions 1 to 10. Where
    the zstd frames are those of the original chunk, they also agree on condition 11 and on
    the decoded values. Where a frame was corrupted, the outcome depends on libzstd, which
    the C library and the zstandard package may take from different versions: libzstd 1.5.5
    and 1.6.0 each accept some corrupted frames that the other rejects, and decode some to
    different bytes without reporting an error.
    """
    rng = np.random.default_rng(11)
    seeds = [e for e in MANIFEST["valid"] if (CONFORMANCE / e["chunk"]).stat().st_size < 20_000]
    checked = 0
    compared = 0
    frames_corrupted = 0
    for entry in seeds:
        chunk = (CONFORMANCE / entry["chunk"]).read_bytes()
        frames = zstd_frames(chunk)
        for mutated in mutations(rng, chunk, 60):
            try:
                expected = ref.decode(mutated)
                expected_status = 0
            except ref.DecodeError as error:
                expected, expected_status = None, -error.condition
            status, decoded = c_decode(context, mutated)
            if expected_status in (0, -11) and zstd_frames(mutated) != frames:
                assert status in (0, -11), (entry["name"], mutated.hex())
                frames_corrupted += 1
            else:
                assert status == expected_status, (entry["name"], mutated.hex())
                if status == 0:
                    assert np.array_equal(decoded, expected)
                    compared += 1
            checked += 1
    assert checked > 5000
    assert compared > 150
    assert frames_corrupted > 500
