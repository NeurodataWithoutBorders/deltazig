"""Write the test files of SPEC.md section 10 to conformance/.

Usage: python generate_conformance.py [output directory]

The valid files are written with the reference encoder. The invalid files are
valid files with bytes changed, zstd frames built by hand, or headers built by
hand. In each one, the condition of SPEC.md section 7 that it is labeled with
holds, and no earlier condition. Some files test the order of the conditions,
and their descriptions name the later conditions that also hold. A header
built by hand is followed by a directory of zero planes, so that a decoder
that only accepts or rejects chunks fails the file if it does not check the
labeled condition. The exceptions have no directory: elements_2_64 and
decoded_size_2_64, because theirs would take more than 2^34 bytes, and
directory_size_2_64, which tests the size of its directory. The output depends
on the version of libzstd, so the files in conformance/ are the test files,
and this script records how they were made.
"""

import json
import math
import pathlib
import struct
import sys

import numpy as np
import zstandard

import deltazig_reference as ref

SEED = 20261220
DTYPES = ["uint8", "int8", "uint16", "int16", "uint32", "int32", "uint64", "int64"]
LARGE_TILE_SHAPE = (2**20, 128)


def encode(array, **options):
    """The reference encoder, with s = 0 for every tile unless a split is given, for the files that test other features."""
    options.setdefault("split", 0)
    return ref.encode(array, **options)


def recording(rng, shape, dtype, step=40):
    """A random walk shared by all columns plus a random walk of each column, like a recording."""
    rows = shape[0]
    columns = math.prod(shape[1:])
    common = np.cumsum(rng.integers(-step, step + 1, size=(rows, 1)), axis=0)
    own = np.cumsum(rng.integers(-step // 4, step // 4 + 1, size=(rows, columns)), axis=0)
    offsets = rng.integers(-1000, 1000, size=(1, columns))
    return (common + own + offsets).astype(np.dtype(dtype)).reshape(shape)


def extremes(rng, shape, dtype):
    """Values that are mostly the extremes of the type, so that differences overflow."""
    info = np.iinfo(dtype)
    special = np.array([info.min, info.max, 0, 1, info.min + 1, info.max - 1], dtype=object)
    if info.min < 0:
        special = np.append(special, -1)
    picks = rng.integers(0, len(special), size=shape)
    values = special[picks]
    uniform = rng.integers(info.min, info.max, size=shape, dtype=dtype, endpoint=True)
    use_uniform = rng.random(shape) < 0.2
    return np.where(use_uniform, uniform, values.astype(dtype)).astype(dtype)


def large_tile_array():
    """The array of the largest tile: x.flat[k] = k mod 251, as uint8."""
    k = np.arange(math.prod(LARGE_TILE_SHAPE), dtype=np.uint64)
    return (k % 251).astype(np.uint8).reshape(LARGE_TILE_SHAPE)


# zstd frames built by hand (RFC 8878, section 3.1.1), with raw blocks.


def zstd_frame(
    content,
    *,
    single_segment=True,
    window_descriptor=None,
    dictionary_id=b"",
    content_size=None,
    content_size_bytes=None,
    checksum=False,
    reserved_bit=False,
    unused_bit=False,
):
    if content_size is None:
        content_size = len(content)
    if content_size_bytes is None:
        content_size_bytes = 1 if single_segment and content_size < 256 else 4
    size_flag = {0: 0, 1: 0, 2: 1, 4: 2, 8: 3}[content_size_bytes]
    if content_size_bytes == 1:
        assert single_segment
    did_flag = {0: 0, 1: 1, 2: 2, 4: 3}[len(dictionary_id)]
    descriptor = (size_flag << 6) | (single_segment << 5) | (unused_bit << 4) | (reserved_bit << 3) | (checksum << 2) | did_flag
    frame = struct.pack("<I", ref.ZSTD_MAGIC) + bytes([descriptor])
    if not single_segment:
        frame += bytes([window_descriptor])
    frame += dictionary_id
    stored_size = content_size - 256 if content_size_bytes == 2 else content_size
    frame += stored_size.to_bytes(content_size_bytes, "little") if content_size_bytes else b""
    block_max = 2**17
    pieces = [content[i : i + block_max] for i in range(0, len(content), block_max)] or [b""]
    for index, piece in enumerate(pieces):
        last = index == len(pieces) - 1
        frame += (last | (0 << 1) | (len(piece) << 3)).to_bytes(3, "little") + piece
    if checksum:
        frame += content_checksum(content)
    return frame


def content_checksum(content):
    """The 4 bytes of the content checksum of a frame, taken from a frame made by libzstd."""
    return zstandard.ZstdCompressor(write_checksum=True).compress(content)[-4:]


def legacy_v07_frame(content):
    """A frame of zstd version 0.7, before RFC 8878, which libzstd with legacy support decodes."""
    assert len(content) < 256
    n = len(content)
    frame = bytes([0x27, 0xB5, 0x2F, 0xFD, 0x20, n])
    frame += bytes([(1 << 6) | ((n >> 16) & 7), (n >> 8) & 255, n & 255]) + content
    return frame + bytes([0xC0, 0, 0])


def skippable_frame(payload=b"skip"):
    return struct.pack("<II", 0x184D2A50, len(payload)) + payload


class Writer:
    def __init__(self, root):
        self.root = pathlib.Path(root)
        (self.root / "valid").mkdir(parents=True, exist_ok=True)
        (self.root / "invalid").mkdir(parents=True, exist_ok=True)
        self.valid = []
        self.invalid = []
        self.names = set()

    def _claim(self, name):
        assert name not in self.names, name
        self.names.add(name)

    def add_valid(self, name, description, array, chunk, rule=None):
        self._claim(name)
        decoded = ref.decode(chunk)
        assert decoded.dtype == array.dtype.newbyteorder("<") and np.array_equal(decoded, array), name
        (self.root / "valid" / f"{name}.dzig").write_bytes(chunk)
        entry = {"name": name, "description": description, "chunk": f"valid/{name}.dzig"}
        if rule is None:
            # In C order, because np.save writes the transpose of an array in C order in Fortran order.
            np.save(self.root / "valid" / f"{name}.npy", np.ascontiguousarray(array.astype(array.dtype.newbyteorder("<"))))
            entry["array"] = f"valid/{name}.npy"
        else:
            entry["array"] = rule
        self.valid.append(entry)

    def add_invalid(self, name, condition, description, chunk):
        self._claim(name)
        try:
            ref.decode(chunk)
        except ref.DecodeError as error:
            assert error.condition == condition, (name, str(error))
        else:
            raise AssertionError(f"{name} was decoded")
        (self.root / "invalid" / f"{name}.dzig").write_bytes(chunk)
        self.invalid.append(
            {"name": name, "condition": condition, "description": description, "chunk": f"invalid/{name}.dzig"}
        )

    def write_manifest(self):
        manifest = {
            "format_version": f"{ref.VERSION_MAJOR}.{ref.VERSION_MINOR}",
            "made_with": {"libzstd": ".".join(map(str, zstandard.ZSTD_VERSION)), "numpy": np.__version__},
            "valid": self.valid,
            "invalid": self.invalid,
        }
        text = json.dumps(manifest, indent=1) + "\n"
        (self.root / "manifest.json").write_text(text)


def coder_with(overrides, checksum=False):
    """A plane coder that codes plane number p (counting over all tiles) with overrides[p](plane)."""
    count = [0]

    def code_plane(plane):
        p = count[0]
        count[0] += 1
        if p in overrides:
            return overrides[p](plane)
        return ref.recommended_plane_coding(plane, checksum=checksum)

    return code_plane


def patch(chunk, offset, fmt, value):
    chunk = bytearray(chunk)
    struct.pack_into(fmt, chunk, offset, value)
    return bytes(chunk)


def header_only(dtype_code, shape, block_rows, group_columns, *, delta_axis=0, haar_axes=None):
    """A header of the given fields. haar_axes is the bit mask, by default every axis but delta_axis."""
    ndim = len(shape)
    if haar_axes is None:
        haar_axes = sum(1 << axis for axis in range(min(ndim, 32)) if axis != delta_axis)
    chunk = ref.MAGIC + bytes([ref.VERSION_MAJOR, ref.VERSION_MINOR, dtype_code, ndim, delta_axis, 0, 0, 0])
    chunk += struct.pack("<3I", block_rows, group_columns, haar_axes)
    return chunk + struct.pack(f"<{len(shape)}Q", *shape)


def zero_directory(nbytes, tiles):
    """A directory of tiles in mode 0 whose planes are coded as zero, for elements of nbytes bytes."""
    return (bytes([0]) + struct.pack("<BI", ref.CODING_ZERO, 0) * nbytes) * tiles


def valid_files(w, rng):
    for dtype in DTYPES:
        array = recording(rng, (300, 5), dtype)
        for mode in ref.MODES:
            chunk = encode(array, block_rows=128, mode=mode)
            w.add_valid(f"{dtype}_mode{mode}", f"{dtype}, mode {mode}, 300 rows of 5 columns in tiles of 128, 128 and 44 rows", array, chunk)
        array = extremes(rng, (200, 7), dtype)
        for mode in ref.MODES:
            chunk = encode(array, block_rows=64, mode=mode)
            w.add_valid(f"{dtype}_extremes_mode{mode}", f"{dtype}, mode {mode}, mostly the extreme values of the type", array, chunk)

    for columns in list(range(1, 34)) + [383, 384, 385]:
        array = recording(rng, (150, columns), "int16")
        chunk = encode(array, block_rows=100, mode=1)
        w.add_valid(f"int16_columns{columns}_mode1", f"int16, mode 1, {columns} columns", array, chunk)
    array = recording(rng, (150, 384), "int16")
    w.add_valid("int16_columns384_mode0", "int16, mode 0, 384 columns", array, encode(array, block_rows=100, mode=0))

    array = recording(rng, (1000,), "int16")
    for mode in ref.MODES:
        w.add_valid(f"int16_1d_mode{mode}", f"a 1-dimensional chunk, mode {mode}", array, encode(array, block_rows=300, mode=mode))
    array = recording(rng, (120, 4, 6), "int16")
    w.add_valid("int16_3d_mode1", "a 3-dimensional chunk of shape (120, 4, 6), mode 1, so a row has 24 columns and two Haar axes", array, encode(array, block_rows=50, mode=1))

    array = recording(rng, (50, 8), "int16")
    w.add_valid("block_rows_above_n0", "B = 1000, greater than n0 = 50", array, encode(array, block_rows=1000, mode=1))
    w.add_valid("block_rows_1", "B = 1, so every row is a tile and is stored without a time difference", array, encode(array, block_rows=1, mode=1))
    w.add_valid("one_element", "a chunk of one element", np.array([-12345], dtype="int16"), ref.encode(np.array([-12345], dtype="int16")))

    array = recording(rng, (300, 16), "int16")
    w.add_valid("mixed_modes", "tiles in modes 0, 1 and 0", array, encode(array, block_rows=100, mode=[0, 1, 0]))
    w.add_valid("recommended_settings", "B, the mode and the split chosen as section 8 recommends", array, ref.encode(array))

    array = recording(rng, (300, 16), "int32", step=8)
    chunk = encode(array, block_rows=100, mode=1)
    entry = ref.parse_directory(chunk, ref.parse_header(chunk))[0]
    assert entry.codings == [ref.CODING_ZSTD, ref.CODING_ZSTD, ref.CODING_ZERO, ref.CODING_ZERO], entry.codings
    w.add_valid("zstd_and_zero_planes", "int32 with small differences, so planes 2 and 3 are zero planes", array, chunk)

    array = recording(rng, (300, 16), "int16")
    stored = coder_with({p: (lambda plane: (ref.CODING_STORED, plane)) for p in range(6)})
    w.add_valid("stored_planes", "every plane stored, though zstd would make most of them shorter", array, encode(array, block_rows=100, mode=1, code_plane=stored))
    noise = rng.integers(-(2**15), 2**15, size=(300, 16), dtype="int16")
    chunk = encode(noise, block_rows=100, mode=0)
    entry = ref.parse_directory(chunk, ref.parse_header(chunk))[0]
    assert ref.CODING_STORED in entry.codings, entry.codings
    w.add_valid("stored_by_recommendation", "uniform noise, whose planes zstd does not make shorter", noise, chunk)
    w.add_valid("zstd_checksum", "zstd frames with content checksums", array, encode(array, block_rows=100, mode=1, code_plane=coder_with({}, checksum=True)))
    constant = np.full((300, 16), 7, dtype="int16")
    w.add_valid("constant", "a constant array, whose high planes are zero planes and whose later tiles are all zero", constant, encode(constant, block_rows=100, mode=1))

    small = recording(rng, (10, 3), "int16")  # planes of 30 bytes
    frames = {
        "zstd_raw_single_segment": dict(),
        "zstd_raw_checksum": dict(checksum=True),
        "zstd_raw_content_size_8_bytes": dict(content_size_bytes=8),
        "zstd_raw_window_2_27": dict(single_segment=False, window_descriptor=17 << 3),
        "zstd_raw_window_2_10": dict(single_segment=False, window_descriptor=0),
        "zstd_raw_dictionary_id_0": dict(dictionary_id=b"\x00\x00\x00\x00"),
    }
    descriptions = {
        "zstd_raw_single_segment": "zstd frames built by hand, with raw blocks and one byte of content size",
        "zstd_raw_checksum": "zstd frames built by hand, with content checksums",
        "zstd_raw_content_size_8_bytes": "zstd frames whose content size takes 8 bytes",
        "zstd_raw_window_2_27": "zstd frames with a window descriptor of exactly 2^27 bytes",
        "zstd_raw_window_2_10": "zstd frames with a window descriptor of 2^10 bytes",
        "zstd_raw_dictionary_id_0": "zstd frames that carry a Dictionary_ID of 0 in 4 bytes",
    }
    for name, options in frames.items():
        coder = lambda plane, options=options: (ref.CODING_ZSTD, zstd_frame(plane, **options))
        chunk = encode(small, block_rows=10, mode=1, code_plane=coder)
        w.add_valid(name, descriptions[name], small, chunk)
    two_byte = recording(rng, (100, 4), "int16")  # planes of 400 bytes
    coder = lambda plane: (ref.CODING_ZSTD, zstd_frame(plane, content_size_bytes=2))
    w.add_valid("zstd_raw_content_size_2_bytes", "zstd frames whose content size takes 2 bytes, stored as the size minus 256", two_byte, encode(two_byte, block_rows=100, mode=0, code_plane=coder))

    large = large_tile_array()
    rule = {"rule": "index_mod_251", "dtype": "uint8", "shape": list(LARGE_TILE_SHAPE)}
    chunk = encode(large, block_rows=LARGE_TILE_SHAPE[0], mode=1)
    w.add_valid("tile_2_27", "one tile of exactly 2^27 elements, mode 1", large, chunk, rule=rule)

    # The arrays below are not drawn from rng, so that the files above do not change.
    coder = lambda plane: (ref.CODING_ZSTD, zstd_frame(plane, unused_bit=True))
    w.add_valid("zstd_raw_unused_bit", "zstd frames whose Unused_Bit is set, which RFC 8878 (section 3.1.1.1.1.3) says a decoder does not interpret", small, encode(small, block_rows=10, mode=1, code_plane=coder))
    many = (np.arange(6 * 3, dtype=np.int16) * 37 % 101 - 50).reshape((6,) + (1,) * 30 + (3,))
    w.add_valid("ndim_32", "a chunk of 32 dimensions, the most that section 6.1 allows, of shape (6, 1, ..., 1, 3)", many, encode(many, block_rows=4, mode=1))
    split_files(w, np.random.default_rng(SEED + 1))
    axes_files(w, np.random.default_rng(SEED + 2))


def mode_1_without_haar_axes(array, block_rows):
    """A chunk in mode 1 with delta_axis 0 and no Haar axis, which section 7 allows.

    Mode 1 then changes no value, so this is the chunk of mode 0 with another haar_axes field and other transform bytes.
    The reference encoder writes such a chunk only for an array of one dimension.
    """
    chunk = bytearray(encode(array, block_rows=block_rows, mode=0))
    header = ref.parse_header(bytes(chunk))
    chunk[20:24] = bytes(4)
    entry_size = 1 + 5 * array.dtype.itemsize
    tiles = -(-array.shape[0] // header.block_rows)
    for t in range(tiles):
        chunk[header.size + t * entry_size] |= 1
    return bytes(chunk)


def axes_files(w, rng):
    """Valid files of the difference axis and the Haar axes (sections 2 and 5.1), from a generator of their own."""

    def add(name, description, array, **options):
        w.add_valid(f"axes_{name}", description, array, encode(array, **options))

    ephys = recording(rng, (300, 13), "int16")
    for mode in ref.MODES:
        chunk = encode(ephys, block_rows=100, mode=mode)
        transposed = encode(ephys.T, block_rows=100, mode=mode, delta_axis=1)
        size = ref.parse_header(chunk).size
        assert chunk[size:] == transposed[size:], "the directory or the payload depends on the order of the axes"
        w.add_valid(f"axes_channels_time_mode{mode}", f"shape (13, 300), (channels, time), delta_axis 1, haar_axes [0], mode {mode}", ephys.T, transposed)

    # The arrays of the next files are recordings whose time axis is moved to its place in the chunk.
    def field(shape, delta_axis, dtype="int16"):
        others = tuple(n for axis, n in enumerate(shape) if axis != delta_axis)
        return np.moveaxis(recording(rng, (shape[delta_axis],) + others, dtype), 0, delta_axis)

    array = field((7, 10, 90), 2)
    for mode in ref.MODES:
        add(f"latitude_longitude_time_mode{mode}", f"shape (7, 10, 90), delta_axis 2, haar_axes [0, 1], mode {mode}", array, block_rows=40, mode=mode, delta_axis=2)
    array = field((60, 5, 9), 0)
    add("time_y_x", "shape (60, 5, 9), delta_axis 0, haar_axes [1, 2], whose lengths take 3 and 4 levels", array, block_rows=25, mode=1)
    add("haar_y", "shape (60, 5, 9), delta_axis 0, haar_axes [1] only", array, block_rows=25, mode=1, haar_axes=[1])
    add("haar_x", "shape (60, 5, 9), delta_axis 0, haar_axes [2] only", array, block_rows=25, mode=1, haar_axes=[2])
    w.add_valid("axes_haar_none", "shape (60, 5, 9), delta_axis 0 and no Haar axis, so mode 1 changes no value", array, mode_1_without_haar_axes(array, block_rows=25))
    array = field((6, 40, 11), 1)
    add("delta_middle", "shape (6, 40, 11), delta_axis 1, haar_axes [0, 2], tiles in modes 1 and 0", array, block_rows=20, mode=[1, 0], delta_axis=1)
    array = field((30, 3, 6, 5), 0)
    add("time_z_y_x", "shape (30, 3, 6, 5), delta_axis 0, haar_axes [1, 2, 3]", array, block_rows=16, mode=1)
    add("haar_z_x", "shape (30, 3, 6, 5), delta_axis 0, haar_axes [1, 3], so axis 2 lies between two Haar axes", array, block_rows=16, mode=1, haar_axes=[1, 3])
    array = field((20, 2, 3, 2, 3), 0)
    add("haar_middle_pair", "shape (20, 2, 3, 2, 3), delta_axis 0, haar_axes [2, 3], with an axis before and after them", array, block_rows=20, mode=1, haar_axes=[2, 3])
    array = field((5, 1, 8), 1)
    add("one_row", "shape (5, 1, 8), delta_axis 1, so the chunk has one row", array, block_rows=1, mode=1, delta_axis=1)
    array = field((9, 1, 1), 0)
    add("one_column", "shape (9, 1, 1), whose Haar axes have one element each", array, block_rows=4, mode=1)

    image = np.cumsum(recording(rng, (21, 34), "int16", step=8), axis=1, dtype=np.int16)
    for mode in ref.MODES:
        add(f"no_delta_image_mode{mode}", f"an image of shape (21, 34) with no difference axis, haar_axes [0, 1], mode {mode}", image, mode=mode, delta_axis=None)
    add("no_delta_block_rows_5", "an image of shape (21, 34) with no difference axis and B = 5, so its one tile holds its one row", image, block_rows=5, mode=1, delta_axis=None)
    add("no_delta_1d", "a 1-dimensional chunk of 77 values with no difference axis, haar_axes [0]", ephys[:77, 0], mode=1, delta_axis=None)
    add("no_delta_movie", "shape (6, 12, 7) with no difference axis, haar_axes [1, 2]", field((6, 12, 7), 0), mode=1, delta_axis=None, haar_axes=[1, 2])

    for dtype in DTYPES:
        array = extremes(rng, (6, 7, 25), dtype)
        add(f"{dtype}_extremes", f"{dtype}, shape (6, 7, 25), delta_axis 2, haar_axes [0, 1], mostly the extreme values of the type", array, block_rows=10, mode=1, delta_axis=2)
    array = field((3,) + (1,) * 29 + (2, 8), 31)
    add("ndim_32_delta_31", "a chunk of 32 dimensions, of shape (3, 1, ..., 1, 2, 8), delta_axis 31", array, block_rows=8, mode=1, delta_axis=31)
    array = field((8, 3) + (1,) * 29 + (4,), 0)
    add("ndim_32_haar_31", "a chunk of 32 dimensions, of shape (8, 3, 1, ..., 1, 4), delta_axis 0 and haar_axes [31]", array, block_rows=8, mode=1, haar_axes=[31])
    array = field((12, 16, 200), 2)
    w.add_valid("axes_recommended_settings", "shape (12, 16, 200), delta_axis 2, B, the mode and the split chosen as section 8 recommends", array, ref.encode(array, delta_axis=2))
    array = field((5, 40, 7), 1)
    add("delta_middle_tile_40_rows", "shape (5, 40, 7), delta_axis 1 and B = 40, so one tile of 40 rows, each of 5 runs of 7 values", array, block_rows=40, mode=1, delta_axis=1)
    array = field((3, 2) + (1,) * 29 + (8,), 0)
    add("ndim_32_no_delta", "a chunk of 32 dimensions, of shape (3, 2, 1, ..., 1, 8), with no difference axis and every axis a Haar axis", array, mode=1, delta_axis=None)


def split_files(w, rng):
    """Valid files of the split (section 5, step 4), from a generator of their own, so that the files above do not change."""
    for dtype in DTYPES:
        array = recording(rng, (37, 5), dtype, step=400)  # 185 values, not a multiple of 8
        for s in range(1, 8):
            chunk = encode(array, block_rows=37, mode=s % 2, split=s)
            w.add_valid(f"{dtype}_split{s}", f"{dtype}, split {s}, mode {s % 2}, one tile of 185 values", array, chunk)
    array = recording(rng, (300, 16), "int16", step=400)
    w.add_valid("mixed_splits", "tiles with splits 0, 3 and 7, in modes 1, 0 and 1", array, encode(array, block_rows=100, mode=[1, 0, 1], split=[0, 3, 7]))
    chunk = ref.encode(array, block_rows=100)
    assert {entry.split for entry in ref.parse_directory(chunk, ref.parse_header(chunk))} - {0}, "the rule chose no split"
    w.add_valid("recommended_split", "B, the mode and the split chosen as section 8 recommends, for differences of a few hundred", array, chunk)

    wide = recording(rng, (300, 16), "int32", step=400)
    chunk = encode(wide, block_rows=100, mode=0, split=5)
    entry = ref.parse_directory(chunk, ref.parse_header(chunk))[0]
    assert entry.codings[2:] == [ref.CODING_ZERO, ref.CODING_ZERO], entry.codings
    w.add_valid("split_zero_planes", "int32, split 5, whose planes 2 and 3 are zero planes", wide, chunk)
    stored = coder_with({p: (lambda plane: (ref.CODING_STORED, plane)) for p in range(6)})
    w.add_valid("split_stored_planes", "int16, split 4, every plane stored", array, encode(array, block_rows=100, mode=1, split=4, code_plane=stored))

    def high_bits_set(plane):
        """Plane 1 of an int16 tile with split 3, stored with its 3 high bits set, which the decoder discards."""
        assert not any(byte & 0xE0 for byte in plane)
        return ref.CODING_STORED, bytes(byte | 0xE0 for byte in plane)

    coder = coder_with({1: high_bits_set, 3: high_bits_set, 5: high_bits_set})
    w.add_valid("split_discarded_bits_set", "int16, split 3, with the 3 high bits of every high part set in a stored plane 1, which the shift discards", array, encode(array, block_rows=100, mode=0, split=3, code_plane=coder))

    odd = recording(rng, (37, 5), "int16", step=400)
    chunk = bytearray(encode(odd, block_rows=37, mode=0, split=3))  # 555 bits of low bits, in 70 bytes
    entry = ref.parse_directory(bytes(chunk), ref.parse_header(bytes(chunk)))[0]
    assert entry.low_length == 70 and chunk[entry.offset + 69] >> 3 == 0
    chunk[entry.offset + 69] |= 0b1111_1000
    w.add_valid("split_unused_bits_set", "int16, split 3, 185 values, with the 5 unused bits of the last byte of the low bits set", odd, bytes(chunk))


def invalid_files(w, rng):
    array = recording(rng, (300, 16), "int16")
    base = encode(array, block_rows=100, mode=1)
    header = ref.parse_header(base)
    entries = ref.parse_directory(base, header)
    entry_size = 1 + 5 * 2
    directory_end = header.size + 3 * entry_size

    # Condition 1.
    w.add_invalid("empty", 1, "a chunk of 0 bytes", b"")
    w.add_invalid("length_23", 1, "the first 23 bytes of a valid chunk", base[:23])
    w.add_invalid("length_23_bad_magic", 1, "the first 23 bytes of a valid chunk with the magic DZIH, which condition 2 also rejects", b"DZIH" + base[4:23])

    # Condition 2.
    w.add_invalid("bad_magic", 2, "the magic is DZIH", b"DZIH" + base[4:])
    w.add_invalid("version_1_0", 2, "version 1.0", base[:4] + bytes([1, 0]) + base[6:])
    w.add_invalid("version_0_0", 2, "version 0.0", base[:4] + bytes([0, 0]) + base[6:])
    w.add_invalid("version_0_2", 2, "version 0.2", base[:4] + bytes([0, 2]) + base[6:])
    w.add_invalid("magic_short_chunk", 2, "24 bytes with a bad magic and ndim 2, so the header is also incomplete", b"XXXX" + base[4:24])
    w.add_invalid("bad_magic_and_dtype", 2, "the magic is DZIH and dtype is 0x04, which condition 3 also rejects", b"DZIH" + base[4:6] + bytes([0x04]) + base[7:])

    # Condition 3.
    for code in (0x04, 0x08, 0x20, 0x80, 0x14):
        w.add_invalid(f"dtype_0x{code:02x}", 3, f"dtype 0x{code:02x}", base[:6] + bytes([code]) + base[7:])
    w.add_invalid("reserved_set", 3, "byte 9, the first of the reserved field, is 1", patch(base, 9, "<B", 1))
    w.add_invalid("reserved_high_bit", 3, "bit 7 of byte 11, the last of the reserved field, is set", patch(base, 11, "<B", 0x80))
    w.add_invalid("delta_axis_ndim", 3, "delta_axis is 2 with ndim 2, and haar_axes is [1]", patch(base, 8, "<B", 2))
    w.add_invalid("delta_axis_254", 3, "delta_axis is 254", patch(base, 8, "<B", 254))
    w.add_invalid("haar_axes_ndim", 3, "haar_axes has bits 1 and 2 with ndim 2", patch(base, 20, "<I", 0b110))
    w.add_invalid("haar_axes_bit_31", 3, "haar_axes has bits 1 and 31 with ndim 2", patch(base, 20, "<I", 2**31 + 0b10))
    w.add_invalid("haar_axes_delta_axis", 3, "haar_axes has bits 0 and 1, and delta_axis is 0", patch(base, 20, "<I", 0b11))
    w.add_invalid("haar_axes_delta_axis_1", 3, "delta_axis is 1, and haar_axes is [1]", patch(base, 8, "<B", 1))
    w.add_invalid("haar_axes_ndim_no_delta", 3, "delta_axis is 255, and haar_axes has bit 2 with ndim 2", patch(patch(base, 8, "<B", 255), 20, "<I", 0b110))
    w.add_invalid("ndim_0", 3, "ndim is 0", base[:7] + bytes([0]) + base[8:])
    w.add_invalid("ndim_33", 3, "ndim is 33, with a directory of one tile", header_only(0x11, (10,) + (1,) * 32, 10, 1) + zero_directory(2, 1))
    w.add_invalid("block_rows_0", 3, "B is 0", patch(base, 12, "<I", 0))
    w.add_invalid("block_rows_0_short", 3, "B is 0 in a chunk of 24 bytes, so the header is also incomplete", patch(base[:24], 12, "<I", 0))

    # Condition 4.
    w.add_invalid("header_24_ndim_2", 4, "24 bytes with ndim 2", base[:24])
    w.add_invalid("header_truncated", 4, "a header of ndim 2 cut to 39 bytes", base[:39])

    # Condition 5.
    w.add_invalid("dimension_0", 5, "the shape is (300, 0), with a directory of three tiles", header_only(0x11, (300, 0), 100, 0) + zero_directory(2, 3))
    w.add_invalid("dimension_0_first", 5, "the shape is (0, 16), of no tiles, so the directory is empty", header_only(0x11, (0, 16), 100, 16))
    w.add_invalid("elements_2_64", 5, "the shape is (2^32, 2^32), of 2^64 elements, with G = 1 and no directory, which conditions 6 and 7 also reject", header_only(0x00, (2**32, 2**32), 1, 1))
    w.add_invalid("decoded_size_2_64", 5, "int32 of shape (2^62,), whose decoded size is 2^64 bytes, with no directory, which condition 7 also rejects", header_only(0x12, (2**62,), 1, 1))

    # Condition 6.
    w.add_invalid("group_columns_above_c", 6, "G = 17 with C = 16", patch(base, 16, "<I", 17))
    w.add_invalid("group_columns_below_c", 6, "G = 8 with C = 16", patch(base, 16, "<I", 8))
    w.add_invalid("group_columns_0", 6, "G = 0", patch(base, 16, "<I", 0))
    w.add_invalid("tile_2_27_plus_1_rows", 6, "shape (2^27 + 1,) and B = 2^27 + 1, with a directory of one tile", header_only(0x00, (2**27 + 1,), 2**27 + 1, 1) + zero_directory(1, 1))
    w.add_invalid("tile_2_27_plus_2_columns", 6, "shape (2, 2^26 + 1) and B = 2, a tile of 2^27 + 2 elements, with a directory of one tile", header_only(0x00, (2, 2**26 + 1), 2, 2**26 + 1) + zero_directory(1, 1))
    w.add_invalid("row_above_2_27", 6, "a row of 2^27 + 1 elements, with a directory of one tile", header_only(0x00, (1, 2**27 + 1), 1, 2**27 + 1) + zero_directory(1, 1))

    w.add_invalid("group_columns_of_axis_0", 6, "shape (4, 6, 50), delta_axis 2 and G = 300, the number of columns with delta_axis 0, where C = 24, with a directory of one tile", header_only(0x00, (4, 6, 50), 50, 300, delta_axis=2) + zero_directory(1, 1))
    w.add_invalid("no_delta_group_columns", 6, "shape (300, 16), delta_axis 255 and G = 16, where C = 4800, with a directory of one tile", header_only(0x00, (300, 16), 300, 16, delta_axis=255) + zero_directory(1, 1))
    w.add_invalid("no_delta_above_2_27", 6, "shape (2, 2^26 + 1) and delta_axis 255, a row of 2^27 + 2 elements, with a directory of one tile", header_only(0x00, (2, 2**26 + 1), 1, 2**27 + 2, delta_axis=255) + zero_directory(1, 1))
    w.add_invalid("delta_axis_1_tile_above_2_27", 6, "shape (2^26 + 1, 2), delta_axis 1 and B = 2, a tile of 2^27 + 2 elements, with a directory of one tile", header_only(0x00, (2**26 + 1, 2), 2, 2**26 + 1, delta_axis=1) + zero_directory(1, 1))
    w.add_invalid("delta_axis_1_rows_above_axis_0", 6, "shape (1, 4, 2^26), delta_axis 1 and B = 4, a tile of 4 rows of 2^26 elements, more rows than the length of axis 0, with a directory of one tile", header_only(0x00, (1, 4, 2**26), 4, 2**26, delta_axis=1) + zero_directory(1, 1))

    # Condition 7.
    w.add_invalid("directory_tiles_of_axis_0", 7, "shape (2, 6), delta_axis 1 and B = 1, so 6 tiles, with a directory of 2 tiles, the number with delta_axis 0", header_only(0x00, (2, 6), 1, 2, delta_axis=1) + zero_directory(1, 2))
    w.add_invalid("directory_truncated", 7, "a chunk cut in the middle of its directory", base[: header.size + entry_size + 3])
    w.add_invalid("directory_missing", 7, "a chunk that ends after its header", base[: header.size])
    w.add_invalid("directory_size_2_64", 7, "uint8 of shape (2^61,) with B = 1, whose directory takes 6 x 2^61 bytes", header_only(0x00, (2**61,), 1, 1))

    # Condition 8. The directory entry of tile t starts at header.size + t * entry_size.
    def entry_offset(t, plane=None):
        start = header.size + t * entry_size
        return start if plane is None else start + 1 + 5 * plane

    w.add_invalid("mode_2", 8, "tile 1 has mode 2, which is reserved", patch(base, entry_offset(1), "<B", 2))
    w.add_invalid("mode_255", 8, "tile 2 has the transform byte 255", patch(base, entry_offset(2), "<B", 255))
    assert [entry.split for entry in entries] == [0, 0, 0]
    w.add_invalid("transform_bit_5", 8, "tile 1 has the transform byte 0x21: mode 1, split 0 and bit 5 set", patch(base, entry_offset(1), "<B", 0x21))
    w.add_invalid("transform_bit_7", 8, "tile 1 has the transform byte 0x81: mode 1, split 0 and bit 7 set", patch(base, entry_offset(1), "<B", 0x81))
    w.add_invalid("mode_3_split_7", 8, "tile 0 has the transform byte 0x1F: mode 3, which is reserved, and split 7", patch(base, entry_offset(0), "<B", 0x1F))
    w.add_invalid("coding_3", 8, "plane 1 of tile 0 has coding 3", patch(base, entry_offset(0, 1), "<B", 3))
    later = patch(base, entry_offset(0, 0), "<B", ref.CODING_STORED)  # tile 0 now breaks condition 9
    w.add_invalid("coding_unknown_after_bad_length", 8, "plane 1 of tile 2 has coding 9, and tile 0 has a stored plane of the wrong length, which condition 8 precedes", patch(later, entry_offset(2, 1), "<B", 9))

    # Condition 9.
    w.add_invalid("stored_length_wrong", 9, "plane 0 of tile 0 is labeled stored, with the length of its zstd frame", later)
    zero_plane = recording(rng, (300, 16), "int32", step=8)
    zero_chunk = encode(zero_plane, block_rows=100, mode=1)
    zero_header = ref.parse_header(zero_chunk)
    zero_entry = zero_header.size + 1 + 5 * 3
    extended = zero_chunk + b"\x00"
    w.add_invalid("zero_plane_length_1", 9, "plane 3 of tile 0 is a zero plane of length 1, and the payload has 1 more byte", patch(extended, zero_entry + 1, "<I", 1))
    stored_coder = coder_with({p: (lambda plane: (ref.CODING_STORED, plane)) for p in range(6)})
    stored = encode(array, block_rows=100, mode=1, code_plane=stored_coder)
    w.add_invalid("stored_length_short", 9, "stored plane 0 of tile 2 has length R x Ct - 1, and the payload is 1 byte shorter", patch(stored[:-1], entry_offset(2, 0) + 1, "<I", 1599))
    w.add_invalid("stored_length_short_payload_unchanged", 9, "stored plane 0 of tile 2 has length R x Ct - 1 and the payload is unchanged, so the plane lengths also do not add up to the payload (condition 10)", patch(stored, entry_offset(2, 0) + 1, "<I", 1599))

    # Condition 10.
    w.add_invalid("payload_extra_byte", 10, "one byte after the last plane", base + b"\x00")
    w.add_invalid("payload_short", 10, "the last byte of the payload is missing", base[:-1])
    w.add_invalid("payload_empty", 10, "the payload is missing", base[:directory_end])
    w.add_invalid("split_without_low_bits", 10, "tile 1 has split 3 in its transform byte, and the payload holds no low bits for it, so it is 600 bytes short", patch(base, entry_offset(1), "<B", 1 + 4 * 3))
    with_low = encode(array, block_rows=100, mode=1, split=[0, 2, 0])
    w.add_invalid("low_bits_without_split", 10, "tile 1 was encoded with split 2 and its transform byte has split 0, so 400 bytes of low bits are left over", patch(with_low, entry_offset(1), "<B", 1))
    w.add_invalid("split_low_bits_short", 10, "tile 1 has split 2, and the last byte of the payload is missing", with_low[:-1])

    # Condition 11. Plane 1 of tile 0 is replaced by other data, and its length in the directory is set to match.
    small = recording(rng, (10, 3), "int16")  # planes of 30 bytes

    def bad_plane(name, description, make_data, plane_number=1, tile_rows=10):
        coder = coder_with({plane_number: lambda plane: (ref.CODING_ZSTD, make_data(plane))})
        w.add_invalid(name, 11, description, encode(small, block_rows=tile_rows, mode=1, code_plane=coder))

    level1 = lambda plane, **kw: zstandard.ZstdCompressor(level=1, **kw).compress(plane)
    bad_plane("zstd_empty", "a zstd plane of length 0", lambda plane: b"")
    bad_plane("zstd_not_a_frame", "a zstd plane that holds the plane itself", lambda plane: plane)
    bad_plane("zstd_two_frames", "two zstd frames, each of the whole plane", lambda plane: level1(plane) + level1(plane))
    bad_plane("zstd_skippable_after", "a frame followed by a skippable frame", lambda plane: level1(plane) + skippable_frame())
    bad_plane("zstd_skippable_before", "a skippable frame followed by a frame", lambda plane: skippable_frame() + level1(plane))
    bad_plane("zstd_trailing_byte", "a frame followed by one byte", lambda plane: level1(plane) + b"\x00")
    bad_plane("zstd_legacy_v07", "a frame of zstd version 0.7, which libzstd with legacy support decodes", legacy_v07_frame)
    bad_plane("zstd_no_content_size", "a frame that does not declare its content size", lambda plane: level1(plane, write_content_size=False))
    bad_plane("zstd_content_size_wrong", "a frame that declares and holds 31 bytes for a plane of 30", lambda plane: zstd_frame(plane + b"\x00"))
    bad_plane("zstd_content_size_short", "a frame that declares 30 bytes and holds 29", lambda plane: zstd_frame(plane[:29], content_size=30))
    bad_plane("zstd_dictionary_id_1", "a frame with Dictionary_ID 1", lambda plane: zstd_frame(plane, dictionary_id=b"\x01"))
    bad_plane("zstd_dictionary_id_high", "a frame with Dictionary_ID 2^31 in 4 bytes", lambda plane: zstd_frame(plane, dictionary_id=struct.pack("<I", 2**31)))
    bad_plane("zstd_window_2_28", "a frame with a window of 2^28 bytes", lambda plane: zstd_frame(plane, single_segment=False, window_descriptor=18 << 3))
    bad_plane("zstd_window_above_2_27", "a frame with a window of 2^27 + 2^24 bytes", lambda plane: zstd_frame(plane, single_segment=False, window_descriptor=(17 << 3) | 1))
    bad_plane("zstd_reserved_bit", "a frame whose reserved bit is set", lambda plane: zstd_frame(plane, reserved_bit=True))
    bad_plane("zstd_bad_checksum", "a frame whose content checksum does not match", lambda plane: zstd_frame(plane, checksum=True)[:-1] + bytes([zstd_frame(plane, checksum=True)[-1] ^ 1]))
    bad_plane("zstd_truncated", "a frame without its last byte", lambda plane: zstd_frame(plane)[:-1])
    bad_plane("zstd_reserved_block_type", "a frame with a block of the reserved type 3", lambda plane: zstd_frame(plane)[:6] + bytes([zstd_frame(plane)[6] | 0b110]) + zstd_frame(plane)[7:])
    bad_plane("zstd_last_tile", "tiles of 5 rows, with a zstd plane of length 0 in plane 1 of the last tile only", lambda plane: b"", plane_number=3, tile_rows=5)

    noisy = recording(rng, (1000, 16), "int16", step=8)
    good = zstandard.ZstdCompressor(level=1).compress(byte_plane_of(noisy))
    assert len(good) < 16000
    # The first block's literals are relabeled as Treeless, which RFC 8878 (section
    # 3.1.1.3.1.1) allows only after a block that defined a Huffman table.
    corrupt = bytearray(good)
    block = zstandard.frame_header_size(good)
    assert (corrupt[block] >> 1) & 0b11 == 2 and corrupt[block + 3] & 0b11 == 2
    corrupt[block + 3] |= 0b11
    coder = coder_with({0: lambda plane: (ref.CODING_ZSTD, bytes(corrupt))})
    w.add_invalid("zstd_treeless_first_block", 11, "a frame whose first block has Treeless literals, with no earlier Huffman table", encode(noisy, block_rows=1000, mode=0, code_plane=coder))

    # Sums and products that a decoder computing in 32 bits would get wrong (section 7).
    zstd_planes = [(t, k) for t, entry in enumerate(entries) for k, coding in enumerate(entry.codings) if coding == ref.CODING_ZSTD]
    (ta, ka), (tb, kb) = zstd_planes[:2]
    pair = entries[ta].lengths[ka] + entries[tb].lengths[kb]
    wrapped = patch(patch(base, entry_offset(ta, ka) + 1, "<I", 2**32 - 1), entry_offset(tb, kb) + 1, "<I", pair + 1)
    w.add_invalid("plane_lengths_wrap_2_32", 10, "two zstd planes have lengths 2^32 - 1 and the sum of their lengths plus 1, so the plane lengths add up to the payload length plus 2^32", wrapped)
    w.add_invalid("columns_2_32_plus_16", 6, "uint8 of shape (1, 2^32 + 16) with G = 16, which equals C modulo 2^32, and a directory of one tile, which is valid for C = 16", header_only(0x00, (1, 2**32 + 16), 1, 16) + zero_directory(1, 1))

    # A decoder checks the whole directory and the payload length before it decodes any zstd frame.
    first_plane = directory_end
    assert entries[0].codings[0] == ref.CODING_ZSTD
    bad_frame = patch(base, first_plane, "<B", base[first_plane] ^ 0xFF)
    w.add_invalid("zstd_bad_tile_0_mode_in_tile_2", 8, "the zstd frame of plane 0 of tile 0 has a bad magic number (condition 11), and tile 2 has mode 255", patch(bad_frame, entry_offset(2), "<B", 255))
    w.add_invalid("zstd_bad_tile_0_payload_extra_byte", 10, "the zstd frame of plane 0 of tile 0 has a bad magic number (condition 11), and one byte follows the last plane", bad_frame + b"\x00")


def byte_plane_of(array):
    return ref.byte_planes(ref.transform_tile(array.view(np.uint16), 0))[0]


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parent.parent / "conformance"
    rng = np.random.default_rng(SEED)
    w = Writer(root)
    valid_files(w, rng)
    invalid_files(w, rng)
    w.write_manifest()
    print(f"{len(w.valid)} valid and {len(w.invalid)} invalid files in {root}")


if __name__ == "__main__":
    main()
