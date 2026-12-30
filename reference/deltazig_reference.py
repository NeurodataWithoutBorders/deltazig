"""Reference encoder and decoder of the deltazig format, version 0.1.

The code follows SPEC.md step by step, and each function names the section
that it implements, so that the code can be checked against the specification
by reading it. It is written to be read, not to be fast.

The decoder is the one that SPEC.md section 10 calls the reference decoder.
The encoder writes the test files in conformance/.
"""

import math
import operator
import struct

import numpy as np
import zstandard

MAGIC = b"DZIG"
VERSION_MAJOR = 0
VERSION_MINOR = 1
FIXED_HEADER_SIZE = 24
MAX_NDIM = 32
MAX_TILE_ELEMENTS = 2**27
MAX_U64 = 2**64 - 1

NO_DELTA_AXIS = 255

MODES = (0, 1)
SPLITS = tuple(range(8))

CODING_STORED = 0
CODING_ZERO = 1
CODING_ZSTD = 2
CODINGS = (CODING_STORED, CODING_ZERO, CODING_ZSTD)

ZSTD_MAGIC = 0xFD2FB528
ZSTD_MAX_WINDOW = 2**27
ZSTD_LEVEL = 1

# The conditions of SPEC.md section 7, in the order in which they are checked.
CONDITIONS = {
    1: "the chunk is shorter than 24 bytes",
    2: "the magic does not match, or the version is not supported",
    3: "dtype, ndim, delta_axis, the reserved field, haar_axes or block_rows is invalid",
    4: "the chunk is shorter than the header",
    5: "a dimension is 0, or the number of elements or the decoded size exceeds 2^64 - 1",
    6: "group_columns differs from C, or a tile has more than 2^27 elements",
    7: "the header and the directory exceed 2^64 - 1 bytes, or the chunk is shorter than them",
    8: "a mode or a plane coding is not known, or one of bits 5 to 7 of a transform byte is set",
    9: "a stored plane has a length other than R x Ct, or a zero plane a length other than 0",
    10: "the sum of the lengths of the low bits and the planes differs from the length of the payload",
    11: "a zstd plane does not meet the conditions of section 6.3",
}


class DecodeError(ValueError):
    """A chunk that a decoder must reject. `condition` is its number in CONDITIONS."""

    def __init__(self, condition, detail):
        self.condition = condition
        super().__init__(f"condition {condition} ({CONDITIONS[condition]}): {detail}")


# Section 3 and section 6.1: element types and the dtype byte.


def dtype_from_code(code):
    """Return the NumPy dtype of a valid dtype byte, or None if the byte is not valid."""
    if code & 0b1110_1100:
        return None
    nbytes = 1 << (code & 0b11)
    kind = "i" if code & 0b1_0000 else "u"
    return np.dtype(f"<{kind}{nbytes}")


def code_from_dtype(dtype):
    dtype = np.dtype(dtype)
    if dtype.kind not in "iu":
        raise TypeError(f"deltazig encodes integers only, not {dtype}")
    signed = 0b1_0000 if dtype.kind == "i" else 0
    return signed | int(math.log2(dtype.itemsize))


def ceil_div(a, b):
    """The ceiling of a / b, for positive integers, exact for integers of any size."""
    return -(-a // b)


def unsigned_of_width(nbytes):
    return np.dtype(f"<u{nbytes}")


def signed_of_width(nbytes):
    return np.dtype(f"<i{nbytes}")


# Section 2: the rows of a chunk. delta_axis is the difference axis, or None if the chunk has none.


def row_count(shape, delta_axis):
    """N, the number of rows."""
    return 1 if delta_axis is None else shape[delta_axis]


def row_shape(shape, delta_axis):
    """The dimensions of a row: those of the chunk without the difference axis."""
    return tuple(n for axis, n in enumerate(shape) if axis != delta_axis)


def rows_of_chunk(array, delta_axis):
    """The rows of a chunk, as an array of shape (N, C)."""
    first = array if delta_axis is None else np.moveaxis(array, delta_axis, 0)
    return np.ascontiguousarray(first).reshape(row_count(array.shape, delta_axis), -1)


def chunk_of_rows(rows, shape, delta_axis):
    """The inverse of rows_of_chunk."""
    if delta_axis is None:
        return np.ascontiguousarray(rows.reshape(shape))
    first = rows.reshape((row_count(shape, delta_axis),) + row_shape(shape, delta_axis))
    return np.ascontiguousarray(np.moveaxis(first, 0, delta_axis))


def row_haar_axes(ndim, delta_axis, haar_axes):
    """The Haar axes, given as axes of the chunk, as axes of a row, in increasing order."""
    row_axes = [axis for axis in range(ndim) if axis != delta_axis]
    return tuple(i for i, axis in enumerate(row_axes) if axis in haar_axes)


# Section 4: tiles.


def row_block_rows(n, block_rows, row_block):
    """R, the number of rows of a row block. The last row block may be shorter than B."""
    return min(block_rows, n - row_block * block_rows)


def tile_shapes(n, columns, block_rows):
    """The shape (R, Ct) of every tile of a chunk of n rows, in the order of section 4, with G = C."""
    row_blocks = ceil_div(n, block_rows)
    return [(row_block_rows(n, block_rows, b), columns) for b in range(row_blocks)]


# Section 5: transform of one tile. The arrays hold w-bit unsigned values, and
# NumPy arithmetic on them is modulo 2^w (section 2).


def shift_right_signed(a, s):
    """a >> s of section 2: an arithmetic shift of the w-bit values read as signed."""
    signed = signed_of_width(a.dtype.itemsize)
    return (a.view(signed) >> s).view(a.dtype)


def haar_steps(shape, axes):
    """The steps of section 5.1 on a row of the given shape, in order: each is an axis and the active region's shape."""
    region = list(shape)
    steps = []
    while any(region[axis] >= 2 for axis in axes):
        steps += [(axis, tuple(region)) for axis in axes if region[axis] >= 2]
        for axis in axes:
            region[axis] = ceil_div(region[axis], 2)
    return steps


def lines_of_region(a, axis, region):
    """A view of the active region of every row of a, whose first axis is the row number, with `axis` of the row last."""
    return np.moveaxis(a[(slice(None),) + tuple(slice(n) for n in region)], axis + 1, -1)


def haar_forward(a, axes):
    """Section 5.1, on every row a[r] of a, along the given axes of the row, in place."""
    for axis, region in haar_steps(a.shape[1:], axes):
        lines = lines_of_region(a, axis, region)
        n = region[axis]
        m = n // 2
        even = lines[..., 0 : 2 * m : 2].copy()
        odd = lines[..., 1 : 2 * m : 2].copy()
        unpaired = lines[..., n - 1].copy()
        h = odd - even
        l = even + shift_right_signed(h, 1)
        lines[..., 0:m] = l
        if n % 2:
            lines[..., m] = unpaired
        lines[..., n - m : n] = h


def haar_inverse(a, axes):
    """The inverse of section 5.1, on every row a[r] of a, in place."""
    for axis, region in reversed(haar_steps(a.shape[1:], axes)):
        lines = lines_of_region(a, axis, region)
        n = region[axis]
        m = n // 2
        l = lines[..., 0:m].copy()
        h = lines[..., n - m : n].copy()
        unpaired = lines[..., m].copy()
        even = l - shift_right_signed(h, 1)
        odd = h + even
        lines[..., 0 : 2 * m : 2] = even
        lines[..., 1 : 2 * m : 2] = odd
        if n % 2:
            lines[..., n - 1] = unpaired


def zigzag(y):
    w = 8 * y.dtype.itemsize
    return (y << 1) ^ shift_right_signed(y, w - 1)


def unzigzag(z):
    one = z.dtype.type(1)
    return (z >> 1) ^ (-(z & one))


def without_unit_axes(shape, axes):
    """The shape of a row without its axes of length 1, and its Haar axes renumbered to match.

    Section 5.1 takes no step along an axis of length 1, so the transform is the same without them. A tile has at most
    2^27 values, so at most 27 axes remain, and a tile viewed with its rows as the first axis stays within the 32
    dimensions that NumPy allows before version 2.
    """
    kept = [axis for axis, n in enumerate(shape) if n > 1]
    return tuple(shape[axis] for axis in kept), tuple(i for i, axis in enumerate(kept) if axis in axes)


def transform_tile(x, mode, shape=None, axes=(0,)):
    """Section 5, steps 1 to 3, on a tile x of w-bit unsigned values of shape (R, Ct).

    shape is the shape of a row, by default (Ct,), and axes are its Haar axes, as axes of the row.
    """
    d = x.copy()
    d[1:] = x[1:] - x[:-1]
    if mode == 1:
        row_shape, row_axes = without_unit_axes(shape or x.shape[1:], axes)
        haar_forward(d.reshape(x.shape[:1] + row_shape), row_axes)  # a view of d
    return zigzag(d)


def inverse_transform_tile(z, mode, shape=None, axes=(0,)):
    """The inverse of section 5, steps 1 to 3, which returns the tile x."""
    y = unzigzag(z)
    if mode == 1:
        row_shape, row_axes = without_unit_axes(shape or z.shape[1:], axes)
        haar_inverse(y.reshape(z.shape[:1] + row_shape), row_axes)  # a view of y
    return np.cumsum(y, axis=0, dtype=y.dtype)


def split(z, s):
    """Section 5, step 4: the low bits l and the high parts h of the zigzagged values z."""
    s = z.dtype.type(s)
    return z & ((z.dtype.type(1) << s) - z.dtype.type(1)), z >> s


def unsplit(h, l, s):
    """The inverse of section 5, step 4. The shift of the unsigned w-bit values discards the s high bits of h."""
    return (h << h.dtype.type(s)) | l


# Section 6.3: the low bits and the byte planes.


def low_bits_length(values, s):
    """The number of bytes of the low bits of a tile of the given number of values."""
    return ceil_div(values * s, 8)


def pack_low_bits(l, s):
    """The bytes of the low bits l, bit j of value n at bit n s + j, and 0 in the bits after the last value."""
    bits = np.zeros(l.size * s, dtype=np.uint8)
    flat = l.reshape(-1).astype(np.uint64)
    for j in range(s):
        bits[j::s] = (flat >> np.uint64(j)) & np.uint64(1)
    return np.packbits(bits, bitorder="little").tobytes()


def unpack_low_bits(data, values, s, dtype):
    """The low bits of the given number of values, from their bytes. The bits after the last value are ignored."""
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="little")[: values * s].astype(np.uint64)
    l = np.zeros(values, dtype=np.uint64)
    for j in range(s):
        l |= bits[j::s] << np.uint64(j)
    return l.astype(dtype)


def byte_planes(z):
    """The byte planes of a tile of high parts (the zigzagged values if s = 0), plane 0 first."""
    as_bytes = z.reshape(-1).view(np.uint8).reshape(-1, z.dtype.itemsize)
    return [as_bytes[:, k].tobytes() for k in range(z.dtype.itemsize)]


def from_byte_planes(planes, shape, nbytes):
    as_bytes = np.empty((shape[0] * shape[1], nbytes), dtype=np.uint8)
    for k, plane in enumerate(planes):
        as_bytes[:, k] = np.frombuffer(plane, dtype=np.uint8)
    return as_bytes.reshape(-1).view(unsigned_of_width(nbytes)).reshape(shape)


# Section 6.3: the conditions on a zstd frame (RFC 8878, section 3.1.1).


def check_zstd_frame(data, plane_size):
    """Check the conditions of section 6.3 on the data of a zstd plane.

    Raises DecodeError with condition 11 if a condition does not hold.
    """

    def reject(detail):
        raise DecodeError(11, detail)

    if len(data) < 5 or struct.unpack_from("<I", data, 0)[0] != ZSTD_MAGIC:
        reject("the data does not begin with the zstd magic number 0xFD2FB528")
    descriptor = data[4]
    content_size_flag = descriptor >> 6
    single_segment = (descriptor >> 5) & 1
    reserved_bit = (descriptor >> 3) & 1
    has_checksum = (descriptor >> 2) & 1
    dictionary_id_flag = descriptor & 0b11
    if reserved_bit:
        reject("the reserved bit of the frame header descriptor is set")
    position = 5

    window_size = None
    if not single_segment:
        if position >= len(data):
            reject("the frame header is truncated")
        window_descriptor = data[position]
        position += 1
        window_log = 10 + (window_descriptor >> 3)
        window_base = 1 << window_log
        window_size = window_base + (window_base // 8) * (window_descriptor & 0b111)

    dictionary_id_size = (0, 1, 2, 4)[dictionary_id_flag]
    if position + dictionary_id_size > len(data):
        reject("the frame header is truncated")
    dictionary_id = int.from_bytes(data[position : position + dictionary_id_size], "little")
    position += dictionary_id_size
    if dictionary_id != 0:
        reject(f"the frame has Dictionary_ID {dictionary_id}")

    content_size_size = (1 if single_segment else 0, 2, 4, 8)[content_size_flag]
    if content_size_size == 0:
        reject("the frame does not declare its content size")
    if position + content_size_size > len(data):
        reject("the frame header is truncated")
    content_size = int.from_bytes(data[position : position + content_size_size], "little")
    if content_size_size == 2:
        content_size += 256
    position += content_size_size
    if content_size != plane_size:
        reject(f"the frame declares {content_size} bytes, and the plane has {plane_size}")

    if single_segment:
        window_size = content_size
    if window_size > ZSTD_MAX_WINDOW:
        reject(f"the frame's window size {window_size} exceeds 2^27 bytes")

    # Find the end of the frame from its block headers (RFC 8878, section
    # 3.1.1.2), so that a second frame or trailing bytes can be detected.
    while True:
        if position + 3 > len(data):
            reject("the frame is truncated")
        block_header = int.from_bytes(data[position : position + 3], "little")
        position += 3
        last_block = block_header & 1
        block_type = (block_header >> 1) & 0b11
        block_size = block_header >> 3
        if block_type == 3:
            reject("the frame has a block of the reserved type")
        position += 1 if block_type == 1 else block_size
        if last_block:
            break
    if has_checksum:
        position += 4
    if position != len(data):
        reject("the data of the plane does not end where the zstd frame ends")

    try:
        plane = zstandard.ZstdDecompressor().decompress(data)
    except zstandard.ZstdError as error:
        reject(f"the frame cannot be decoded: {error}")
    if len(plane) != plane_size:
        reject(f"the frame decodes to {len(plane)} bytes, and the plane has {plane_size}")
    return plane


# Section 6 and section 7: decoding.


class Header:
    def __init__(self, dtype, shape, block_rows, group_columns, delta_axis=0, haar_axes=()):
        self.dtype = dtype
        self.shape = shape
        self.delta_axis = delta_axis  # None if the chunk has no difference axis
        self.haar_axes = haar_axes
        self.block_rows = block_rows
        self.group_columns = group_columns
        self.size = FIXED_HEADER_SIZE + 8 * len(shape)
        self.nbytes = dtype.itemsize
        self.rows = row_count(shape, delta_axis)
        self.row_shape = row_shape(shape, delta_axis)
        self.columns = math.prod(self.row_shape)
        self.row_haar_axes = row_haar_axes(len(shape), delta_axis, haar_axes)


def parse_header(chunk):
    """Section 6.1, with conditions 1 to 6 of section 7."""
    if len(chunk) < FIXED_HEADER_SIZE:
        raise DecodeError(1, f"the chunk has {len(chunk)} bytes")

    magic = chunk[0:4]
    version_major, version_minor, dtype_code, ndim = chunk[4], chunk[5], chunk[6], chunk[7]
    delta_axis = chunk[8]
    reserved = chunk[9:12]
    block_rows, group_columns, haar_mask = struct.unpack_from("<3I", chunk, 12)
    if magic != MAGIC:
        raise DecodeError(2, f"the magic is {magic!r}")
    if (version_major, version_minor) != (VERSION_MAJOR, VERSION_MINOR):
        raise DecodeError(2, f"version {version_major}.{version_minor} is not supported")

    dtype = dtype_from_code(dtype_code)
    if dtype is None:
        raise DecodeError(3, f"dtype is 0x{dtype_code:02x}")
    if not 1 <= ndim <= MAX_NDIM:
        raise DecodeError(3, f"ndim is {ndim}")
    if delta_axis >= ndim and delta_axis != NO_DELTA_AXIS:
        raise DecodeError(3, f"delta_axis is {delta_axis}, and ndim is {ndim}")
    if any(reserved):
        raise DecodeError(3, f"the reserved field is {reserved.hex()}")
    if haar_mask >> ndim:
        raise DecodeError(3, f"haar_axes is 0x{haar_mask:08x}, and ndim is {ndim}")
    if delta_axis != NO_DELTA_AXIS and (haar_mask >> delta_axis) & 1:
        raise DecodeError(3, f"haar_axes is 0x{haar_mask:08x}, which holds the difference axis {delta_axis}")
    if block_rows == 0:
        raise DecodeError(3, "block_rows is 0")

    header_size = FIXED_HEADER_SIZE + 8 * ndim
    if len(chunk) < header_size:
        raise DecodeError(4, f"the chunk has {len(chunk)} bytes, and the header {header_size}")

    shape = struct.unpack_from(f"<{ndim}Q", chunk, FIXED_HEADER_SIZE)
    if 0 in shape:
        raise DecodeError(5, f"the shape {shape} has a dimension of 0")
    elements = math.prod(shape)
    if elements > MAX_U64:
        raise DecodeError(5, f"the shape {shape} has {elements} elements")
    if elements * dtype.itemsize > MAX_U64:
        raise DecodeError(5, f"the decoded size is {elements * dtype.itemsize} bytes")

    haar_axes = tuple(axis for axis in range(ndim) if (haar_mask >> axis) & 1)
    header = Header(dtype, shape, block_rows, group_columns, None if delta_axis == NO_DELTA_AXIS else delta_axis, haar_axes)
    if group_columns != header.columns:
        raise DecodeError(6, f"group_columns is {group_columns}, and C is {header.columns}")
    largest_tile = min(header.rows, block_rows) * min(header.columns, group_columns)
    if largest_tile > MAX_TILE_ELEMENTS:
        raise DecodeError(6, f"tile 0 has {largest_tile} elements")
    return header


class DirectoryEntry:
    def __init__(self, mode, split, codings, lengths, offset, low_length):
        self.mode = mode
        self.split = split
        self.codings = codings
        self.lengths = lengths
        self.offset = offset
        self.low_length = low_length


def parse_directory(chunk, header):
    """Section 6.2, with conditions 7 to 10 of section 7."""
    nbytes = header.nbytes
    entry_size = 1 + 5 * nbytes
    tiles = ceil_div(header.rows, header.block_rows)
    directory_end = header.size + tiles * entry_size
    if directory_end > MAX_U64:
        raise DecodeError(7, f"the header and the directory take {directory_end} bytes")
    if len(chunk) < directory_end:
        raise DecodeError(7, f"the chunk has {len(chunk)} bytes, and the header and the directory {directory_end}")

    raw_entries = []
    for t in range(tiles):
        start = header.size + t * entry_size
        transform = chunk[start]
        codings = []
        lengths = []
        for k in range(nbytes):
            coding, length = struct.unpack_from("<BI", chunk, start + 1 + 5 * k)
            codings.append(coding)
            lengths.append(length)
        raw_entries.append((transform, codings, lengths))

    for t, (transform, codings, _) in enumerate(raw_entries):
        mode = transform & 0b11
        if mode not in MODES:
            raise DecodeError(8, f"tile {t} has mode {mode}")
        if transform >> 5:
            raise DecodeError(8, f"tile {t} has the transform byte 0x{transform:02x}, with one of bits 5 to 7 set")
        for k, coding in enumerate(codings):
            if coding not in CODINGS:
                raise DecodeError(8, f"plane {k} of tile {t} has coding {coding}")

    shapes = tile_shapes(header.rows, header.columns, header.block_rows)
    for t, (_, codings, lengths) in enumerate(raw_entries):
        plane_size = shapes[t][0] * shapes[t][1]
        for k, (coding, length) in enumerate(zip(codings, lengths)):
            if coding == CODING_STORED and length != plane_size:
                raise DecodeError(9, f"stored plane {k} of tile {t} has length {length}, not {plane_size}")
            if coding == CODING_ZERO and length != 0:
                raise DecodeError(9, f"zero plane {k} of tile {t} has length {length}")

    low_lengths = [low_bits_length(shape[0] * shape[1], transform >> 2) for (transform, _, _), shape in zip(raw_entries, shapes)]
    total = sum(low_lengths) + sum(sum(lengths) for _, _, lengths in raw_entries)
    payload = len(chunk) - directory_end
    if total != payload:
        raise DecodeError(10, f"the low bits and the planes take {total} bytes, and the payload has {payload}")

    entries = []
    offset = directory_end
    for (transform, codings, lengths), low_length in zip(raw_entries, low_lengths):
        entries.append(DirectoryEntry(transform & 0b11, transform >> 2, codings, lengths, offset, low_length))
        offset += low_length + sum(lengths)
    return entries


def decode_plane(chunk, coding, offset, length, plane_size):
    data = chunk[offset : offset + length]
    if coding == CODING_STORED:
        return data
    if coding == CODING_ZERO:
        return bytes(plane_size)
    return check_zstd_frame(data, plane_size)


def decode(chunk):
    """Decode an encoded chunk to a NumPy array, or raise DecodeError."""
    chunk = bytes(chunk)
    header = parse_header(chunk)
    entries = parse_directory(chunk, header)
    unsigned = unsigned_of_width(header.nbytes)
    rows = np.empty((header.rows, header.columns), dtype=unsigned)
    shapes = tile_shapes(header.rows, header.columns, header.block_rows)
    for t, (entry, shape) in enumerate(zip(entries, shapes)):
        plane_size = shape[0] * shape[1]
        low_data = chunk[entry.offset : entry.offset + entry.low_length]
        planes = []
        offset = entry.offset + entry.low_length
        for coding, length in zip(entry.codings, entry.lengths):
            planes.append(decode_plane(chunk, coding, offset, length, plane_size))
            offset += length
        h = from_byte_planes(planes, shape, header.nbytes)
        l = unpack_low_bits(low_data, plane_size, entry.split, unsigned).reshape(shape)
        z = unsplit(h, l, entry.split)
        first_row = t * header.block_rows
        rows[first_row : first_row + shape[0]] = inverse_transform_tile(z, entry.mode, header.row_shape, header.row_haar_axes)
    return chunk_of_rows(rows, header.shape, header.delta_axis).view(header.dtype)


# Section 8: encoding.


def recommended_block_rows(shape, nbytes, delta_axis=0):
    """The value of B that section 8 recommends."""
    n = row_count(shape, delta_axis)
    columns = math.prod(row_shape(shape, delta_axis))
    if columns > MAX_TILE_ELEMENTS:
        raise ValueError(f"a row of {columns} elements does not fit in a tile of at most 2^27 elements")
    row_bytes = columns * nbytes
    by_cache = min(2000, 1_536_000 // row_bytes)
    by_tile_bytes = ceil_div(65_536, row_bytes)
    longest = min(n, MAX_TILE_ELEMENTS // columns, max(64, by_tile_bytes, by_cache))
    tiles = ceil_div(n, longest)
    return ceil_div(n, tiles)


def recommended_plane_coding(plane, level=ZSTD_LEVEL, checksum=False):
    """The plane coding of section 8: zero, zstd if shorter than the plane, or stored."""
    if not any(plane):
        return CODING_ZERO, b""
    compressor = zstandard.ZstdCompressor(level=level, write_checksum=checksum, write_content_size=True)
    compressed = compressor.compress(plane)
    if len(compressed) < len(plane):
        return CODING_ZSTD, compressed
    return CODING_STORED, plane


def split_rule(z):
    """The split that section 8 recommends for a tile of zigzagged values z, before the limit on the tile's length."""
    n = z.size
    s = 0
    while s < 7 and 100 * int(np.count_nonzero((z >> z.dtype.type(s)) >= 256)) > n:
        s += 1
    while s > 0:
        low = (z & z.dtype.type((1 << s) - 1)).reshape(-1).astype(np.intp)
        squares = sum(int(c) * int(c) for c in np.bincount(low, minlength=1 << s))
        if (1 << s) * squares <= n * n + n * n // 8:
            break
        s -= 1
    return s


def encode_tile(x, mode, split_choice, code_plane, shape=None, axes=(0,)):
    """The directory entry and the data of one tile. split_choice is a split from 0 to 7 or "rule" (section 8)."""
    z = transform_tile(x, mode, shape, axes)
    s = split_rule(z) if split_choice == "rule" else operator.index(split_choice)
    entry, data = encode_split_tile(z, mode, s, code_plane)
    if split_choice == "rule" and s > 0 and len(data) > x.nbytes:
        entry, data = encode_split_tile(z, mode, 0, code_plane)
    return entry, data


def encode_split_tile(z, mode, s, code_plane):
    l, h = split(z, s)
    coded = [code_plane(plane) for plane in byte_planes(h)]
    entry = bytes([mode + 4 * s]) + b"".join(struct.pack("<BI", coding, len(data)) for coding, data in coded)
    return entry, pack_low_bits(l, s) + b"".join(data for _, data in coded)


def per_tile(choice, allowed, tiles, what):
    """The choice of each tile: one allowed value for every tile, or a sequence of one for each tile."""
    if choice in allowed:
        return [choice] * tiles
    try:
        choices = list(choice)
    except TypeError:
        raise ValueError(f"{what} {choice!r} is not one of {allowed} or a sequence of them") from None
    if len(choices) != tiles:
        raise ValueError(f"{len(choices)} values of {what} for {tiles} tiles")
    if any(c not in allowed for c in choices):
        raise ValueError(f"the values of {what} {choices} are not all in {allowed}")
    return choices


def check_axes(ndim, delta_axis, haar_axes):
    """The Haar axes of a chunk to encode, or ValueError for axes that condition 3 of section 7 rejects."""
    if delta_axis is not None and delta_axis not in range(ndim):
        raise ValueError(f"delta_axis {delta_axis} is not an axis of a chunk of {ndim} dimensions")
    if haar_axes is None:
        return tuple(axis for axis in range(ndim) if axis != delta_axis)
    if any(axis not in range(ndim) or axis == delta_axis for axis in haar_axes):
        raise ValueError(f"haar_axes {haar_axes} are not axes of the chunk other than delta_axis")
    # As Python integers, because 1 << axis is computed in the type of a NumPy scalar, and can overflow it.
    return tuple(sorted({operator.index(axis) for axis in haar_axes}))


def encode(array, block_rows=None, mode="trial", code_plane=None, split="trial", delta_axis=0, haar_axes=None):
    """Encode a NumPy array of integers as a chunk.

    block_rows is B, by default the value of section 8. mode is 0, 1, "trial"
    (section 8), or a sequence with the mode of each tile. split is a split
    from 0 to 7, "rule" or "trial" (section 8), or a sequence with the split
    of each tile, each a split or "rule". code_plane maps the bytes of a plane
    to a (coding, data) pair, by default as in section 8. The trials use the
    default, whichever code_plane is given. delta_axis is the difference axis,
    or None for no difference. haar_axes are the axes of the transform of mode
    1, by default every axis but delta_axis. If haar_axes is given and empty,
    the chunk is that of mode 0, whichever valid mode is given (section 9).
    """
    array = np.asarray(array)
    given_no_haar_axis = haar_axes is not None and len(haar_axes) == 0
    if array.ndim < 1 or array.ndim > MAX_NDIM:
        raise ValueError(f"a chunk has 1 to {MAX_NDIM} dimensions, not {array.ndim}")
    if 0 in array.shape:
        raise ValueError("every dimension of a chunk is at least 1")
    dtype_code = code_from_dtype(array.dtype)
    nbytes = array.dtype.itemsize
    little_endian = array.astype(array.dtype.newbyteorder("<"), copy=False)
    haar_axes = check_axes(array.ndim, delta_axis, None if given_no_haar_axis else haar_axes)
    row = row_shape(array.shape, delta_axis)
    axes = row_haar_axes(array.ndim, delta_axis, haar_axes)
    rows = rows_of_chunk(np.ascontiguousarray(little_endian).view(unsigned_of_width(nbytes)), delta_axis)
    n, columns = rows.shape
    if block_rows is None:
        block_rows = recommended_block_rows(array.shape, nbytes, delta_axis)
    block_rows = operator.index(block_rows)
    if not 1 <= block_rows <= 2**32 - 1:
        raise ValueError(f"block_rows {block_rows} is not between 1 and 2^32 - 1")
    if min(n, block_rows) * columns > MAX_TILE_ELEMENTS:
        raise ValueError(f"block_rows {block_rows} gives a tile of more than 2^27 elements")
    if code_plane is None:
        code_plane = recommended_plane_coding

    shapes = tile_shapes(n, columns, block_rows)
    tiles = [rows[t * block_rows : t * block_rows + shape[0]] for t, shape in enumerate(shapes)]
    # The trials of section 8 code the first tile more than once, so they use a coder without state.
    if mode == "trial":
        lengths = [len(encode_tile(tiles[0], m, 0, recommended_plane_coding, row, axes)[1]) for m in MODES]
        modes = [0 if lengths[0] <= lengths[1] else 1] * len(tiles)
    else:
        modes = per_tile(mode, MODES, len(tiles), "mode")
    if given_no_haar_axis:
        modes = [0] * len(tiles)
    if split == "trial":
        lengths = [len(encode_tile(tiles[0], modes[0], c, recommended_plane_coding, row, axes)[1]) for c in ("rule", 0)]
        splits = ["rule" if lengths[0] <= lengths[1] else 0] * len(tiles)
    else:
        splits = per_tile(split, SPLITS + ("rule",), len(tiles), "split")

    header = MAGIC + bytes([VERSION_MAJOR, VERSION_MINOR, dtype_code, array.ndim])
    header += bytes([NO_DELTA_AXIS if delta_axis is None else delta_axis, 0, 0, 0])
    header += struct.pack("<3I", block_rows, columns, sum(1 << axis for axis in haar_axes))
    header += struct.pack(f"<{array.ndim}Q", *array.shape)
    entries = []
    payload = []
    for tile, tile_mode, tile_split in zip(tiles, modes, splits):
        entry, data = encode_tile(tile, tile_mode, tile_split, code_plane, row, axes)
        entries.append(entry)
        payload.append(data)
    return header + b"".join(entries) + b"".join(payload)
