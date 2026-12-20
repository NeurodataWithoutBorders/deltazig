# deltazig: a chunk format for lossless compression of multichannel integer time series

Format version 0.1, a draft. Files in a draft version must not be written to public archives, because a draft version may change without a way to read files written with it.

## 1. Purpose and scope

This document defines how one chunk of a multichannel integer time series, such as an extracellular electrophysiology recording of shape (samples, channels), is encoded into bytes and decoded back. Each encoded chunk is self-describing, so that it can be decoded without the metadata of any container that holds it. Its use in HDF5 and Zarr is described in section 9.

The encoding is lossless. Every valid input is decoded to exactly the values that were encoded.

The key words MUST, MUST NOT, SHOULD and MAY are used as described in RFC 2119.

## 2. Terms

- **Chunk.** An array of integers of shape (n0, n1, ..., nk), k ≥ 0, in C order. Axis 0 is time. A chunk is the unit that a container compresses, for example one HDF5 chunk or one Zarr chunk.
- **Row.** The elements of a chunk that share one index along axis 0. A row has C = n1 × ... × nk elements (C = 1 if k = 0), indexed j = 0, ..., C − 1 in C order.
- **Column.** The elements of a chunk that share one index j within the row. For a (samples, channels) chunk, a column is one channel.
- **Tile.** A rectangle of the chunk, made of the rows in one row block and the columns in one column group (section 4). Tiles are encoded independently of each other.
- **w.** The width of the element type in bits: 8, 16, 32 or 64.
- **Arithmetic.** Unless stated otherwise, arithmetic on values is modulo 2^w, so that every step is invertible for any input. A value read "as signed" is its two's complement interpretation in w bits. `a >> s` is an arithmetic shift of a value read as signed, which rounds toward minus infinity.

## 3. Element types

The element type is one of int8, int16, int32, int64, uint8, uint16, uint32 and uint64. The transforms in section 5 act on the w bits of each value, so signed and unsigned types of the same width are encoded in the same way. The type is stored in the header so that a decoder can return values of the right type.

The byte order of the encoded data is defined by section 6 and does not depend on the machine. The byte order of the values that an encoder reads and that a decoder writes is a parameter of the call, because containers differ: an HDF5 filter sees values in the byte order of the dataset's type in the file, and a Zarr codec passes arrays in the byte order of the machine (section 9).

## 4. Tiles

The encoder chooses two parameters, which are stored in the header:

- **block_rows** (B ≥ 1). Axis 0 is divided into row blocks of B rows, starting at row 0. The last row block holds the remaining n0 − B × floor((n0 − 1) / B) rows, which may be fewer than B.
- **group_columns** (G ≥ 1). The columns are divided into column groups of G columns, starting at column 0. The last column group holds the remaining columns, which may be fewer than G. G = C gives one column group.

Tiles are ordered by row block, and within a row block by column group. Tile t covers row block floor(t / Q) and column group t mod Q, where Q = ceil(C / G) is the number of column groups.

A tile is encoded as a small chunk of its own, of shape (R, Ct), where R is the number of rows in its row block and Ct the number of columns in its column group. R × Ct MUST be less than 2^32 for every tile, because the length of a stored plane, R × Ct bytes, is held in 4 bytes (section 6.2). In section 5, row r and column i refer to positions within the tile (0 ≤ r < R, 0 ≤ i < Ct).

Tiles exist for two reasons. A tile of a few thousand rows is small enough to stay in a processor's cache (2000 rows of 384 int16 channels take 1.5 MB), so that the transform and the entropy coder can work on it in one pass. Column groups of fewer than C columns let a reader decode only the tiles that hold the channels it needs.

A chunk with n0 = 0 or C = 0 has no tiles.

## 5. Transform of one tile

Each tile has a mode, stored in the tile directory (section 6.2). The encoder MAY choose a different mode for each tile. A decoder MUST reject a mode that it does not know.

For a tile with values x[r][i], the encoder computes:

1. **Time difference.** d[r][i] = x[r][i] − x[r − 1][i], with x[−1][i] = 0. The first row of every tile is therefore kept as it is.
2. **Transform across columns**, on each row d[r] separately, which gives y[r]:
   - Mode 0: y[r][i] = d[r][i].
   - Mode 1: the integer Haar transform of section 5.1.
   - Mode 2: the mean prediction of section 5.2, with all columns in one group.
   - Mode 3: the mean prediction of section 5.2, with the interleaved groups of section 5.3.
3. **Zigzag.** z[r][i] = (y << 1) XOR (y >> (w − 1)), with y read as signed. Small negative and positive values both become small unsigned values.

The decoder applies the inverse of each step in reverse order.

### 5.1 Integer Haar transform (mode 1)

The transform is the S-transform, a lifting scheme, applied to a row of n = Ct values and then repeatedly to its low-pass half until one value is left.

One level acts on the first n positions of the row (n ≥ 2). With m = floor(n / 2), for each j < m it takes the even value e = a[2j] and the odd value o = a[2j + 1], and computes

- h = o − e,
- l = e + (h >> 1).

Both are computed modulo 2^w, and h is reduced modulo 2^w before it is shifted, so that (h >> 1) is the shift of the w-bit value read as signed. A reference implementation that computes in wider integers must reduce h before the shift. Otherwise it gives different values when o − e overflows w bits.

The level writes the high values h to positions n − m + j, the low values l to positions j, and, if n is odd, the unpaired last value a[n − 1] to position m. All positions are read before any is written. The next level acts on the first m + (n mod 2) positions. Levels continue while n ≥ 2. A row of one value is not changed.

For a row of 384 values, the levels act on the first 384, 192, 96, 48, 24, 12, 6, 3 and 2 positions.

The inverse of a level computes e = l − (h >> 1) and o = h + e, and the levels are inverted from the last to the first.

### 5.2 Mean prediction (modes 2 and 3)

Each column is predicted by the mean of columns that come before it in its group, which removes a signal that the columns of a group share. The columns of the tile are divided into groups (one group in mode 2, section 5.3 for mode 3). Within each group, the columns are numbered k = 0, 1, 2, ... in increasing order of i.

For the column numbered k in its group:

- if k = 0, y[r][i] = d[r][i];
- if k ≥ 1, let 2^m be the largest power of two that is at most k. Let S be the sum of d[r] over the columns numbered 0 to 2^m − 1 in the same group, each value read as signed, computed modulo 2^64 and read as a signed 64-bit integer. Then p = S >> m (an arithmetic shift of the 64-bit value), reduced modulo 2^w, and y[r][i] = d[r][i] − p.

The predictor p depends only on values of columns that come earlier in the same group, so the decoder can compute it from columns that it has already decoded. The mean is computed only over a power of two of columns, so a shift replaces the division. For w ≤ 32 and fewer than 2^32 columns, S is the exact sum and p is the floor of the mean of those columns.

### 5.3 Interleaved groups (mode 3)

The header holds two parameters, group_count (K ≥ 1) and run_length (W ≥ 1). The columns are dealt to the K groups in runs of W: the first W columns go to group 0, the next W to group 1, and so on, and after K runs the cycle starts again at group 0. Column i of the tile therefore belongs to group floor((i mod (K × W)) / W).

Interleaved groups suit data in which columns that share a signal are spaced at a regular interval. For example, a Neuropixels 1.0 probe converts its 384 channels in 12 time slots, and with K = 12 and W = 2, the 32 channels that are converted in the same slot, stored in channel order, fall in one group.

The groups follow the index i within the tile. If a tile starts at a column s of the data that is a multiple of W, the column s + i, which belongs to group g of the tile, belongs to group (s / W + g) mod K of the data, so the groups of the tile are those of the data, numbered differently. Because the prediction uses only columns of the same group, the numbering does not matter. An encoder that uses mode 3 SHOULD therefore choose G as a multiple of W, and a container that splits the columns into chunks SHOULD start each chunk at a multiple of W columns.

## 6. Byte layout

All integers in the header and the tile directory are unsigned and little-endian.

An encoded chunk is the header, then the tile directory, then the payload.

### 6.1 Header

| Offset | Size | Field | Meaning |
|---|---|---|---|
| 0 | 4 | magic | The bytes 0x44 0x5A 0x49 0x47 ("DZIG") |
| 4 | 1 | version_major | 0 for a draft |
| 5 | 1 | version_minor | 1 |
| 6 | 1 | dtype | Bits 0 to 3: log2 of the width in bytes (0 to 3). Bit 4: 1 if signed. Bits 5 to 7: 0. |
| 7 | 1 | ndim | Number of dimensions, 1 to 32 |
| 8 | 4 | flags | Reserved, MUST be 0 |
| 12 | 4 | block_rows | B |
| 16 | 4 | group_columns | G |
| 20 | 2 | group_count | K (0 if no tile uses mode 3) |
| 22 | 2 | run_length | W (0 if no tile uses mode 3) |
| 24 | 8 × ndim | shape | n0, ..., nk as unsigned 64-bit integers |

The header is 24 + 8 × ndim bytes long, and the shape starts at a multiple of 8 bytes.

A decoder MUST reject a chunk whose version_major it does not support. A decoder that supports a version_major MUST decode every version_minor of it that it knows, and MUST reject a version_minor higher than the highest it knows, because a minor version may add a mode or a plane coding. An encoder MUST write the lowest version_minor that defines every feature the chunk uses, so that a chunk that uses no feature of a later minor version can be read by older decoders.

### 6.2 Tile directory

The directory has one entry for each tile, in the order of section 4. Each entry is

| Size | Field | Meaning |
|---|---|---|
| 1 | mode | 0 to 3 (section 5) |
| 5 × (w / 8) | planes | For each byte plane k = 0, ..., w / 8 − 1 (section 6.3): 1 byte of plane coding, then 4 bytes of the length of the plane's data in the payload |

so an entry has 1 + 5 × (w / 8) bytes.

### 6.3 Payload

For each tile, in the order of the directory, and for each byte plane k = 0, ..., w / 8 − 1 in increasing order, the payload holds the data of the plane, of the length given in the directory.

Byte plane k of a tile is the sequence of byte k (bits 8k to 8k + 7) of each zigzagged value z[r][i], in the order r = 0, ..., R − 1 and, within each row, i = 0, ..., Ct − 1. It has R × Ct bytes. Plane 0 holds the least significant bytes.

The plane coding is one of:

- 0, **stored**: the data is the plane itself, of length R × Ct.
- 1, **zero**: every byte of the plane is 0, and the data has length 0.
- 2, **zstd**: the data is exactly one Zstandard frame (RFC 8878) whose decoded content is the plane, with no skippable frames and no bytes after the frame. The frame MUST declare its content size (Frame_Content_Size), which MUST equal R × Ct, MUST NOT use a dictionary (Dictionary_ID absent or 0), and MUST NOT have a window size above 2^27 bytes. The frame MAY carry the content checksum, and a decoder MUST verify it if it is present. Zstandard libraries differ in how they treat a second frame or trailing bytes (some ignore them, some decode them), so a decoder MUST check these conditions itself.

The encoder MAY choose the coding and the zstd level of each plane. Splitting the values into byte planes and coding each plane separately is what gives the format its ratio: for a recording whose time differences are small, the planes of high bytes are mostly 0 and are compressed to a few bytes, while the plane of low bytes holds the noise.

The offset of a tile's data in the payload is the sum of the lengths of all earlier planes in the directory, so a reader can locate any tile after reading the header and the directory.

## 7. Decoding requirements

Encoded chunks may come from untrusted sources. A decoder MUST reject the chunk, without reading or writing outside its buffers, if any of the following holds:

- the magic does not match, or the version is not supported (section 6.1);
- dtype is not one of the 8 valid values of section 6.1, a bit of flags is set, ndim is 0 or above 32, B is 0, or G is 0;
- the product of the shape, the decoded size in bytes, the number of tiles, the size of the directory or the running sum of the plane lengths overflows a 64-bit integer, or one of them exceeds a limit set by the caller;
- a tile has R × Ct of 2^32 or more;
- the chunk is shorter than the header and the directory;
- a mode or a plane coding is not known, a tile has mode 3 and K or W is 0, or no tile has mode 3 and K or W is not 0;
- the sum of the plane lengths differs from the length of the payload (no bytes may follow the last plane);
- a stored plane has a length other than R × Ct, or a zero plane a length other than 0;
- a zstd plane does not meet the conditions of section 6.3, its frame is invalid, it fails its checksum, or it decodes to a length other than R × Ct.

A decoder MAY decode only the tiles that overlap a requested region of the chunk.

## 8. Encoder recommendations

These choices affect only the size and the speed, and every decoder must accept any other valid choice.

- B is the largest divisor of n0 that is at most 2000, or, if that divisor is less than half of min(n0, 2000), ceil(n0 / ceil(n0 / 2000)). This rule was chosen in the [ephys-lossless-compression](https://github.com/rly/ephys-lossless-compression) benchmark for the Blosc2 prototype, where a block length that does not divide the chunk length slowed both encoding and decoding. Tiles are not padded, so the rule may matter less here, which has not been measured.
- G = C, unless readers are expected to read a few channels at a time. Blocks of 64 channels compressed within 0.5% of blocks of all channels in that benchmark.
- Planes are coded with zstd at level 1, as zero when all their bytes are 0, and as stored when zstd does not make them shorter. An encoded chunk is then never longer than its header and directory plus the size of the chunk, which bounds the buffer that an encoder needs.
- The mode of every 64th chunk is chosen by encoding the whole chunk in each candidate mode and keeping the smallest, and the same mode is used for all tiles of that chunk and of the chunks up to the next trial. In the benchmark, where the trial was run on the first chunk of each segment of 10 or 20 chunks, choosing the mode for every chunk compressed at most 0.3% better. The candidate modes are 0 and 1, and also 2 and 3 when K and W are known for the data, as for Neuropixels 1.0 recordings.

## 9. Use in containers

A binding MUST reject a decoded header whose element type or shape differs from the type and the chunk shape that the container declares, before it writes any value, because the container's buffer is sized from the container's metadata.

- **HDF5.** A filter with its own ID, registered with The HDF Group. A decoder needs no client data (cd_values), because the encoded chunk holds its parameters. The encoder's choices (B, G, the candidate modes and the zstd level) are stored as cd_values when the dataset is created. The filter callback receives neither the element type nor the chunk shape, so the filter's set_local callback appends them to cd_values, together with the byte order of the dataset's type in the file, and its can_apply callback refuses types other than the integers of section 3. The layout of cd_values is an open question (section 11).
- **Zarr v3.** An array-to-bytes codec, with a name registered in the Zarr codec registry and a JSON schema of its configuration. Its configuration holds the encoder's choices, and a decoder reads the parameters from the encoded chunk. The arrays that a Zarr codec passes are in the byte order of the machine.
- **WebAssembly.** The same C library compiled with Emscripten, with libzstd, for HDF5 readers such as h5wasm and Zarr readers such as zarrita.js.

## 10. Conformance

A set of test files accompanies this document. Each is an encoded chunk with the array it decodes to (as a .npy file), or an encoded chunk that a decoder MUST reject. They cover at least:

- every element type, each mode, and the extreme values of each type;
- one column, a row of 1 to 33 columns, 383, 384 and 385 columns, and a 1-dimensional and a 3-dimensional chunk;
- a last row block shorter than B and a last column group shorter than G;
- mode 3 with G a multiple of W and with G not a multiple;
- each condition of the zstd plane coding (section 6.3): two frames, a skippable frame, trailing bytes, no declared content size, a dictionary, and a window above 2^27 bytes;
- every plane coding, and a chunk with tiles in different modes;
- a chunk with no tiles;
- each condition of section 7, as a chunk that must be rejected.

A decoder conforms if it decodes every valid test file to its array and rejects every invalid one. An encoder conforms if every chunk it writes is decoded to its input by the reference decoder.

The reference decoder is written in Python with NumPy and the zstandard package, and follows this document step by step. It is slow, and it can be checked against this document by reading it. If any two decoders disagree on a valid chunk, this document decides which one is wrong. If it does not decide, it is ambiguous and must be corrected.

## 11. Open questions

1. **Checksums.** A zstd frame can carry a checksum of its content, but stored and zero planes and the header are not covered. A checksum of the whole decoded chunk (for example CRC32C) would cover everything at a small cost in speed. Checksums could also be left to the containers, which provide them (HDF5's Fletcher32 filter, Zarr v3's crc32c codec).
2. **Interleaved groups for other data.** K and W have been chosen and measured only for Neuropixels 1.0. Neuropixels 2.0 probes convert their channels in a different order, which has not been measured.
3. **Float data.** The format covers integers only. LFP or processed series stored as float32 would need a mapping to integers, or a separate codec.
4. **Limits.** Section 4 limits a tile to fewer than 2^32 elements. Whether to fix a maximum size of a chunk or a row in the format itself, so that every decoder can accept every valid chunk.
5. **Planes for 1-byte types.** For w = 8 there is one plane, so the byte split gives nothing and the format is the transform followed by zstd.
6. **HDF5 cd_values.** The layout of the encoder's choices, the element type, the chunk shape and the byte order in cd_values (section 9). They are stored in every file, so their layout is part of the format.
7. **Other tile codings.** A tile is coded only as byte planes. A coder that models the values directly, such as the adaptive range coder of muxpred, which compressed the Neuropixels AP band 9% better than this format in the benchmark, would need a directory entry of another form.
