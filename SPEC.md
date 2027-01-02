# deltazig: a chunk format for lossless compression of multichannel integer time series

Format version 0.1, a draft. Files in a draft version must not be written to public archives, because a draft version may change without a way to read files written with it.

## 1. Purpose and scope

This document defines how one chunk of a multichannel integer time series, such as an extracellular electrophysiology recording of shape (samples, channels), is encoded into bytes and decoded back. The axis along which differences are taken and the axes that the Haar transform acts on are parameters of the chunk, so that recordings stored as (channels, samples), imaging movies and geospatial grids can be encoded without being transposed first. Each encoded chunk is self-describing, so that it can be decoded without the metadata of any container that holds it. Its use in HDF5 and Zarr is described in section 9.

The encoding is lossless. Every valid input is decoded to exactly the values that were encoded. Lossy compression is outside the scope of this format.

The key words MUST, MUST NOT, SHOULD and MAY are used as described in RFC 2119.

Measurements cited in this document ("the benchmark") are from the [ephys-lossless-compression](https://github.com/rly/ephys-lossless-compression) benchmark, on one Apple M1 Pro, one thread, and are recorded in DECISIONS.md.

## 2. Terms

- **Chunk.** An array of integers of shape (n0, n1, ..., nk), k ≥ 0, in C order. A chunk is the unit that a container compresses, for example one HDF5 chunk or one Zarr chunk.
- **Difference axis** (delta_axis). The axis of the chunk along which differences between consecutive elements are taken, which is time in a recording. A chunk may also have no difference axis.
- **Haar axes** (haar_axes). A set of axes of the chunk, without the difference axis, on which the Haar transform of mode 1 acts (section 5.1). The set may be empty.
- **Row.** The elements of a chunk that share one index r along the difference axis. A chunk has N rows, where N is its length along the difference axis. A chunk with no difference axis has one row (N = 1), which holds every element of the chunk. The axes of a row are the axes of the chunk other than the difference axis, in the same order. A row has C elements, where C is the product of the lengths of its axes (C = 1 if it has none), indexed j = 0, ..., C − 1 in C order.
- **Column.** The elements of a chunk that share one index j within the row. For a (samples, channels) chunk whose difference axis is 0, or a (channels, samples) chunk whose difference axis is 1, a column is one channel.
- **Tile.** A rectangle of the chunk, made of the rows in one row block and the columns in one column group (section 4). Tiles are encoded independently of each other.
- **w.** The width of the element type in bits: 8, 16, 32 or 64.
- **Arithmetic.** Unless stated otherwise, arithmetic on values is modulo 2^w, so that every step is invertible for any input. A value read "as signed" is its two's complement interpretation in w bits. `a >> s` is an arithmetic shift of a value read as signed, which rounds toward minus infinity.

The rows of a chunk, and so every step below, depend on the position of the difference axis only through the order in which the elements of the chunk are read and written. A chunk is encoded to the same tile directory and payload as the chunk with the difference axis moved to the front, with the Haar axes moved with it. A chunk with no difference axis is encoded as if it had an additional first axis of length 1, and that axis were the difference axis.

Examples of the parameters:

| Data | Shape | delta_axis | haar_axes |
|---|---|---|---|
| Electrophysiology in NWB | (time, channels) | 0 | [1] |
| Transposed electrophysiology | (channels, time) | 1 | [0] |
| Calcium imaging | (time, y, x) | 0 | [1, 2] |
| Geospatial grid | (latitude, longitude, time) | 2 | [0, 1] |
| Volumetric imaging | (time, z, y, x) | 0 | [1, 2, 3] |
| Image | (y, x) | none | [0, 1] |

## 3. Element types

The element type is one of int8, int16, int32, int64, uint8, uint16, uint32 and uint64. The transforms in section 5 act on the w bits of each value, so signed and unsigned types of the same width are encoded in the same way. The type is stored in the header so that a decoder can return values of the right type.

The byte order of the encoded data is defined by section 6 and does not depend on the machine. An encoder reads, and a decoder writes, values in little-endian byte order. Big-endian data is converted before it is encoded, or refused (section 9).

## 4. Tiles

The encoder chooses two parameters, which are stored in the header:

- **block_rows** (B ≥ 1). The rows are divided into row blocks of B rows, starting at row 0. The last row block holds the remaining N − B × floor((N − 1) / B) rows, which may be fewer than B.
- **group_columns** (G ≥ 1). The columns are divided into column groups of G columns, starting at column 0. The last column group holds the remaining columns, which may be fewer than G. G = C gives one column group. In this version, G MUST equal C. Other values are reserved for a later minor version (DECISIONS.md).

Tiles are ordered by row block, and within a row block by column group. Tile t covers row block floor(t / Q) and column group t mod Q, where Q = ceil(C / G) is the number of column groups. A chunk has T = ceil(N / B) × Q tiles.

A tile is encoded as a small chunk of its own, of shape (R, Ct), where R is the number of rows in its row block and Ct the number of columns in its column group. R × Ct MUST be at most 2^27 for every tile, so that each plane of a tile (R × Ct bytes, section 6.3) is at most 128 MiB. A tile that large is already too large to stay in a cache, and with this limit, every zstd frame of the format can be decoded with a window of at most 2^27 bytes. A chunk whose rows have more than 2^27 elements cannot be encoded in this version, which includes every chunk of more than 2^27 elements with no difference axis. In section 5, row r and column i refer to positions within the tile (0 ≤ r < R, 0 ≤ i < Ct).

Tiles exist for two reasons. A tile of a few thousand rows is small enough to stay in a processor's cache (2000 rows of 384 int16 channels take 1.5 MB), so that the transform and the entropy coder can work on it in one pass. Tiles are independent, so the tiles of one chunk can be decoded on several threads, which matters where a container decodes each chunk in one call, as the HDF5 filter pipeline does. Column groups of fewer than C columns would also let a reader decode only the tiles that hold the channels it needs, once readers that do so exist.

Every dimension of a chunk is at least 1, as in HDF5 and Zarr, which store no empty chunks. The largest tile of a chunk is tile 0, of min(N, B) × min(C, G) elements.

## 5. Transform of one tile

Each tile has a mode and a split, stored in the tile directory (section 6.2). The encoder MAY choose a different mode and a different split for each tile. This version defines modes 0, 1 and 2. Mode 2 is allowed only in a chunk with a predictor (section 6.1), and the value 3 is reserved. A decoder MUST reject a mode that it does not know.

A chunk of int16 or uint16 values may also have a value map (section 6.1), which replaces each value of the chunk by a code of 16 bits: a rank (section 5.2) or a multiple of a step (section 5.3). The encoder replaces the values by their codes before step 1, and the decoder replaces the codes by their values after it has inverted the steps. In the steps, x is then the code. The value map applies to every tile of the chunk, in any mode.

The value maps and the prediction of mode 2 treat values as signed. In a chunk of uint16 values that has a value map or a predictor (section 6.1), the encoder therefore first subtracts 2^15 from every value, modulo 2^16, in every tile and before the value map, and the decoder adds 2^15 to every value, modulo 2^16, as its last step. Both invert the highest bit of the value. In sections 5.2 to 5.4 and in the steps below, the values are then these signed ones, from −32,768 for 0 to 32,767 for 65,535. In a chunk of uint16 values with neither a value map nor a predictor, the values are encoded as they are.

For a tile with values x[r][i], the encoder computes:

1. **Difference** along the difference axis. d[r][i] = x[r][i] − x[r − 1][i], with x[−1][i] = 0. In step 1, d[0][i] is therefore x[0][i], and with no difference axis, d = x.
2. **Transform across the Haar axes**, on each row d[r] separately, which gives y[r]:
   - Mode 0: y[r][i] = d[r][i].
   - Mode 1: the integer Haar transform of section 5.1.
   - Mode 2: the prediction of section 5.4 takes the place of steps 1 and 2, and gives y[r][i] from the values of x.
3. **Zigzag.** z[r][i] = (y << 1) XOR (y >> (w − 1)), with y read as signed and the left shift taken on the unsigned w-bit value. Small negative and positive values both become small unsigned values. The inverse is y = (z >>> 1) XOR −(z AND 1), where >>> is a logical shift of the unsigned w-bit value. In C, the left shift must be applied to the unsigned type, because shifting a negative signed integer left is undefined.
4. **Split.** With the tile's split s, from 0 to 7 (section 6.2), each value is divided into its low bits l[r][i] = z AND (2^s − 1) and its high part h[r][i] = z >>> s. The low bits are stored as they are (section 6.3), and the high parts are stored in byte planes. With s = 0, h = z and there are no low bits. The inverse is z = ((h << s) mod 2^w) OR l. An encoder writes h < 2^(w − s), and a decoder ignores the s high bits of h, which the shift discards.

The decoder applies the inverse of each step in reverse order.

The split exists because the lowest bits of a noisy recording are close to random, so that zstd cannot make them shorter, while they make the values larger. With s = 1, for example, every difference y with −256 ≤ y ≤ 255 has h ≤ 255 and so lies in plane 0 alone, while without the split, only the differences from −128 to 127 do. Plane 1 then holds fewer nonzero bytes, and is made shorter by zstd. Recordings whose differences are larger than those of the Neuropixels 1.0 AP band, such as downsampled LFP, wideband recordings and the Neuropixels 2.0 AP band, gain the most (DECISIONS.md, "The split").

### 5.1 Integer Haar transform (mode 1)

The transform is the S-transform, a lifting scheme, applied along each Haar axis of a row, and then repeatedly to the low-pass part, until one value is left along each Haar axis. In this version G = C, so a row of a tile is a whole row of the chunk, and has the axes of section 2.

**One step** acts on n ≥ 2 values a[0], ..., a[n − 1]. With m = floor(n / 2), for each j < m it takes the even value e = a[2j] and the odd value o = a[2j + 1], and computes

- h = o − e,
- l = e + (h >> 1).

Both are computed modulo 2^w, and h is reduced modulo 2^w before it is shifted, so that (h >> 1) is the shift of the w-bit value read as signed. A reference implementation that computes in wider integers must reduce h before the shift. Otherwise it gives different values when o − e overflows w bits.

The step writes the high values h to positions n − m + j, the low values l to positions j, and, if n is odd, the unpaired last value a[n − 1] to position m. All positions are read before any is written.

**One level** acts on the active region of the row. Each Haar axis has an active length, which is the length of the axis at the first level. The active region holds the elements whose index along every Haar axis is less than the active length of that axis, with every index along the axes that are not Haar axes. The level takes the Haar axes in increasing order. For each one whose active length n is at least 2, it applies the step to every line of n elements of the active region along that axis. The step along one axis acts on the values that the step along the previous axis has written. The active region does not change during a level. After the level, each active length n becomes ceil(n / 2).

Levels continue while a Haar axis has an active length of at least 2. An axis whose active length has reached 1 is passed over by later levels. If every Haar axis has length 1, or there is no Haar axis, mode 1 changes no value.

The order of the axes is part of the format, because the shift in l rounds, so that another order can give other values.

For a row of 384 values with one axis, the levels act on the first 384, 192, 96, 48, 24, 12, 6, 3 and 2 positions. For a row of shape (5, 9) with two Haar axes, the active regions of the four levels are (5, 9), (3, 5), (2, 3) and (1, 2). The row of shape (2, 3)

```
10 12  7
14 20  9
```

with two Haar axes is transformed in three steps, along the first axis, along the second axis, and, in the second level, along the second axis on the active region (1, 2):

```
12 16  8        14  8  4        11 -6  4
 4  8  2         6  2  4         6  2  4
```

The inverse of a step computes e = l − (h >> 1) and o = h + e. The levels are inverted from the last to the first, and the axes within a level in decreasing order.

### 5.2 Ranks (value_map 1)

Each column j has a table of the K_j values that may occur in it, and a value is encoded as its position in the table. Converters of 10 or 12 bits whose output was rescaled to 16 bits, for example, leave gaps between the values that occur, and the ranks close them.

The content of the value map section (section 6.1) is

1. K_j − 1 for each column j = 0, ..., C − 1, as C unsigned 16-bit integers,
2. the tables of columns 0 to C − 1, one after the other, as unsigned 16-bit integers. The first entry of a table is its first value, and each later entry is the difference from the previous value, modulo 2^16.

K_j MUST be at most N. With E the sum of all K_j, the content is 2C + 2E bytes, which is at most 2C + 2C × min(N, 65,536). The value of code c in column j is entry i of the table of column j, counted from 0, where

```
i = min((c + floor(K_j / 2)) mod 2^16, K_j − 1)
```

Every code therefore gives a value, also in a damaged chunk. An encoder lists the distinct values of each column in increasing order as int16, so that the code of a value is its position minus floor(K_j / 2).

### 5.3 Step (value_map 2)

Software that rescales the integer codes of a converter by a factor that is not an integer, and rounds, stores values on a grid. This map holds the grid of each column instead of a table: a step a, an offset b and a rounding term e, each with 20 fraction bits.

The content of the value map section is

1. a for each column, as C signed 32-bit integers in byte planes (section 6.1),
2. b for each column, in the same form,
3. e for each column, in the same form,
4. the number X of exceptions, as an unsigned 64-bit integer,
5. the positions of the exceptions, as X unsigned 64-bit integers in byte planes,
6. the corrections of the exceptions, as X signed 8-bit integers,

which is 12C + 8 + 9X bytes, and MUST be at most D bytes, where D is the decoded size of the chunk, or 65,536 if that is more. The value of code k in its column, with k read as signed, is

```
g = floor((a + 2^19) / 2^20)
d = a − g × 2^20
u = d × k + b + (e if k ≥ 0, else −e − 1)    modulo 2^32, read as signed
value = g × k + (u >> 20)                    modulo 2^16
```

where u >> 20 is an arithmetic shift of the 32-bit value. The arithmetic of g and d is that of exact integers, because a + 2^19 can exceed 32 bits, and u is the exact sum taken modulo 2^32. The step is divided into its nearest integer g and the remainder d, from −2^19 to 2^19 − 1, so that a decoder needs only 32-bit arithmetic for each value. Every code has a defined value, but the value is that of the grid only if the exact sum is from −2^31 to 2^31 − 1. With d = −2^19 and b = 0, this holds for k from about −4095 to 4095, and the limit is larger in proportion for a smaller d. Values that need other codes are stored as exceptions, or the chunk uses another map. With e > 0, halves are rounded away from zero for codes of both signs.

The correction of an exception is then added, modulo 2^16, to the value at its position, which is r × C + j for column j of row r of the chunk (section 2). The positions MUST be strictly increasing and less than N × C.

### 5.4 Prediction (mode 2)

Mode 2 predicts each value from K values, the taps, in nearby columns of the same row and of the 4 rows before it, and from up to two signals that many columns share, with a weight for each of them and for each column. The taps differ between slots, which are the groups of columns that a probe converts at the same time.

The content of the predictor section (section 6.1) is

| Field | Type | Entries | Limits |
|---|---|---|---|
| S, the slot period in columns | unsigned 16-bit | 1 | 1 to 256, and at most C |
| W, the slot width in columns | unsigned 16-bit | 1 | At least 1, and divides S |
| F, the position of column 0 in the slot period | unsigned 16-bit | 1 | Less than S |
| K, the number of taps | unsigned 16-bit | 1 | 1 to 16 |
| Ks, the number of signals | unsigned 16-bit | 1 | 0 to 2 |
| H, the shift of the signals | unsigned 16-bit | 1 | 0 to 14, and 0 if Ks is 0 |
| Taps | pairs of δ, a signed 8-bit integer, and λ, an unsigned 8-bit integer | P × K, slot by slot | δ from −16 to 16, λ from 0 to 4 |
| Weights | signed 16-bit, in byte planes | (K + Ks) × C: tap by tap, then signal by signal | |
| Offsets | signed 32-bit, in byte planes | C | |
| Means | signed 16-bit, in byte planes | C | |
| U, the share of each column in the signals | signed 16-bit, in byte planes | C, if Ks > 0 | |
| V, the weights of the 8 earlier signals | signed 16-bit, in byte planes | S × 8, position by position, if Ks > 0 | |
| Z, the feedback | signed 16-bit, in byte planes | S × Ks, position by position | |

where P = S / W is the number of slots. The content is 12 + 2PK + 2(K + Ks)C + 6C bytes, and 2C + 16S + 2S × Ks bytes more if Ks > 0. It MUST be at most D bytes, the limit of section 5.3. The limits on S and on the content keep the memory and the time that a predictor takes in proportion to the values of the chunk, except in small chunks, and a decoder can check the limit on the content from the size that the frame declares, before it allocates memory for it. Column j is at position s = (j + F) mod S of period floor((j + F) / S), and in slot floor(s / W). For a whole row of a Neuropixels 1.0 probe, S is 24, W is 2 and F is 0. For Neuropixels 2.0, S is 32. F is not 0 when the first column of a chunk is not the first column of a slot period.

For every column j and every tap of its slot with λ = 0, column j + δ MUST be outside the chunk or in an earlier slot than column j. If Ks is 2, the weight of signal 1 MUST be 0 for every column of periods 0 to 3, because that signal is computed from these columns.

With x the values of the tile, or their codes if the chunk has a value map, the prediction p of x[r][j] is

```
A = offset[j] + sum over k < K of weight[k][j] × x[r − λ_k][j + δ_k]
              + sum over g < Ks of weight[K + g][j] × signal_g    modulo 2^32, read as signed
p = sat(A >> 10)
```

where (δ_k, λ_k) is tap k of the slot of column j, x is read as signed, A >> 10 is an arithmetic shift of the 32-bit value, and sat(v) = min(max(v, −32768), 32767). If r − λ_k is less than 0, mean[j + δ_k] takes the place of x[r − λ_k][j + δ_k], so that every tile can be decoded alone. A term whose column j + δ_k is less than 0 or at least C is 0. Then y[r][j] = x[r][j] − p, modulo 2^16.

If Ks > 0, a decoder keeps the last 8 values of the **shared signal**, M_1 (the latest) to M_8, which are 0 at the start of every tile. The shared signal has a value for each position of each row, whether or not the chunk has a column there, and in a row the positions follow each other in increasing order. With h = 2^(H − 1), or 0 if H is 0, and y read as signed, the signals at position s of row r are

```
signal_0 = sat((sum over i from 1 to 8 of V[s][i − 1] × M_i + 2^13) >> 14)
signal_1 = sat((sum over the columns j at position s in periods 0 to 3 of U[j] × y[r][j] + h) >> H)
```

and after the columns at position s have been computed, the next value of the shared signal is

```
sat((sum over the columns j at position s of U[j] × y[r][j] + sum over g < Ks of Z[s][g] × signal_g + h) >> H)
```

Each sum is taken modulo 2^32 and read as signed before its shift. signal_0 is the shared signal as predicted from its earlier values, and signal_1 what the first columns at the position show of it. U × y measures the part of the noise that the prediction missed, and the feedback adds the part that the signals removed. An encoder uses Z[s][g] = the sum over the columns j at position s of U[j] × weight[K + g][j] / 1024, rounded.

A decoder computes the rows in order, and within a row the positions in increasing order, with x[r][j] = y[r][j] + p. The columns at one position can be computed in parallel, and if Ks is 0, also those of one slot. The sums wrap, and p and the signals are limited to the range of int16, so any weights and any y give a defined result, also in a damaged chunk.

## 6. Byte layout

All integers in the header and the tile directory are unsigned and little-endian.

An encoded chunk is the header, then the value map section and the predictor section, if the chunk has them, then the tile directory, then the payload.

### 6.1 Header

| Offset | Size | Field | Meaning |
|---|---|---|---|
| 0 | 4 | magic | The bytes 0x44 0x5A 0x49 0x47 ("DZIG") |
| 4 | 1 | version_major | 0 for a draft |
| 5 | 1 | version_minor | 1 |
| 6 | 1 | dtype | Bits 0 and 1: log2 of the width in bytes (0 to 3). Bits 2 and 3: 0. Bit 4: 1 if signed. Bits 5 to 7: 0. The valid values are 0x00 to 0x03 (uint8 to uint64) and 0x10 to 0x13 (int8 to int64). |
| 7 | 1 | ndim | Number of dimensions, 1 to 32 |
| 8 | 1 | delta_axis | The difference axis, from 0 to ndim − 1, or 255 if the chunk has none |
| 9 | 1 | value_map | 0 for none, 1 for ranks (section 5.2), 2 for a step (section 5.3) |
| 10 | 1 | predictor | 0 for none, 1 for the predictor of section 5.4 |
| 11 | 1 | checksum | 1 if every directory entry has a checksum (section 6.2), or 0 if none has |
| 12 | 4 | block_rows | B |
| 16 | 4 | group_columns | G |
| 20 | 4 | haar_axes | The Haar axes, as a bit mask: bit i is 1 if axis i is a Haar axis. The bits of the difference axis and of axes from ndim up MUST be 0. |
| 24 | 8 × ndim | shape | n0, ..., nk as unsigned 64-bit integers |

The header is 24 + 8 × ndim bytes long, and the shape starts at a multiple of 8 bytes. value_map and predictor MUST be 0 unless dtype is 0x11 (int16) or 0x01 (uint16).

If value_map is not 0, the value map section follows the shape. If predictor is not 0, the predictor section follows the value map section, or the shape if there is none. Each section is

| Size | Field | Meaning |
|---|---|---|
| 8 | length | The length L of the frame, as an unsigned 64-bit integer |
| L | frame | One Zstandard frame that meets the conditions of section 6.3, except that its content size is that of the content |

The contents are defined in sections 5.2, 5.3 and 5.4. A field described as **in byte planes** holds byte 0, the least significant byte, of every entry, then byte 1 of every entry, and so on. The other fields hold their entries one after the other. All of them are little-endian. A chunk may have a predictor and no tile in mode 2.

The header names the Haar axes explicitly, whether or not they are the default of section 8 and whether or not a tile uses mode 1. For a chunk of shape (samples, channels), delta_axis is 0 and haar_axes is 2.

A decoder MUST reject a chunk whose version_major it does not support.

While version_major is 0, each version_minor is a separate format, because a draft may change in any way. An encoder MUST write the version_minor that it implements, and a decoder MUST reject a version_minor that it does not implement. Until the first release of a library that implements this specification, version 0.1 may itself change, and the test files are regenerated with each change. From that release, every change to the format gives a new version_minor.

From version 1.0, a minor version may only add features, such as a mode or a plane coding. A decoder that supports a version_major MUST decode every version_minor of it that it knows, and MUST reject a version_minor higher than the highest it knows. An encoder MUST write the lowest version_minor that defines every feature the chunk uses, so that a chunk that uses no feature of a later minor version can be read by older decoders.

### 6.2 Tile directory

The directory has one entry for each tile, in the order of section 4. Each entry is

| Size | Field | Meaning |
|---|---|---|
| 1 | transform | Bits 0 and 1: the mode, 0, 1 or 2 (section 5). Bits 2 to 4: the split s, 0 to 7 (section 5, step 4). Bits 5 to 7: 0. |
| 5 × (w / 8) | planes | For each byte plane k = 0, ..., w / 8 − 1 (section 6.3): 1 byte of plane coding, then 4 bytes of the length of the plane's data in the payload |
| 4, or 0 if the checksum field is 0 | checksum | The checksum of the tile, as an unsigned 32-bit integer |

so an entry has 1 + 5 × (w / 8) bytes, and 4 more if the checksum field of the header is 1. A tile in mode m with split s has the transform byte m + 4s.

The checksum of a tile is the lowest 32 bits of the 64-bit XXH3 hash, with a seed of 0 and the default secret ([the xxHash specification](https://github.com/Cyan4973/xxHash/blob/v0.8.4/doc/xxhash_spec.md), "XXH3 64-bits"), of these bytes, one after the other:

1. the 24 + 8 × ndim bytes of the chunk's header, as they are stored;
2. the R × Ct values of the tile, each as w / 8 bytes in little-endian order, in the order r = 0, ..., R − 1 and, within each row, i = 0, ..., Ct − 1. These are the values of the array that the chunk holds, after the value map, its exceptions (sections 5.2 and 5.3) and the addition of 2^15 to uint16 values (section 5).

The values are those that a decoder returns, so the checksum covers every plane coding, the low bits, the sections and the arithmetic of the decoder. The header is included because a change of its dtype, its shape or its difference axis can leave the bytes of the values the same and give them another meaning. The sections and the directory have no checksum of their own: a change in them either makes the values of a tile different, which the checksum of that tile detects, or leaves them the same.

### 6.3 Payload

For each tile, in the order of the directory, the payload holds the tile's low bits, and then, for each byte plane k = 0, ..., w / 8 − 1 in increasing order, the data of the plane, of the length given in the directory.

The low bits of a tile take ceil(R × Ct × s / 8) bytes, which is 0 bytes if s = 0. The low bits l of value number n = r × Ct + i are bits n × s to n × s + s − 1 of these bytes, with the least significant bit of l first, where bit b is bit b mod 8 of byte floor(b / 8). An encoder sets the bits after those of the last value to 0, and a decoder ignores them.

Byte plane k of a tile is the sequence of byte k (bits 8k to 8k + 7) of each high part h[r][i], in the order r = 0, ..., R − 1 and, within each row, i = 0, ..., Ct − 1. It has R × Ct bytes. Plane 0 holds the least significant bytes.

The plane coding is one of:

- 0, **stored**: the data is the plane itself, of length R × Ct.
- 1, **zero**: every byte of the plane is 0, and the data has length 0.
- 2, **zstd**: the data is exactly one Zstandard frame (RFC 8878), which begins with the magic number 0xFD2FB528 (the bytes 0x28 0xB5 0x2F 0xFD) and whose decoded content is the plane, with no skippable frames and no bytes after the frame. The frame MUST declare its content size (Frame_Content_Size), which MUST equal R × Ct. Its Dictionary_ID MUST be absent or 0, and a decoder MUST decode the frame with no dictionary. Its window size MUST NOT exceed 2^27 bytes (a frame with the Single_Segment_Flag set has no window descriptor, and its window size is its Frame_Content_Size, which is at most 2^27 bytes for a plane by section 4). The frame MAY carry the content checksum of RFC 8878, and a decoder MUST verify it if it is present, whatever the checksum field of the header is. Zstandard libraries differ in how they treat a second frame, trailing bytes and frames of the versions before RFC 8878 (some ignore them, some decode them), and libzstd's one-shot decompression does not enforce a maximum window size. A decoder therefore MUST parse the frame header itself and check every condition above, before or during decompression. To detect a second frame or trailing bytes, it checks that the compressed size of the first frame (for example, from ZSTD_findFrameCompressedSize) equals the length of the plane's data.

The encoder MAY choose the coding and the zstd level of each plane. Splitting the values into byte planes and coding each plane separately is what gives the format its ratio: for a recording whose time differences are small, the planes of high bytes are mostly 0 and are compressed to a few bytes, while the plane of low bytes holds the noise.

The offset of a tile's data in the payload is the sum of the lengths of the low bits and the planes of all earlier tiles, so a reader can locate any tile after reading the header and the directory.

## 7. Decoding requirements

Encoded chunks may come from untrusted sources. A decoder MUST reject the chunk, without reading or writing outside its buffers, if any of the following conditions holds. The conditions are numbered in the order in which a decoder can check them, and a decoder that reports which condition failed reports the first one that holds in this order. Each condition is checked for every tile before the next condition is checked. Sums and products are computed without wrapping around. A decoder that decodes only some tiles (see below) MUST still check every condition on the header and the directory, including the lengths of stored and zero planes and the sum of condition 10, condition 11, and conditions 12 and 13 for the tiles that it decodes. It need not read the zstd frames of other tiles.

1. The chunk is shorter than 24 bytes.
2. The magic does not match, or the version is not supported (section 6.1).
3. dtype is not one of the 8 valid values of section 6.1, ndim is 0 or above 32, delta_axis is neither less than ndim nor 255, value_map is above 2, predictor is above 1, value_map or predictor is not 0 and dtype is neither 0x11 nor 0x01, checksum is above 1, haar_axes has a bit set for the difference axis or for an axis from ndim up, or B is 0.
4. The chunk is shorter than the header of 24 + 8 × ndim bytes.
5. A dimension of the shape is 0, or the product of the shape or the decoded size in bytes exceeds 2^64 − 1.
6. G differs from C, or a tile has R × Ct greater than 2^27.
7. The size of the header, the sections and the directory exceeds 2^64 − 1, or the chunk is shorter than them. This includes a chunk that ends within the length of a section.
8. A mode or a plane coding is not known, the mode is 2 and predictor is 0, or one of bits 5 to 7 of a transform byte is set.
9. A stored plane has a length other than R × Ct, or a zero plane a length other than 0.
10. The sum of the lengths of the low bits and the planes of every tile differs from the length of the payload (no bytes may follow the last plane).
11. The frame of a section does not meet the conditions of section 6.3, is invalid or fails its checksum, or its content does not have the length or breaks a limit given in section 5.2, 5.3 or 5.4. The value map section is checked before the predictor section.
12. A zstd plane does not meet the conditions of section 6.3, its frame is invalid, it fails its checksum, or it decodes to a length other than R × Ct.
13. The checksum field is 1, and the checksum of a tile differs from that of its values (section 6.2).

A decoder MAY also reject a chunk that exceeds a limit set by its caller, such as a largest decoded size, or a limit of its platform, such as a decoded size or a workspace larger than the address space of a 32-bit platform. Conformance (section 10) is tested with no such limits.

A decoder MAY decode only the tiles that overlap a requested region of the chunk. If the chunk has checksums, it computes every value of each of these tiles, also of a tile of which only some rows are requested, because condition 13 needs them.

## 8. Encoder recommendations

These choices affect only the size and the speed, and every decoder must accept any other valid choice.

- The difference axis is the axis along which the values change least, which is time in most data. The default is axis 0. The Haar axes are by default every axis other than the difference axis. In excerpts of eight datasets, the Haar transform along latitude and longitude raised the ratio of two satellite grids by 7% and 23% over differences in time alone. Of six excerpts of microscopy, five were compressed best with no difference axis, by 4% to 8% over the best mode with differences in time, and the sixth with differences in time in mode 0 (DECISIONS.md, "The difference axis and the Haar axes"). Having no difference axis therefore suits images, and can also suit noisy movies. It makes the chunk one tile, so that no part of the chunk can be decoded alone.
- The longest tile has B0 = min(N, floor(2^27 / C), max(64, ceil(65,536 / (C × w / 8)), min(2000, floor(1,536,000 / (C × w / 8))))) rows, and the rows are divided into ceil(N / B0) tiles of nearly equal length, with B = ceil(N / ceil(N / B0)). For recordings of 17 to a few hundred int16 channels, this gives B0 = min(N, 2000), and a tile of 2000 rows of 384 int16 channels takes about 1.5 MB. For narrow rows, B0 rows hold at least 64 KiB (2048 rows of 16 int16 channels, 32,768 rows of one), and in a chunk of more than one tile, every tile but the last holds more than half as much, because in the benchmark, tiles of 2000 rows of one channel (4 kB) compressed 5% to 7% worse than tiles of 256 kB, while tiles of 2000 rows of 16 to 128 channels were within 0.4% of the best ratio and among the fastest to decode. For wide rows, such as the frames of an imaging movie, B0 is at least 64 where the limit of section 4 allows it, because the first row of each tile is stored without a difference. The floor of 64 rows is a guess that has not been measured. Tiles are not padded, so B need not divide N. The last tile is shorter than the others by fewer rows than the chunk has tiles, so it is much shorter only in a chunk of many tiles (with 16 int16 channels, a chunk of 4,190,210 rows is divided into 2046 tiles of 2048 rows and one of 2 rows). Tiles of equal length compress better than a long tile followed by a short one: in the benchmark, two LF recordings with chunks of 2500 rows of 384 channels compressed 0.8% and 1.0% better in two tiles of 1250 rows than in tiles of 2000 and 500 rows. The value 2000 was measured on Apple silicon only and is provisional until the measurements are repeated on x86-64 processors, many of which have 1 to 2 MB of L2 cache.
- Planes are coded with zstd at level 1, as zero when all their bytes are 0, and as stored when zstd does not make them shorter. With these rules and the encoding of a tile with s = 0 whenever its split would make it longer than its values (next item), an encoded chunk is never longer than its header and directory plus the size of the chunk, which bounds the size of the output. libzstd compresses fastest into a buffer of ZSTD_compressBound(R × Ct) bytes, slightly more than a plane, so an encoder compresses each plane into a scratch buffer of that size, or leaves that margin at the end of its output.
- The split of a tile is chosen by a rule from its zigzagged values z, of which there are n = R × Ct. First, s is the smallest value from 0 to 6 for which at most 1% of the values have z >>> s ≥ 256 (100 a ≤ n, where a is the number of such values), or 7 if there is none. Then, while s > 0 and 2^s × (c_0² + ... + c_(2^s − 1)²) > (1 + 1/8) × n², where c_v is the number of values with z AND (2^s − 1) = v, s is decreased by 1. The first step makes the high parts of 99% of the values fit in plane 0. The second keeps low bits that are far from uniform in the byte planes, where zstd can make them shorter: the sum is n² / 2^s if every combination of the low bits is equally common, and is larger otherwise. With w = 8, every z is less than 256, so s = 0. A tile whose split would make it longer than R × Ct × w / 8 bytes, which is possible when zstd cannot make the planes of the high parts shorter, is encoded with s = 0, so that the bound of the previous item holds.
- The encoder is configured in one of two ways. Either one mode is used for every tile, chosen when the dataset is created (for example, by encoding a sample of the data in each mode), or the first tile of each chunk is encoded in modes 0 and 1, both with s = 0, and the mode that gives the shorter tile (mode 0 if both are the same length) is used for every tile of that chunk. Likewise, either the rule for the split is used for every tile or for none, or the first tile is also encoded in the chosen mode with the split of the rule, and the rule is used for every tile of the chunk if that does not make the first tile longer, and s = 0 otherwise. The trial of the split matters for values on a grid (section 5.3) that are encoded without a value map. Their low bits can pass the second step of the rule while their differences take few distinct values, which zstd exploits only when the values are not split. In the benchmark, a mode chosen once for each recording gave the same ratio as repeated trials on 48 of 51 recordings (DECISIONS.md).
- For int16 and uint16 values, a value map is chosen for each chunk before its modes. The step map is tried if the distinct values of every column lie on a grid with a step of at least 1.5, apart from a small number of exceptions, and ranks are tried otherwise. Unless the predictor is turned on (next item), the map is used only if it makes the chunk at least 10% shorter, with its section counted, because a chunk with a map can take longer to decode (DECISIONS.md, "Value maps have to save 10% by default"). Values that were rescaled before they were stored pass this threshold if the rescaling left most integers unused. Values do not pass it where the rescaling left only a few percent of the integers unused, or where a converter skips a few codes. A writer that turns the predictor on prefers short chunks, so the step map is then used wherever it is found, and ranks are used if they save at least about 1.5%, or 3% in a chunk with one set of weights for all columns. The encoder decides by encoding rows of the chunk with the map and without it, which it takes from four places in a chunk of 12,000 rows or more. Before this, without a predictor, it estimates the saving of a map from a sample of the rows, one in 16 or, in a shorter chunk, at least 512, and looks no further if the estimate is below 8%. The estimate compares the values that occur within one standard deviation of each column's mean with all the integers there. The sampled rows are not evenly spaced, because the data may be periodic. It skips the comparison for ranks for a long chunk whose columns use nearly every value near their mean, and for a chunk in which the columns together have more than one distinct value for every two values, because the table of the ranks would take more space than they save. Values of a converter of 14 bits, whose codes have few gaps, are therefore encoded without ranks, also when the predictor is on, and the encoder does not need to be told the number of bits.
- For int16 and uint16 values, a predictor is optional, and an encoder leaves it out by default, because mode 2 makes both encoding and decoding slower (DECISIONS.md, "Prediction is off by default"). It suits data that are written once and whose size matters most, such as archives. This item and the next two apply when the predictor is turned on. The predictor is fitted to each chunk, to the codes if there is a value map. Each slot has 8 terms, which are 8 taps, 7 taps and one signal, or 6 taps and two, with δ from −8 to 8. Each tap is the one that most reduces the variance that is left, summed as logarithms over up to 32 columns of the slot, and the weights of each column are those of least squares. The fit uses blocks of 256 rows, one for every 2000 rows of the chunk, but at least 8 if they fit and at most 32 (fewer in a chunk of more than 512 columns). The shares U, the weights V and Z, and the taps and weights are fitted in turn, starting from what taps with δ from −3 to 3 leave, until a turn saves less than 0.003 bits per value. The slot orders S = 24 and S = 32, both with W = 2, are compared by the length that they are expected to give. A chunk of at most 192 columns has S = 8 and W = 1, with which each column can be predicted from its neighbors of lower index, and which leaves fewer empty places in vectors of 16 values, or S = C and W = 1 if it has fewer than 8 columns. If S does not divide C, each multiple of 8 below S is compared as F, because a chunk of some of a probe's channels may start within a slot period. An encoder that is given the slot order of the probe can skip the comparison. Signals and S = 32 make decoding slower, so each is used only if it is expected to make the chunk at least about 0.25% shorter. The threshold of S = 32 depends on the number of columns.
- The weights of a predictor may be the same in every column. This suits images and maps, whose columns are alike, and short chunks, in which weights for each column take more space than they save. Such a predictor has S = 16, W = 1 and 8 taps, with δ from −3 to 3, or from −3 to −1 in the row to be predicted, and no signals. It is fitted to about 32,768 values spread over the chunk, less those that are missing or have a missing source. The lowest value of a chunk counts as a mark of missing values if at least one value in 1024 equals it and the next one is more than 100 above it. The weights of a slot add up to exactly 1024 if they then leave less after rounding, because otherwise a prediction misses by a part of the height of the values. The columns within 3 of either edge have weights of their own, for the sources that exist. A chunk of fewer than 512 rows is given one set of weights, and one of 4096 rows or more a set for each column. Between them, up to 128 columns from the middle of the chunk are encoded in both ways, and the shorter way is used. A chunk of fewer than 32 columns, or whose slot order is given, has weights for each column.
- Mode 2 is used for every tile of a chunk if it makes the first tile, with its share of the predictor section, at least 2% shorter, or 3% with one set of weights for all columns, than the best of the choices for modes 0 and 1 does, and otherwise the chunk has no predictor. It is not tried in a chunk of fewer than 64 columns, because a decoder that computes 16 columns at a time spends as long on a row of few columns as on one of 16 × S. In a chunk of 64 to 95 columns, it is tried only if the middle rows of the chunk, at most 4096 of them, take at least 6.25 bits for each value in the shorter of modes 0 and 1, because shorter values gain too little for the time that the prediction takes. These thresholds depend on the speed of the decoder.
- The bytes of a chunk without a predictor depend only on the chunk, the configuration and the version of the zstd library. The bytes of a chunk with a predictor may also depend on the build of the encoder and on the processor, because the weights are fitted in floating point. In both cases chunks can be encoded in any order and in parallel, and every decoder gives the same values.
- Checksums (section 6.2) are off by default, and an encoder offers them as an option. It computes them from the values that it was given, so that they also detect a mistake of the encoder. It writes no content checksums in zstd frames, with or without this option, because they cover fewer kinds of damage.
- The sections add to the length of a chunk, so the bound above does not hold for a chunk with sections. An encoder that promises the bound encodes a chunk that exceeds it again without sections.

## 9. Use in containers

A binding MUST reject a decoded header whose element type or shape differs from the type and the chunk shape that the container declares, before it writes any value, because the container's buffer is sized from the container's metadata.

An encoded chunk holds its own parameters, so the same bytes serve as an HDF5 chunk and as a Zarr chunk. A tool that refers to the chunks of an HDF5 file from Zarr, such as kerchunk or VirtualiZarr, translates the HDF5 filter and its cd_values into a Zarr codec configuration, and for this format, the codec's name is enough.

- **HDF5.** A filter with its own ID, registered with The HDF Group. The revision of the layout and the encoder's choices (B, the mode or the trial of section 8, the zstd level, the difference axis, the Haar axes, the use of the split's rule or its trial, the checksums, the value map, the predictor and the slot order) are stored as cd_values when the dataset is created. The filter callback receives neither the element type nor the chunk shape, so the filter's set_local callback appends them to cd_values, and its can_apply callback refuses types other than the little-endian integers of section 3. When a chunk is decoded, the parameters of the chunk are read from its header, and only the element type and the chunk shape are read from cd_values. The proposed layout, which section 11, question 4, leaves open until version 1.0, is

  | cd_values | Set by | Meaning |
  |---|---|---|
  | 0 | user | The revision of this layout, 1 |
  | 1 | user | B, or 0 for the value of section 8 |
  | 2 | user | The mode without a predictor, 0 or 1, or 255 for the trial of section 8 |
  | 3 | user | The zstd level |
  | 4 | user | delta_axis, or 255 for no difference axis |
  | 5 | user | haar_axes as the bit mask of section 6.1, or 0 for every axis other than the difference axis |
  | 6 | user | The split: 0 for none, 1 for the rule of section 8 in every tile, or 255 for its trial |
  | 7 | user | 1 to write the checksum of each tile (section 6.2), or 0 |
  | 8 | user | The value map: 0 for none, or 1 for the choice of section 8 |
  | 9 | user | The predictor: 0 for none, 1 for mode 2 in every tile, or 255 for the comparison of section 8 |
  | 10 | user | The slot order as S × 65,536 + W, or 0 to compare the orders of section 8 |
  | 11 | user | F, or 65,535 to compare the values of section 8 |
  | 12 | set_local | The dtype byte of section 6.1 |
  | 13 | set_local | ndim |
  | 14 to 13 + ndim | set_local | The chunk shape |

  For a (latitude, longitude, time) dataset, entry 4 is 2 and entry 5 is 3 (binary 011). A mask of 0 does not mean an empty set of Haar axes. A chunk is encoded without the Haar transform by setting entry 2 to mode 0. The set_local callback refuses axes that condition 3 of section 7 rejects.
- **Zarr v3.** An array-to-bytes codec, with a name registered in the Zarr codec registry and a JSON schema of its configuration. Its configuration holds the encoder's choices, each optional with the default of section 8, so that a configuration that gives only the codec's name is valid, and a decoder reads the parameters from the encoded chunk. For example,

  ```json
  {"name": "deltazig", "configuration": {"block_rows": 2000, "mode": "auto", "level": 1, "delta_axis": 2, "haar_axes": [0, 1], "split": "auto", "checksum": false, "value_map": "auto", "predictor": "none", "slot_order": "auto"}}
  ```

  mode is 0, 1 or "auto", the trial of section 8, and applies where mode 2 is not used. delta_axis is an axis, or null for no difference axis, and is 0 if it is not given. haar_axes is a list of axes, and holds every axis other than the difference axis if it is not given. An empty list that is given in the configuration gives the same chunk as mode 0 with haar_axes not given, whatever mode is, so the haar_axes field of its header holds every axis other than the difference axis. If haar_axes is not given, mode applies as it is given, also to a 1-dimensional chunk with delta_axis 0, which has no other axis. split is "none", "rule" (the rule of section 8 in every tile) or "auto" (its trial), and is "auto" if it is not given. checksum is true to write the checksum of each tile (section 6.2), and is false if it is not given. value_map is "none" or "auto" (the choice of section 8). predictor is "none", "always" (mode 2 in every tile) or "auto" (the comparison of section 8). slot_order is "auto" (the comparison of section 8) or an object with the keys period (S), width (W) and first (F, or "auto"). value_map and slot_order are "auto" and predictor is "none" if they are not given, and the three have no effect on element types other than int16 and uint16. The codec converts an array that it receives in big-endian byte order to little-endian before it encodes it.
- **WebAssembly.** The same C library compiled with Emscripten, with libzstd, for HDF5 readers such as h5wasm and Zarr readers such as zarrita.js.

## 10. Conformance

The directory `conformance/` holds the test files of this document, listed in `conformance/manifest.json`. Each is an encoded chunk with the array it decodes to (as a .npy file, or, for an array too large to store, such as the tile of 2^27 elements below, as a rule that generates it), or an encoded chunk that a decoder MUST reject. They cover at least:

- every element type, each mode, and the extreme values of each type;
- each split from 1 to 7 with each element type, tiles whose number of values is not a multiple of 8, a split with stored and zero planes, high parts whose discarded high bits are set, and low bits whose unused bits are set;
- each position of the difference axis in chunks of 2 and 3 dimensions, no difference axis (also in a chunk of 32 dimensions), one, two and three Haar axes, none, Haar axes with another axis between, before or after them, and difference and Haar axes numbered 31;
- ranks and step maps with extreme values and wrapping sums, step maps with exceptions, also with a correction of 0, predictors with other slot orders, 1 to 16 taps, no, one and two signals, sums that wrap and predictions that are limited to int16, and maps and predictors together, with each position of the difference axis;
- uint16 chunks with values from 0 to 65,535 and with ranks, a step map with exceptions, and a predictor that some tiles do not use;
- a predictor and a step map whose contents have the largest size that section 5.3 allows, one of them in a chunk of less than 65,536 bytes, and a predictor with S = C; and contents and slot periods one step above these limits;
- one column, a row of 1 to 33 columns, 383, 384 and 385 columns, and a 1-dimensional, a 3-dimensional and a 32-dimensional chunk;
- a last row block shorter than B, B greater than N, and a tile of exactly 2^27 elements;
- each condition of the zstd plane coding (section 6.3): two frames, a skippable frame, trailing bytes, a frame of a version before RFC 8878, no declared content size, a nonzero Dictionary_ID, and a window above 2^27 bytes;
- every plane coding, zstd frames with and without a content checksum, a zstd frame whose Unused_Bit is set, a stored plane that zstd could have made shorter, and a chunk with tiles in different modes;
- checksums of tiles with zstd, stored and zero planes, of a chunk whose difference axis is not the first, and of a chunk with a step map, exceptions and a predictor; and checksums that differ from those of the values, in the last tile, and in a tile before one that is not valid for another reason;
- sums and products that do not fit in 32 bits, such as plane lengths whose sum equals the payload length modulo 2^32 and a C that equals G modulo 2^32;
- a chunk whose first tile has an invalid zstd frame and whose directory or payload length also fails a condition, for which the condition of the directory or the payload length is reported, because those conditions are checked for every tile before any zstd frame;
- each condition of section 7, as a chunk that must be rejected. Each invalid file is labeled with the number of the condition that it violates, and no earlier condition holds for it.

A decoder conforms if it decodes every valid test file to its array and rejects every invalid one. An encoder conforms if every chunk it writes is decoded to its input by the reference decoder.

The reference decoder, `reference/deltazig_reference.py`, is written in Python with NumPy and the zstandard and xxhash packages, and follows this document step by step. It is slow, and it can be checked against this document by reading it. If any two decoders disagree on a valid chunk, the decoder that contradicts this document is wrong. If neither contradicts it, this document is ambiguous and must be corrected.

## 11. Open questions

1. **Checksums.** Section 6.2 defines an optional checksum of each tile, which is off by default. Whether an encoder should write it by default is open. The containers have checksums of the encoded bytes (HDF5's Fletcher32 filter, Zarr v3's crc32c codec), which detect damage in storage and do not detect a decoder that computes wrong values.
2. **Float data.** The format covers integers only. Two mappings of float32 values to integers are lossless, and they suit two kinds of data. Many float32 recordings hold integer codes of a converter multiplied by a gain, for example samples stored in volts. Their values lie on a grid of the gain's step, as do the rescaled integer values of section 5.3, so the codes could be recovered and the values recomputed exactly as float32(c × s), with a correction for each value that differs. That recomputation is exact on every platform only with IEEE 754 multiplication rounded to nearest, without fused multiply-add or the reassociation that compilers allow for speed. pcodec has a mode for such data (FloatMult, in version 1.1.0). Values that come out of filtering or resampling lie on no grid, and the bits of their mantissas are close to random. The bits of each value can be mapped one to one to an integer that orders as the float does, by inverting the bits other than the sign bit of negative values and reading the result as a signed integer. Time differences of those integers are small while the values stay within one power of two, and the byte planes of the sign and the exponent can be compressed, but no lossless codec can compress the low bytes of the mantissa much. Whether the format should define either mapping, or leave float data to a separate codec, is open.
3. **Limits.** Section 4 limits a tile to 2^27 elements, but a chunk may still have any number of rows. Whether to also fix a maximum size of a chunk in the format itself, so that every decoder can accept every valid chunk.
4. **Stored configuration.** The layout of the HDF5 cd_values (the encoder's choices, the element type and the chunk shape, section 9) and of the Zarr codec's configuration in zarr.json. Both are stored in every file, so their layout is part of the format. Section 9 proposes a layout, with these points open: cd_values are unsigned, so negative zstd levels would need an offset or two's complement. Whether the layout needs a revision number is also open.
5. **Other tile codings.** A tile is coded only as byte planes. A coder that models the values directly, such as the adaptive range coder of [muxpred](https://github.com/rly/muxpred), would need a directory entry of another form. muxpred compressed the Neuropixels AP band 9% better than this format in the benchmark before mode 2 was added, but most of that gain comes from its prediction across channels, and the gain of its coder alone has not been measured.
6. **Encoding with a predictor.** Section 8 leaves the predictor out by default. Whether it should be on by default, for all data or for the kinds that gain the most, can change until version 1.0, and the choice does not affect decoders. When it is on, section 8 fits it to every chunk, which takes most of the time of encoding. Whether the taps, or the whole predictor, can be fitted once for a recording and passed to the encoder without lowering the ratio has not been measured. The thresholds of section 8 for mode 2 (2%, 3% with one set of weights for all columns, and 6.25 bits in chunks of 64 to 95 columns), and whether to try a predictor on LFP and on probes other than Neuropixels, are open as well: on LFP of other probes, the prototype of mode 2 gave ratios 1% to 6% lower than modes 0 and 1 (`DECISIONS.md`, "Value maps and prediction").
7. **Corrupted zstd frames.** Condition 12 requires a decoder to reject an invalid zstd frame, but libzstd does not detect every corruption of a frame that has no checksum, and its versions differ. In the C library's tests, on mutated test files, libzstd 1.5.5 and 1.6.0 each accepted a corrupted frame that the other rejected, and they decoded another corrupted frame to different bytes without reporting an error. RFC 8878 does not allow a match offset larger than the frame's Window_Size, but libzstd 1.6.0 accepts such a frame when it decodes the frame in one call into a buffer that holds the whole plane, as the C library and the reference decoder do, while its streaming decompression rejects the same frame. A decoder that keeps only a window of Window_Size bytes therefore rejects frames that these two decoders accept. Two decoders that use different versions of libzstd can therefore disagree on whether a corrupted chunk is valid and on its values. Whether condition 12, and condition 11 for the frames of the sections, should be limited to what a decoder can check for itself (the conditions of section 6.3, the checksum and the decoded length) is open. In a chunk with the checksums of section 6.2, decoders that disagree on such a frame still return no wrong values, except with a probability of about 1 in 2^32.
8. **Haar axes and trials.** The separable Haar transform along several axes has been measured on excerpts of eight datasets only (DECISIONS.md). Whether version 1.0 keeps it, or allows at most one Haar axis, should be decided after a benchmark on more imaging and geospatial data. The trial of section 8 compares modes only. Whether an encoder should also try a chunk with no difference axis, and whether a chunk with no difference axis should be divided into tiles, is open as well.
9. **A value map with one table for all columns.** Deferred to a minor version after 1.0, which section 6.1 allows. The ranks of section 5.2 have a table for each column, which takes too much space in an image. A list of the distinct values of the whole chunk, stored once, would take less, and made excerpts of satellite images shorter in a prototype that computed the sizes. It cannot replace the ranks, because the values that one channel leaves unused are used by others. A decoder of version 1.0 would reject the chunks that use it, and decode all others.
