# Decisions

Each entry records what was chosen, the measurements behind it, and what was rejected. Entries are added by pull request, and an entry that is later reversed is kept, with a new entry that explains the reversal.

## A standalone format, not a Blosc2 filter (December 19, 2026)

**Chosen.** deltazig defines its own chunk format (`SPEC.md`), implemented by its own library, with HDF5, Zarr and WebAssembly bindings on top.

**Measurements.** In the ephys-lossless-compression benchmark ([`explored/README.md`](https://github.com/rly/ephys-lossless-compression/blob/5af88e1/explored/README.md), "deltazig's transform without Blosc2"), the time difference and zigzag followed by a byte split and zstd gave the same ratio as the blosc2-deltazig filter, within 0.3%, so Blosc2 adds nothing to the ratio. In a pilot on 15 one-second chunks from five series of that benchmark (one Apple M1 Max, one thread, [deltazz-benchmarks, `findings.md`](https://github.com/bendichter/deltazz-benchmarks/blob/fdf883b/findings.md)), a standalone C++ prototype that compresses the low and high byte planes of each block of 2,000 samples with zstd gave the ratio of blosc2-deltazig within 0.01%, and decoded at 2,359 MB/s, against 2,177 MB/s for blosc2-deltazig, without the Haar mode, and at 1,848 MB/s against 1,892 MB/s with it, so it was 8% faster without the Haar mode and 2% slower with it. The pilot's findings note that small timing differences may be noise, and in the benchmark, two configurations that decoded the same chunks differed in median decoding speed by up to 12%, so these differences do not favor either design. The pilot was run outside the shared benchmark and has not yet been rerun in it.

**Rejected.** A Blosc2 filter registered in c-blosc2. hdf5plugin already distributes Blosc2 under a registered HDF5 filter ID, so such a filter would need no new HDF5 filter ID. It was not chosen for three reasons. Zarr v3 has a codec for the original Blosc format but none for Blosc2, and numcodecs has none either, so Zarr would still need a new codec. The Blosc developers would have to accept and maintain the filter, while one small deltazig library can be the basis of the HDF5 filter, the Zarr codec and the WebAssembly build. The speed differences above are within noise, so speed does not favor the Blosc2 filter either. A transform codec followed by the standard Blosc codec, as a Zarr pipeline: in the same pilot it kept the ratio but decoded at 1,244 MB/s, because the transform and the compression are separate passes over the whole chunk.

## Byte planes, not bit planes (December 19, 2026)

**Chosen.** Each zigzagged value is split into bytes, and each byte plane is compressed separately with zstd.

**Measurements** (ephys-lossless-compression, [`explored/README.md`](https://github.com/rly/ephys-lossless-compression/blob/5af88e1/explored/README.md)). On the pilot set, the time difference and zigzag followed by a byte shuffle and zstd level 1 gave 3.45. A bit shuffle gave 3.24 at zstd level 1 and 3.37 at level 6. Packing each channel's values into blocks of 32 at the bit width of the largest gave at most 2.92. Sprintz, which packs bits, gave ratios 4% to 8% lower than the time difference with byte planes on the raw Neuropixels AP band. In the pilot of the previous entry, a split into 2 raw low bits, a byte plane and a packed 6-bit plane took 5.1% more bytes than byte planes.

**Reason.** zstd's entropy coder learns the distribution of each byte's values, which for the low byte of a small difference is the bell-shaped distribution of the noise. Bit planes code each bit position separately and lose the dependence between the bits of one value.

## Self-describing chunks with tiles (December 19, 2026)

**Chosen.** Each encoded chunk holds its type, shape, tile sizes and a directory of its tiles (`SPEC.md`, section 6), so that it can be decoded without the metadata of its container, as tools such as kerchunk and VirtualiZarr do when they read the chunks of HDF5 files outside the HDF5 library, and so that a reader can decode only the tiles that it needs. Column groups, which would let a reader decode only the channels that it needs, are deferred (next entry).

**Measurements** ([ephys-lossless-compression draft](https://github.com/rly/ephys-lossless-compression/blob/5af88e1/paper/draft.md), section 5.10). Reading 16 channels of 10 seconds of a 384-channel recording took 19 ms when only the overlapping blocks of 16 channels were decoded, against 102 ms for blocks of all channels. Through h5py, whose filter pipeline decodes whole chunks, blocks of 64 channels made reads 16% to 40% slower than blocks of all channels, and no reader in common use decodes only part of a chunk, so the gain needs readers that use the tile directory.

## One column group, and tiles of at most 2^27 values, in version 0.1 (December 20, 2026)

**Chosen.** In version 0.1, group_columns (G) must equal the number of columns, so a chunk has one column group, and the field is kept so that other values can be allowed in a later minor version. A tile has at most 2^27 values, so that each of its planes is at most 128 MiB. Every dimension of a chunk is at least 1.

**Measurements** (previous entry, and [ephys-lossless-compression draft](https://github.com/rly/ephys-lossless-compression/blob/5af88e1/paper/draft.md), section 5.8). No reader in common use decodes only part of a chunk, and through h5py, blocks of 64 channels made reads 16% to 40% slower than blocks of all channels. Blocks of 64 channels also decoded at 69% of the speed of blocks of all channels when whole chunks were read.

**Reason.** Column groups help only readers that decode part of a chunk, and none exists yet. Zarr v3 sharding already lets a reader fetch part of an array. The limit on tiles keeps every tile far smaller than a size at which its purpose (fitting in a cache) is lost, makes every zstd frame of the format decodable with a window of 2^27 bytes, and keeps the buffers of one tile within the 32-bit address space of WebAssembly. HDF5 and Zarr store no chunk with a dimension of 0, and NumPy cannot represent some shapes that contain a 0, so such chunks would only add cases to test.

**Rejected.** Column groups in version 0.1, until a reader that decodes only the needed tiles shows a gain. Tiles of up to 2^32 values, which the 4-byte plane lengths would allow.

## The integer Haar transform as a mode (December 19, 2026)

**Chosen.** Mode 1 applies the integer Haar transform (the S-transform) across the columns of each row of time differences (`SPEC.md`, section 5.1), so that a signal shared by neighboring columns is removed without a model of the probe.

**Measurements** ([ephys-lossless-compression draft](https://github.com/rly/ephys-lossless-compression/blob/5af88e1/paper/draft.md), section 5.9). On 51 multichannel recordings, the Haar mode raised the ratio of three of the four Neuropixels LF-band recordings by 17% to 38%, of a downsampled LFP recording by 10%, of three wideband recordings by 4% to 13%, of three of the twelve raw Neuropixels AP-band recordings by 6% to 35%, and of five of six rescaled recordings by 3% to 10%. On the other recordings it changed the ratio by −24% to +2%, and it lowered it most on recordings whose values lie on a grid. Tiles in the Haar mode were decoded more slowly on 42 of the 51 recordings, by up to 27%. A trial of both modes on the first chunk of each segment of 10 or 20 chunks gave ratios within 0.3% of choosing the mode for every chunk.

**Rejected.** The Haar mode for every tile, because it lowers the ratio on most AP-band recordings and on grid data.

## Mean prediction is not in version 0.1 (December 19, 2026)

**Chosen.** Version 0.1 defines modes 0 and 1. The mode values 2 and 3, and bytes 20 to 23 of the header, are reserved, so that mean prediction across columns can be added in a later minor version without changing the layout. Its draft definition is in sections 5.2 and 5.3 of [`SPEC.md` at commit dc17496](https://github.com/NeurodataWithoutBorders/deltazig/blob/dc17496/SPEC.md): mode 2 predicts each column from the mean of the columns before it, and mode 3 does the same within interleaved groups of columns, such as the channels that a Neuropixels 1.0 probe converts in the same time slot.

**Measurements** (ephys-lossless-compression, [`explored/README.md`](https://github.com/rly/ephys-lossless-compression/blob/5af88e1/explored/README.md), "Mean modes in deltazig"). The blosc2-deltazig prototype implements both modes. On 38 recordings, a choice among the four modes gave the same ratio as the choice between modes 0 and 1 on all but three: dwiel-np07-ap rose by 20% (from 2.79 to 3.34), ibl-cshl047-ap by 1.7% and mohapatra-m509-ap by 0.6%. On recordings whose values lie on a grid, the mean modes lowered the ratio by 19% to 29%, and the trials did not choose them. Blocks in the mean modes were decoded at a median of about 1.0 GB/s, against 1.6 GB/s for mode 0 in the same session. The gain on dwiel-np07-ap comes from noise tied to the probe's sampling slots. On the other recordings, the Haar mode already removed what a mean would.

**Rejected.** Modes 2 and 3 in version 0.1, because they raised the ratio by more than 2% on one recording of 38, and every decoder would have to implement and test them. Their addition should be reconsidered when recordings from another source show noise tied to the sampling slots, and the group parameters of mode 3 should then be measured for probes other than Neuropixels 1.0. If mode 3 is added, bytes 20 to 23 should be required to be 0 in a chunk with no tile in mode 3.

## Choosing the mode without state shared between chunks (December 19, 2026)

**Chosen.** An encoder uses either one mode for every tile, chosen when the dataset is created, or a trial of modes 0 and 1 on the first tile of each chunk, whose winner is used for every tile of that chunk (`SPEC.md`, section 8). Either way, the bytes of a chunk depend only on the chunk and the encoder's configuration.

**Measurements** ([ephys-lossless-compression draft](https://github.com/rly/ephys-lossless-compression/blob/5af88e1/paper/draft.md), section 5.9). On 48 of 51 multichannel recordings, a mode chosen once per recording from a trial on its first chunk gave the same ratio as trials repeated through the recording. On two recordings it gave a ratio 0.01% and 0.16% lower. On aind-790025-opto-ap, mode 0 won the trial in the first segment and mode 1 in the other two, so the ratio was 3.2% lower. Choosing the mode by encoding every whole chunk in both modes halved the median encoding speed. A trial on the first tile of each chunk has not been measured.

**Rejected.** A trial on every 64th chunk, whose winner is used up to the next trial. The Python writer of blosc2-deltazig used it in the benchmark: it compressed the chunks itself, in order, and wrote them with HDF5's direct chunk write. An HDF5 filter cannot do the same, because it is called with one chunk and its client data, with no chunk index and no state shared between calls. Applications may also write chunks in any order, and Zarr may encode them in parallel. The bytes of each chunk would also depend on which chunks had been written before it.

## A new format, with pcodec and WavPack as alternatives (December 19, 2026)

**Chosen.** deltazig is developed as a new format for raw multichannel recordings, although pcodec and WavPack compress them almost as well and can already be used in Zarr.

**Measurements** ([ephys-lossless-compression draft](https://github.com/rly/ephys-lossless-compression/blob/5af88e1/paper/draft.md), abstract and section 5, on one Apple M1 Pro, one thread). On 25 raw recordings, the harmonic mean ratio was 2.90 for the blosc2-deltazig prototype with the mode chosen by trials, 2.85 for pcodec at its default level 8 on transposed chunks, and 2.89 for WavPack level 3. Over the 25 raw recordings, the prototype decoded at a median of 1.6 GB/s, about twice as fast as pcodec and 21 times as fast as WavPack. The gap to pcodec differed by group: the median decoding speed was 2,020 against 772 MB/s on the Neuropixels AP band (2.6 times as fast), 1,180 against 848 MB/s on the LF band (1.4 times), 1,145 against 785 MB/s on the wideband recordings (1.5 times) and 1,010 against 772 MB/s on the rescaled AP band (1.3 times). Encoding differed more: in the groups of raw AP-band, LF-band and wideband recordings, the prototype's median encoding speed was 590 to 1,190 MB/s, against 100 to 140 MB/s for pcodec (4 to 9 times as fast) and under 55 MB/s for WavPack. pcodec compressed some data better: on the wideband recordings from other probes its ratio was 2.16 against 2.12, and on 20 rescaled Neuropixels AP-band recordings, 14 of which have values on a grid, pcodec at level 12 reached 2.68 against 2.38, because pcodec exploits the grid and deltazig does not.

**Reason.** The ratios on raw recordings are within 2% of each other, so the case for deltazig rests mainly on speed, first of decoding and then of encoding. A recording is written once and read many times: analyses such as spike sorting and motion correction read the raw data several times, and a decoder that is slower than a fast disk would slow them down, although this has not yet been measured in a full analysis. WavPack decodes at under 100 MB/s on one thread. Without the Haar mode, deltazig gives up some ratio to pcodec: in the pilot of the first entry, pcodec at level 8 gave 2.938 against 2.912 on the AP band and 4.262 against 4.108 on the LF band. The Haar mode more than recovers this where neighboring channels share a signal: on the four Neuropixels LF-band recordings of the benchmark, the prototype reached 4.71 against 4.14 for pcodec at level 12. On one of the four, jazayeri-perle-lf, pcodec at level 12 still gave the higher ratio, 5.73 against 5.14. pcodec also compresses floating-point data, which deltazig does not (`SPEC.md`, section 11). A second reason is that the data must stay readable for decades. The format is defined by `SPEC.md`, a few hundred lines, and by RFC 8878 for zstd, so a decoder can be written again from these documents alone.

**Rejected.** pcodec through an HDF5 filter, which is the strongest alternative, because it needs no new format. An HDF5 filter for pcodec has been proposed in [HDFGroup/hdf5_plugins#326](https://github.com/HDFGroup/hdf5_plugins/pull/326), and pcodec codecs for zarrita.js ([manzt/zarrita.js#479](https://github.com/manzt/zarrita.js/pull/479)) and zarr-matlab ([catalystneuro/zarr-matlab#45](https://github.com/catalystneuro/zarr-matlab/pull/45)) have been written. It was not chosen because the prototype decoded 1.3 to 2.6 times as fast, depending on the group of recordings, and encoded 4 to 9 times as fast. All of these speeds were measured on one Apple M1 Pro, and the pcodec filter has not been benchmarked through HDF5. This decision should be reconsidered if the gap in decoding speed is much smaller on x86-64 processors, or if the pcodec filter is distributed by hdf5plugin long before deltazig has two conforming decoders. WavPack, because it decodes at under 100 MB/s on one thread and has no HDF5 filter in hdf5plugin. VBZ, the registered HDF5 filter 32020 for nanopore signal data, which also takes differences and zigzag-encodes them before zstd, because in the pilot of the first entry it gave the same ratio (2.915 on the AP band) but decoded at 897 MB/s against 2,359 MB/s, and it has no transform across channels.

## The library in C (December 19, 2026)

**Chosen.** The library is written in C11, behind a plain C header. A second decoder is to be written in Rust from `SPEC.md`, without reading the C library, and with a pure-Rust zstd decoder, so that the two decoders do not share libzstd and can also disagree about zstd frames.

**Reason.** Every user of the library loads a C interface: HDF5 filter plugins, which h5py, MATLAB, HDFView, R and Julia load, Python bindings through ctypes or cffi, and WebAssembly builds through Emscripten. The core is small (validating the header and directory, two transforms for four widths, zigzag, splitting the planes, and calls to zstd), so the abstractions of C++ would add little. zstd, Blosc, LZ4, zfp and bitshuffle are also written in C. The transforms of blosc2-deltazig are in C and can be reused. The library is to have no global state, keep its zstd contexts in a context that the caller can reuse, decode into a buffer of the caller's type and shape, decode a region of tiles on request, give a bound on the encoded size, and return a distinct error code for each condition of `SPEC.md`, section 7.

**Rejected.** C++, because a C++ library needs a C wrapper for all of these users, and a plugin linked against one version of libstdc++ can fail to load in a program that ships another (MATLAB on Linux ships its own). Rust for the main library, because building hdf5plugin would then need a Rust toolchain, although pcodec's HDF5 filter is a Rust codec used through a C shim. Rust was chosen for the second decoder instead, because memory safety matters most in code that parses untrusted bytes, as a decoder for readers in the browser would, and because disagreements between two decoders written separately expose bugs and gaps in the specification.

## Little-endian values only (December 19, 2026)

**Chosen.** The library reads and writes values in little-endian byte order, and the HDF5 filter refuses datasets whose integer type is big-endian (`SPEC.md`, sections 3 and 9). Version 1.0 of the library supports only little-endian processors, and its build refuses big-endian targets such as s390x.

**Reason.** The processors in common use (x86-64, ARM, RISC-V, and POWER under Linux) are little-endian. The encoded bytes do not depend on the byte order of the values, so support for big-endian datasets and processors can be added to the library later, with a byte swap, without a change to the format.

**Rejected.** The byte order as a parameter of the library and an entry in the HDF5 cd_values, because it adds a code path and a stored field for data that no known user has. Big-endian integers do occur where data comes from FITS files (astropy returns them as big-endian arrays, and h5py keeps that byte order) or from older SEG-Y seismic files. Such data is converted to little-endian before it is written.

## The name diffzig (December 19, 2026)

**Chosen.** diffzig, for the two steps that every mode shares (the time difference and the zigzag). On December 19, 2026, the name was not taken on PyPI, npm, crates.io or conda-forge.

**Rejected.** deltazz, the name used while the transform was prototyped as a Blosc2 filter in rly/blosc2-deltazz (since renamed [rly/blosc2-deltazig](https://github.com/rly/blosc2-deltazig)), because it is hard to say.

## The name deltazig (December 19, 2026)

**Chosen.** deltazig, for the same two steps. On December 19, 2026, deltazig was not taken on PyPI, npm, crates.io or conda-forge.

**Rejected.** diffzig (previous entry), because it is hard to say.

**Accepted risk.** The name can be read as that of a project written in the Zig programming language. Zig has a small user base, mostly of systems programmers, which is unlikely to overlap with the users of this format, and the zig in the name refers to zigzag encoding.
