# Decisions

Each entry records what was chosen, the measurements behind it, and what was rejected. Entries are added by pull request, and an entry that is later reversed is kept, with a new entry that explains the reversal.

## A standalone format, not a Blosc2 filter (December 19, 2026)

**Chosen.** deltazig defines its own chunk format (`SPEC.md`), implemented by its own library, with HDF5, Zarr and WebAssembly bindings on top.

**Measurements.** In the ephys-lossless-compression benchmark, the time difference and zigzag followed by a byte split and zstd gave the same ratio as the blosc2-deltazig filter, within 0.3%, so Blosc2 adds nothing to the ratio. In a pilot on 15 one-second chunks from five series of that benchmark (one Apple M1 Max, one thread), a standalone C++ prototype that compresses the low and high byte planes of each block of 2,000 samples with zstd gave the ratio of blosc2-deltazig within 0.01%, and decoded at 2,359 MB/s, against 2,177 MB/s for blosc2-deltazig, without the Haar mode, and at 1,848 MB/s against 1,892 MB/s with it, so it was 8% faster without the Haar mode and 2% slower with it. The pilot was run outside the shared benchmark and has not yet been rerun in it.

**Rejected.** A registered Blosc2 filter: its chunks cannot be decoded without the B2ND metadata of the array, and readers would depend on the filter being part of c-blosc2. A transform codec followed by the standard Blosc codec, as a Zarr pipeline: in the same pilot it kept the ratio but decoded at 1,244 MB/s, because the transform and the compression are separate passes over the whole chunk.

## Byte planes, not bit planes (December 19, 2026)

**Chosen.** Each zigzagged value is split into bytes, and each byte plane is compressed separately with zstd.

**Measurements** (ephys-lossless-compression, `explored/README.md`). On the pilot set, the time difference and zigzag followed by a byte shuffle and zstd level 1 gave 3.45. A bit shuffle gave 3.24 at zstd level 1 and 3.37 at level 6. Packing each channel's values into blocks of 32 at the bit width of the largest gave at most 2.92. Sprintz, which packs bits, gave ratios 4% to 8% lower than the time difference with byte planes on the raw Neuropixels AP band. In the pilot of the previous entry, a split into 2 raw low bits, a byte plane and a packed 6-bit plane took 5.1% more bytes than byte planes.

**Reason.** zstd's entropy coder learns the distribution of each byte's values, which for the low byte of a small difference is the bell-shaped distribution of the noise. Bit planes code each bit position separately and lose the dependence between the bits of one value.

## Self-describing chunks with tiles (December 19, 2026)

**Chosen.** Each encoded chunk holds its type, shape, tile sizes and a directory of its tiles (`SPEC.md`, section 6), so that it can be decoded without the metadata of its container, and a reader can decode only the tiles that hold the channels it needs.

**Measurements** (ephys-lossless-compression draft, section 5.10). Reading 16 channels of 10 seconds of a 384-channel recording took 19 ms when only the overlapping blocks of 16 channels were decoded, against 102 ms for blocks of all channels. Through h5py, whose filter pipeline decodes whole chunks, blocks of 64 channels made reads 16% to 40% slower than blocks of all channels, and no reader in common use decodes only part of a chunk, so the gain needs readers that use the tile directory.

## The integer Haar transform as a mode (December 19, 2026)

**Chosen.** Mode 1 applies the integer Haar transform (the S-transform) across the columns of each row of time differences (`SPEC.md`, section 5.1), so that a signal shared by neighboring columns is removed without a model of the probe.

**Measurements** (ephys-lossless-compression draft, section 5.9). On 51 multichannel recordings, the Haar mode raised the ratio of three of the four Neuropixels LF-band recordings by 17% to 38%, of a downsampled LFP recording by 10%, of three wideband recordings by 4% to 13%, of three of the twelve raw Neuropixels AP-band recordings by 6% to 35%, and of five of six rescaled recordings by 3% to 10%. On the other recordings it changed the ratio by −24% to +2%, and it lowered it most on recordings whose values lie on a grid. Tiles in the Haar mode were decoded more slowly on 42 of the 51 recordings, by up to 27%. A trial of both modes on the first chunk of each segment of 10 or 20 chunks gave ratios within 0.3% of choosing the mode for every chunk.

**Rejected.** The Haar mode for every tile, because it lowers the ratio on most AP-band recordings and on grid data.

## The name diffzig (December 19, 2026)

**Chosen.** diffzig, for the two steps that every mode shares (the time difference and the zigzag). On December 19, 2026, the name was not taken on PyPI, npm, crates.io or conda-forge.

**Rejected.** deltazz, the name used while the transform was prototyped as a Blosc2 filter in rly/blosc2-deltazz (since renamed [rly/blosc2-deltazig](https://github.com/rly/blosc2-deltazig)), because it is hard to say.

## The name deltazig (December 19, 2026)

**Chosen.** deltazig, for the same two steps. On December 19, 2026, deltazig was not taken on PyPI, npm, crates.io or conda-forge.

**Rejected.** diffzig (previous entry), because it is hard to say.
