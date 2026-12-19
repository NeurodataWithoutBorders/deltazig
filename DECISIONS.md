# Decisions

Each entry records what was chosen, the measurements behind it, and what was rejected. Entries are added by pull request, and an entry that is later reversed is kept, with a new entry that explains the reversal.

## A standalone format, not a Blosc2 filter (December 19, 2026)

**Chosen.** deltazig defines its own chunk format (`SPEC.md`), implemented by its own library, with HDF5, Zarr and WebAssembly bindings on top.

**Measurements.** In the ephys-lossless-compression benchmark, the time difference and zigzag followed by a byte split and zstd gave the same ratio as the blosc2-deltazig filter, within 0.3%, so Blosc2 adds nothing to the ratio. In a pilot on 15 one-second chunks from five series of that benchmark (one Apple M1 Max, one thread), a standalone C++ prototype that compresses the low and high byte planes of each block of 2,000 samples with zstd gave the ratio of blosc2-deltazig within 0.01%, and decoded at 2,359 MB/s against 2,177 MB/s without the Haar mode and at 1,848 MB/s against 1,892 MB/s with it.

**Rejected.** A registered Blosc2 filter: its chunks cannot be decoded without the B2ND metadata of the array, and readers would depend on the filter being part of c-blosc2. A transform codec followed by the standard Blosc codec, as a Zarr pipeline: in the same pilot it kept the ratio but decoded at 1,244 MB/s, because the transform and the compression are separate passes over the whole chunk.

## Byte planes, not bit planes (December 19, 2026)

**Chosen.** Each zigzagged value is split into bytes, and each byte plane is compressed separately with zstd.

**Measurements** (ephys-lossless-compression, `explored/README.md`). On the pilot set, the time difference and zigzag followed by a byte shuffle and zstd level 1 gave 3.45. A bit shuffle gave 3.24 at zstd level 1 and 3.37 at level 6. Packing each channel's values into blocks of 32 at the bit width of the largest gave at most 2.92. Sprintz, which packs bits, gave ratios 4% to 8% lower than the time difference with byte planes on the raw Neuropixels AP band. In the pilot of the previous entry, a split into 2 raw low bits, a byte plane and a packed 6-bit plane took 5.1% more bytes than byte planes.

**Reason.** zstd's entropy coder learns the distribution of each byte's values, which for the low byte of a small difference is the bell-shaped distribution of the noise. Bit planes code each bit position separately and lose the dependence between the bits of one value.

## Self-describing chunks with tiles (December 19, 2026)

**Chosen.** Each encoded chunk holds its type, shape, tile sizes and a directory of its tiles (`SPEC.md`, section 6), so that it can be decoded without the metadata of its container, and a reader can decode only the tiles that hold the channels it needs.

**Measurements** (ephys-lossless-compression draft, section 5.10). Reading 16 channels of 10 seconds of a 384-channel recording took 19 ms when only the overlapping blocks of 16 channels were decoded, against 102 ms for blocks of all channels.

## The name diffzig (December 19, 2026)

**Chosen.** diffzig, for the two steps that every mode shares (the time difference and the zigzag). On December 19, 2026, the name was not taken on PyPI, npm, crates.io or conda-forge.

**Rejected.** deltazz, the name of the Blosc2 filter, so that the two formats are not confused.

## The name deltazig (December 19, 2026)

**Chosen.** deltazig, for the same two steps, and the Blosc2 filter deltazz was renamed blosc2-deltazig, so that its name shows that it applies the transform of this format inside Blosc2. On December 19, 2026, deltazig was not taken on PyPI, npm, crates.io or conda-forge.

**Rejected.** diffzig (previous entry), because it is hard to say. Keeping deltazz for the filter beside deltazig, because the two names differ by two letters and would be confused.
