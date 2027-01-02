# Decisions

Each entry records what was chosen, the measurements behind it, and what was rejected. Entries are added by pull request, and an entry that is later reversed is kept, with a new entry that explains the reversal.

## A standalone format, not a Blosc2 filter (December 19, 2026)

**Chosen.** deltazig defines its own chunk format (`SPEC.md`), implemented by its own library, with HDF5, Zarr and WebAssembly bindings on top.

**Measurements.** In the ephys-lossless-compression benchmark ([`explored/README.md`](https://github.com/rly/ephys-lossless-compression/blob/5af88e1/explored/README.md), "deltazig's transform without Blosc2"), the time difference and zigzag followed by a byte split and zstd gave the same ratio as the blosc2-deltazig filter, within 0.3%, so Blosc2 adds nothing to the ratio. In a pilot on 15 one-second chunks from five series of that benchmark (one Apple M1 Max, one thread, [deltazz-benchmarks, `findings.md`](https://github.com/bendichter/deltazz-benchmarks/blob/fdf883b/findings.md)), a standalone C++ prototype that compresses the low and high byte planes of each block of 2,000 samples with zstd gave the ratio of blosc2-deltazig within 0.01%, and decoded at 2,359 MB/s, against 2,177 MB/s for blosc2-deltazig, without the Haar mode, and at 1,848 MB/s against 1,892 MB/s with it, so it was 8% faster without the Haar mode and 2% slower with it. The pilot's findings note that small timing differences may be noise, and in the benchmark, two configurations that decoded the same chunks differed in median decoding speed by up to 12%, so these differences do not favor either design. The pilot was run outside the shared benchmark and has not yet been rerun in it.

**Rejected.** A Blosc2 filter registered in c-blosc2. hdf5plugin already distributes Blosc2 under a registered HDF5 filter ID, so such a filter would need no new HDF5 filter ID. It was not chosen for three reasons. Zarr v3 has a codec for the original Blosc format but none for Blosc2, and numcodecs has none either, so Zarr would still need a new codec. The Blosc developers would have to accept and maintain the filter, while one small deltazig library can be the basis of the HDF5 filter, the Zarr codec and the WebAssembly build. The speed differences above are within noise, so speed does not favor the Blosc2 filter either. A transform codec followed by the standard Blosc codec, as a Zarr pipeline: in the same pilot it kept the ratio but decoded at 1,244 MB/s, because the transform and the compression are separate passes over the whole chunk.

## Byte planes, not bit planes (December 19, 2026)

**Chosen.** Each zigzagged value is split into bytes, and each byte plane is compressed separately with zstd.

**Measurements** (ephys-lossless-compression, [`explored/README.md`](https://github.com/rly/ephys-lossless-compression/blob/5af88e1/explored/README.md)). On the pilot set, the time difference and zigzag followed by a byte shuffle and zstd level 1 gave 3.45. A bit shuffle gave 3.24 at zstd level 1 and 3.37 at level 6. Packing each channel's values into blocks of 32 at the bit width of the largest gave at most 2.92. Sprintz, which packs bits, gave ratios 4% to 8% lower than the time difference with byte planes on the raw Neuropixels AP band. In the pilot of the previous entry, a split into 2 raw low bits, a byte plane and a packed 6-bit plane took 5.1% more bytes than byte planes.

**Reason.** zstd's entropy coder learns the distribution of each byte's values, which for the low byte of a small difference is the bell-shaped distribution of the noise. Bit planes code each bit position separately and lose the dependence between the bits of one value. Byte planes lose the same kind of dependence between the bytes of one value: the sum of the entropies of the low and the high byte exceeds the entropy of the 16-bit value by the information that the two bytes share. That is close to 0 when the high byte is almost always 0, and it grows when large values or values on a grid make the high byte vary. This is probably part of why the prototype came within 2% of the entropy of the zigzagged differences on the Neuropixels and Frank lab recordings that were checked, but 7% above it on one with large values and 32% above it on one whose values lie on a grid. zstd's own coding loss accounts for the rest, and the shared information has not been measured on these chunks.

## Self-describing chunks with tiles (December 19, 2026)

**Chosen.** Each encoded chunk holds its type, shape, tile sizes and a directory of its tiles (`SPEC.md`, section 6), so that it can be decoded without the metadata of its container, and a reader can decode only the tiles that hold the channels it needs.

**Measurements** ([ephys-lossless-compression draft](https://github.com/rly/ephys-lossless-compression/blob/5af88e1/paper/draft.md), section 5.10). Reading 16 channels of 10 seconds of a 384-channel recording took 19 ms when only the overlapping blocks of 16 channels were decoded, against 102 ms for blocks of all channels. Through h5py, whose filter pipeline decodes whole chunks, blocks of 64 channels made reads 16% to 40% slower than blocks of all channels, and no reader in common use decodes only part of a chunk, so the gain needs readers that use the tile directory.

## One column group, and tiles of at most 2^27 values, in version 0.1 (December 20, 2026)

**Chosen.** This entry partly reverses the previous one. In version 0.1, group_columns (G) must equal the number of columns, so a chunk has one column group, and the field is kept so that other values can be allowed in a later minor version. A tile has at most 2^27 values, so that each of its planes is at most 128 MiB. Every dimension of a chunk is at least 1.

**Measurements** (previous entry, and [ephys-lossless-compression draft](https://github.com/rly/ephys-lossless-compression/blob/5af88e1/paper/draft.md), section 5.8). No reader in common use decodes only part of a chunk, and through h5py, blocks of 64 channels made reads 16% to 40% slower than blocks of all channels. Blocks of 64 channels also decoded at 69% of the speed of blocks of all channels when whole chunks were read.

**Reason.** Column groups help only readers that decode part of a chunk, and none exists yet. With one column group, the tile directory still lets a reader decode a range of rows within a chunk, which has not been measured. Zarr v3 sharding already lets a reader fetch part of an array. The limit on tiles keeps every tile far smaller than a size at which its purpose (fitting in a cache) is lost, makes every zstd frame of the format decodable with a window of 2^27 bytes, and keeps the buffers of one tile within the 32-bit address space of WebAssembly. HDF5 and Zarr store no chunk with a dimension of 0, and NumPy cannot represent some shapes that contain a 0, so such chunks would only add cases to test.

**Rejected.** Column groups in version 0.1, until a reader that decodes only the needed tiles shows a gain. Tiles of up to 2^32 values, which the 4-byte plane lengths would allow.

## The integer Haar transform as a mode (December 19, 2026)

**Chosen.** Mode 1 applies the integer Haar transform (the S-transform) across the columns of each row of time differences (`SPEC.md`, section 5.1), so that a signal shared by neighboring columns is removed without a model of the probe.

**Measurements** ([ephys-lossless-compression draft](https://github.com/rly/ephys-lossless-compression/blob/5af88e1/paper/draft.md), section 5.9). On 51 multichannel recordings, the Haar mode raised the ratio of three of the four Neuropixels LF-band recordings by 17% to 38%, of a downsampled LFP recording by 10%, of three wideband recordings by 4% to 13%, of three of the twelve raw Neuropixels AP-band recordings by 6% to 35%, and of five of six rescaled recordings by 3% to 10%. On the other recordings it changed the ratio by −24% to +2%, and it lowered it most on recordings whose values lie on a grid. Tiles in the Haar mode were decoded more slowly on 42 of the 51 recordings, by up to 27%. A trial of both modes on the first chunk of each segment of 10 or 20 chunks gave ratios within 0.3% of choosing the mode for every chunk.

**Rejected.** The Haar mode for every tile, because it lowers the ratio on most AP-band recordings and on grid data.

## The difference axis and the Haar axes (December 24, 2026)

**Chosen.** Two parameters of the chunk, stored in its header, name the axis along which differences are taken (delta_axis, or none) and the axes of the Haar transform (haar_axes), as [proposed in issue 1](https://github.com/NeurodataWithoutBorders/deltazig/issues/1#issuecomment-7926080996). The defaults are axis 0 and every other axis. With several Haar axes, the transform is separable: each level visits every Haar axis once, and the next level acts on the low-pass part along all of them (`SPEC.md`, section 5.1). A chunk with the defaults whose row has at most one axis longer than 1, such as a (time, channels) chunk, has the same tile directory and payload as a chunk written before this change, and differs from it only in bytes 20 to 23. A chunk in mode 1 whose row has two or more axes longer than 1 does not, because its row was transformed before as one sequence of C values. A chunk written before this change has 0 in bytes 20 to 23, which means no Haar axis, so if it has tiles in mode 1, they are decoded to wrong values without an error.

**Measurements** ([`benchmarks/measure_axes.py`](benchmarks/measure_axes.py), on one Apple M5 Max, one thread, libzstd 1.6.0). Each excerpt was encoded as one chunk by the C library, with the B, the zstd level and the trial of the split of section 8. The numbers are compression ratios. "One axis" is the transform of the flattened row, as one sequence of C values, which was the transform before this change. "Last axis" is the transform along the last axis alone, and "each axis" along every axis but the difference axis. With no difference axis, "axes after 0" leaves axis 0 out of the Haar axes, and "every axis" is the default. The columns "last axis" and "every axis" were measured on an Apple M1 Pro, on which the other columns gave the same ratios.

| Excerpt | Shape | mode 0 | mode 1, one axis | mode 1, last axis | mode 1, each axis | no delta, mode 0 | no delta, mode 1, axes after 0 | no delta, mode 1, every axis |
|---|---|---|---|---|---|---|---|---|
| two-photon, DANDI:000871 | 64 × 512 × 512 | 1.551 | 1.470 | 1.468 | 1.458 | 1.621 | 1.544 | 1.525 |
| two-photon, DANDI:000219 | 500 × 159 × 161 | 2.991 | 2.919 | 2.918 | 2.937 | 3.236 | 2.948 | 3.036 |
| two-photon, DANDI:000402 | 500 × 140 × 140 | 1.418 | 1.414 | 1.413 | 1.413 | 1.427 | 1.473 | 1.472 |
| C. elegans, DANDI:001075 | 57 × 512 × 512 | 3.005 | 2.948 | 2.929 | 2.927 | 3.183 | 3.174 | 3.189 |
| zebrafish plane, DANDI:000350 | 8 × 940 × 2048 | 3.134 | 3.162 | 3.107 | 3.101 | 2.839 | 3.354 | 3.374 |
| C. elegans volumes, DANDI:000541 | 32 × 256 × 128 × 21 | 44.814 | 30.348 | 37.565 | 31.860 | 35.319 | 28.524 | 34.159 |
| sea surface temperature, OISST | 30 × 720 × 1440 | 4.723 | 5.327 | 5.272 | 5.797 | 3.182 | 3.626 | 4.630 |
| infrared, GOES-16 band 13 | 12 × 1500 × 2500 | 2.246 | 2.331 | 2.331 | 2.413 | 1.906 | 2.277 | 2.395 |

- On the two satellite grids, the transform along latitude and longitude gave the best ratio, 10.0% and 3.5% above the transform along longitude alone, 8.8% and 3.5% above the transform of the flattened row, and 23% and 7% above mode 0.
- On the six microscopy excerpts, no choice with several Haar axes and differences in time was the best. Five were compressed best with no difference axis (two in mode 0 and three in mode 1), by 4% to 8% over the best choice with differences in time, and the sixth in mode 0 with differences in time.
- With no difference axis, the default Haar axes, which include axis 0, raised the ratio over the Haar axes after axis 0 on the two grids, DANDI:000219 and DANDI:000541, by 3% to 28%, and changed it by less than 1.3% on the other four.
- The machine was in use during the measurement, and the speeds of one chunk varied by a factor of two between runs, so only ratios of speeds within a run are given, over four runs on the sea surface temperatures. In mode 1, the chunk was decoded with two Haar axes at 61% to 74% of the speed with one axis. In mode 0, the chunk stored as (latitude, longitude, time) was decoded at 71% to 79% of the speed of the chunk stored as (time, latitude, longitude).

These are single excerpts, from outside the shared benchmark, which holds only electrophysiology. @rly reran the script on an Apple M1 Pro and obtained the same ratios in the columns that were first measured on the M5 Max. No run on an x86-64 processor is recorded. The measurements support having the parameters. They are not enough to choose defaults for imaging, or to settle that version 1.0 needs several Haar axes (`SPEC.md`, section 11, question 8).

**Reason.** The position of the time axis is set by the files that already exist and by the way they are read. Zarr's transpose codec could move it, but it copies the whole chunk, HDF5 has no such filter, and neither can give a Haar transform along two axes. Holding the axes in the header keeps chunks self-describing, so that the same bytes serve in HDF5 and in Zarr. No difference axis was included in this change because it costs little (the chunk is one row, so the tiles and the transform need no other case) and because it gave the best ratio on five of the eight excerpts.

**Rejected.**

- Each axis transformed through all of its levels before the next axis. On the first tile of each excerpt, transformed with NumPy (the last table of the script), it gave a lower ratio than the chosen order on all eight excerpts, by 0.6% to 28%.
- One level only. In the same table, it gave a lower ratio on the two satellite grids (by 1.5% and 4.3%) and on the zebrafish excerpt, and a higher one on the other five, which mode 0 compressed better than either.
- A header that marks the default Haar axes with a mask of 0. It would have left the existing test files unchanged, but it gives a chunk two forms of the same parameters, and a decoder a rule to apply. The options of the C library and the cd_values do use 0 for the default.
- A way to ask the C library or the HDF5 filter for an empty set of Haar axes. A mask of 0 means the default there, and with 32 dimensions and no difference axis no other value is free. An empty set would only give mode 1 the result of mode 0, so an empty list in the Zarr configuration or the reference encoder gives the chunk of mode 0. The format still allows mode 1 with no Haar axis, and the test file `axes_haar_none` covers it.
- Tiles for a chunk with no difference axis. They would need another axis along which to divide the chunk, or Haar axes that a tile cuts. This can be added in a later minor version.

## The split (December 21, 2026)

**Chosen.** Each tile has a split s from 0 to 7, stored in bits 2 to 4 of the byte that holds its mode. The low s bits of each zigzagged value are stored packed before the tile's planes, and the byte planes hold the rest of the value (`SPEC.md`, section 5, step 4, and section 6.3). The encoder chooses s for each tile by a rule, and a trial on the first tile of each chunk decides whether the rule is used in that chunk (`SPEC.md`, section 8). Splits of 8 or more are not defined, because a plane of random bytes stored as it is takes as many bytes as 8 random bits for each value, so a split of s + 8 gives a tile no shorter than a split of s. A split of 0 writes the same bytes as before the split was defined, so chunks written before it are still valid, and a decoder that does not know the split rejects a chunk that uses it (condition 8), because the bits that hold the split were required to be 0.

**Measurements of the rule** (ephys-lossless-compression [commit 149cad0](https://github.com/rly/ephys-lossless-compression/commit/149cad0), [`scripts/split_rules.py`](https://github.com/rly/ephys-lossless-compression/blob/149cad0/scripts/split_rules.py) and `results/split_rules.csv`). The rules were compared in an emulation of the byte planes of mode 0 in Python, with zstd at level 1 from libzstd 1.6.0, on the segments of all 62 recordings of the benchmark. The emulation's ratios match those of the C library in mode 0 within 0.004. The harmonic mean ratio of the 62 recordings was 2.531 with no split, 2.581 with the best split of each tile, and 2.567 with the rule and the trial of section 8. With the rule and the trial, no recording had a lower ratio than with no split, and 53 of the 62 came within 0.5% of the best split of each tile. The largest shortfall was on dwiel-np07-ap, at 9.7% (2.06 against 2.29), and the next largest were 2.8% on two rescaled Neuropixels 2.0 AP-band recordings. The trial of the mode chooses mode 1 for dwiel-np07-ap, which gave a ratio of 2.79 in the benchmark. In the benchmark, the configurations with and without the split wrote the same number of bytes for that recording, so the split was not used in mode 1 either, and in mode 1, the best split of each tile shortened the recording by less than 0.001% (below).

The emulation was repeated with the trial of the mode of section 8, so that each chunk is in the mode that deltazig-v0.1 chooses ([commit 921ae83](https://github.com/rly/ephys-lossless-compression/commit/921ae83), `results/split_rules_modetrial.csv`). Its ratios with the rule and the trial of the split matched those of deltazig-v0.1 in the benchmark within 0.005 on every recording. The harmonic mean ratio of the 62 recordings was 2.613 with no split, 2.662 with the best split of each tile, and 2.652 with the rule and the trial. No recording had a lower ratio than with no split, and 55 of the 62 came within 0.5% of the best split of each tile. On the 23 recordings whose tiles were mostly in mode 1, the rule and the trial gave 2.960, against 2.964 with the best split and 2.937 with no split, and the largest shortfall was 0.4% (buzsaki-cgm32-lfp). On the four raw Neuropixels LF-band recordings, the best split of each tile gave the same length as no split, and on dwiel-np07-ap, 1,071 bytes less in 248 MB. The largest shortfalls, 2.3% to 2.8%, were on recordings in mode 0 whose values lie on a grid: three rescaled Neuropixels 2.0 AP-band recordings and allen-vbn-1053709239-lf.

The first step of the rule takes the smallest split for which at most 1% of the values have a high part of 256 or more. That step alone gave a harmonic mean ratio of 2.546, against 2.474 for a threshold of 0.1% and 2.567 for 5%. Alone, it lowered the ratio of six recordings by 1.5% to 7.4% against no split, and the threshold of 5% lowered three by 1.5% to 3.8%. A threshold of 5% with the second step and the trial has not been tried. The second step lowers the split while its low bits are far from uniform, measured by the sum of their squared counts, which can be computed exactly in integers. With both steps and no trial, the mean was 2.561, and four recordings lost 1.5% to 3.9% against no split: aind-625749-np1-ap, aind-634568-np1-ap and aind-634569-np1-ap, whose values lie on a grid, and allen-vc-715093703-ap. The trial on the first tile restored all four.

**Measurements in the benchmark** (ephys-lossless-compression [commit 81f56a0](https://github.com/rly/ephys-lossless-compression/commit/81f56a0), configurations deltazig-v0.1 and deltazig-v0.1-nosplit, which differ only in the split, on chunks of one second, one Apple M1 Pro, one thread). The split raised the ratio of the eight rescaled Neuropixels 2.0 AP-band recordings by 1.6% to 3.7%, of five of the eight wideband recordings by 0.2% to 5.9%, of four of the five LFP recordings by 0.1% to 7.3%, and of the five Allen LF files, whose values lie on a grid, by 0.1% to 6.6%. It left the raw Neuropixels 1.0 AP and LF bands unchanged and lowered no recording. The harmonic mean ratio of the wideband group rose from 2.12 to 2.16, against 2.17 for pcodec at level 12 and 2.21 for muxpred, and that of the LFP group rose from 2.06 to 2.11. In the pilot cited in "Byte planes, not bit planes", a split of every value into 2 raw low bits, a byte plane and a packed 6-bit plane took 5.1% more bytes than byte planes. That pilot used five raw Neuropixels series (ibl-cshl047-ap, ibl-cshl047-lf, dwiel-np07-ap, jazayeri-perle-ap and jazayeri-perle-lf), whose differences are small. In the benchmark, the configurations with and without the split wrote the same number of bytes for all five, so the rule and the trial did not split their tiles, which agrees with the pilot.

**Measurements of speed** (ephys-lossless-compression [`scripts/split_timing.py`](https://github.com/rly/ephys-lossless-compression/blob/30327d7/scripts/split_timing.py) and [`results/split_timing.csv`](https://github.com/rly/ephys-lossless-compression/blob/30327d7/results/split_timing.csv), the C library at commit d590ae6, whose sources are those of 5790d99, one Apple M1 Pro, one thread). The benchmark at commit 81f56a0 measured the two configurations in separate runs, and on the twelve Neuropixels AP-band recordings, where they wrote the same bytes, deltazig-v0.1 was decoded 8% to 13% more slowly in each, so its speeds cannot be compared between the two configurations. The script therefore encodes and decodes every chunk with both configurations in turn, and the configuration that goes first alternates from one chunk to the next. On the 35 recordings where the two wrote the same bytes, the median ratio of their decoding speeds was 0.996 (0.94 to 1.01). The median decoding speed of deltazig-v0.1 on the Neuropixels AP band was 2,667 MB/s in this run, against 2,379 MB/s in the benchmark, so speeds from different runs can differ by about 12%.

When the rule gives s = 0 for the first tile of a chunk, the trial of the split computes the rule, transforms that tile again if the trial of the mode chose mode 0, and codes it only once. When the rule gives a split, the trial codes the first tile a second time, which costs most on chunks of few tiles. On the 35 recordings where the two configurations wrote the same bytes, the encoding speed was a median of 2.5% lower with the trial, and 1.3% lower on ibl-cshl047-ap, a chunk of which has 15 tiles. The encoding speed was 20% to 28% lower on the four LFP recordings whose ratio the split raised, whose chunks have one tile, and 18% to 26% lower on the five Allen LF files, whose chunks have two. The split changed the speed of decoding in both directions. On the eight rescaled Neuropixels 2.0 recordings, chunks were decoded 24% to 36% faster with it and encoded 14% to 32% faster, because zstd has less data to code (aind-602454-np2: 1,195 against 963 MB/s for decoding, 737 against 560 MB/s for encoding). On the wideband recordings, buzsaki-cgm32-128 and buzsaki-ms21-128, whose ratios rose by 5.9% and 3.6%, were decoded 30% and 7% faster, but buzsaki-e1513f1-128 and buzsaki-ymv07-64, whose ratios rose by 1.2% and 1.6%, were decoded 20% and 14% more slowly, and the other three, whose ratios rose by less than 0.2%, 1% to 6% more slowly. On the four LFP recordings whose ratio the split raised, decoding was 0.3% to 13% slower.

**Rejected.** A split chosen by a trial of every split on every tile, which would code each tile eight times. A split chosen from the mean of the values (the floor of log2 of the mean, minus 0 to 4), which gave ratios 13% to 33% lower than no split on aind-625749-np1-ap. A guard on the Shannon entropy of the low bits, which gave the same ratios as the sum of squared counts within 0.004 but needs floating point, whose results may differ between platforms at the threshold, so that two encoders could write different bytes. Splits of more than 7 bits, for the reason above.

## Mean prediction is not in version 0.1 (December 19, 2026)

*Reversed in part by "Value maps and prediction" (December 30, 2026), which defines mode 2 as prediction from chosen taps. Mode 3 is reserved.*

**Chosen.** Version 0.1 defines modes 0 and 1. The mode values 2 and 3 are reserved, so that mean prediction across columns can be added in a later minor version. Its draft definition is in sections 5.2 and 5.3 of [`SPEC.md` at commit dc17496](https://github.com/NeurodataWithoutBorders/deltazig/blob/dc17496/SPEC.md): mode 2 predicts each column from the mean of the columns before it, and mode 3 does the same within interleaved groups of columns, such as the channels that a Neuropixels 1.0 probe converts in the same time slot. That draft put the two 16-bit parameters of mode 3 in bytes 20 to 23 of the header, which hold haar_axes ("The difference axis and the Haar axes"), so mode 3 would need another place for them.

**Measurements** (ephys-lossless-compression, [`explored/README.md`](https://github.com/rly/ephys-lossless-compression/blob/5af88e1/explored/README.md), "Mean modes in deltazig"). The blosc2-deltazig prototype implements both modes. On 38 recordings, a choice among the four modes gave the same ratio as the choice between modes 0 and 1 on all but three: dwiel-np07-ap rose by 20% (from 2.79 to 3.34), ibl-cshl047-ap by 1.7% and mohapatra-m509-ap by 0.6%. On recordings whose values lie on a grid, the mean modes lowered the ratio by 19% to 29%, and the trials did not choose them. Blocks in the mean modes were decoded at a median of about 1.0 GB/s, against 1.6 GB/s for mode 0 in the same session. The gain on dwiel-np07-ap comes from noise tied to the probe's sampling slots. On the other recordings, the Haar mode already removed what a mean would.

**Rejected.** Modes 2 and 3 in version 0.1, because they raised the ratio by more than 2% on one recording of 38, and every decoder would have to implement and test them. Their addition should be reconsidered when recordings from another source show noise tied to the sampling slots, and the group parameters of mode 3 should then be measured for probes other than Neuropixels 1.0. If mode 3 is added, the bytes that hold its parameters should be required to be 0 in a chunk with no tile in mode 3.

## Recovering the codes of values on a grid (December 20, 2026)

*Decided by "Value maps and prediction" (December 30, 2026), which adds a step and an offset for each column, with a list of exceptions in place of a plane of corrections.*

**Open.** The format does not model values on a grid. Whether it should was open question 6 of `SPEC.md` section 11, and it was to be decided after a C implementation of the recovery measured below had been timed. "Value maps and prediction" answers it. The script fits each channel's step on the first chunk of a recording, which is state shared between chunks (see "Choosing the mode without state shared between chunks"), so the C implementation has to fit the step on each chunk.

**Measurements** (ephys-lossless-compression [`scripts/grid_codes.py`](https://github.com/rly/ephys-lossless-compression/blob/7ec0f72/scripts/grid_codes.py) and [`results/grid_codes.csv`](https://github.com/rly/ephys-lossless-compression/blob/7ec0f72/results/grid_codes.csv), 30 chunks of one second from each recording, the C library at commit 12b738d with libzstd 1.6.0). The Allen Institute and AIND recordings were written by Open Ephys, which stores each value as the 10-bit or 14-bit code times the channel's step in units of 0.195 µV, rounded. The values of the Allen LF files that were checked were truncated toward zero instead (ephys-lossless-compression [commit d51badf](https://github.com/rly/ephys-lossless-compression/commit/d51badf)), so on a channel whose values cross zero, the values on one side of zero lie on a grid shifted by one unit. The step differs between the channels of a probe because of each channel's gain calibration, so the script fits a step for each channel on the first chunk and an offset for each channel in each chunk. It replaces each value by its code, recomputes the value from the code with the step and offset in fixed point with 20 fraction bits, and stores the difference from the original value in a plane of corrections. The codes and the corrections are each encoded with deltazig, and the step and offset add 8 bytes per channel. Each chunk keeps the shorter of this encoding and plain deltazig, plus one byte to say which. Every chunk was decoded back to its original values. On the 15 recordings whose values lie on a grid, the harmonic mean ratio rose from 2.11 to 2.78, against 2.49 for pcodec at level 12. The four AIND Neuropixels 1.0 recordings rose from 2.62 to 2.89 to between 3.45 and 3.58, the eight AIND Neuropixels 2.0 recordings from 1.76 to 2.00 to between 2.32 and 2.49, allen-vbn-1044385384-ap from 2.00 to 2.84, allen-dg-1187475832-ap from 2.45 to 3.45, and allen-vc-715093703-lf from 2.39 to 3.88. The fitted Neuropixels 1.0 steps differed from the nominal 625/52 by up to 0.1%, and with the nominal step for every channel, 13% of the values of allen-vbn-1044385384-ap needed a correction. With the fitted steps, between 0.001% and 1.5% of the values needed one. The values of allen-vc-715093703-ap do not lie on a grid, and every one of its chunks kept plain deltazig. The speed of the fit and of the decoder was not measured, because the script is written in Python. With the split ([`results/grid_codes.csv`](https://github.com/rly/ephys-lossless-compression/blob/81f56a0/results/grid_codes.csv) at commit 81f56a0, the C library at 5e2a820), plain deltazig gave 2.16 on the 15 recordings and the recovery 2.78. Four Allen LF files whose values lie on a grid were added to the benchmark later (commit e63b651), so the benchmark has 19 recordings on a grid, and the recovery has not been measured on those four.

**Accepted risk.** Until the format models the grid, the ratio of deltazig with the split on the 15 recordings above is 13% lower than that of pcodec at level 12 (2.16 against 2.49). In the benchmark at commit 81f56a0, it is 10% lower on the 20 rescaled Neuropixels AP-band recordings, 14 of which have values on a grid (2.42 against 2.68), and 20% lower on the five Allen LF files (2.36 against 2.96). The Allen Institute and AIND publish large collections of such recordings.

## Value maps and prediction (December 30, 2026)

**Chosen.** Three additions for int16 chunks, each optional for the encoder (`SPEC.md`, sections 5.2 to 5.4 and 6.1). Ranks replace each value by its position among the values that its column uses in the chunk. The step map replaces it by a multiple of the column's step. Mode 2 predicts each value from 1 to 16 values in nearby columns of the same row and of the 4 rows before it, and from up to two signals that many columns share, with weights for each column. A shared signal is a weighted sum of what the prediction left in the columns converted earlier, so a decoder computes it from values that it has decoded. The parameters are stored in one or two sections after the shape, named by header bytes 9 and 10, which were required to be 0 before this change. The bytes of a chunk without them do not change. Decoding uses integer arithmetic only. The predictor of the encoder has 8 terms: 8 taps, 7 taps and one signal, or 6 taps and two. The bytes of a chunk with a predictor may differ between builds. The version stays at 0.1, because no data has been written to archives.

**Measurements.** The sixth second (30,000 × 384 values) of the middle segment of each of 18 Neuropixels AP-band recordings of the shared benchmark, six of them from probes with 14 bits, with the C library at commit 24a4517, zstd level 1, libzstd 1.5.7, and one thread of a cloud Intel Xeon, as the median of 5 passes in which the builds took turns ([`scripts/chunk_timing.py`](https://github.com/rly/ephys-lossless-compression/blob/aa1a1b3/scripts/chunk_timing.py) and [`results/chunk_timing.csv`](https://github.com/rly/ephys-lossless-compression/blob/aa1a1b3/results/chunk_timing.csv)). "Before this change" is commit 3bea207. pcodec 1.1.0 at level 12 had the values of each channel together, and its times include the transpose.

| | Harmonic mean ratio | Median decoding, MB/s | Median encoding, MB/s |
|---|---|---|---|
| Before this change | 2.839 | 1618 | 918 |
| Value maps and prediction | 3.169 | 1066 | 170 |
| Value maps only | 2.937 | 1541 | 459 |
| pcodec, level 12 | 2.834 | 618 | 67 |

With both, the ratio rose on 17 chunks, by 3% to 42%, and is the same on allen-vc-715093703-ap. Every chunk decoded at least 1.32 times as fast as with pcodec, and encoded at least 1.8 times as fast. Encoding takes between 5 and 6 times as long as before this change, because the encoder computes covariances and tries a value map on every chunk.

These are harmonic mean ratios on all segments of the 94 recordings of the shared benchmark at its commit [e50c846](https://github.com/rly/ephys-lossless-compression/tree/e50c846), with libzstd 1.5.7 ([`scripts/library_ratios.py`](https://github.com/rly/ephys-lossless-compression/blob/aa1a1b3/scripts/library_ratios.py) and [`results/library_ratios.csv`](https://github.com/rly/ephys-lossless-compression/blob/aa1a1b3/results/library_ratios.csv)). Every chunk was decoded and compared with its values. The C library was at commit b70c6a3 for 62 recordings and at 24a4517 for the 32 that were added to the benchmark later, and the two differ in one comment. The ratios of pcodec 12 are those of the published results of the benchmark.

| Recordings | Before this change | Value maps and prediction | Value maps only | pcodec, level 12 |
|---|---|---|---|---|
| Neuropixels 1.0 AP band (24) | 3.239 | 3.839 | 3.574 | 3.343 |
| Neuropixels 2.0 AP band, 12-bit (19) | 3.532 | 3.907 | 3.533 | 3.484 |
| Neuropixels 2.0 AP band, 14-bit, as acquired (9) | 2.342 | 2.439 | 2.342 | 2.342 |
| Neuropixels 2.0 AP band, 14-bit, rescaled when saved (8) | 1.891 | 2.505 | 2.387 | 2.139 |
| Other Neuropixels AP band (3) | 3.582 | 3.795 | 3.582 | 3.577 |
| Neuropixels LF band (9) | 3.036 | 4.573 | 4.253 | 3.390 |
| LFP, other probes (5) | 2.112 | 2.136 | 2.112 | 1.927 |
| Wideband, other probes (8) | 2.155 | 2.175 | 2.154 | 2.174 |
| Single channels (3) | 3.453 | 3.500 | 3.500 | 3.496 |
| Processed before storage (6) | 3.158 | 3.242 | 3.158 | 3.139 |
| All (94) | 2.805 | 3.188 | 3.024 | 2.870 |

With both, no segment has a lower ratio than before. With value maps only, the three segments of buzsaki-yutamouse33-96 are 0.7% longer than before, because the encoder uses the step map without comparing it with the values themselves, and no other segment is longer. With both, nine recordings have a lower ratio than with pcodec 12: allen-vc-715093703-ap, which was re-referenced before storage, by 4.1%, and eight others by 1.7% at most. Four of these are wideband recordings of other probes, two are single channels, one is an LF-band recording, and one has 64 channels.

The encoder was developed on most of these recordings, so they are not an independent test of it. Of the 32 that were added later, prototypes had been measured on the 25 with Neuropixels 2.0. The other seven, with Neuropixels 1.0, were chosen before any of them was compressed, and were first measured after the predictor had been designed, although some thresholds of the encoder were set later, with timings that included them. On these seven, the harmonic mean ratio rose from 3.689 to 4.029 with both, by 4% to 16% for each recording, against 3.672 for pcodec 12.

On one Apple M1 Pro, with the C library at commit c92330e, libzstd 1.6.0 and one thread, up to three chunks of one second were timed from each of 29 Neuropixels AP-band recordings ([`results/chunk_timing_m1.csv`](https://github.com/rly/ephys-lossless-compression/blob/aa1a1b3/results/chunk_timing_m1.csv)). These are medians over the recordings, and the harmonic mean of their ratios.

| | Harmonic mean ratio | Median decoding, MB/s | Median encoding, MB/s |
|---|---|---|---|
| Before this change | 3.205 | 2512 | 1623 |
| Value maps and prediction | 3.474 | 1251 | 238 |
| Value maps only | 3.238 | 1958 | 862 |
| pcodec, level 12 | 3.163 | 762 | 141 |

With both, every recording decoded at 1.18 to 2.35 times the speed of pcodec 12, and encoded at 1.23 to 2.67 times. Value maps and prediction together cost more speed there than on the Xeon: in the median, a recording decoded at 52% of the speed before the change, and encoding took nearly 7 times as long.

The shared signals were studied on one chunk from each of the same 18 recordings, for nine of them another second, on which value maps and prediction give 3.172. They are used on 10 of these chunks. Without them, the harmonic mean ratio is 3.115, and the ratio of each of these chunks is 0.7% to 12% lower. If signals and S = 32 are used wherever they save anything, the harmonic mean ratio is 3.176, and the five chunks of 14-bit probes on which this raises the ratio, by 0.05% to 0.5%, decode 16% to 20% slower. The encoder therefore requires each to save about 0.25%.

The scripts of the tables are in the shared benchmark. Those of the other comparisons in this entry, which needed builds with other choices of the encoder, are not public. Nobody else has rerun any of them, so by the rules of `AGENTS.md` they do not count as findings yet.

In a chunk of 12,000 rows or more, the encoder judges ranks on 4096 rows, which it takes from four places in the chunk. The middle 4096 rows alone, which were used in the timing on the M1 Pro, gave an estimate of 2.1% on one chunk of ucl-al036-20200805-ap, a 14-bit recording with a large slow signal, on which ranks save 0.8%. With rows from four places, the estimate is 0.9%, so the chunk has no ranks. With its 384 columns and prediction, it decodes on the Xeon at 1.26 times the speed of pcodec 12, against 0.95 times with ranks.

**Reason.** The columns that a probe converts at the same time share noise, which neither the time difference nor the Haar transform removes. Values that were rescaled before they were stored, and the codes of converters that skip values, leave gaps, on which a predictor would spend bits. The taps are given for each slot and not for each column so that the columns of a slot can be decoded in parallel. Weights and taps are stored in each chunk, so that no state is shared between chunks.

**Rejected.** Ranks as the only value map, because the step map decodes faster on rescaled recordings at nearly the same ratio. On the two chunks that use it, ranks gave a ratio 1.7% lower and 2.0% higher, and decoded 28% and 13% slower. A step map as the only one, because the gaps of some converters do not lie on a grid. Weights that a decoder adapts from the values it has decoded, because errors of rounding would have to be equal on every machine. Requiring that equal input gives equal bytes on every build, because the weights are fitted in floating point.

**Not measured.** The threshold of 1.5% for ranks was measured on a prototype only. The estimate of the length assumes normally distributed residuals, and how far it is from the actual length was not measured. The effect of prediction on LFP of probes other than Neuropixels, on which a prototype gave ratios 1% to 6% lower than modes 0 and 1, so that mode 2 is compared with them for each chunk.

## Prediction is off by default (January 1, 2027)

**Chosen.** The encoder looks for a value map by default, and fits a predictor only when the writer asks for it. When it does, the rules of "Value maps and prediction", "Choices of the encoder for few columns" and "One set of weights for all columns" decide for each chunk whether mode 2 is used. Before this change, they did so by default. The format does not change, so every decoder still has to support mode 2. The default can change until version 1.0.

**Measurements** (from the tables of "Value maps and prediction"). The sizes are those of the harmonic mean ratios, and the speeds are medians on one thread of an Apple M1 Pro.

| | Length, 94 recordings | Length, 29 AP-band recordings | Decoding of the 29, MB/s | Encoding of the 29, MB/s |
|---|---|---|---|---|
| Neither value maps nor prediction | 100% | 100% | 2512 | 1623 |
| Value maps, ranks from 1.5% | 92.8% | 99.0% | 1958 | 862 |
| Value maps and prediction | 88.0% | 92.3% | 1251 | 238 |

**Reason.** In the median, prediction halves the decoding speed of AP-band recordings and encoding takes nearly 7 times as long, for chunks that are 8% shorter. Whether that is worth it depends on how the data are used, which the encoder cannot know. An archive, whose files are written once and often read over a network, gains from it. A program that reads raw data many times from a fast local disk, for example to train a model, or that reads many small parts at random, loses. Value maps alone give most of the gain on the recordings that gain the most, those in which a rescaling before storage left most integers unused. When the writer decides, the chunks of one dataset also decode at similar speeds.

**What the value maps cost.** They are used on 36 of the 94 recordings. On 19 of these, in which a rescaling before storage left most integers unused, they make the chunks 18% to 43% shorter. On 16 others they save 0.2% to 6.4%, and on buzsaki-yutamouse33-96 they cost 0.7%. None of the 29 recordings timed on the M1 Pro was rescaled. The 11 of them that have value maps are 0.3% to 6.4% shorter, and decode at 0.60 to 0.85 times the speed without them. The other 18 decode as fast as without them. The next entry therefore raises the threshold.

**Cost.** With the value maps of the table and no prediction, 40 of the 94 recordings have a lower ratio than with pcodec 12, by 10% on zenodo-14449576-np2, 5.8% on jazayeri-perle-lf and at most 4.1% on the others. With prediction, nine do. On the 19 excerpts of images and maps, the harmonic mean ratio is 2.144 without prediction and 2.265 with it.

**Rejected.** Mode 2 by default wherever it makes a chunk at least 2% shorter, as before this change. Mode 2 by default with a higher threshold, such as 5% or 10%. The encoder would still have to fit a predictor to most chunks to know what it saves, and the chunks of one recording could decode at very different speeds. pcodec makes a similar choice: its automatic choice of a delta encoding leaves out its linear prediction (`Conv1`) "due to decompression performance costs" ([pco 1.1.0](https://docs.rs/crate/pco/1.1.0/source/src/chunk_config.rs)).

## Value maps have to save 10% by default (January 1, 2027)

**Chosen.** Without a predictor, the encoder uses a value map only in a chunk that it makes at least 10% shorter, judged on a sample of the rows. Before this change, ranks had to save about 1.5%, and the step map was used wherever one was found. With a predictor, which a writer turns on for the shortest chunks, those rules still apply. The format does not change, and the threshold can change until version 1.0.

**Measurements** (the C library at commit 2164d3b with libzstd 1.5.7, on the 36 recordings of the shared benchmark that had value maps before this change, with [`scripts/library_ratios.py`](https://github.com/rly/ephys-lossless-compression/blob/6ba1b78/scripts/library_ratios.py) and [`results/library_ratios_default.csv`](https://github.com/rly/ephys-lossless-compression/blob/6ba1b78/results/library_ratios_default.csv)). Every chunk was decoded and compared with its values. The chunks of the other 58 recordings do not change. These are harmonic mean ratios.

| Recordings | Neither value maps nor prediction | Ranks from 1.5% | Maps from 10% (the default) | With prediction | pcodec, level 12 |
|---|---|---|---|---|---|
| Neuropixels 1.0 AP band (24) | 3.239 | 3.574 | 3.522 | 3.839 | 3.343 |
| Neuropixels LF band (9) | 3.036 | 4.253 | 4.223 | 4.573 | 3.390 |
| Neuropixels 2.0 AP band, 14-bit, rescaled when saved (8) | 1.891 | 2.387 | 2.387 | 2.505 | 2.139 |
| All (94) | 2.805 | 3.024 | 3.012 | 3.188 | 2.870 |

With the new threshold, 19 of the 25 recordings that were rescaled before they were stored have a value map in every chunk, and no other recording has one. In these 19, the rescaling left most integers unused. The other six are from the open data of AIND (682745, 741753, 790025, 796263, 836656 and 890751). Before they were stored, their values were divided by 12 or 15, which nearly undid the earlier scaling. At most 6% of the integers in the range of a channel never occur, and a map has little to save. No segment is longer than without value maps.

The 18 chunks of "Value maps and prediction" were timed again on the same Xeon ([`results/chunk_timing_default.csv`](https://github.com/rly/ephys-lossless-compression/blob/6ba1b78/results/chunk_timing_default.csv)). Two of them, from rescaled recordings, have a value map, and decode at 1.26 and 2.09 times the speed without it. The other 16 are as long as without value maps.

| | Harmonic mean ratio | Median decoding, MB/s | Median encoding, MB/s |
|---|---|---|---|
| Neither value maps nor prediction | 2.839 | 1605 | 971 |
| The default | 2.923 | 1541 | 524 |
| With prediction | 3.169 | 1091 | 180 |
| pcodec, level 12 | 2.834 | 665 | 72 |

Encoding takes 1.8 times as long as without value maps in the median, because the encoder scans every chunk for one, which the next entry changes. None of the 29 recordings timed on the M1 Pro for "Value maps and prediction" was rescaled, so their chunks are those without value maps, which decoded at 2512 MB/s in the median.

On all 94 recordings, with the harness of the shared benchmark and libzstd 1.6.0 on an Apple M1 Pro, the medians over the recordings were as follows ([`results/raw`](https://github.com/rly/ephys-lossless-compression/tree/908b081/results/raw)). These speeds are for other recordings than those of the table of the 29, and were measured in another way, so the two cannot be compared. The first row is commit 5e2a820, from before the choice of axes, and the next two are c532b73.

| | Median decoding, MB/s | Median encoding, MB/s |
|---|---|---|
| Neither value maps nor prediction | 1783 | 1124 |
| The default | 1841 | 719 |
| With prediction | 1148 | 227 |
| pcodec, level 12 | 776 | 128 |

In the median, a recording was encoded at 0.65 times the speed without value maps.

**Reason.** On the recordings other than these 19, ranks saved at most 6.4% and lowered the decoding speed by up to 40%, which is the trade that made prediction opt-in. On the two rescaled chunks that were timed, the step map raised the decoding speed, because zstd has less to decode. No recording saves between 6.4% and 17%, so any threshold in that range makes the same choice for each of them. The threshold was chosen on these recordings, so this does not show that it suits other data.

**Cost.** The harmonic mean ratio of the 94 recordings is 0.4% lower than with ranks from 1.5%. 47 of them have a lower ratio than with pcodec 12, in place of 40, by 10% on zenodo-14449576-np2 and jazayeri-perle-lf and at most 4.1% on the others.

**Rejected.** The same threshold when prediction is on, because a writer who turns it on has chosen short chunks over speed.

## Estimating the saving of a value map from a sample (January 1, 2027)

**Chosen.** Without a predictor, the encoder first estimates what a value map would save from one row in 16, or from at least 512 rows in a shorter chunk, and looks for a map only if the estimate is at least 8%. Before this change, it scanned every value of every chunk, and encoded 4096 rows with and without ranks wherever they were expected to save 0.3%. A map still has to save 10% in the comparison of the encoded rows. Chunks of fewer than 2048 rows are scanned in full. The format does not change.

**Measurements.** The 18 chunks of "Value maps and prediction" were timed again on the same kind of Xeon, with the C library at commit 07d8c71 ([`results/chunk_timing_default.csv`](https://github.com/rly/ephys-lossless-compression/blob/a800a7c/results/chunk_timing_default.csv)).

| | Harmonic mean ratio | Median decoding, MB/s | Median encoding, MB/s |
|---|---|---|---|
| Neither value maps nor prediction | 2.839 | 1649 | 921 |
| The default | 2.923 | 1656 | 876 |
| With prediction | 3.169 | 1064 | 168 |
| pcodec, level 12 | 2.834 | 626 | 68 |

In the median, encoding takes 1.06 times as long as without value maps, against 1.8 times before this change. Three chunks take longer, because their estimate is above 8%: the two that get a value map, at 1.7 and 4.0 times, and the one of allen-vc-715093703-ap, which was re-referenced before it was stored, at 2.0 times.

On all 94 recordings of the shared benchmark, every segment has the size that it had before this change, and every chunk was decoded and compared with its values. From all the rows of a chunk, the estimate is at least 24% on each of the 19 recordings that get a value map, which is three times the cutoff.

With the harness of the shared benchmark and libzstd 1.6.0 on an Apple M1 Pro, the medians over the 94 recordings were as follows ([`results/raw`](https://github.com/rly/ephys-lossless-compression/tree/0004f9c/results/raw)). The first row is commit 5e2a820, from before the choice of axes, and the next two are 6cd01a3, which scanned only chunks of fewer than 1024 rows in full.

| | Median decoding, MB/s | Median encoding, MB/s |
|---|---|---|
| Neither value maps nor prediction | 1783 | 1124 |
| The default | 1807 | 1052 |
| With prediction | 1140 | 222 |
| pcodec, level 12 | 776 | 128 |

In the median, a recording was encoded at 0.91 times the speed without value maps, against 0.65 times before this change.

The limit was raised from 1024 to 2048 rows after that run, in which three LFP recordings with chunks of 1250 rows were encoded at 0.77 to 0.83 times the speed from before this change. In such a chunk, the sample is half of the rows. It takes nearly as long as the scan, and shows gaps that the whole chunk does not have, so that the scan follows. On the Xeon, chunks from these recordings took 46% to 54% longer to encode than before this change at commit 6cd01a3, and at most 1% longer at e119bc8, which has the limit of 2048 rows. On the M1 Pro, the 14 LF and LFP recordings were timed at both commits in alternation. The four with chunks of 1250 rows were encoded 1.09 to 1.18 times as fast at e119bc8, and the others at 0.97 to 1.05 times the speed.

Commit e119bc8 also keeps the flags of the scan and their sum in local variables. On the Xeon, this removed a slowdown of 16% in chunks of 1000 rows, which are not sampled. On the M1 Pro, it made no measurable difference.

**Reason.** Values that no row of the chunk has are in no sample either, so the sample seldom hides the gaps that a map removes. Where it finds gaps that are not there, the scan of the whole chunk follows, and costs only time. The rows are not evenly spaced, because a sample with the period of the data could hold only rows of one kind.

**Rejected.** Choosing the map once for a recording, which would be state shared between chunks (see "Choosing the mode without state shared between chunks"). One row in 8, which took about 1 ms longer for each chunk of 30,000 × 384 values. A cutoff of 6%, which the estimates of one 14-bit recording exceeded.

## Choices of the encoder for few columns (December 30, 2026)

**Chosen.** Rules of the encoder when prediction is on, none of which changes the format. Mode 2 is not tried in chunks of fewer than 64 columns, nor in chunks of 64 to 95 columns whose middle rows take fewer than 6.25 bits for each value in the shorter of modes 0 and 1. In chunks of at most 192 columns, the predictor has S = 8 and W = 1, in place of a choice between S = 24 and 32 with W = 2. Mode 2 has to make the first tile at least 2% shorter than the best of modes 0 and 1.

**Measurements.** The 18 chunks of the first table of "Value maps and prediction", cut to 64 to 112 of their 384 columns, on the same Xeon, as the median of 7 passes ([`results/chunk_timing_few_channels.csv`](https://github.com/rly/ephys-lossless-compression/blob/aa1a1b3/results/chunk_timing_few_channels.csv)). The speed is relative to pcodec 1.1.0 at level 12 on the same chunks.

| Columns | Recordings | With these rules: decoding, ratio | Mode 2 in every chunk | Without mode 2 | pcodec 12: ratio |
|---|---|---|---|---|---|
| 64 | 12 with 12 bits | 1.61 to 2.82, 3.332 | 0.96 to 1.30, 3.621 | 1.63 to 2.82, 3.332 | 3.171 |
| 64 | 6 with 14 bits | 0.95 to 1.05, 2.432 | 0.95 to 1.04, 2.432 | 1.59 to 2.27, 2.347 | 2.325 |
| 80 | 12 with 12 bits | 1.73 to 3.07, 3.334 | 1.09 to 1.51, 3.632 | 1.74 to 3.09, 3.334 | 3.170 |
| 80 | 6 with 14 bits | 1.05 to 1.22, 2.432 | 1.05 to 1.21, 2.432 | 1.75 to 2.52, 2.345 | 2.323 |
| 96 | 12 with 12 bits | 1.34 to 2.39, 3.637 | 1.21 to 1.73, 3.644 | 1.83 to 3.42, 3.338 | 3.177 |
| 96 | 6 with 14 bits | 1.14 to 1.35, 2.435 | 1.13 to 1.33, 2.435 | 1.85 to 2.61, 2.347 | 2.325 |
| 112 | 12 with 12 bits | 1.38 to 2.41, 3.647 | 1.24 to 1.84, 3.654 | 1.89 to 3.51, 3.350 | 3.184 |
| 112 | 6 with 14 bits | 1.21 to 1.45, 2.437 | 1.22 to 1.43, 2.437 | 1.89 to 2.53, 2.348 | 2.326 |

In the 12 recordings with 12 bits, with 64 or 80 columns, the chunks that these rules give are 9% longer on average than those with mode 2, and decode 1.6 times as fast in the median.

With 192 columns, a choice between S = 24 and 32 raised the harmonic mean ratio from 3.151 to 3.172, and by 3.5% at most, and lowered the median decoding speed from 1023 to 766 MB/s. The script of the comparison with 192 columns is not public. Nobody else has rerun any of these measurements, so by the rules of `AGENTS.md` they do not count as findings yet.

**Reason.** Mode 2 is computed in vectors of 16 columns for each position of the slot period, so the time for a row does not fall in proportion to the number of columns. With S = 8, 128 columns fill the vectors, and 192 columns fill three quarters of them. zstd decodes long codes more slowly than short ones, so on the 14-bit recordings the prediction, which shortens them, costs a smaller part of the time.

**Rejected.** Mode 2 for the 12-bit recordings with 64 to 95 columns, whose ratio it would raise, because some of them would then decode more slowly than with pcodec 12. Modes 0 and 1 for the 14-bit recordings with 64 to 95 columns, because their ratio would fall below that of pcodec 12 on five of the six. With 64 columns they decode at about the speed of pcodec 12, from 5% slower to 5% faster.

**On an Apple M1 Pro**, nine recordings, three of them with 14 bits, decoded at these speeds relative to pcodec 12: 0.95 to 3.40 with 64 columns, 1.02 to 3.74 with 80, 1.06 to 1.52 with 96, and 1.05 to 1.59 with 112. With 64 columns, two of the 14-bit recordings are slower than pcodec 12, at 0.95 and 0.99 times its speed, and have a ratio 4.2% and 2.1% higher than without mode 2.

## Value maps and prediction for uint16 (December 30, 2026)

**Chosen.** A chunk of uint16 values may have a value map and a predictor, as one of int16 values may. If it has either, the encoder subtracts 2^15 from every value first, and the decoder adds it back last (`SPEC.md`, section 5). A chunk with neither is encoded as before this change.

**Reason.** Satellite images and the images of many cameras are uint16. Predictions are limited to the range of int16, so values on both sides of 32,768, read as int16, would be predicted across a jump of 65,536. With 2^15 subtracted, the order of the values is kept, and the value maps, the fit and the arithmetic of the decoder are those of int16. A chunk of int16 values and one of the same values plus 32,768 as uint16 differ only in the element type of the header, and in the checksums if they have them.

**Measurements** (up to 16 chunks of 1024 × 1024 for each of two Sentinel-2 L2A bands, whose values are below 10,000). The ratio rose from 1.947 to 2.027 (red) and from 1.805 to 1.843 (near infrared), which is that of the same values as int16. A predictor in every chunk gave 2.034 and 1.835. A Neuropixels chunk shifted to uint16 has the ratio of the int16 chunk, 3.983, against 3.536 without the change.

**Rejected.** A second set of rules for unsigned values in the predictor and the step map, which would need kernels of their own. Subtracting 2^15 in every uint16 chunk, which would change the bytes of chunks that gain nothing from it.

## A checksum of the values of each tile (December 30, 2026)

**Chosen.** An optional checksum for each tile, in its directory entry: the lowest 32 bits of the XXH3 64-bit hash of the chunk's header and of the tile's decoded values (`SPEC.md`, section 6.2). It is off by default. Before this change, the option for checksums set the content checksum of each zstd frame, which leaves stored planes, zero planes and low bits without one. A decoder still verifies a zstd content checksum that it finds, and the encoder does not write any.

**Reason.** Prediction computes each value from earlier ones, so damage spreads within a tile. A checksum of the values also detects a decoder that computes wrong values, which a checksum of the encoded bytes cannot. With one checksum for each tile, a reader that decodes some tiles can verify them. The header is in the hash because a change of the element type or of the difference axis can leave the bytes of the values as they are.

**Cost** (the 18 chunks of "Value maps and prediction", on the same Xeon). Decoding took 5.9% longer in the median (4.4% to 8.0%), encoding 1.2% longer, and a chunk was 4 bytes longer for each tile of 1.5 MB. On an Apple M1 Pro, decoding took 3.9% longer in the median of 29 recordings, and 3.2% to 4.1% with 64 to 112 columns.

**Rejected.** XXH64, which hashed 11.6 GB/s on a cloud Intel Xeon, against 20.9 GB/s for XXH3. CRC32C, which needs an instruction that WebAssembly does not have to be fast. A checksum of the whole chunk, which cannot be verified when some tiles are decoded. Leaving checksums to the containers, which have them for the encoded bytes only. XXH3 is a longer algorithm than either, but its author publishes a specification, and it has libraries for C, Python, Rust, Go, Java and JavaScript, so an author of a decoder does not have to write it.

## Limits of a section that scale with the chunk (December 30, 2026)

**Chosen.** The slot period S is at most the number of columns C, and the content of a step map or a predictor is at most the decoded size of the chunk, or 65,536 bytes if that is more (`SPEC.md`, sections 5.3 and 5.4).

**Reason.** Before this change, a chunk of a few hundred bytes with one row could hold a predictor whose tables took a decoder more than 100 times the memory of the values. The limits follow the size of the data and not the number of channels of a probe, so they leave room for chunks of other kinds with many columns. The encoder's own predictors and step maps are below them, because it fits them only to chunks of at least 64 rows.

**Rejected.** Fixed limits on C and S for chunks with a predictor, which would have excluded wide rows such as those of images.

## Choosing the mode without state shared between chunks (December 19, 2026)

**Chosen.** An encoder uses either one mode for every tile, chosen when the dataset is created, or a trial of modes 0 and 1 on the first tile of each chunk, whose winner is used for every tile of that chunk (`SPEC.md`, section 8). Either way, the bytes of a chunk depend only on the chunk and the encoder's configuration.

**Measurements** ([ephys-lossless-compression draft](https://github.com/rly/ephys-lossless-compression/blob/5af88e1/paper/draft.md), section 5.9). On 48 of 51 multichannel recordings, a mode chosen once per recording from a trial on its first chunk gave the same ratio as trials repeated through the recording. On two recordings it gave a ratio 0.01% and 0.16% lower. On aind-790025-opto-ap, mode 0 won the trial in the first segment and mode 1 in the other two, so the ratio was 3.2% lower. Choosing the mode by encoding every whole chunk in both modes halved the median encoding speed. With the C library (ephys-lossless-compression [commit bb9327d](https://github.com/rly/ephys-lossless-compression/commit/bb9327d), codec deltazig-v0.1, December 20, 2026), a trial on the first tile of each chunk gave ratios from 0.16% lower to 0.27% higher than the trials on every 64th chunk, on each of the 51 multichannel recordings. On the four Neuropixels LF-band recordings, whose chunks of 2500 rows have two tiles, the trial lowered the median encoding speed to 573 MB/s, against 606 MB/s for the trials on every 64th chunk.

**Rejected.** A trial on every 64th chunk, whose winner is used up to the next trial. The Python writer of blosc2-deltazig used it in the benchmark: it compressed the chunks itself, in order, and wrote them with HDF5's direct chunk write. An HDF5 filter cannot do the same, because it is called with one chunk and its client data, with no chunk index and no state shared between calls. Applications may also write chunks in any order, and Zarr may encode them in parallel. The bytes of each chunk would also depend on which chunks had been written before it.

## Tiles of nearly equal length (December 20, 2026)

**Chosen.** The encoder recommendation of `SPEC.md` section 8 divides the rows of a chunk into as many tiles as tiles of the longest recommended length would need, and makes them nearly equal in length.

**Measurements** (the C library, on one Apple M1 Pro). On jazayeri-perle-lf and npultra-zye0031-lf, whose one-second chunks have 2500 rows of 384 channels, two tiles of 1250 rows gave ratios of 5.133 and 5.115, against 5.091 and 5.065 for tiles of 2000 and 500 rows, and one tile of 2500 rows gave 5.135 and 5.122. In chunks of 1, 4 and 10 seconds of the Neuropixels LF band, the rescaled LF band and the LFP (ephys-lossless-compression [`scripts/long_tiles.py`](https://github.com/rly/ephys-lossless-compression/blob/710b8f0/scripts/long_tiles.py) and [`results/long_tiles.csv`](https://github.com/rly/ephys-lossless-compression/blob/710b8f0/results/long_tiles.csv), the C library at commit b93c930, whose sources are those of 5790d99), tiles of 4000, 8000 and 16,000 rows and of the whole chunk changed the ratio of each of the 14 recordings by −0.4% to +0.2% against the recommended tiles. They lowered the median encoding speed, on the LF band in chunks of 10 seconds from 769 MB/s with the recommended tiles to 474 MB/s with tiles of the whole chunk, because the trials of the mode and the split code the first tile more than once.

**Rejected.** Tiles longer than 2000 rows for chunks of many rows, because they did not raise the ratio and they lowered the encoding speed. Tiles of the longest length followed by a shorter last tile, because a short tile is compressed worse. The largest divisor of the number of rows, which the blosc2-deltazig prototype uses because Blosc2 pads a chunk to a whole number of blocks, because deltazig does not pad tiles.

## A new format, with pcodec and WavPack as alternatives (December 19, 2026)

**Chosen.** deltazig is developed as a new format for raw multichannel recordings, although pcodec and WavPack compress them almost as well and can already be used in Zarr.

**Measurements** ([ephys-lossless-compression draft](https://github.com/rly/ephys-lossless-compression/blob/5af88e1/paper/draft.md), abstract and section 5, on one Apple M1 Pro, one thread). On 25 raw recordings, the harmonic mean ratio was 2.90 for the blosc2-deltazig prototype with the mode chosen by trials, 2.85 for pcodec at its default level 8 on transposed chunks, and 2.89 for WavPack level 3. Over the 25 raw recordings, the prototype decoded at a median of 1.6 GB/s, about twice as fast as pcodec and 21 times as fast as WavPack. The gap to pcodec differed by group: the median decoding speed was 2,020 against 772 MB/s on the Neuropixels AP band (2.6 times as fast), 1,180 against 848 MB/s on the LF band (1.4 times), 1,145 against 785 MB/s on the wideband recordings (1.5 times) and 1,010 against 772 MB/s on the rescaled AP band (1.3 times). Encoding differed more: in the groups of raw AP-band, LF-band and wideband recordings, the prototype's median encoding speed was 590 to 1,190 MB/s, against 100 to 140 MB/s for pcodec (4 to 9 times as fast) and under 55 MB/s for WavPack. pcodec compressed some data better: on the wideband recordings from other probes its ratio was 2.16 against 2.12, and on 20 rescaled Neuropixels AP-band recordings, 14 of which have values on a grid, pcodec at level 12 reached 2.68 against 2.38, because pcodec exploits the grid and deltazig does not. With the C library (ephys-lossless-compression [commit bb9327d](https://github.com/rly/ephys-lossless-compression/commit/bb9327d), codec deltazig-v0.1, December 20, 2026, before the split of section 8 of `SPEC.md`), the ratios of the multichannel recordings were within 0.4% of the prototype's. With the split (ephys-lossless-compression [draft at 81f56a0](https://github.com/rly/ephys-lossless-compression/blob/81f56a0/paper/draft.md), section 5, the C library at commit 5e2a820, December 21, 2026), the median decoding speed was 2,379 MB/s on the Neuropixels AP band (3.0 times pcodec at level 8 on transposed chunks), 2,145 MB/s on the LF band (2.5 times), 1,237 MB/s on the wideband recordings (1.5 times) and 1,320 MB/s on the rescaled AP band (1.7 times). Its median encoding speed was 552 to 1,186 MB/s in the groups of raw AP-band, LF-band and wideband recordings, 3.8 to 8.3 times pcodec's.

**Reason.** The ratios on raw recordings are within 2% of each other, so the case for deltazig rests mainly on speed, first of decoding and then of encoding. A recording is written once and read many times: analyses such as spike sorting and motion correction read the raw data several times, and a decoder that is slower than a fast disk would slow them down, although this has not yet been measured in a full analysis. WavPack decodes at under 100 MB/s on one thread. Without the Haar mode, deltazig gives up some ratio to pcodec: in the pilot of the first entry, pcodec at level 8 gave 2.938 against 2.912 on the AP band and 4.262 against 4.108 on the LF band. The Haar mode more than recovers this where neighboring channels share a signal: on the four Neuropixels LF-band recordings of the benchmark, the prototype reached 4.71 against 4.14 for pcodec at level 12. On one of the four, jazayeri-perle-lf, pcodec at level 12 still gave the higher ratio, 5.73 against 5.14. pcodec also compresses floating-point data, which deltazig does not (`SPEC.md`, section 11). A second reason is that the data must stay readable for decades. The format is defined by `SPEC.md`, a few hundred lines, and by RFC 8878 for zstd, so a decoder can be written again from these documents alone.

**Rejected.** pcodec through an HDF5 filter, which is the strongest alternative, because it needs no new format. An HDF5 filter for pcodec has been proposed in [HDFGroup/hdf5_plugins#326](https://github.com/HDFGroup/hdf5_plugins/pull/326), and pcodec codecs for zarrita.js ([manzt/zarrita.js#479](https://github.com/manzt/zarrita.js/pull/479)) and zarr-matlab ([catalystneuro/zarr-matlab#45](https://github.com/catalystneuro/zarr-matlab/pull/45)) have been written. It was not chosen because the prototype decoded 1.3 to 2.6 times as fast, depending on the group of recordings, and encoded 4 to 9 times as fast, and the C library decoded 1.5 to 3.0 times as fast and encoded 3.8 to 8.3 times as fast. All of these speeds were measured on one Apple M1 Pro, and the pcodec filter has not been benchmarked through HDF5. This decision should be reconsidered if the gap in decoding speed is much smaller on x86-64 processors, or if the pcodec filter is distributed by hdf5plugin long before deltazig has two conforming decoders. WavPack, because it decodes at under 100 MB/s on one thread and has no HDF5 filter in hdf5plugin. VBZ, the registered HDF5 filter 32020 for nanopore signal data, which also takes differences and zigzag-encodes them before zstd, because in the pilot of the first entry it gave the same ratio (2.915 on the AP band) but decoded at 897 MB/s against 2,359 MB/s, and it has no transform across channels.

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

**Rejected.** diffzig (previous entry), because it is also hard to say.

**Accepted risk.** The name can be read as that of a project written in the Zig programming language. Zig has a small user base, mostly of systems programmers, which is unlikely to overlap with the users of this format, and the zig in the name refers to zigzag encoding.

## One set of weights for all columns (December 30, 2026)

**Chosen.** A choice of the encoder when prediction is on, which does not change the format. In chunks of fewer than 4096 rows, the encoder can give every column the same weights (`SPEC.md`, section 8). Such weights have to make the first tile 3% shorter than modes 0 and 1 do, and weights for each column 2%. In a chunk with one set of weights, ranks also need 3%, in place of 1.5%.

**Reason.** The columns of an image are alike, and weights for each column take 22 bytes per column, which a chunk of a few hundred rows does not win back. The chunk still stores the weights of every column, but zstd makes repeated ones short. The noisier tiles of images use a split, with which every mode decodes slowly, and mode 2 the most. Ranks can be what makes shared weights pay, so without the higher threshold for ranks, both together would be used for a gain below 3%.

**Measurements** (up to 16 chunks from each of 19 excerpts of elevation, satellite images and climate data, with libzstd 1.5.7, [`scripts/image_compression.py`](https://github.com/rly/ephys-lossless-compression/blob/aa1a1b3/scripts/image_compression.py) and [`results/image_compression.csv`](https://github.com/rly/ephys-lossless-compression/blob/aa1a1b3/results/image_compression.csv)). With weights for each column only, the harmonic mean ratio is 2.148 (a build that is not public), and it is 2.265 with the choice. The ratio rose in 16 of the 19 excerpts, by 6.5% in the median of all 19 and by up to 28% (500 hPa geopotential of ERA5), and fell in none. That of pcodec 1.1.0 at level 12, in the better of two orders of the values, is 2.250, and deltazig has the higher ratio in 11 excerpts. Before the value maps and the prediction, the harmonic mean was 2.143.

**The cost is decoding speed.** On the first chunk of each excerpt, on one thread of a cloud Intel Xeon, deltazig decoded at 0.53 to 0.89 times the speed of pcodec 12 on 11 of the 19, and at 1.10 to 1.83 times on the others. Without mode 2, it is slower on ten of these 11, at 0.66 to 0.95 times, because their tiles use a split. On an Apple M1 Pro, nine are slower than pcodec 12, at 0.64 to 0.96 times its speed, and the others decode at 1.07 to 1.55 times. Without mode 2, four are slower there, at 0.86 to just under 1 times.

In 324 chunk shapes of 512 to 3072 rows from the 18 Neuropixels recordings, one set of weights raised the ratio by 0.09% in the geometric mean, and lowered it by more than 0.2% in 6 of them, by 2.1% at most.

**Rejected.** A gain of 2% for one set of weights, which gives 2.268 on the excerpts, and a gain of 5%, which gives 2.257 and lowers the ratio of the Neuropixels chunk shapes by up to 5.7%. Trying both kinds of weights on the whole chunk, which would take longer to encode than a trial on 128 columns. Shared weights for more than 4096 columns, for which the encoder tries no predictor, have not been measured.
