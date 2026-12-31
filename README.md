# deltazig

deltazig is a lossless compression format for multichannel integer time series, such as raw extracellular electrophysiology recordings. Each channel is replaced by its difference between consecutive samples. The differences of each sample can then be transformed across channels by an integer Haar transform, which removes a signal that neighboring channels share, or each value can be predicted from nearby channels and samples instead. The results are zigzag-encoded, their lowest bits can be stored apart, and the rest is split into byte planes, each of which is compressed with zstd. Each encoded chunk holds its own parameters, so it can be decoded without the metadata of any container, and all implementations are to share one specification and one set of test files.

**Status: draft.** The format is at version 0.x and may change in ways that make files written with it unreadable by later versions. Do not write deltazig data to public archives or keep the only copy of any data in it. Until the library's first release, version 0.1 itself may change, so chunks written with one commit may be rejected by a later one ([SPEC.md](SPEC.md), section 6.1).

- [SPEC.md](SPEC.md) defines the format.
- [DECISIONS.md](DECISIONS.md) records the design decisions and the measurements behind them.
- [AGENTS.md](AGENTS.md) holds the rules for contributors, people and coding agents alike, and names the maintainers.
- [The code of conduct](.github/CODE_OF_CONDUCT.md) applies to everyone who takes part.

## Why the format works

An extracellular electrophysiology recording holds one voltage trace for each recording site (a channel), sampled tens of thousands of times per second and stored as the integers that the analog-to-digital converter produced. A Neuropixels probe records 384 channels at 30 kHz, about 83 GB per hour.

**Consecutive samples of a channel are close.** The difference between consecutive samples removes each channel's level and leaves small numbers. Zigzag encoding maps small differences of either sign to small unsigned numbers (0, −1, 1, −2, 2 become 0, 1, 2, 3, 4). The high byte of a 16-bit value is then almost always 0, so zstd compresses the plane of high bytes to almost nothing and codes the plane of low bytes close to its entropy. On the Neuropixels and Frank lab recordings among six that were checked, the prototype came within 2% of the order-0 entropy of the zigzagged differences. It came less close on a recording with large values (7% over) and on one whose values lie on a grid (32% over). After the time difference, a better predictor along time gains little. On the AP band of four IBL probes, a fitted linear predictor of order 16 lowered the order-0 entropy by about 1% (4.52 against 4.57 bits per sample), and on the benchmark's twelve Neuropixels AP-band recordings, the per-channel model of muxpred, which combines such a predictor with an adaptive coder, compressed 4% better than the time difference (3.43 against 3.29).

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/deltazig-bytes-dark.png"><img src="docs/deltazig-bytes.png" alt="48 samples of one channel of a Neuropixels 1.0 AP-band recording, the high and low bytes of each sample without and with the time difference and zigzag encoding, and, for one tile of 2000 samples of 384 channels, the histograms of the high and low bytes and the size of each plane after zstd at level 1: 724 kB without the transform and 451 kB with it, of which the high bytes take 96 bytes." width="800"></picture>

**Neighboring channels share part of their signal.** Sites that are close together pick up the same slow field potentials and can pick up the same noise. The Haar mode transforms the values of all channels at one sample so that a shared signal ends up in a few values. It raised the ratio of three of four Neuropixels LF-band recordings by 17% to 39%. It lowered the ratio of most AP-band recordings, so the encoder chooses between the time difference alone (mode 0) and the Haar mode (mode 1). By default, the C library codes the first tile of each chunk in both modes and uses the mode of the shorter one for the whole chunk ([SPEC.md](SPEC.md), section 8). In the benchmark, the ratios with this trial were within 0.2% of those of the better fixed mode on 54 of 59 multichannel recordings ([benchmark draft at 81f56a0](https://github.com/rly/ephys-lossless-compression/blob/81f56a0/paper/draft.md), section 5.9). Because the first tile is coded twice, the trial lowered the median encoding speed by 7% on the AP band, whose chunks hold 15 tiles, and by 35% on the LF band, whose chunks hold two. Tiles in the Haar mode were also decoded up to 33% more slowly. A writer that knows the better mode for its data can fix the mode for a whole dataset and skip the trial.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/deltazig-haar-dark.png"><img src="docs/deltazig-haar.png" alt="The differences in time of 16 neighboring channels of a Neuropixels LF-band recording at one sample, all between −18 and −32, and the values after each of the four levels of the Haar transform. At each level, neighboring pairs are replaced by their mean, carried to the next level, and their difference, which is stored. After the last level, one value (−27) holds the shared signal and the other 15 values lie between −6 and 6." width="800"></picture>

**Channels that are converted together share noise.** A Neuropixels probe converts groups of channels at the same time, and part of their noise is the same. Mode 2 predicts each value of 16 bits from nearby channels of the same sample and from the samples before it, with weights that the encoder fits to each chunk and stores in it. Recordings that were rescaled before they were stored, and some converters, never produce certain values, so the encoder can also replace each value by a code without these gaps. In the ephys-lossless-compression benchmark, these steps raised the harmonic mean ratio of 17 recordings of the Neuropixels 1.0 AP band from 3.09 to 3.77, and the C library decodes such recordings more slowly with them ([DECISIONS.md](DECISIONS.md), "Value maps and prediction").

**The lowest bits of a noisy value are close to random.** In wideband recordings and the Neuropixels 2.0 AP band, the differences are larger, so many of them need a second byte, and the plane of high bytes is no longer mostly 0. Their lowest bits are noise, which zstd cannot compress. The encoder can therefore store the lowest few bits of each value of a tile as they are, and split the rest into byte planes, so that more of the values fit in one byte. The number of bits is chosen for each tile by a rule, and the rule is used in a chunk only if a trial on its first tile shows that the split does not make that tile longer, which it can on values that lie on a grid. In the ephys-lossless-compression benchmark, the split raised the ratio of the Neuropixels 2.0 AP band by 1.6% to 3.7%, of wideband recordings by up to 5.9% and of downsampled LFP recordings by up to 7.3%, and lowered none.

**The format is built for speed.** Analyses such as spike sorting read the raw data, often several times. NWB stores a recording as an array of shape (time, channels), and HDF5 and Zarr store arrays in row-major order, so the values of all channels at one sample lie together, as they do in the raw files of SpikeGLX and Open Ephys. The transforms work on these rows directly, with integer additions and subtractions that compilers vectorize. In the benchmark, zstd at level 1 decoded the two byte planes of six recordings at 2.5 to 3.4 GB/s on one thread ([benchmark draft at d7105b6](https://github.com/rly/ephys-lossless-compression/blob/d7105b6/paper/draft.md), section 5.1), and the C library decoded the Neuropixels AP band at a median of 2.4 to 2.7 GB/s in two runs ([benchmark draft at 81f56a0](https://github.com/rly/ephys-lossless-compression/blob/81f56a0/paper/draft.md), section 5.1, and [`results/split_timing.csv`](https://github.com/rly/ephys-lossless-compression/blob/30327d7/results/split_timing.csv) at commit 30327d7). Tiles of a few thousand rows fit in a processor's cache, and the tiles of a chunk can be decoded on several threads.

**Other data.** The same properties hold for many multichannel integer time series that are sampled fast compared with how quickly their signal changes, so the format may also suit EEG, ECoG and other intracranial recordings, multichannel audio, seismic arrays, and vibration or motion sensors. The axis along which differences are taken and the axes of the Haar transform are parameters (`delta_axis` and `haar_axes`), so chunks can also be stored as (channels, time), (frames, height, width) or (latitude, longitude, time). On excerpts of two satellite grids, the Haar transform along latitude and longitude raised the ratio by 7% and 23%. On five of six excerpts of microscopy, the best ratio was reached with no differences in time ([DECISIONS.md](DECISIONS.md), "The difference axis and the Haar axes"). The other kinds of data have not been tested.

The format does not cover floating-point data (`SPEC.md`, section 11). The measurements of electrophysiology are from the [ephys-lossless-compression](https://github.com/rly/ephys-lossless-compression) benchmark, and those of the satellite grids and microscopy from [`benchmarks/measure_axes.py`](benchmarks/measure_axes.py). Each step of the format is shown with interactive figures on the benchmark's [results page](https://rly.github.io/ephys-lossless-compression/#how).

## Implementations

- [`c/`](c/): a C library in C11 with a C API, which the HDF5 filter, the Zarr codec and the WebAssembly build are to call.
- [`reference/`](reference/): the reference decoder in Python and NumPy, which follows the specification step by step, with the encoder that writes the test files in [`conformance/`](conformance/).
- [`benchmarks/`](benchmarks/): the script that measures the choices of `delta_axis` and `haar_axes` on excerpts of imaging and geospatial data.

Planned:

- A decoder in Rust, with a pure-Rust zstd decoder, written in a repository that holds only the specification and the test files, as a second implementation (`AGENTS.md`). Compiled to WebAssembly, it could also serve browser readers such as Neurosift.
- An HDF5 filter, for HDF5 and NWB files read with h5py, PyNWB, MATLAB and other readers that load HDF5 filter plugins.
- A Zarr v3 codec, for zarr-python.
- A WebAssembly build, for HDF5 and Zarr readers in the browser, such as h5wasm and zarrita.js.

## Prototype

A prototype of the transform as a Blosc2 filter is at [blosc2-deltazig](https://github.com/rly/blosc2-deltazig). The format's compression ratio and speed are measured through the C library in the [ephys-lossless-compression](https://github.com/rly/ephys-lossless-compression) benchmark ([results](https://rly.github.io/ephys-lossless-compression/)).

## Related work

- The integer Haar transform of mode 1 is the S-transform, used in lossless image coding.
- Zigzag encoding maps small signed values to small unsigned values, as in Protocol Buffers.
- VBZ, Oxford Nanopore's registered HDF5 filter for nanopore signal data, also takes differences between consecutive values and zigzag-encodes them, then packs them with StreamVByte and compresses them with zstd (see DECISIONS.md).
- Sprintz (Blalock et al., 2018) also predicts each value from the previous sample of its channel, and packs the differences into bits rather than compressing byte planes (see DECISIONS.md).
- Blosc2's bytedelta filter takes differences between consecutive bytes of each shuffled byte stream, rather than between consecutive values of a channel.
- Audio codecs such as FLAC and WavPack remove the signal that the two channels of a stereo recording share. The Haar mode does the same across many channels.

## License

BSD 3-Clause. See [LICENSE](LICENSE).
