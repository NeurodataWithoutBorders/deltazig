# deltazig

deltazig is a lossless compression format for multichannel integer time series, such as raw extracellular electrophysiology recordings. Each channel is replaced by its difference between consecutive samples. The differences of each sample can then be transformed across channels by an integer Haar transform, which removes a signal that neighboring channels share. The results are zigzag-encoded and split into byte planes, and each plane is compressed with zstd. Each encoded chunk holds its own parameters, so it can be decoded without the metadata of any container, and all implementations share one specification and one set of test files.

**Status: draft.** The format is at version 0.x and may change in ways that make files written with it unreadable by later versions. Do not write deltazig data to public archives or keep the only copy of any data in it.

- [SPEC.md](SPEC.md) defines the format.
- [DECISIONS.md](DECISIONS.md) records the design decisions and the measurements behind them.
- [AGENTS.md](AGENTS.md) holds the rules for contributors, people and coding agents alike, and names the maintainers.
- [The code of conduct](.github/CODE_OF_CONDUCT.md) applies to everyone who takes part.

## Planned implementations

- A C library in C11 with a C API, which the HDF5 filter, the Zarr codec and the WebAssembly build call.
- A reference decoder in Python and NumPy, which follows the specification step by step.
- A decoder in Rust, written from the specification without reading the C library, as a second implementation that can disagree with the first. Compiled to WebAssembly, it could also serve readers in the browser, such as Neurosift, which open files from any source.
- An HDF5 filter, for HDF5 and NWB files read with h5py, PyNWB, MATLAB and other readers that load HDF5 filter plugins.
- A Zarr v3 codec, for zarr-python.
- A WebAssembly build, for HDF5 and Zarr readers in the browser, such as h5wasm and zarrita.js.

## Prototype

The transform has been prototyped as a Blosc2 filter, [blosc2-deltazig](https://github.com/rly/blosc2-deltazig), whose compression ratio and speed are measured in the [ephys-lossless-compression](https://github.com/rly/ephys-lossless-compression) benchmark ([results](https://rly.github.io/ephys-lossless-compression/)).

## Related work

- The integer Haar transform of mode 1 is the S-transform, used in lossless image coding.
- Zigzag encoding maps small signed values to small unsigned values, as in Protocol Buffers.
- Sprintz (Blalock et al., 2018) also predicts each value from the previous sample of its channel, and packs the differences into bits rather than compressing byte planes (see DECISIONS.md).
- Blosc2's bytedelta filter takes differences between consecutive bytes of each shuffled byte stream, rather than between consecutive values of a channel.
- Audio codecs such as FLAC and WavPack remove the signal that the two channels of a stereo recording share. The Haar mode does the same across many channels.

## License

BSD 3-Clause. See [LICENSE](LICENSE).
