# deltazig

deltazig is a lossless compression format for multichannel integer time series, such as raw extracellular electrophysiology recordings. Each channel is replaced by its difference between consecutive samples. The differences of each sample can then be transformed across channels, either by an integer Haar transform or by subtracting the mean of other channels, taken over all channels or over groups of channels, such as those that a Neuropixels probe digitizes at the same moment. The results are zigzag-encoded and split into byte planes, and each plane is compressed with zstd. Each encoded chunk holds its own parameters, so it can be decoded without the metadata of any container, and all implementations share one specification and one set of test files.

**Status: draft.** The format is at version 0.x and may change in ways that make files written with it unreadable by later versions. Do not write deltazig data to public archives or keep the only copy of any data in it.

- [SPEC.md](SPEC.md) defines the format.
- [DECISIONS.md](DECISIONS.md) records the design decisions and the measurements behind them.
- [AGENTS.md](AGENTS.md) holds the rules for contributors, people and coding agents alike.

## Planned implementations

- A C library with a C API, which the other implementations call.
- A reference decoder in Python and NumPy, which follows the specification step by step.
- An HDF5 filter, for HDF5 and NWB files read with h5py, PyNWB, MATLAB and other readers that load HDF5 filter plugins.
- A Zarr v3 codec, for zarr-python.
- A WebAssembly build, for HDF5 and Zarr readers in the browser, such as h5wasm and zarrita.js.

The transform comes from the [blosc2-deltazig](https://github.com/rly/blosc2-deltazig) filter for Blosc2, and its compression ratio and speed were measured in the [ephys-lossless-compression](https://github.com/rly/ephys-lossless-compression) benchmark ([results](https://rly.github.io/ephys-lossless-compression/)).

## License

BSD 3-Clause. See [LICENSE](LICENSE).
