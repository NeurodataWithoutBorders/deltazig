# deltazig

deltazig is a lossless compression format for multichannel integer time series, such as raw extracellular electrophysiology recordings. Each channel is replaced by its difference between consecutive samples, optionally followed by a transform across channels, and the zigzag-encoded result is split into byte planes that are compressed with zstd. The format is meant to be used as an HDF5 filter, as a Zarr v3 codec, and from WebAssembly, with one specification and test files shared by all implementations.

**Status: draft.** The format is at version 0.x and may change in ways that make files written with it unreadable by later versions. Do not write deltazig data to public archives or keep the only copy of any data in it.

- [SPEC.md](SPEC.md) defines the format.
- [DECISIONS.md](DECISIONS.md) records the design decisions and the measurements behind them.
- [AGENTS.md](AGENTS.md) holds the rules for contributors, people and coding agents alike.

The transform comes from the [blosc2-deltazig](https://github.com/rly/blosc2-deltazig) filter for Blosc2, and its compression ratio and speed were measured in the [ephys-lossless-compression](https://github.com/rly/ephys-lossless-compression) benchmark ([results](https://rly.github.io/ephys-lossless-compression/)).

## License

BSD 3-Clause. See [LICENSE](LICENSE).
