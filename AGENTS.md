# Rules for contributors

These rules apply to people and to coding agents. Code can be written and benchmarked quickly, so the same work may be done twice, which costs little. What costs a lot is two implementations that disagree about the format. The rules below keep the format in one place.

## Maintainers and conduct

- The maintainers are Ryan Ly ([@rly](https://github.com/rly)) and Ben Dichter ([@bendichter](https://github.com/bendichter)).
- A pull request that changes `SPEC.md` or the test files in `conformance/` is merged after a maintainer other than its author has approved it. GitHub requests that review from the maintainers listed in `.github/CODEOWNERS`.
- Everyone who takes part follows the [code of conduct](.github/CODE_OF_CONDUCT.md).

## The specification is the contract

- `SPEC.md` is authoritative. If code and the specification disagree, the code is wrong, or the specification is ambiguous and must be corrected first.
- Any change to the format (the header, the tile directory, a mode, a plane coding, a rule for rejecting input) is made as a pull request to `SPEC.md`, approved by a maintainer other than its author, before or together with the code that implements it. A change to code alone must not change the bytes that are written or accepted.
- The format stays at version 0.x, and no deltazig data may be written to public archives, until the maintainers agree to release 1.0. Version 1.0 is released only when all of the following hold:
  - two decoders written from `SPEC.md` by different people, neither of whom has read the other's code (for example, the C library and the Rust decoder), decode every valid test file and reject every invalid one. Code that a coding agent writes counts as written by the person who directs the agent, and the two decoders are written with different AI models, or one of them without one;
  - the C library, the Rust decoder and the reference decoder, given the same fuzzed inputs and the same limit on the decoded size, agree on which to accept and which to reject, and decode every accepted input to the same values;
  - the decoder of the C library has been fuzzed under AddressSanitizer, and every failure found has been fixed;
  - the HDF5 filter ID is registered with The HDF Group, and the codec name is registered in the Zarr codec registry;
  - the measurements in `DECISIONS.md` have been rerun by someone other than their author, on an x86-64 processor as well as on Apple silicon;
  - the layouts of the HDF5 cd_values and of the Zarr codec's configuration are fixed;
  - every other open question in section 11 of `SPEC.md` has been answered or deferred to a later version.

## Test files check what is correct

- An implementation is correct if it decodes every valid test file to its array and rejects every invalid one (`SPEC.md`, section 10). Run the test files before saying that a change is done.
- If a test file and `SPEC.md` disagree, the test file is wrong and is corrected.
- The reference decoder (Python and NumPy) is to follow `SPEC.md` step by step, so that it can be checked against the specification by reading it, and the data stay readable if the fast library is no longer maintained. If any two decoders disagree on a valid file, the one that contradicts the specification is wrong. If neither does, the specification is ambiguous and must be corrected first.
- Two implementations written independently from the specification are welcome, because where they disagree, one of them has a bug or the specification has a gap. The second of two decoders is written on a branch, or in another repository, that holds only `SPEC.md` and the test files, so that neither its author nor a coding agent reads the first decoder's code. A disagreement found by fuzzing inside the decoding of a zstd block is a bug in one of the zstd libraries, and is reported to it.

## Explore freely, decide in writing

- Experiments go on branches or in other repositories, without asking anyone.
- Decisions go in `DECISIONS.md`: what was chosen, the measurements behind it, and what was rejected and why. Read it before starting an experiment, so that work already done is not repeated by accident.
- Measurements that support a decision come from the shared benchmark ([ephys-lossless-compression](https://github.com/rly/ephys-lossless-compression), with its dataset list), with the machine stated. A finding counts once someone other than its author has rerun the script that produced it.

## Coordination

- Before starting work that will take more than about an hour, open or claim a GitHub issue for it, so that two people or agents do not build the same thing at once.
