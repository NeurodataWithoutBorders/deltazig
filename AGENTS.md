# Rules for contributors

These rules apply to people and to coding agents. Code can be written and benchmarked quickly, so the same work may be done twice, which costs little. What costs a lot is two implementations that disagree about the format. The rules below keep the format in one place.

## The specification is the contract

- `SPEC.md` is authoritative. If code and the specification disagree, the code is wrong, or the specification is ambiguous and must be corrected first.
- Any change to the format (the header, the tile directory, a mode, a plane coding, a rule for rejecting input) is made as a pull request to `SPEC.md`, approved by the maintainers, before or together with the code that implements it. A change to code alone must not change the bytes that are written or accepted.
- The format stays at version 0.x until the maintainers agree to release 1.0. Until then, no deltazig data may be written to public archives.

## Test files decide what is correct

- An implementation is correct if it decodes every valid test file to its array and rejects every invalid one (`SPEC.md`, section 10). Run the test files before saying that a change is done.
- The reference decoder (Python and NumPy) follows `SPEC.md` step by step, so that it can be checked against the specification by reading it, and the data stay readable if the fast library is no longer maintained. If any two decoders disagree on a valid file, the specification decides which one is wrong. If it does not decide, it is ambiguous and must be corrected first.
- Two implementations written independently from the specification are welcome, because where they disagree, one of them has a bug or the specification has a gap.

## Explore freely, decide in writing

- Experiments go on branches or in other repositories, without asking anyone.
- Decisions go in `DECISIONS.md`: what was chosen, the measurements behind it, and what was rejected and why. Read it before starting an experiment, so that work already done is not repeated by accident.
- Measurements that support a decision come from the shared benchmark ([ephys-lossless-compression](https://github.com/rly/ephys-lossless-compression), with its dataset list), with the machine stated. A finding counts once someone other than its author has rerun the script that produced it.

## Coordination

- Each part of the project (the specification, the C library, the reference decoder, the HDF5 filter, the Zarr codec, the WebAssembly build) has one owner, who merges changes to it.
- Before starting work that will take more than about an hour, open or claim a GitHub issue for it.
