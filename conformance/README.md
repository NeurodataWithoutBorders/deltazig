# Test files

These are the test files of `SPEC.md` section 10, for format version 0.1. `manifest.json` lists them:

- `valid`: each entry has a `chunk`, the encoded chunk, and an `array`, the array it decodes to. The array is a `.npy` file, or, for the array of `tile_2_27`, a rule: `index_mod_251` means that element k of the array in C order is k mod 251, of the given type and shape.
- `invalid`: each entry has a `chunk` that a decoder must reject, and the number of the condition of `SPEC.md` section 7 that it violates. No earlier condition holds for it.

A decoder conforms if it decodes every valid chunk to its array, with the type and shape of the array, and rejects every invalid chunk. A decoder that reports which condition failed reports the condition given in the manifest.

The files were made by `reference/generate_conformance.py` with the versions of libzstd and NumPy recorded in the manifest. Another version of libzstd may write other bytes for the same zstd planes, so the files here, not the script's output, are the test files. If a file and `SPEC.md` disagree, the file is wrong and is corrected (`AGENTS.md`).
