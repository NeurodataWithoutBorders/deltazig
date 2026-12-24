# C library

A C11 library that encodes and decodes chunks of format version 0.1, with libzstd. The API is in `include/deltazig.h`. The status codes −1 to −11 are the conditions of `SPEC.md` section 7, and the library builds for little-endian processors only.

```sh
make            # build/libdeltazig.a and the shared library, with libzstd found by pkg-config
make test       # the test files, and comparisons with the reference decoder (Python with NumPy, zstandard and pytest)
make size-limit CC="gcc -m32"   # build/size_limit, which checks that DZ_ERROR_SIZE_LIMIT is returned in a 32-bit build for a workspace of more than 4 GiB
make conformance CC="gcc -m32"  # build/run_conformance, which decodes the test files with no Python, in any build that make can run
make asan       # the library built with AddressSanitizer and UndefinedBehaviorSanitizer, in build-asan/
make fuzz       # build-asan/mutate ITERATIONS SEED FILE..., which passes mutated test files to the decoder's fuzz target, and build-asan/mutate_encode, the same for the encoder's (seeds in fuzz/encode_seeds/)
make libfuzzer FUZZ_CC=$(brew --prefix llvm)/bin/clang   # build-fuzz/decode_fuzzer and build-fuzz/encode_fuzzer, with libFuzzer
```

The tests load the shared library with ctypes. To run them against the sanitizer build on macOS, preload the AddressSanitizer runtime:

```sh
DYLD_INSERT_LIBRARIES=$(cc -print-file-name=libclang_rt.asan_osx_dynamic.dylib) ASAN_OPTIONS=detect_leaks=0 \
  DELTAZIG_LIBRARY=build-asan/libdeltazig.dylib python -m pytest tests
```

On Linux, preload `$(gcc -print-file-name=libasan.so)` with `LD_PRELOAD` instead.

## Fuzzing runs

Each run is listed with the commit whose library (`src/` and `include/`) it tested. The seeds were the test files of `conformance/`, and every run was made on Apple silicon. libzstd was not instrumented.

| Date | Commit | Driver | Inputs | Result |
| --- | --- | --- | --- | --- |
| December 20, 2026 | 3ac31f0 | `build-asan/mutate`, from the 154 test files | 50 million | no failure |
| December 20, 2026 | 3ac31f0 | libFuzzer, 30 minutes on 6 processes (`-fork=6 -max_len=65536`), from the test files other than `tile_2_27.dzig` | 90.5 million | no crash, out-of-memory error or timeout; coverage stopped growing at 290 edges |
| December 20, 2026 | e3b9ec1 | `build-asan/mutate`, from the 157 test files | 20 million | no failure |
| December 20, 2026 | d7789ea | `build-asan/mutate` with the fuzz target of bd2b204, which decodes row ranges that end within a tile and compares them with the whole decode, from the 163 test files | 1 million | no failure |
| December 20, 2026 | d7789ea | libFuzzer with the fuzz target of bd2b204, 3 minutes on 4 processes (`-fork=4 -max_len=65536`), from the test files other than `tile_2_27.dzig` | 24.3 million | no crash, out-of-memory error or timeout; coverage stopped growing at 292 edges |
| December 21, 2026 | 5e2a820 | `build-asan/mutate`, seed 20261221, from the 150 valid test files smaller than 20 KB | 2 million | no failure |
| December 21, 2026 | 5790d99 | `build-asan/mutate`, seed 20261222, from the 150 valid test files smaller than 20 KB | 5 million | no failure |
| December 21, 2026 | 5790d99 | `build-asan/mutate_encode`, seed 20261222, from the 24 files of `fuzz/encode_seeds/` | 5 million | no failure |
| December 21, 2026 | 5790d99 | libFuzzer with `decode_fuzzer`, 20 minutes on 4 processes (`-fork=4 -max_len=65536`), from the valid and invalid test files other than `tile_2_27.dzig` | 112 million | no crash, out-of-memory error or timeout; coverage stopped growing at 316 edges |
| December 21, 2026 | 5790d99 | libFuzzer with `encode_fuzzer`, 20 minutes on 4 processes (`-fork=4 -max_len=65536`), from the 24 files of `fuzz/encode_seeds/` | 12 million | no crash, out-of-memory error or timeout; coverage stopped growing at 486 edges within 4 seconds. Four inputs were reported as slow when the computer woke from sleep, and each took 7 ms or less when run again |
| December 21, 2026 | 5790d99 | `build-asan/mutate_encode` with the fuzz target that also sets the checksum of each zstd frame from byte 1, seed 20261223, from the 24 files of `fuzz/encode_seeds/` | 2 million | no failure |
| December 24, 2026 | 92cddbc | `build-asan/mutate`, seeds 20261221 and 20261222, from the 267 valid and invalid test files of at most 20 KB | 2 million | no failure |
| December 24, 2026 | 92cddbc | `build-asan/mutate_encode` with the fuzz target that also sets the difference axis and the Haar axes, seeds 20261221 and 20261222, from the 24 files of `fuzz/encode_seeds/` | 2 million | no failure |
