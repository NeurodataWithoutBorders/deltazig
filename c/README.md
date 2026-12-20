# C library

A C11 library that encodes and decodes chunks of format version 0.1, including chunks of several column groups, with libzstd. `dz_decode_region` decodes a region of rows and columns, and decodes only the tiles that overlap it. The API is in `include/deltazig.h`. The status codes −1 to −11 are the conditions of `SPEC.md` section 7, and the library builds for little-endian processors only.

```sh
make            # build/libdeltazig.a and the shared library, with libzstd found by pkg-config
make test       # the test files, and comparisons with the reference decoder (Python with NumPy, zstandard and pytest)
make asan       # the library built with AddressSanitizer and UndefinedBehaviorSanitizer, in build-asan/
make fuzz       # build-asan/mutate ITERATIONS SEED FILE..., which passes mutated test files to the fuzz target
make libfuzzer FUZZ_CC=$(brew --prefix llvm)/bin/clang   # build-fuzz/decode_fuzzer, with libFuzzer
```

The tests load the shared library with ctypes. To run them against the sanitizer build on macOS, preload the AddressSanitizer runtime:

```sh
DYLD_INSERT_LIBRARIES=$(cc -print-file-name=libclang_rt.asan_osx_dynamic.dylib) ASAN_OPTIONS=detect_leaks=0 \
  DELTAZIG_LIBRARY=build-asan/libdeltazig.dylib python -m pytest tests
```
