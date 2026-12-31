# Builds the deltazig library with libzstd, found with pkg-config.
#   make            the static and shared libraries in build/
#   make test       the conformance and differential tests (needs Python with NumPy, zstandard, xxhash and pytest)
#   make size-limit build/size_limit, which checks the size limit of a 32-bit build, such as CC="gcc -m32"
#   make conformance build/run_conformance, which runs the test files with no Python, in any build such as CC="gcc -m32"
#   make asan       the libraries built with AddressSanitizer and UndefinedBehaviorSanitizer, in build-asan/
#   make fuzz       build-asan/mutate and build-asan/mutate_encode, which pass mutated files to the decoder's and the
#                   encoder's fuzz targets under the sanitizers
#   make libfuzzer  build-fuzz/decode_fuzzer and build-fuzz/encode_fuzzer, the fuzz targets with libFuzzer, built with
#                   FUZZ_CC (a clang that ships libFuzzer)

CC ?= cc
FUZZ_CC ?= clang
PYTHON ?= python3
ZSTD_CFLAGS := $(shell pkg-config --cflags libzstd)
ZSTD_LIBS := $(shell pkg-config --libs libzstd) -lm
WARNINGS := -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror
CFLAGS ?= -O3
BUILD ?= build

ifeq ($(shell uname),Darwin)
SHARED := libdeltazig.dylib
SHARED_FLAGS := -dynamiclib -install_name @rpath/libdeltazig.dylib
else
SHARED := libdeltazig.so
SHARED_FLAGS := -shared
endif

SOURCES := src/deltazig.c
HEADERS := include/deltazig.h src/kernels.h src/sections.h src/predict_kernel.h src/fit.h third_party/xxhash.h

all: $(BUILD)/libdeltazig.a $(BUILD)/$(SHARED)

$(BUILD)/deltazig.o: $(SOURCES) $(HEADERS)
	mkdir -p $(BUILD)
	$(CC) -std=c11 $(CFLAGS) $(WARNINGS) -fPIC -Iinclude -isystem third_party $(ZSTD_CFLAGS) -c src/deltazig.c -o $@

$(BUILD)/libdeltazig.a: $(BUILD)/deltazig.o
	ar rcs $@ $^

$(BUILD)/$(SHARED): $(BUILD)/deltazig.o
	$(CC) $(SHARED_FLAGS) $(LDFLAGS) -o $@ $^ $(ZSTD_LIBS)

test: all
	DELTAZIG_LIBRARY=$(BUILD)/$(SHARED) $(PYTHON) -m pytest -q -p no:cacheprovider tests

size-limit: $(BUILD)/libdeltazig.a
	$(CC) -std=c11 $(CFLAGS) $(WARNINGS) -Iinclude tests/size_limit.c $(BUILD)/libdeltazig.a $(ZSTD_LIBS) -o $(BUILD)/size_limit
	$(BUILD)/size_limit

conformance: $(BUILD)/libdeltazig.a
	$(CC) -std=c11 $(CFLAGS) $(WARNINGS) -Iinclude tests/run_conformance.c $(BUILD)/libdeltazig.a $(ZSTD_LIBS) -o $(BUILD)/run_conformance
	$(BUILD)/run_conformance ../conformance

asan:
	$(MAKE) BUILD=build-asan CFLAGS="-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all" LDFLAGS="-fsanitize=address,undefined"

fuzz: asan
	$(CC) -std=c11 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all $(WARNINGS) -Iinclude \
		fuzz/decode_fuzzer.c fuzz/mutate.c build-asan/libdeltazig.a $(ZSTD_LIBS) -o build-asan/mutate
	$(CC) -std=c11 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all $(WARNINGS) -Iinclude \
		fuzz/encode_fuzzer.c fuzz/mutate.c build-asan/libdeltazig.a $(ZSTD_LIBS) -o build-asan/mutate_encode

libfuzzer:
	mkdir -p build-fuzz
	$(FUZZ_CC) -std=c11 -O1 -g -fsanitize=fuzzer,address,undefined -fno-sanitize-recover=all $(WARNINGS) -Iinclude -isystem third_party $(ZSTD_CFLAGS) \
		src/deltazig.c fuzz/decode_fuzzer.c $(ZSTD_LIBS) -o build-fuzz/decode_fuzzer
	$(FUZZ_CC) -std=c11 -O1 -g -fsanitize=fuzzer,address,undefined -fno-sanitize-recover=all $(WARNINGS) -Iinclude -isystem third_party $(ZSTD_CFLAGS) \
		src/deltazig.c fuzz/encode_fuzzer.c $(ZSTD_LIBS) -o build-fuzz/encode_fuzzer

clean:
	rm -rf build build-asan build-fuzz build-sse2 build-plain

.PHONY: all test size-limit conformance asan fuzz libfuzzer clean
