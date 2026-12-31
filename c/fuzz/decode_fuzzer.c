/*
 * A fuzz target for the decoder, for libFuzzer and similar tools. Each input is
 * a chunk. The target checks it, decodes it if its decoded size is at most
 * 64 MiB, and decodes a range of its rows chosen from a hash of its bytes. The
 * range may start and end anywhere, including within a tile, and may be empty.
 * Where the whole chunk is decoded, the rows must equal the rows of the whole.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "deltazig.h"

#define MAX_DECODED_SIZE (UINT64_C(64) << 20)

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);

/* FNV-1a, so that the range of rows depends on every byte of the input. */
static uint64_t hash_bytes(const uint8_t *data, size_t size) {
    uint64_t h = UINT64_C(14695981039346656037);
    for (size_t i = 0; i < size; i++) {
        h = (h ^ data[i]) * UINT64_C(1099511628211);
    }
    return h;
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    static dz_context *context = NULL;
    if (context == NULL) {
        context = dz_context_create();
        if (context == NULL) {
            abort();
        }
    }
    dz_info info;
    int inspected = dz_inspect(data, size, &info);
    int decoded = dz_decode(context, data, size, NULL, 0, NULL);
    if (inspected != DZ_OK) {
        /* With an invalid header or directory, dz_decode fails with the same condition. */
        if (decoded != inspected) {
            abort();
        }
        return 0;
    }
    if (info.decoded_size > MAX_DECODED_SIZE) {
        return 0;
    }
    uint8_t *values = malloc((size_t)info.decoded_size);
    if (values == NULL) {
        return 0;
    }
    int whole = dz_decode(context, data, size, values, (size_t)info.decoded_size, NULL);
    if (whole != DZ_OK && whole != DZ_ERROR_SECTION && whole != DZ_ERROR_ZSTD_PLANE &&
        whole != DZ_ERROR_CHECKSUM) {
        abort();
    }
    uint64_t h = hash_bytes(data, size);
    uint64_t first = h % info.rows;
    uint64_t count = (h >> 32) % (info.rows - first + 1);
    size_t row_bytes = (size_t)(info.decoded_size / info.rows);
    size_t rows_size = (size_t)count * row_bytes;
    uint8_t *rows = malloc(rows_size > 0 ? rows_size : 1);
    if (rows == NULL) {
        free(values);
        return 0;
    }
    int part = dz_decode_rows(context, data, size, first, count, rows, rows_size, NULL);
    /* The sections are checked for any range, and its tiles are among those of the whole decode. */
    if ((part == DZ_ERROR_SECTION) != (whole == DZ_ERROR_SECTION) ||
        (part != DZ_OK && whole == DZ_OK) || (part == DZ_ERROR_ZSTD_PLANE && whole != DZ_ERROR_ZSTD_PLANE) ||
        (part != DZ_OK && part != DZ_ERROR_SECTION && part != DZ_ERROR_ZSTD_PLANE && part != DZ_ERROR_CHECKSUM)) {
        abort();
    }
    /* Each index along the axes before the difference axis has a run of the rows' values. */
    size_t runs = 1;
    for (unsigned d = 0; info.delta_axis != DZ_NO_DELTA_AXIS && d < info.delta_axis; d++) {
        runs *= (size_t)info.shape[d];
    }
    size_t run_row = row_bytes / runs;
    size_t run_bytes = (size_t)count * run_row;
    for (size_t o = 0; whole == DZ_OK && o < runs; o++) {
        const uint8_t *run = values + (o * (size_t)info.rows + (size_t)first) * run_row;
        if (memcmp(rows + o * run_bytes, run, run_bytes) != 0) {
            abort();
        }
    }
    free(rows);
    free(values);
    return 0;
}
