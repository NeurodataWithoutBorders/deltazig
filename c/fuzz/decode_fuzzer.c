/*
 * A fuzz target for the decoder, for libFuzzer and similar tools. Each input is
 * a chunk. The target checks it, decodes it if its decoded size is at most
 * 64 MiB, and decodes a range of its rows and a region of rows and columns,
 * chosen from a hash of its bytes. The ranges may start and end anywhere,
 * including within a tile, and the range of rows may be empty. Where the whole
 * chunk is decoded, the rows and the region must equal those of the whole.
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
    if (whole != DZ_OK && whole != DZ_ERROR_ZSTD_PLANE) {
        abort();
    }
    uint64_t h = hash_bytes(data, size);
    uint64_t first = h % info.shape[0];
    uint64_t count = (h >> 32) % (info.shape[0] - first + 1);
    size_t row_bytes = (size_t)(info.decoded_size / info.shape[0]);
    size_t rows_size = (size_t)count * row_bytes;
    uint8_t *rows = malloc(rows_size > 0 ? rows_size : 1);
    if (rows == NULL) {
        free(values);
        return 0;
    }
    int part = dz_decode_rows(context, data, size, first, count, rows, rows_size, NULL);
    /* The zstd frames of the rows' tiles are among those that the whole decode checked. */
    if (part != DZ_OK && (part != DZ_ERROR_ZSTD_PLANE || whole == DZ_OK)) {
        abort();
    }
    if (whole == DZ_OK && memcmp(rows, values + (size_t)first * row_bytes, rows_size) != 0) {
        abort();
    }
    size_t element = row_bytes / (size_t)info.columns;
    uint64_t first_column = (h >> 16) % info.columns;
    uint64_t column_count = (h >> 48) % (info.columns - first_column) + 1;
    size_t region_row = (size_t)column_count * element;
    uint8_t *region = malloc(rows_size > 0 ? rows_size : 1); /* region_row * count is at most rows_size */
    if (region == NULL) {
        free(rows);
        free(values);
        return 0;
    }
    part = dz_decode_region(context, data, size, first, count, first_column, column_count, region, rows_size, NULL);
    if (part != DZ_OK && (part != DZ_ERROR_ZSTD_PLANE || whole == DZ_OK)) {
        abort();
    }
    for (uint64_t r = 0; whole == DZ_OK && r < count; r++) {
        const uint8_t *expected = values + (size_t)(first + r) * row_bytes + (size_t)first_column * element;
        if (memcmp(region + (size_t)r * region_row, expected, region_row) != 0) {
            abort();
        }
    }
    free(region);
    free(rows);
    free(values);
    return 0;
}
