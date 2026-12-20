/*
 * A fuzz target for the decoder, for libFuzzer and similar tools. Each input is
 * a chunk. The target checks it, decodes it if its decoded size is at most
 * 64 MiB, and decodes a range of its rows and a region of rows and columns,
 * chosen from its length.
 */
#include <stdint.h>
#include <stdlib.h>

#include "deltazig.h"

#define MAX_DECODED_SIZE (UINT64_C(64) << 20)

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);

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
    int status = dz_decode(context, data, size, values, (size_t)info.decoded_size, NULL);
    if (status != DZ_OK && status != DZ_ERROR_ZSTD_PLANE) {
        abort();
    }
    uint64_t first = size % info.shape[0];
    uint64_t count = info.shape[0] - first;
    status = dz_decode_rows(context, data, size, first, count, values, (size_t)info.decoded_size, NULL);
    if (status != DZ_OK && status != DZ_ERROR_ZSTD_PLANE) {
        abort();
    }
    uint64_t first_column = (size / 7) % info.columns;
    uint64_t column_count = (size / 3) % (info.columns - first_column) + 1;
    status = dz_decode_region(context, data, size, first, count, first_column, column_count, values,
                              (size_t)info.decoded_size, NULL);
    if (status != DZ_OK && status != DZ_ERROR_ZSTD_PLANE) {
        abort();
    }
    free(values);
    return 0;
}
