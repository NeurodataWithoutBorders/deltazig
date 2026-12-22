/*
 * A fuzz target for the encoder, for libFuzzer and similar tools. Each input
 * describes a chunk of two dimensions and the encoder's options:
 *
 *     byte 0   bits 0 to 2: the element type, one of the eight of SPEC.md
 *              section 3. Bit 3: if set, each column is a running sum of
 *              small steps, so that its differences are small. Bits 4 to 6:
 *              the left shift of each step, so that the differences span
 *              the splits of section 5.
 *     byte 1   the mode (byte 1 mod 3, minus 1) and the split (byte 1 / 3
 *              mod 3, minus 1), each a trial, 0 or 1, the checksum of each
 *              zstd frame (byte 1 / 9 mod 2), and the ranks (byte 1 / 18
 *              mod 3: none, their trial, or always), which apply to int16.
 *              Running sums of steps shifted left lie on a grid.
 *     byte 2   the number of columns, minus 1.
 *     byte 3   B, or 0 for the value of section 8.
 *     the rest the values, row by row, or with bit 3 of byte 0, one step for
 *              each value, read as a signed byte.
 *
 * The target encodes the chunk into a buffer of dz_encoded_size_bound bytes,
 * or of dz_encoded_size_bound_ranks bytes with the ranks, decodes it, and
 * aborts if encoding fails, if the encoded chunk is longer than the bound, if
 * decoding fails, or if the decoded values differ.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "deltazig.h"

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);

static const uint8_t DTYPES[8] = {DZ_UINT8, DZ_UINT16, DZ_UINT32, DZ_UINT64,
                                  DZ_INT8,  DZ_INT16,  DZ_INT32,  DZ_INT64};

static void store(uint8_t *values, size_t index, size_t width, uint64_t value) {
    switch (width) {
    case 1: {
        uint8_t v = (uint8_t)value;
        memcpy(values + index, &v, 1);
        break;
    }
    case 2: {
        uint16_t v = (uint16_t)value;
        memcpy(values + 2 * index, &v, 2);
        break;
    }
    case 4: {
        uint32_t v = (uint32_t)value;
        memcpy(values + 4 * index, &v, 4);
        break;
    }
    default:
        memcpy(values + 8 * index, &value, 8);
        break;
    }
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    static dz_context *context = NULL;
    if (context == NULL) {
        context = dz_context_create();
        if (context == NULL) {
            abort();
        }
    }
    if (size < 5) {
        return 0;
    }
    uint8_t dtype = DTYPES[data[0] & 7];
    int running_sum = (data[0] >> 3) & 1;
    unsigned shift = (data[0] >> 4) & 7;
    dz_encode_options options = dz_default_options();
    options.mode = data[1] % 3 - 1;
    options.split = data[1] / 3 % 3 - 1;
    options.zstd_checksum = data[1] / 9 % 2;
    options.ranks = data[1] / 18 % 3;
    uint64_t columns = (uint64_t)data[2] + 1;
    options.block_rows = data[3];
    const uint8_t *rest = data + 4;
    size_t rest_size = size - 4;

    size_t width = (size_t)1 << (dtype & 3);
    size_t element_bytes = running_sum ? 1 : width;
    uint64_t rows = rest_size / element_bytes / columns;
    if (rows == 0) {
        return 0;
    }
    uint64_t shape[2] = {rows, columns};
    size_t count = (size_t)(rows * columns);
    uint8_t *values = malloc(count * width);
    if (values == NULL) {
        return 0;
    }
    if (running_sum) {
        /* Each column starts at 0, and each value adds a step to the value above it, modulo 2^w. */
        uint64_t *sums = calloc((size_t)columns, sizeof(*sums));
        if (sums == NULL) {
            free(values);
            return 0;
        }
        for (size_t i = 0; i < count; i++) {
            int64_t step = (int64_t)(int8_t)rest[i] * ((int64_t)1 << shift);
            sums[i % columns] += (uint64_t)step;
            store(values, i, width, sums[i % columns]);
        }
        free(sums);
    } else {
        memcpy(values, rest, count * width);
    }

    size_t bound = options.ranks != DZ_RANKS_NONE ? dz_encoded_size_bound_ranks(dtype, 2, shape, options.block_rows)
                                                  : dz_encoded_size_bound(dtype, 2, shape, options.block_rows);
    if (bound == 0) {
        abort();
    }
    uint8_t *chunk = malloc(bound);
    uint8_t *decoded = malloc(count * width);
    if (chunk == NULL || decoded == NULL) {
        free(chunk);
        free(decoded);
        free(values);
        return 0;
    }
    size_t chunk_size = 0;
    if (dz_encode(context, values, dtype, 2, shape, &options, chunk, bound, &chunk_size) != DZ_OK ||
        chunk_size > bound) {
        abort();
    }
    if (dz_decode(context, chunk, chunk_size, decoded, count * width, NULL) != DZ_OK ||
        memcmp(decoded, values, count * width) != 0) {
        abort();
    }
    free(decoded);
    free(chunk);
    free(values);
    return 0;
}
