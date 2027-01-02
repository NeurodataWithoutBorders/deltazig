/*
 * A fuzz target for the encoder, for libFuzzer and similar tools. Each input
 * describes a chunk of three dimensions and the encoder's options:
 *
 *     byte 0   bits 0 to 2: the element type, one of the eight of SPEC.md
 *              section 3. Bit 3: if set, each column is a running sum of
 *              small steps, so that its differences are small. Bits 4 to 6:
 *              the left shift of each step, so that the differences span
 *              the splits of section 5. Bit 7 is ignored.
 *     byte 1   the mode (byte 1 mod 3, minus 1) and the split (byte 1 / 3
 *              mod 3, minus 1), each a trial, 0 or 1, and the checksum of
 *              each tile (byte 1 / 9 mod 2). For int16 and uint16, also the
 *              value map, automatic if byte 1 / 18 mod 2 is 1, the predictor
 *              (byte 1 / 36 mod 3), off, on or a trial, and the
 *              slot order, S = 8, W = 1 and F = 3 if byte 1 / 108 is 1.
 *     byte 2   the number of columns of the values, minus 1.
 *     byte 3   B, or 0 for the value of section 8.
 *     byte 4   the axes. The shape is (rows, p, q), where p is bits 5 to 7
 *              plus 1, and q the number of columns divided by p, rounded up.
 *              Bits 0 and 1: the difference axis, or none if 3. Bits 2 to 4:
 *              the Haar axes, without the difference axis, or the default if
 *              no other bit is set.
 *     the rest the values, row by row, or with bit 3 of byte 0, one step for
 *              each value, read as a signed byte.
 *
 * The target encodes the chunk into a buffer of dz_encoded_size_bound bytes,
 * decodes it, and aborts if encoding fails, if the encoded chunk is longer than
 * the bound, if decoding fails, or if the decoded values differ.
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
    if (size < 6) {
        return 0;
    }
    uint8_t dtype = DTYPES[data[0] & 7];
    int running_sum = (data[0] >> 3) & 1;
    unsigned shift = (data[0] >> 4) & 7;
    dz_encode_options options = dz_default_options();
    options.mode = data[1] % 3 - 1;
    options.split = data[1] / 3 % 3 - 1;
    options.checksum = data[1] / 9 % 2;
    options.value_map = data[1] / 18 % 2 == 1 ? DZ_VALUE_MAP_AUTO : DZ_VALUE_MAP_NONE;
    const int predictors[3] = {DZ_PREDICTOR_OFF, DZ_PREDICTOR_ON, DZ_PREDICTOR_TRIAL};
    options.predictor = predictors[data[1] / 36 % 3];
    if (data[1] / 108 == 1 && data[2] >= 7) { /* at least 8 columns */
        options.slot_period = 8;
        options.slot_width = 1;
        options.slot_first = 3;
    }
    uint64_t p = (uint64_t)(data[4] >> 5) + 1;
    uint64_t q = ((uint64_t)data[2] + p) / p;
    uint64_t columns = p * q;
    options.block_rows = data[3];
    unsigned delta_axis = data[4] & 3u;
    options.haar_axes = (data[4] >> 2) & 7u & ~(delta_axis < 3 ? 1u << delta_axis : 0u);
    options.delta_axis = delta_axis < 3 ? (uint8_t)delta_axis : DZ_NO_DELTA_AXIS;
    const uint8_t *rest = data + 5;
    size_t rest_size = size - 5;

    size_t width = (size_t)1 << (dtype & 3);
    size_t element_bytes = running_sum ? 1 : width;
    uint64_t rows = rest_size / element_bytes / columns;
    if (rows == 0) {
        return 0;
    }
    uint64_t shape[3] = {rows, p, q};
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

    size_t bound = dz_encoded_size_bound(dtype, 3, shape, options.delta_axis, options.block_rows);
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
    if (dz_encode(context, values, dtype, 3, shape, &options, chunk, bound, &chunk_size) != DZ_OK ||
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
