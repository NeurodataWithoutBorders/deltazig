/*
 * Where size_t has 32 bits, decodes and encodes a chunk of shape (1, 2^27) of
 * int64 values, whose workspace takes more than 2^32 bytes, and checks that
 * both calls return DZ_ERROR_SIZE_LIMIT. The values take 1 GiB, allocated with
 * calloc and not written. It also decodes one value of a chunk of shape
 * (1, 2^27 + 1) in column groups of 2^27 columns with dz_decode_region, and
 * checks that the call returns DZ_ERROR_SIZE_LIMIT: the workspace of a tile of
 * 2^27 columns takes more than 2^32 bytes, although the output takes 8. It also
 * checks that encoding a shape of (2, 2^28), whose rows no chunk can have and
 * whose size does not fit in size_t, returns DZ_ERROR_ARGUMENT. Where size_t
 * has 64 bits, the test is skipped.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "deltazig.h"

static void write_le(uint8_t *p, uint64_t v, int size) {
    for (int i = 0; i < size; i++) {
        p[i] = (uint8_t)(v >> (8 * i));
    }
}

int main(void) {
    if (SIZE_MAX > UINT32_MAX) {
        printf("size_limit: skipped, because size_t has more than 32 bits\n");
        return 0;
    }
    const uint64_t columns = UINT64_C(1) << 27;
    uint64_t shape[2] = {1, columns};

    /* One tile in mode 1, with eight zero planes. */
    uint8_t chunk[24 + 16 + 41] = {0};
    memcpy(chunk, "DZIG", 4);
    chunk[4] = DZ_FORMAT_VERSION_MAJOR;
    chunk[5] = DZ_FORMAT_VERSION_MINOR;
    chunk[6] = DZ_INT64;
    chunk[7] = 2;
    write_le(chunk + 12, 1, 4);
    write_le(chunk + 16, columns, 4);
    write_le(chunk + 24, shape[0], 8);
    write_le(chunk + 32, shape[1], 8);
    chunk[40] = DZ_MODE_HAAR;
    for (int k = 0; k < 8; k++) {
        chunk[41 + 5 * k] = 1;
    }

    size_t size = (size_t)(columns * 8);
    void *values = calloc(1, size);
    dz_context *context = dz_context_create();
    if (values == NULL || context == NULL) {
        printf("size_limit: cannot allocate the values\n");
        return 1;
    }
    int decoded = dz_decode(context, chunk, sizeof chunk, values, size, NULL);

    /* Two tiles, of G = 2^27 columns and of the last column, each in mode 0 with eight zero planes. */
    uint8_t grouped[24 + 16 + 2 * 41] = {0};
    memcpy(grouped, chunk, 24);
    write_le(grouped + 24, 1, 8);
    write_le(grouped + 32, columns + 1, 8);
    for (int tile = 0; tile < 2; tile++) {
        grouped[40 + 41 * tile] = DZ_MODE_DIFFERENCE;
        for (int k = 0; k < 8; k++) {
            grouped[41 + 41 * tile + 5 * k] = 1;
        }
    }
    int64_t one = 0;
    int region = dz_decode_region(context, grouped, sizeof grouped, 0, 1, 5, 1, &one, sizeof one, NULL);
    uint8_t out[256];
    size_t out_size = 0;
    dz_encode_options options = dz_default_options();
    int encoded = dz_encode(context, values, DZ_INT64, 2, shape, &options, out, sizeof out, &out_size);
    uint64_t wide_shape[2] = {2, UINT64_C(1) << 28};
    int wide = dz_encode(context, values, DZ_INT64, 2, wide_shape, &options, out, sizeof out, &out_size);
    dz_context_free(context);
    free(values);
    printf("size_limit: dz_decode returned %d, dz_decode_region returned %d, dz_encode returned %d, and %d for "
           "rows of 2^28 elements\n", decoded, region, encoded, wide);
    int passed = decoded == DZ_ERROR_SIZE_LIMIT && region == DZ_ERROR_SIZE_LIMIT && encoded == DZ_ERROR_SIZE_LIMIT &&
                 wide == DZ_ERROR_ARGUMENT;
    return passed ? 0 : 1;
}
