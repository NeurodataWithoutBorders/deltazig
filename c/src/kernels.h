/*
 * The transform of SPEC.md section 5 and the byte planes of section 6.3, for
 * one element width. deltazig.c includes this file once for each width, with
 * DZ_BITS defined as 8, 16, 32 or 64. Every function name ends in the width,
 * for example encode_tile_16.
 *
 * Values are held as unsigned integers of DZ_BITS bits, so that arithmetic is
 * modulo 2^w (section 2). Shifts of values read as signed are written with
 * unsigned operations, so that no step depends on implementation-defined
 * behavior.
 */

#define DZ_CAT_(name, bits) name##_##bits
#define DZ_CAT(name, bits) DZ_CAT_(name, bits)
#define DZ_FN(name) DZ_CAT(name, DZ_BITS)

#if DZ_BITS == 8
#define DZ_UT uint8_t
#elif DZ_BITS == 16
#define DZ_UT uint16_t
#elif DZ_BITS == 32
#define DZ_UT uint32_t
#elif DZ_BITS == 64
#define DZ_UT uint64_t
#else
#error "DZ_BITS must be 8, 16, 32 or 64"
#endif

#define DZ_BYTES (DZ_BITS / 8)
#define DZ_TOP_BIT ((DZ_UT)((DZ_UT)1 << (DZ_BITS - 1)))

/* v >> 1 of section 2: an arithmetic shift of the value read as signed. */
static inline DZ_UT DZ_FN(shift_right_signed)(DZ_UT v) {
    return (DZ_UT)((v >> 1) | (v & DZ_TOP_BIT));
}

/* Section 5, step 3. The sign mask is all ones if y read as signed is negative. */
static inline DZ_UT DZ_FN(zigzag)(DZ_UT y) {
    DZ_UT sign = (DZ_UT)(0u - (DZ_UT)(y >> (DZ_BITS - 1)));
    return (DZ_UT)((DZ_UT)(y << 1) ^ sign);
}

static inline DZ_UT DZ_FN(unzigzag)(DZ_UT z) {
    return (DZ_UT)((DZ_UT)(z >> 1) ^ (DZ_UT)(0u - (DZ_UT)(z & 1u)));
}

/* Section 5.1, on one row a of n values, with tmp of n values as workspace. */
static void DZ_FN(haar_forward)(DZ_UT *a, size_t n, DZ_UT *tmp) {
    while (n >= 2) {
        size_t m = n / 2;
        size_t next = n - m; /* m + (n mod 2), the size of the next level */
        for (size_t j = 0; j < m; j++) {
            DZ_UT e = a[2 * j];
            DZ_UT o = a[2 * j + 1];
            DZ_UT h = (DZ_UT)(o - e);
            tmp[j] = (DZ_UT)(e + DZ_FN(shift_right_signed)(h));
            tmp[next + j] = h; /* position n - m + j */
        }
        if (n % 2) {
            tmp[m] = a[n - 1];
        }
        memcpy(a, tmp, n * sizeof(DZ_UT));
        n = next;
    }
}

/* The inverse of section 5.1. The levels are inverted from the last to the first. */
static void DZ_FN(haar_inverse)(DZ_UT *a, size_t n, DZ_UT *tmp) {
    size_t sizes[64];
    int levels = 0;
    while (n >= 2) {
        sizes[levels++] = n;
        n = n - n / 2;
    }
    while (levels-- > 0) {
        size_t size = sizes[levels];
        size_t m = size / 2;
        size_t next = size - m;
        for (size_t j = 0; j < m; j++) {
            DZ_UT l = a[j];
            DZ_UT h = a[next + j];
            DZ_UT e = (DZ_UT)(l - DZ_FN(shift_right_signed)(h));
            tmp[2 * j] = e;
            tmp[2 * j + 1] = (DZ_UT)(h + e);
        }
        if (size % 2) {
            tmp[size - 1] = a[m];
        }
        memcpy(a, tmp, size * sizeof(DZ_UT));
    }
}

/*
 * Section 5 and section 6.3: transforms a tile x of rows x columns values,
 * whose rows are columns values apart, and writes its byte planes, each of
 * rows x columns bytes. row and tmp each hold columns values.
 */
static void DZ_FN(encode_tile)(const DZ_UT *x, size_t rows, size_t columns, int mode,
                               uint8_t *const *planes, DZ_UT *row, DZ_UT *tmp) {
    for (size_t r = 0; r < rows; r++) {
        const DZ_UT *current = x + r * columns;
        if (r == 0) {
            memcpy(row, current, columns * sizeof(DZ_UT));
        } else {
            const DZ_UT *previous = current - columns;
            for (size_t i = 0; i < columns; i++) {
                row[i] = (DZ_UT)(current[i] - previous[i]);
            }
        }
        if (mode == 1) {
            DZ_FN(haar_forward)(row, columns, tmp);
        }
        size_t base = r * columns;
        for (size_t i = 0; i < columns; i++) {
            DZ_UT z = DZ_FN(zigzag)(row[i]);
            for (int k = 0; k < DZ_BYTES; k++) {
                planes[k][base + i] = (uint8_t)(z >> (8 * k));
            }
        }
    }
}

/*
 * The inverse of encode_tile, for rows first to last - 1 of the tile, which
 * are written to out. Rows before first are decoded into acc, because each row
 * is the sum of the rows before it. row, tmp and acc each hold columns values.
 */
static void DZ_FN(decode_tile)(const uint8_t *const *planes, size_t columns, int mode,
                               size_t first, size_t last, DZ_UT *out,
                               DZ_UT *row, DZ_UT *tmp, DZ_UT *acc) {
    const DZ_UT *previous = NULL;
    for (size_t r = 0; r < last; r++) {
        size_t base = r * columns;
        for (size_t i = 0; i < columns; i++) {
            DZ_UT z = 0;
            for (int k = 0; k < DZ_BYTES; k++) {
                z = (DZ_UT)(z | (DZ_UT)((DZ_UT)planes[k][base + i] << (8 * k)));
            }
            row[i] = DZ_FN(unzigzag)(z);
        }
        if (mode == 1) {
            DZ_FN(haar_inverse)(row, columns, tmp);
        }
        DZ_UT *target = r >= first ? out + (r - first) * columns : acc;
        if (previous == NULL) {
            memcpy(target, row, columns * sizeof(DZ_UT));
        } else {
            for (size_t i = 0; i < columns; i++) {
                target[i] = (DZ_UT)(previous[i] + row[i]);
            }
        }
        previous = target;
    }
}

#undef DZ_TOP_BIT
#undef DZ_BYTES
#undef DZ_UT
#undef DZ_FN
#undef DZ_CAT
#undef DZ_CAT_
