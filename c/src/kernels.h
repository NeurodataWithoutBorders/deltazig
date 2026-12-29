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

/* One level of section 5.1, of n positions: the low values and the unpaired value go to low, the high values to high. */
static void DZ_FN(haar_forward_level)(const DZ_UT *restrict a, DZ_UT *restrict low, DZ_UT *restrict high,
                                      size_t n) {
    size_t m = n / 2;
    for (size_t j = 0; j < m; j++) {
        DZ_UT e = a[2 * j];
        DZ_UT h = (DZ_UT)(a[2 * j + 1] - e);
        high[j] = h;
        low[j] = (DZ_UT)(e + DZ_FN(shift_right_signed)(h));
    }
    if (n % 2) {
        low[m] = a[n - 1];
    }
}

/*
 * Section 5.1 on one row d of n >= 2 values, written to y. The high values of
 * each level go to their positions in y, and the low values to lo and next in
 * turn, each of n / 2 + 1 values.
 */
static void DZ_FN(haar_forward)(const DZ_UT *restrict d, size_t n, DZ_UT *restrict y, DZ_UT *restrict lo,
                                DZ_UT *restrict next) {
    size_t m = n / 2;
    DZ_FN(haar_forward_level)(d, lo, y + (n - m), n);
    for (n = n - m; n >= 2; n = n - m) {
        m = n / 2;
        DZ_FN(haar_forward_level)(lo, next, y + (n - m), n);
        DZ_UT *swap = lo;
        lo = next;
        next = swap;
    }
    y[0] = lo[0];
}

/* Writes the zigzagged values of y to the byte planes, from position base. */
static void DZ_FN(scatter)(const DZ_UT *restrict y, size_t columns, size_t base, uint8_t *const *planes) {
    for (int k = 0; k < DZ_BYTES; k++) {
        uint8_t *restrict plane = planes[k] + base;
        for (size_t i = 0; i < columns; i++) {
            plane[i] = (uint8_t)(DZ_FN(zigzag)(y[i]) >> (8 * k));
        }
    }
}

/*
 * Section 5 and section 6.3: transforms a tile x of rows x columns values,
 * whose rows are stride values apart, and writes its byte planes, each of
 * rows x columns bytes. work holds 3 * columns + 4 values.
 */
static void DZ_FN(encode_tile)(const DZ_UT *x, size_t rows, size_t columns, size_t stride, int mode,
                               uint8_t *const *planes, DZ_UT *work) {
    DZ_UT *d = work;
    DZ_UT *y = work + columns;
    DZ_UT *lo = y + columns;
    DZ_UT *next = lo + columns / 2 + 2;
    int haar = mode == 1 && columns >= 2;
    for (size_t r = 0; r < rows; r++) {
        const DZ_UT *current = x + r * stride;
        if (r == 0) {
            memcpy(d, current, columns * sizeof(DZ_UT));
        } else {
            const DZ_UT *previous = current - stride;
            for (size_t i = 0; i < columns; i++) {
                d[i] = (DZ_UT)(current[i] - previous[i]);
            }
        }
        if (haar) {
            DZ_FN(haar_forward)(d, columns, y, lo, next);
            DZ_FN(scatter)(y, columns, r * columns, planes);
        } else {
            DZ_FN(scatter)(d, columns, r * columns, planes);
        }
    }
}

/* Gathers value index of a tile from its byte planes, and reverses the zigzag. */
static inline DZ_UT DZ_FN(gather)(const uint8_t *const *planes, size_t index) {
    DZ_UT z = 0;
    for (int k = 0; k < DZ_BYTES; k++) {
        z = (DZ_UT)(z | (DZ_UT)((DZ_UT)planes[k][index] << (8 * k)));
    }
    return DZ_FN(unzigzag)(z);
}

/* The inverse of one level of section 5.1, of n positions, from its low and high values. */
static void DZ_FN(haar_inverse_level)(const DZ_UT *restrict low, const DZ_UT *restrict high,
                                      DZ_UT *restrict out, size_t n) {
    size_t m = n / 2;
    for (size_t j = 0; j < m; j++) {
        DZ_UT h = high[j];
        DZ_UT e = (DZ_UT)(low[j] - DZ_FN(shift_right_signed)(h));
        out[2 * j] = e;
        out[2 * j + 1] = (DZ_UT)(h + e);
    }
    if (n % 2) {
        out[n - 1] = low[m];
    }
}

/*
 * The inverse of section 5.1 on one row y of columns values, followed by the
 * inverse of the time difference: target = previous + the inverse of y, or the
 * inverse of y alone if previous is NULL. sizes holds the number of positions
 * of each of the levels levels (levels >= 1). lo and next each hold
 * columns / 2 + 1 values.
 */
static void DZ_FN(haar_inverse_add)(const DZ_UT *restrict y, const size_t *sizes, int levels,
                                    const DZ_UT *restrict previous, DZ_UT *restrict target,
                                    DZ_UT *restrict lo, DZ_UT *restrict next) {
    lo[0] = y[0];
    for (int k = levels - 1; k >= 1; k--) {
        size_t n = sizes[k];
        DZ_FN(haar_inverse_level)(lo, y + (n - n / 2), next, n);
        DZ_UT *swap = lo;
        lo = next;
        next = swap;
    }
    size_t n = sizes[0];
    size_t m = n / 2;
    const DZ_UT *high = y + (n - m);
    if (previous == NULL) {
        for (size_t j = 0; j < m; j++) {
            DZ_UT h = high[j];
            DZ_UT e = (DZ_UT)(lo[j] - DZ_FN(shift_right_signed)(h));
            target[2 * j] = e;
            target[2 * j + 1] = (DZ_UT)(h + e);
        }
        if (n % 2) {
            target[n - 1] = lo[m];
        }
    } else {
        for (size_t j = 0; j < m; j++) {
            DZ_UT h = high[j];
            DZ_UT e = (DZ_UT)(lo[j] - DZ_FN(shift_right_signed)(h));
            target[2 * j] = (DZ_UT)(e + previous[2 * j]);
            target[2 * j + 1] = (DZ_UT)(h + e + previous[2 * j + 1]);
        }
        if (n % 2) {
            target[n - 1] = (DZ_UT)(lo[m] + previous[n - 1]);
        }
    }
}

/*
 * The inverse of encode_tile, for rows first to last - 1 and columns
 * column_first to column_last - 1 of the tile. Row r is written to
 * out + (r - first) * stride. Rows that are not written whole are decoded into
 * the two rows of acc, in turn, because each row is the sum of the rows before
 * it. work holds 2 * columns + 4 values, and acc 2 * columns values.
 */
static void DZ_FN(decode_tile)(const uint8_t *const *planes, size_t columns, int mode, size_t first,
                               size_t last, size_t column_first, size_t column_last, DZ_UT *out,
                               size_t stride, DZ_UT *work, DZ_UT *acc) {
    size_t sizes[64];
    int levels = 0;
    for (size_t n = columns; mode == 1 && n >= 2; n = n - n / 2) {
        sizes[levels++] = n;
    }
    if (columns == 1 && first == 0) {
        /* One column, as a running sum held in a register. */
        DZ_UT sum = 0;
        for (size_t r = 0; r < last; r++) {
            sum = (DZ_UT)(sum + DZ_FN(gather)(planes, r));
            out[r * stride] = sum;
        }
        return;
    }
    DZ_UT *y = work;
    DZ_UT *lo = work + columns;
    DZ_UT *next = lo + columns / 2 + 2;
    const DZ_UT *previous = NULL;
    const int whole_rows = column_first == 0 && column_last == columns;
    for (size_t r = 0; r < last; r++) {
        const size_t base = r * columns;
        DZ_UT *target = r >= first && whole_rows ? out + (r - first) * stride : acc + (r % 2) * columns;
        if (levels == 0) {
            if (previous == NULL) {
                for (size_t i = 0; i < columns; i++) {
                    target[i] = DZ_FN(gather)(planes, base + i);
                }
            } else {
                for (size_t i = 0; i < columns; i++) {
                    target[i] = (DZ_UT)(previous[i] + DZ_FN(gather)(planes, base + i));
                }
            }
        } else {
            for (size_t i = 0; i < columns; i++) {
                y[i] = DZ_FN(gather)(planes, base + i);
            }
            DZ_FN(haar_inverse_add)(y, sizes, levels, previous, target, lo, next);
        }
        if (r >= first && !whole_rows) {
            memcpy(out + (r - first) * stride, target + column_first, (column_last - column_first) * sizeof(DZ_UT));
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
