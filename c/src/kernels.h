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
static inline void DZ_FN(haar_forward_level)(const DZ_UT *restrict a, DZ_UT *restrict low, DZ_UT *restrict high,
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
 * turn, each of n / 2 + 1 values. lo and next are not restrict, because C11
 * (6.7.3.1) does not define the assignment of one restrict parameter to another.
 */
static void DZ_FN(haar_forward)(const DZ_UT *restrict d, size_t n, DZ_UT *restrict y, DZ_UT *lo, DZ_UT *next) {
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

/*
 * One level of section 5.1 along axis axis of a row a, in place, on the active
 * region of the level. work holds as many values as the row.
 */
static void DZ_FN(haar_forward_axis)(DZ_UT *a, const haar_plan *plan, int level, unsigned axis,
                                     DZ_UT *restrict work) {
    size_t index[DZ_MAX_NDIM] = {0};
    const unsigned last = plan->ndim - 1;
    const size_t n = active_length(plan, level, axis);
    const size_t m = n / 2;
    if (axis == last) {
        do {
            DZ_UT *line = a + region_offset(plan, index);
            DZ_FN(haar_forward_level)(line, work, work + (n - m), n);
            memcpy(line, work, n * sizeof(DZ_UT));
        } while (next_line(plan, level, axis, index));
        return;
    }
    /* Runs of the active elements along the last axis are transformed together. */
    const size_t run = active_length(plan, level, last);
    const size_t stride = plan->stride[axis];
    do {
        DZ_UT *base = a + region_offset(plan, index);
        for (size_t j = 0; j < m; j++) {
            const DZ_UT *even = base + 2 * j * stride;
            const DZ_UT *odd = even + stride;
            DZ_UT *low = base + j * stride; /* at or before even, so no value is overwritten before it is read */
            DZ_UT *restrict high = work + j * run;
            for (size_t i = 0; i < run; i++) {
                DZ_UT e = even[i];
                DZ_UT h = (DZ_UT)(odd[i] - e);
                high[i] = h;
                low[i] = (DZ_UT)(e + DZ_FN(shift_right_signed)(h));
            }
        }
        if (n % 2) {
            memcpy(base + m * stride, base + (n - 1) * stride, run * sizeof(DZ_UT));
        }
        for (size_t j = 0; j < m; j++) {
            memcpy(base + (n - m + j) * stride, work + j * run, run * sizeof(DZ_UT));
        }
    } while (next_line(plan, level, axis, index));
}

/* Section 5.1 on one row a, in place: at each level, every Haar axis in turn. work holds as many values as the row. */
static void DZ_FN(haar_forward_axes)(DZ_UT *a, const haar_plan *plan, DZ_UT *restrict work) {
    for (int level = 0; level < plan->levels; level++) {
        for (unsigned axis = 0; axis < plan->ndim; axis++) {
            if (plan->haar[axis] && active_length(plan, level, axis) >= 2) {
                DZ_FN(haar_forward_axis)(a, plan, level, axis, work);
            }
        }
    }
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
 * whose rows are columns values apart, and writes its byte planes, each of
 * rows x columns bytes. plan is the Haar transform of a row, or NULL in mode 0.
 * work holds 3 * columns + 4 values.
 */
static void DZ_FN(encode_tile)(const DZ_UT *x, size_t rows, size_t columns, const haar_plan *plan,
                               uint8_t *const *planes, DZ_UT *work) {
    DZ_UT *d = work;
    DZ_UT *y = work + columns;
    DZ_UT *lo = y + columns;
    DZ_UT *next = lo + columns / 2 + 2;
    const int whole_row = plan != NULL && plan->kind == HAAR_WHOLE_ROW;
    const int along_axes = plan != NULL && plan->kind == HAAR_ALONG_AXES;
    for (size_t r = 0; r < rows; r++) {
        const DZ_UT *current = x + r * columns;
        if (r == 0) {
            memcpy(d, current, columns * sizeof(DZ_UT));
        } else {
            const DZ_UT *previous = current - columns;
            for (size_t i = 0; i < columns; i++) {
                d[i] = (DZ_UT)(current[i] - previous[i]);
            }
        }
        if (whole_row) {
            DZ_FN(haar_forward)(d, columns, y, lo, next);
            DZ_FN(scatter)(y, columns, r * columns, planes);
        } else {
            if (along_axes) {
                DZ_FN(haar_forward_axes)(d, plan, y);
            }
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
static inline void DZ_FN(haar_inverse_level)(const DZ_UT *restrict low, const DZ_UT *restrict high,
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
 * columns / 2 + 1 values, and are not restrict, as in haar_forward.
 */
static void DZ_FN(haar_inverse_add)(const DZ_UT *restrict y, const size_t *sizes, int levels,
                                    const DZ_UT *restrict previous, DZ_UT *restrict target,
                                    DZ_UT *lo, DZ_UT *next) {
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

/* The inverse of haar_forward_axis. */
static void DZ_FN(haar_inverse_axis)(DZ_UT *a, const haar_plan *plan, int level, unsigned axis,
                                     DZ_UT *restrict work) {
    size_t index[DZ_MAX_NDIM] = {0};
    const unsigned last = plan->ndim - 1;
    const size_t n = active_length(plan, level, axis);
    const size_t m = n / 2;
    if (axis == last) {
        do {
            DZ_UT *line = a + region_offset(plan, index);
            memcpy(work, line, n * sizeof(DZ_UT));
            DZ_FN(haar_inverse_level)(work, work + (n - m), line, n);
        } while (next_line(plan, level, axis, index));
        return;
    }
    const size_t run = active_length(plan, level, last);
    const size_t stride = plan->stride[axis];
    do {
        DZ_UT *base = a + region_offset(plan, index);
        for (size_t j = 0; j < m; j++) {
            memcpy(work + j * run, base + (n - m + j) * stride, run * sizeof(DZ_UT));
        }
        if (n % 2) {
            memcpy(base + (n - 1) * stride, base + m * stride, run * sizeof(DZ_UT));
        }
        /* From the last pair down, so that each low value is read before a pair is written over it. */
        for (size_t j = m; j-- > 0;) {
            const DZ_UT *low = base + j * stride;
            const DZ_UT *restrict high = work + j * run;
            DZ_UT *even = base + 2 * j * stride;
            DZ_UT *odd = even + stride;
            for (size_t i = 0; i < run; i++) {
                DZ_UT h = high[i];
                DZ_UT e = (DZ_UT)(low[i] - DZ_FN(shift_right_signed)(h));
                even[i] = e;
                odd[i] = (DZ_UT)(h + e);
            }
        }
    } while (next_line(plan, level, axis, index));
}

/* The inverse of haar_forward_axes: the levels and the axes in reverse order. */
static void DZ_FN(haar_inverse_axes)(DZ_UT *a, const haar_plan *plan, DZ_UT *restrict work) {
    for (int level = plan->levels - 1; level >= 0; level--) {
        for (unsigned axis = plan->ndim; axis-- > 0;) {
            if (plan->haar[axis] && active_length(plan, level, axis) >= 2) {
                DZ_FN(haar_inverse_axis)(a, plan, level, axis, work);
            }
        }
    }
}

/*
 * The inverse of encode_tile, for rows first to last - 1 of the tile, which
 * are written to out. Rows before first are decoded into the two rows of acc,
 * in turn, because each row is the sum of the rows before it. work holds
 * 2 * columns + 4 values, and acc 2 * columns values. If hash is not NULL, the
 * rows of out are added to it.
 */
static void DZ_FN(decode_tile)(const uint8_t *const *planes, size_t columns, const haar_plan *plan,
                               size_t first, size_t last, DZ_UT *out, DZ_UT *work, DZ_UT *acc,
                               tile_hash *hash) {
    size_t sizes[64];
    int levels = 0;
    const haar_kind kind = plan == NULL ? HAAR_IDENTITY : plan->kind;
    for (size_t n = columns; kind == HAAR_WHOLE_ROW && n >= 2; n = n - n / 2) {
        sizes[levels++] = n;
    }
    if (columns == 1 && first == 0) {
        /* One column, as a running sum held in a register. */
        DZ_UT sum = 0;
        for (size_t r = 0; r < last; r++) {
            sum = (DZ_UT)(sum + DZ_FN(gather)(planes, r));
            out[r] = sum;
        }
        if (hash != NULL) {
            hash_bytes(hash, out, last * sizeof(DZ_UT));
        }
        return;
    }
    DZ_UT *y = work;
    DZ_UT *lo = work + columns;
    DZ_UT *next = lo + columns / 2 + 2;
    const DZ_UT *previous = NULL;
    const uint8_t *hashed = (const uint8_t *)out;
    for (size_t r = 0; r < last; r++) {
        const size_t base = r * columns;
        DZ_UT *target = r >= first ? out + (r - first) * columns : acc + (r % 2) * columns;
        if (kind == HAAR_IDENTITY) {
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
            if (kind == HAAR_WHOLE_ROW) {
                DZ_FN(haar_inverse_add)(y, sizes, levels, previous, target, lo, next);
            } else {
                DZ_FN(haar_inverse_axes)(y, plan, lo);
                if (previous == NULL) {
                    memcpy(target, y, columns * sizeof(DZ_UT));
                } else {
                    for (size_t i = 0; i < columns; i++) {
                        target[i] = (DZ_UT)(previous[i] + y[i]);
                    }
                }
            }
        }
        previous = target;
        if (hash != NULL && r >= first) {
            hash_rows(hash, &hashed, target + columns, r + 1 == last);
        }
    }
}

/*
 * Section 2: copies rows of a chunk whose difference axis is not its first axis
 * to consecutive rows of outer * inner values. Row r of the chunk holds, for
 * each of the outer indices o along the axes before the difference axis, the
 * inner values from (o * length + r) * inner, where length is the length of the
 * difference axis. The rows are copied in blocks, so that the values that are
 * read and written together stay in a cache.
 */
static void DZ_FN(load_rows)(const DZ_UT *restrict x, size_t outer, size_t length, size_t inner, size_t rows,
                             DZ_UT *restrict out) {
    const size_t columns = outer * inner;
    for (size_t start = 0; start < rows; start += ROWS_PER_COPY) {
        const size_t end = rows - start < ROWS_PER_COPY ? rows : start + ROWS_PER_COPY;
        for (size_t o = 0; o < outer; o++) {
            const DZ_UT *in = x + o * length * inner;
            DZ_UT *to = out + o * inner;
            if (inner == 1) {
                for (size_t r = start; r < end; r++) {
                    to[r * columns] = in[r];
                }
            } else {
                for (size_t r = start; r < end; r++) {
                    memcpy(to + r * columns, in + r * inner, inner * sizeof(DZ_UT));
                }
            }
        }
    }
}

/* The inverse of load_rows. */
static void DZ_FN(store_rows)(const DZ_UT *restrict in, size_t outer, size_t length, size_t inner, size_t rows,
                              DZ_UT *restrict x) {
    const size_t columns = outer * inner;
    for (size_t start = 0; start < rows; start += ROWS_PER_COPY) {
        const size_t end = rows - start < ROWS_PER_COPY ? rows : start + ROWS_PER_COPY;
        for (size_t o = 0; o < outer; o++) {
            const DZ_UT *from = in + o * inner;
            DZ_UT *to = x + o * length * inner;
            if (inner == 1) {
                for (size_t r = start; r < end; r++) {
                    to[r] = from[r * columns];
                }
            } else {
                for (size_t r = start; r < end; r++) {
                    memcpy(to + r * inner, from + r * columns, inner * sizeof(DZ_UT));
                }
            }
        }
    }
}

#undef DZ_TOP_BIT
#undef DZ_BYTES
#undef DZ_UT
#undef DZ_FN
#undef DZ_CAT
#undef DZ_CAT_
