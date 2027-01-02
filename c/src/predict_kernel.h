/*
 * The prediction of SPEC.md section 5.4 on the rows of a tile, for one
 * instruction set. sections.h includes this file once for each instruction set
 * of the build, with DZ_ISA defined as plain, sse2, avx2 or neon, and with
 * DZ_ISA_NUMBER defined as the number of that name below. Every function name
 * ends in the name of the instruction set.
 *
 * Columns whose positions in the slot period are equal are computed side by
 * side, in vectors of 16 values: value b of position s is column b S + s - F.
 * The operations on vectors below are the only code that differs between the
 * instruction sets, and all give the same values.
 */

#define DZ_CAT_(name, isa) name##_##isa
#define DZ_CAT(name, isa) DZ_CAT_(name, isa)
#define DZ_FN(name) DZ_CAT(name, DZ_ISA)

#if DZ_ISA_NUMBER == DZ_ISA_AVX2
#define DZ_TARGET __attribute__((target("avx2")))
#else
#define DZ_TARGET
#endif
#define DZ_OP DZ_TARGET static DZ_ALWAYS_INLINE

/*
 * vec holds 16 signed 16-bit values, and sums 16 signed 32-bit sums. The sums
 * may be held in another order than the values: sum i belongs to value
 * sum_order[i].
 *
 *   load, store   16 consecutive values, at any address
 *   store_half    the first 8 of them. The compiler then leaves out the
 *                 computation of the others where a vector is made of two
 *                 registers, so that a row of few columns takes less time.
 *   add, sub      modulo 2^16
 *   and           bitwise
 *   load_sums     16 consecutive sums, in the order of sum_order
 *   add_products  sums + a x + b y modulo 2^32, with the weights a and b of a
 *                 pair of taps as written by pair_weights
 *   predictions   the sums shifted right by 10 bits and limited to int16, in
 *                 the order of the values
 *
 * total holds one 32-bit sum, signal one 16-bit value, and signals the last 8
 * values of the shared signal, the latest first. They stay in the registers of
 * the vectors, because each value of the shared signal depends on the one
 * before it, and a move to the other registers and back would delay them all.
 *
 *   dot_16        the sum of the products of 16 pairs of values
 *   dot_4         the same for the first 4 pairs
 *   dot_signals   the same for signals and 8 weights
 *   dot_feedback  the same for signals 0 and 1 and 2 weights
 *   make_total    a total from an integer
 *   add_totals    modulo 2^32, as are the sums of products
 *   to_signal     a total shifted right and limited to int16
 *   repeat        16 values equal to a signal
 *   push_signal   adds a signal in front, and drops the last
 *
 * The decoder knows the residuals of a row before it predicts the row, so it
 * first computes the parts of the sums that depend on them alone. In what is
 * left, a value of the shared signal waits only for the products of the one
 * before it. running holds one 32-bit sum, and both holds signals 1 and 0.
 *
 *   known_sums    for 4 positions, from their residuals: signal 1, and the
 *                 part of the next value of the shared signal that does not
 *                 depend on signal 0. The weight of signal 1 is in feedback_1.
 *   earlier_sum   a running sum of half and dot_signals
 *   add_newest    a running sum plus the product of a signal and a weight
 *   load_running  a running sum from an integer
 *   limit         a running sum shifted right and limited to int16
 *   newest        the first of signals
 *   drop_newest   signals without the first, and 0 in the last place
 *   join          signal 1, as written by known_sums, and signal 0
 *   add_both      sums + a x + b y modulo 2^32 for the signals 1 and 0, with
 *                 the weights a and b as written by pair_weights
 */
#if DZ_ISA_NUMBER == DZ_ISA_AVX2

typedef __m256i DZ_FN(vec);
typedef struct { __m256i low, high; } DZ_FN(sums);

static const uint8_t DZ_FN(sum_order)[16] = {0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15};

DZ_OP __m256i load_avx2(const int16_t *p) { return _mm256_loadu_si256((const __m256i *)(const void *)p); }
DZ_OP void store_avx2(int16_t *p, __m256i v) { _mm256_storeu_si256((__m256i *)(void *)p, v); }
DZ_OP void store_half_avx2(int16_t *p, __m256i v) { _mm_storeu_si128((__m128i *)(void *)p, _mm256_castsi256_si128(v)); }
DZ_OP __m256i add_avx2(__m256i a, __m256i b) { return _mm256_add_epi16(a, b); }
DZ_OP __m256i sub_avx2(__m256i a, __m256i b) { return _mm256_sub_epi16(a, b); }
DZ_OP __m256i and_avx2(__m256i a, __m256i b) { return _mm256_and_si256(a, b); }

DZ_OP sums_avx2 load_sums_avx2(const int32_t *p) {
    sums_avx2 s = {_mm256_loadu_si256((const __m256i *)(const void *)p),
                   _mm256_loadu_si256((const __m256i *)(const void *)(p + 8))};
    return s;
}

DZ_OP sums_avx2 add_products_avx2(sums_avx2 s, __m256i x, __m256i y, const int16_t *weights) {
    s.low = _mm256_add_epi32(s.low, _mm256_madd_epi16(_mm256_unpacklo_epi16(x, y), load_avx2(weights)));
    s.high = _mm256_add_epi32(s.high, _mm256_madd_epi16(_mm256_unpackhi_epi16(x, y), load_avx2(weights + 16)));
    return s;
}

DZ_OP __m256i predictions_avx2(sums_avx2 s) {
    return _mm256_packs_epi32(_mm256_srai_epi32(s.low, WEIGHT_FRACTION_BITS),
                              _mm256_srai_epi32(s.high, WEIGHT_FRACTION_BITS));
}

typedef __m128i DZ_FN(total);
typedef __m128i DZ_FN(signal);
typedef __m128i DZ_FN(signals);

DZ_OP __m128i add_4_avx2(__m128i v) {
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4e));
    return _mm_add_epi32(v, _mm_shuffle_epi32(v, 0xb1));
}

DZ_OP __m256i repeat_avx2(__m128i signal) { return _mm256_broadcastw_epi16(signal); }

DZ_OP __m128i dot_16_avx2(__m256i a, __m256i b) {
    const __m256i products = _mm256_madd_epi16(a, b);
    return add_4_avx2(_mm_add_epi32(_mm256_castsi256_si128(products), _mm256_extracti128_si256(products, 1)));
}

DZ_OP __m128i dot_4_avx2(__m256i a, const int16_t *b) {
    const __m128i four = _mm_loadl_epi64((const __m128i *)(const void *)b);
    const __m128i products = _mm_madd_epi16(_mm256_castsi256_si128(a), four);
    return _mm_add_epi32(products, _mm_shuffle_epi32(products, 0xb1));
}

DZ_OP __m128i dot_signals_avx2(__m128i signals, const int16_t *weights) {
    return add_4_avx2(_mm_madd_epi16(signals, _mm_loadu_si128((const __m128i *)(const void *)weights)));
}

DZ_OP __m128i dot_feedback_avx2(__m128i signal_0, __m128i signal_1, const int16_t *weights) {
    int32_t pair;
    memcpy(&pair, weights, sizeof(pair));
    return _mm_madd_epi16(_mm_unpacklo_epi16(signal_0, signal_1), _mm_cvtsi32_si128(pair));
}

DZ_OP __m128i make_total_avx2(int32_t v) { return _mm_cvtsi32_si128(v); }
DZ_OP __m128i add_totals_avx2(__m128i a, __m128i b) { return _mm_add_epi32(a, b); }

DZ_OP __m128i to_signal_avx2(__m128i v, unsigned bits) {
    v = _mm_sra_epi32(v, _mm_cvtsi32_si128((int)bits));
    return _mm_packs_epi32(v, v);
}

DZ_OP __m128i no_signals_avx2(void) { return _mm_setzero_si128(); }

DZ_OP __m128i push_signal_avx2(__m128i signals, __m128i signal) {
    return _mm_alignr_epi8(signals, _mm_slli_si128(signal, 14), 14);
}

DZ_OP __m128i load_four_avx2(const int32_t *p) { return _mm_loadu_si128((const __m128i *)(const void *)p); }
DZ_OP __m128i load_one_avx2(const int32_t *p) { return _mm_cvtsi32_si128(*p); }

/* The sums of the first two values of a, b, c and d. */
DZ_OP __m128i add_pairs_avx2(__m128i a, __m128i b, __m128i c, __m128i d) {
    const __m128 first = _mm_castsi128_ps(_mm_unpacklo_epi64(a, b));
    const __m128 second = _mm_castsi128_ps(_mm_unpacklo_epi64(c, d));
    return _mm_add_epi32(_mm_castps_si128(_mm_shuffle_ps(first, second, 0x88)),
                         _mm_castps_si128(_mm_shuffle_ps(first, second, 0xdd)));
}

DZ_OP void known_sums_avx2(const int16_t *residuals, const int16_t *shares, const size_t lanes, const unsigned signals,
                           const int32_t *feedback_1, unsigned shift, int32_t *known, int32_t *signal_1) {
    const __m128i half = _mm_set1_epi32(shift > 0 ? 1 << (shift - 1) : 0);
    __m128i head[4];
    __m128i four;
    __m256i sums[4];
    for (size_t s = 0; s < 4; s++) {
        sums[s] = _mm256_madd_epi16(load_avx2(residuals + s * lanes), load_avx2(shares + s * lanes));
        head[s] = _mm256_castsi256_si128(sums[s]);
        for (size_t b = 16; b < lanes; b += 16) {
            sums[s] = _mm256_add_epi32(
                sums[s], _mm256_madd_epi16(load_avx2(residuals + s * lanes + b), load_avx2(shares + s * lanes + b)));
        }
    }
    const __m256i pairs = _mm256_hadd_epi32(_mm256_hadd_epi32(sums[0], sums[1]), _mm256_hadd_epi32(sums[2], sums[3]));
    four = _mm_add_epi32(_mm256_castsi256_si128(pairs), _mm256_extracti128_si256(pairs, 1));
    four = _mm_add_epi32(four, half);
    if (signals == 2) {
        __m128i s = add_pairs_avx2(head[0], head[1], head[2], head[3]);
        s = _mm_sra_epi32(_mm_add_epi32(s, half), _mm_cvtsi32_si128((int)shift));
        s = _mm_unpacklo_epi16(_mm_packs_epi32(s, s), _mm_setzero_si128());
        _mm_storeu_si128((__m128i *)(void *)signal_1, s);
        four = _mm_add_epi32(four, _mm_madd_epi16(s, load_four_avx2(feedback_1)));
    }
    _mm_storeu_si128((__m128i *)(void *)known, four);
}

DZ_OP __m128i earlier_sum_avx2(__m128i signals, const int16_t *weights, int32_t half) {
    return _mm_add_epi32(dot_signals_avx2(signals, weights), _mm_cvtsi32_si128(half));
}

DZ_OP __m128i add_newest_avx2(__m128i sum, __m128i signal, const int32_t *weight) {
    return _mm_add_epi32(sum, _mm_madd_epi16(signal, load_one_avx2(weight)));
}

DZ_OP __m128i load_running_avx2(const int32_t *p) { return load_one_avx2(p); }
DZ_OP __m128i limit_avx2(__m128i v, unsigned bits) { return to_signal_avx2(v, bits); }
DZ_OP __m128i newest_avx2(__m128i signals) { return signals; }
DZ_OP __m128i drop_newest_avx2(__m128i signals) { return _mm_srli_si128(signals, 2); }

typedef __m128i DZ_FN(running);
typedef __m256i DZ_FN(both);

DZ_OP __m256i join_avx2(const int32_t *signal_1, __m128i signal_0) {
    return _mm256_broadcastd_epi32(_mm_unpacklo_epi16(load_one_avx2(signal_1), signal_0));
}

DZ_OP sums_avx2 add_both_avx2(sums_avx2 s, __m256i both, const int16_t *weights) {
    s.low = _mm256_add_epi32(s.low, _mm256_madd_epi16(both, load_avx2(weights)));
    s.high = _mm256_add_epi32(s.high, _mm256_madd_epi16(both, load_avx2(weights + 16)));
    return s;
}

#elif DZ_ISA_NUMBER == DZ_ISA_SSE2

typedef struct { __m128i half[2]; } DZ_FN(vec);
typedef struct { __m128i quarter[4]; } DZ_FN(sums);

static const uint8_t DZ_FN(sum_order)[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};

DZ_OP __m128i load_half_sse2(const void *p) { return _mm_loadu_si128((const __m128i *)p); }

DZ_OP vec_sse2 load_sse2(const int16_t *p) {
    vec_sse2 v = {{load_half_sse2(p), load_half_sse2(p + 8)}};
    return v;
}

DZ_OP void store_sse2(int16_t *p, vec_sse2 v) {
    _mm_storeu_si128((__m128i *)(void *)p, v.half[0]);
    _mm_storeu_si128((__m128i *)(void *)(p + 8), v.half[1]);
}

DZ_OP void store_half_sse2(int16_t *p, vec_sse2 v) { _mm_storeu_si128((__m128i *)(void *)p, v.half[0]); }

DZ_OP vec_sse2 add_sse2(vec_sse2 a, vec_sse2 b) {
    vec_sse2 v = {{_mm_add_epi16(a.half[0], b.half[0]), _mm_add_epi16(a.half[1], b.half[1])}};
    return v;
}

DZ_OP vec_sse2 sub_sse2(vec_sse2 a, vec_sse2 b) {
    vec_sse2 v = {{_mm_sub_epi16(a.half[0], b.half[0]), _mm_sub_epi16(a.half[1], b.half[1])}};
    return v;
}

DZ_OP vec_sse2 and_sse2(vec_sse2 a, vec_sse2 b) {
    vec_sse2 v = {{_mm_and_si128(a.half[0], b.half[0]), _mm_and_si128(a.half[1], b.half[1])}};
    return v;
}

DZ_OP sums_sse2 load_sums_sse2(const int32_t *p) {
    sums_sse2 s = {{load_half_sse2(p), load_half_sse2(p + 4), load_half_sse2(p + 8), load_half_sse2(p + 12)}};
    return s;
}

DZ_OP sums_sse2 add_products_sse2(sums_sse2 s, vec_sse2 x, vec_sse2 y, const int16_t *weights) {
    for (int i = 0; i < 2; i++) {
        const __m128i low = _mm_unpacklo_epi16(x.half[i], y.half[i]);
        const __m128i high = _mm_unpackhi_epi16(x.half[i], y.half[i]);
        s.quarter[2 * i] = _mm_add_epi32(s.quarter[2 * i], _mm_madd_epi16(low, load_half_sse2(weights + 16 * i)));
        s.quarter[2 * i + 1] =
            _mm_add_epi32(s.quarter[2 * i + 1], _mm_madd_epi16(high, load_half_sse2(weights + 16 * i + 8)));
    }
    return s;
}

DZ_OP vec_sse2 predictions_sse2(sums_sse2 s) {
    vec_sse2 v;
    for (int i = 0; i < 2; i++) {
        v.half[i] = _mm_packs_epi32(_mm_srai_epi32(s.quarter[2 * i], WEIGHT_FRACTION_BITS),
                                    _mm_srai_epi32(s.quarter[2 * i + 1], WEIGHT_FRACTION_BITS));
    }
    return v;
}

typedef __m128i DZ_FN(total);
typedef __m128i DZ_FN(signal);
typedef __m128i DZ_FN(signals);

DZ_OP __m128i add_4_sse2(__m128i v) {
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4e));
    return _mm_add_epi32(v, _mm_shuffle_epi32(v, 0xb1));
}

DZ_OP vec_sse2 repeat_sse2(__m128i signal) {
    const __m128i pairs = _mm_unpacklo_epi16(signal, signal);
    vec_sse2 r;
    r.half[0] = r.half[1] = _mm_shuffle_epi32(pairs, 0);
    return r;
}

DZ_OP __m128i dot_16_sse2(vec_sse2 a, vec_sse2 b) {
    return add_4_sse2(_mm_add_epi32(_mm_madd_epi16(a.half[0], b.half[0]), _mm_madd_epi16(a.half[1], b.half[1])));
}

DZ_OP __m128i dot_4_sse2(vec_sse2 a, const int16_t *b) {
    const __m128i products = _mm_madd_epi16(a.half[0], _mm_loadl_epi64((const __m128i *)(const void *)b));
    return _mm_add_epi32(products, _mm_shuffle_epi32(products, 0xb1));
}

DZ_OP __m128i dot_signals_sse2(__m128i signals, const int16_t *weights) {
    return add_4_sse2(_mm_madd_epi16(signals, _mm_loadu_si128((const __m128i *)(const void *)weights)));
}

DZ_OP __m128i dot_feedback_sse2(__m128i signal_0, __m128i signal_1, const int16_t *weights) {
    int32_t pair;
    memcpy(&pair, weights, sizeof(pair));
    return _mm_madd_epi16(_mm_unpacklo_epi16(signal_0, signal_1), _mm_cvtsi32_si128(pair));
}

DZ_OP __m128i make_total_sse2(int32_t v) { return _mm_cvtsi32_si128(v); }
DZ_OP __m128i add_totals_sse2(__m128i a, __m128i b) { return _mm_add_epi32(a, b); }

DZ_OP __m128i to_signal_sse2(__m128i v, unsigned bits) {
    v = _mm_sra_epi32(v, _mm_cvtsi32_si128((int)bits));
    return _mm_packs_epi32(v, v);
}

DZ_OP __m128i no_signals_sse2(void) { return _mm_setzero_si128(); }

DZ_OP __m128i push_signal_sse2(__m128i signals, __m128i signal) {
    return _mm_or_si128(_mm_slli_si128(signals, 2), _mm_srli_si128(_mm_slli_si128(signal, 14), 14));
}

DZ_OP __m128i load_four_sse2(const int32_t *p) { return _mm_loadu_si128((const __m128i *)(const void *)p); }
DZ_OP __m128i load_one_sse2(const int32_t *p) { return _mm_cvtsi32_si128(*p); }

/* The sums of the first two values of a, b, c and d. */
DZ_OP __m128i add_pairs_sse2(__m128i a, __m128i b, __m128i c, __m128i d) {
    const __m128 first = _mm_castsi128_ps(_mm_unpacklo_epi64(a, b));
    const __m128 second = _mm_castsi128_ps(_mm_unpacklo_epi64(c, d));
    return _mm_add_epi32(_mm_castps_si128(_mm_shuffle_ps(first, second, 0x88)),
                         _mm_castps_si128(_mm_shuffle_ps(first, second, 0xdd)));
}

DZ_OP void known_sums_sse2(const int16_t *residuals, const int16_t *shares, const size_t lanes, const unsigned signals,
                           const int32_t *feedback_1, unsigned shift, int32_t *known, int32_t *signal_1) {
    const __m128i half = _mm_set1_epi32(shift > 0 ? 1 << (shift - 1) : 0);
    __m128i head[4];
    __m128i four;
    __m128i sums[4];
    for (size_t s = 0; s < 4; s++) {
        head[s] = _mm_madd_epi16(load_half_sse2(residuals + s * lanes), load_half_sse2(shares + s * lanes));
        sums[s] = head[s];
        for (size_t b = 8; b < lanes; b += 8) {
            sums[s] = _mm_add_epi32(sums[s], _mm_madd_epi16(load_half_sse2(residuals + s * lanes + b),
                                                            load_half_sse2(shares + s * lanes + b)));
        }
        sums[s] = _mm_add_epi32(sums[s], _mm_unpackhi_epi64(sums[s], sums[s]));
    }
    four = add_pairs_sse2(sums[0], sums[1], sums[2], sums[3]);
    four = _mm_add_epi32(four, half);
    if (signals == 2) {
        __m128i s = add_pairs_sse2(head[0], head[1], head[2], head[3]);
        s = _mm_sra_epi32(_mm_add_epi32(s, half), _mm_cvtsi32_si128((int)shift));
        s = _mm_unpacklo_epi16(_mm_packs_epi32(s, s), _mm_setzero_si128());
        _mm_storeu_si128((__m128i *)(void *)signal_1, s);
        four = _mm_add_epi32(four, _mm_madd_epi16(s, load_four_sse2(feedback_1)));
    }
    _mm_storeu_si128((__m128i *)(void *)known, four);
}

DZ_OP __m128i earlier_sum_sse2(__m128i signals, const int16_t *weights, int32_t half) {
    return _mm_add_epi32(dot_signals_sse2(signals, weights), _mm_cvtsi32_si128(half));
}

DZ_OP __m128i add_newest_sse2(__m128i sum, __m128i signal, const int32_t *weight) {
    return _mm_add_epi32(sum, _mm_madd_epi16(signal, load_one_sse2(weight)));
}

DZ_OP __m128i load_running_sse2(const int32_t *p) { return load_one_sse2(p); }
DZ_OP __m128i limit_sse2(__m128i v, unsigned bits) { return to_signal_sse2(v, bits); }
DZ_OP __m128i newest_sse2(__m128i signals) { return signals; }
DZ_OP __m128i drop_newest_sse2(__m128i signals) { return _mm_srli_si128(signals, 2); }

typedef __m128i DZ_FN(running);
typedef __m128i DZ_FN(both);

DZ_OP __m128i join_sse2(const int32_t *signal_1, __m128i signal_0) {
    return _mm_shuffle_epi32(_mm_unpacklo_epi16(load_one_sse2(signal_1), signal_0), 0);
}

DZ_OP sums_sse2 add_both_sse2(sums_sse2 s, __m128i both, const int16_t *weights) {
    for (int i = 0; i < 4; i++) {
        s.quarter[i] = _mm_add_epi32(s.quarter[i], _mm_madd_epi16(both, load_half_sse2(weights + 8 * i)));
    }
    return s;
}

#elif DZ_ISA_NUMBER == DZ_ISA_NEON

typedef int16x8x2_t DZ_FN(vec);
typedef int32x4x4_t DZ_FN(sums);

static const uint8_t DZ_FN(sum_order)[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};

DZ_OP int16x8x2_t load_neon(const int16_t *p) {
    int16x8x2_t v = {{vld1q_s16(p), vld1q_s16(p + 8)}};
    return v;
}

DZ_OP void store_neon(int16_t *p, int16x8x2_t v) {
    vst1q_s16(p, v.val[0]);
    vst1q_s16(p + 8, v.val[1]);
}

DZ_OP void store_half_neon(int16_t *p, int16x8x2_t v) { vst1q_s16(p, v.val[0]); }

DZ_OP int16x8x2_t add_neon(int16x8x2_t a, int16x8x2_t b) {
    int16x8x2_t v = {{vaddq_s16(a.val[0], b.val[0]), vaddq_s16(a.val[1], b.val[1])}};
    return v;
}

DZ_OP int16x8x2_t sub_neon(int16x8x2_t a, int16x8x2_t b) {
    int16x8x2_t v = {{vsubq_s16(a.val[0], b.val[0]), vsubq_s16(a.val[1], b.val[1])}};
    return v;
}

DZ_OP int16x8x2_t and_neon(int16x8x2_t a, int16x8x2_t b) {
    int16x8x2_t v = {{vandq_s16(a.val[0], b.val[0]), vandq_s16(a.val[1], b.val[1])}};
    return v;
}

DZ_OP int32x4x4_t load_sums_neon(const int32_t *p) {
    int32x4x4_t s = {{vld1q_s32(p), vld1q_s32(p + 4), vld1q_s32(p + 8), vld1q_s32(p + 12)}};
    return s;
}

DZ_OP int32x4x4_t add_products_neon(int32x4x4_t s, int16x8x2_t x, int16x8x2_t y, const int16_t *weights) {
    const int16x8x2_t a = load_neon(weights);
    const int16x8x2_t b = load_neon(weights + 16);
    for (int i = 0; i < 2; i++) {
        s.val[2 * i] = vmlal_s16(s.val[2 * i], vget_low_s16(x.val[i]), vget_low_s16(a.val[i]));
        s.val[2 * i + 1] = vmlal_high_s16(s.val[2 * i + 1], x.val[i], a.val[i]);
        s.val[2 * i] = vmlal_s16(s.val[2 * i], vget_low_s16(y.val[i]), vget_low_s16(b.val[i]));
        s.val[2 * i + 1] = vmlal_high_s16(s.val[2 * i + 1], y.val[i], b.val[i]);
    }
    return s;
}

DZ_OP int16x8x2_t predictions_neon(int32x4x4_t s) {
    int16x8x2_t v;
    for (int i = 0; i < 2; i++) {
        v.val[i] = vqmovn_high_s32(vqmovn_s32(vshrq_n_s32(s.val[2 * i], WEIGHT_FRACTION_BITS)),
                                   vshrq_n_s32(s.val[2 * i + 1], WEIGHT_FRACTION_BITS));
    }
    return v;
}

typedef int32x2_t DZ_FN(total); /* the sum of its two values */
typedef int16x4_t DZ_FN(signal);
typedef int16x8_t DZ_FN(signals);

DZ_OP int16x8x2_t repeat_neon(int16x4_t signal) {
    int16x8x2_t r;
    r.val[0] = r.val[1] = vdupq_lane_s16(signal, 0);
    return r;
}

DZ_OP int32x2_t add_4_neon(int32x4_t v) { return vadd_s32(vget_low_s32(v), vget_high_s32(v)); }

DZ_OP int32x2_t dot_16_neon(int16x8x2_t a, int16x8x2_t b) {
    int32x4_t sums = vmull_s16(vget_low_s16(a.val[0]), vget_low_s16(b.val[0]));
    sums = vmlal_high_s16(sums, a.val[0], b.val[0]);
    sums = vmlal_s16(sums, vget_low_s16(a.val[1]), vget_low_s16(b.val[1]));
    return add_4_neon(vmlal_high_s16(sums, a.val[1], b.val[1]));
}

DZ_OP int32x2_t dot_4_neon(int16x8x2_t a, const int16_t *b) {
    return add_4_neon(vmull_s16(vget_low_s16(a.val[0]), vld1_s16(b)));
}

DZ_OP int32x2_t dot_signals_neon(int16x8_t signals, const int16_t *weights) {
    const int16x8_t w = vld1q_s16(weights);
    return add_4_neon(vmlal_high_s16(vmull_s16(vget_low_s16(signals), vget_low_s16(w)), signals, w));
}

DZ_OP int32x2_t dot_feedback_neon(int16x4_t signal_0, int16x4_t signal_1, const int16_t *weights) {
    int32_t pair;
    memcpy(&pair, weights, sizeof(pair));
    return vget_low_s32(vmull_s16(vzip1_s16(signal_0, signal_1), vreinterpret_s16_s32(vdup_n_s32(pair))));
}

DZ_OP int32x2_t make_total_neon(int32_t v) { return vset_lane_s32(v, vdup_n_s32(0), 0); }
DZ_OP int32x2_t add_totals_neon(int32x2_t a, int32x2_t b) { return vadd_s32(a, b); }

DZ_OP int16x4_t to_signal_neon(int32x2_t v, unsigned bits) {
    v = vshl_s32(vpadd_s32(v, v), vdup_n_s32(-(int32_t)bits));
    return vqmovn_s32(vcombine_s32(v, v));
}

DZ_OP int16x8_t no_signals_neon(void) { return vdupq_n_s16(0); }

DZ_OP int16x8_t push_signal_neon(int16x8_t signals, int16x4_t signal) {
    return vextq_s16(vdupq_lane_s16(signal, 0), signals, 7);
}

DZ_OP void known_sums_neon(const int16_t *residuals, const int16_t *shares, const size_t lanes, const unsigned signals,
                           const int32_t *feedback_1, unsigned shift, int32_t *known, int32_t *signal_1) {
    const int32x4_t half = vdupq_n_s32(shift > 0 ? 1 << (shift - 1) : 0);
    int32x4_t head[4];
    int32x4_t sums[4];
    for (size_t s = 0; s < 4; s++) {
        const int16x8_t x = vld1q_s16(residuals + s * lanes);
        const int16x8_t w = vld1q_s16(shares + s * lanes);
        head[s] = vmull_s16(vget_low_s16(x), vget_low_s16(w));
        sums[s] = vmlal_high_s16(head[s], x, w);
        for (size_t b = 8; b < lanes; b += 8) {
            const int16x8_t y = vld1q_s16(residuals + s * lanes + b);
            const int16x8_t v = vld1q_s16(shares + s * lanes + b);
            sums[s] = vmlal_high_s16(vmlal_s16(sums[s], vget_low_s16(y), vget_low_s16(v)), y, v);
        }
    }
    int32x4_t four = vpaddq_s32(vpaddq_s32(sums[0], sums[1]), vpaddq_s32(sums[2], sums[3]));
    four = vaddq_s32(four, half);
    if (signals == 2) {
        int32x4_t s = vpaddq_s32(vpaddq_s32(head[0], head[1]), vpaddq_s32(head[2], head[3]));
        s = vshlq_s32(vaddq_s32(s, half), vdupq_n_s32(-(int32_t)shift));
        const int16x4_t limited = vqmovn_s32(s);
        vst1q_s32(signal_1, vmovl_s16(limited));
        four = vmlal_s16(four, limited, vmovn_s32(vld1q_s32(feedback_1)));
    }
    vst1q_s32(known, four);
}

typedef int32x4_t DZ_FN(running); /* the first of its values */

DZ_OP int32x4_t earlier_sum_neon(int16x8_t signals, const int16_t *weights, int32_t half) {
    const int16x8_t w = vld1q_s16(weights);
    const int32x4_t sums = vmlal_high_s16(vmull_s16(vget_low_s16(signals), vget_low_s16(w)), signals, w);
    return vaddq_s32(vdupq_n_s32(vaddvq_s32(sums)), vdupq_n_s32(half));
}

DZ_OP int32x4_t add_newest_neon(int32x4_t sum, int16x4_t signal, const int32_t *weight) {
    return vmlal_s16(sum, signal, vreinterpret_s16_s32(vld1_dup_s32(weight)));
}

DZ_OP int32x4_t load_running_neon(const int32_t *p) { return vld1q_dup_s32(p); }
DZ_OP int16x4_t limit_neon(int32x4_t v, unsigned bits) { return vqmovn_s32(vshlq_s32(v, vdupq_n_s32(-(int32_t)bits))); }
DZ_OP int16x4_t newest_neon(int16x8_t signals) { return vget_low_s16(signals); }
DZ_OP int16x8_t drop_newest_neon(int16x8_t signals) { return vextq_s16(signals, vdupq_n_s16(0), 1); }

typedef int16x4_t DZ_FN(both);

DZ_OP int16x4_t join_neon(const int32_t *signal_1, int16x4_t signal_0) {
    return vzip1_s16(vreinterpret_s16_s32(vld1_dup_s32(signal_1)), signal_0);
}

DZ_OP int32x4x4_t add_both_neon(int32x4x4_t s, int16x4_t both, const int16_t *weights) {
    const int16x8x2_t a = load_neon(weights);
    const int16x8x2_t b = load_neon(weights + 16);
    for (int i = 0; i < 2; i++) {
        s.val[2 * i] = vmlal_lane_s16(s.val[2 * i], vget_low_s16(a.val[i]), both, 0);
        s.val[2 * i + 1] = vmlal_high_lane_s16(s.val[2 * i + 1], a.val[i], both, 0);
        s.val[2 * i] = vmlal_lane_s16(s.val[2 * i], vget_low_s16(b.val[i]), both, 1);
        s.val[2 * i + 1] = vmlal_high_lane_s16(s.val[2 * i + 1], b.val[i], both, 1);
    }
    return s;
}

#else

typedef struct { uint16_t value[16]; } DZ_FN(vec);
typedef struct { uint32_t sum[16]; } DZ_FN(sums);

static const uint8_t DZ_FN(sum_order)[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};

DZ_OP vec_plain load_plain(const int16_t *p) {
    vec_plain v;
    memcpy(v.value, p, sizeof(v.value));
    return v;
}

DZ_OP void store_plain(int16_t *p, vec_plain v) {
    memcpy(p, v.value, sizeof(v.value));
}

DZ_OP void store_half_plain(int16_t *p, vec_plain v) { memcpy(p, v.value, 8 * sizeof(int16_t)); }

DZ_OP vec_plain add_plain(vec_plain a, vec_plain b) {
    for (int i = 0; i < 16; i++) {
        a.value[i] = (uint16_t)(a.value[i] + b.value[i]);
    }
    return a;
}

DZ_OP vec_plain sub_plain(vec_plain a, vec_plain b) {
    for (int i = 0; i < 16; i++) {
        a.value[i] = (uint16_t)(a.value[i] - b.value[i]);
    }
    return a;
}

DZ_OP vec_plain and_plain(vec_plain a, vec_plain b) {
    for (int i = 0; i < 16; i++) {
        a.value[i] = (uint16_t)(a.value[i] & b.value[i]);
    }
    return a;
}

DZ_OP sums_plain load_sums_plain(const int32_t *p) {
    sums_plain s;
    memcpy(s.sum, p, sizeof(s.sum));
    return s;
}

DZ_OP sums_plain add_products_plain(sums_plain s, vec_plain x, vec_plain y, const int16_t *weights) {
    /* The products are at most 2^30, and the sums wrap as unsigned integers. */
    for (int i = 0; i < 16; i++) {
        s.sum[i] += (uint32_t)(int32_t)((int16_t)x.value[i] * weights[i]);
    }
    for (int i = 0; i < 16; i++) {
        s.sum[i] += (uint32_t)(int32_t)((int16_t)y.value[i] * weights[16 + i]);
    }
    return s;
}

DZ_OP vec_plain predictions_plain(sums_plain s) {
    vec_plain v;
    for (int i = 0; i < 16; i++) {
        const int32_t p = shift_right_i32(s.sum[i], WEIGHT_FRACTION_BITS);
        v.value[i] = (uint16_t)(p < INT16_MIN ? INT16_MIN : p > INT16_MAX ? INT16_MAX : p);
    }
    return v;
}

typedef uint32_t DZ_FN(total);
typedef int16_t DZ_FN(signal);
typedef struct { int16_t value[SIGNAL_HISTORY]; } DZ_FN(signals);

DZ_OP vec_plain repeat_plain(int16_t signal) {
    vec_plain r;
    for (int i = 0; i < 16; i++) {
        r.value[i] = (uint16_t)signal;
    }
    return r;
}

DZ_OP uint32_t dot_plain(const int16_t *a, const int16_t *b, int n) {
    uint32_t sum = 0;
    for (int i = 0; i < n; i++) {
        sum += (uint32_t)(int32_t)(a[i] * b[i]);
    }
    return sum;
}

DZ_OP uint32_t dot_16_plain(vec_plain a, vec_plain b) {
    int16_t x[16], y[16];
    memcpy(x, a.value, sizeof(x));
    memcpy(y, b.value, sizeof(y));
    return dot_plain(x, y, 16);
}

DZ_OP uint32_t dot_4_plain(vec_plain a, const int16_t *b) {
    int16_t x[4];
    memcpy(x, a.value, sizeof(x));
    return dot_plain(x, b, 4);
}

DZ_OP uint32_t dot_signals_plain(signals_plain signals, const int16_t *weights) {
    return dot_plain(signals.value, weights, SIGNAL_HISTORY);
}

DZ_OP uint32_t dot_feedback_plain(int16_t signal_0, int16_t signal_1, const int16_t *weights) {
    return (uint32_t)(int32_t)(signal_0 * weights[0]) + (uint32_t)(int32_t)(signal_1 * weights[1]);
}

DZ_OP uint32_t make_total_plain(int32_t v) { return (uint32_t)v; }
DZ_OP uint32_t add_totals_plain(uint32_t a, uint32_t b) { return a + b; }

DZ_OP int16_t to_signal_plain(uint32_t v, unsigned bits) {
    const int32_t shifted = shift_right_i32(v, bits);
    return (int16_t)(shifted < INT16_MIN ? INT16_MIN : shifted > INT16_MAX ? INT16_MAX : shifted);
}

DZ_OP signals_plain no_signals_plain(void) {
    signals_plain s = {{0}};
    return s;
}

DZ_OP signals_plain push_signal_plain(signals_plain signals, int16_t signal) {
    signals_plain s;
    s.value[0] = signal;
    memcpy(s.value + 1, signals.value, (SIGNAL_HISTORY - 1) * sizeof(int16_t));
    return s;
}

DZ_OP void known_sums_plain(const int16_t *residuals, const int16_t *shares, const size_t lanes, const unsigned signals,
                            const int32_t *feedback_1, unsigned shift, int32_t *known, int32_t *signal_1) {
    const uint32_t half = shift > 0 ? 1u << (shift - 1) : 0;
    for (size_t s = 0; s < 4; s++) {
        uint32_t sum = half + dot_plain(residuals + s * lanes, shares + s * lanes, (int)lanes);
        if (signals == 2) {
            const int16_t limited = to_signal_plain(dot_plain(residuals + s * lanes, shares + s * lanes, 4) + half, shift);
            signal_1[s] = limited;
            sum += (uint32_t)(limited * (int16_t)feedback_1[s]);
        }
        memcpy(known + s, &sum, sizeof(sum));
    }
}

typedef uint32_t DZ_FN(running);

DZ_OP uint32_t earlier_sum_plain(signals_plain signals, const int16_t *weights, int32_t half) {
    return dot_signals_plain(signals, weights) + (uint32_t)half;
}

DZ_OP uint32_t add_newest_plain(uint32_t sum, int16_t signal, const int32_t *weight) {
    return sum + (uint32_t)(signal * (int16_t)*weight);
}

DZ_OP uint32_t load_running_plain(const int32_t *p) { return (uint32_t)*p; }
DZ_OP int16_t limit_plain(uint32_t v, unsigned bits) { return to_signal_plain(v, bits); }
DZ_OP int16_t newest_plain(signals_plain signals) { return signals.value[0]; }

DZ_OP signals_plain drop_newest_plain(signals_plain signals) {
    signals_plain s = {{0}};
    memcpy(s.value, signals.value + 1, (SIGNAL_HISTORY - 1) * sizeof(int16_t));
    return s;
}

typedef struct { int16_t signal[2]; } DZ_FN(both);

DZ_OP both_plain join_plain(const int32_t *signal_1, int16_t signal_0) {
    const both_plain both = {{(int16_t)*signal_1, signal_0}};
    return both;
}

DZ_OP sums_plain add_both_plain(sums_plain s, both_plain both, const int16_t *weights) {
    return add_products_plain(s, repeat_plain(both.signal[0]), repeat_plain(both.signal[1]), weights);
}

#endif

/*
 * Writes the weights a and b of a pair of taps, of 16 values each, in the order
 * that add_products reads them: interleaved for the instructions of x86 that
 * add two products, and one after the other for the others.
 */
static void DZ_FN(pair_weights)(const int16_t *a, const int16_t *b, int16_t *out) {
#if DZ_ISA_NUMBER == DZ_ISA_AVX2 || DZ_ISA_NUMBER == DZ_ISA_SSE2
    for (int i = 0; i < 16; i++) {
        out[2 * i] = a[DZ_FN(sum_order)[i]];
        out[2 * i + 1] = b[DZ_FN(sum_order)[i]];
    }
#else
    memcpy(out, a, 16 * sizeof(int16_t));
    memcpy(out + 16, b, 16 * sizeof(int16_t));
#endif
}

#if DZ_ISA_NUMBER == DZ_ISA_AVX2 || DZ_ISA_NUMBER == DZ_ISA_SSE2
/* Transposes 8 x 8 values, from rows from_stride values apart to rows to_stride values apart. */
DZ_OP void DZ_FN(transpose_8x8)(const int16_t *from, size_t from_stride, int16_t *to, size_t to_stride) {
    __m128i a[8], b[8];
    for (size_t k = 0; k < 8; k++) {
        a[k] = _mm_loadu_si128((const __m128i *)(const void *)(from + k * from_stride));
    }
    for (int k = 0; k < 4; k++) {
        b[2 * k] = _mm_unpacklo_epi16(a[2 * k], a[2 * k + 1]);
        b[2 * k + 1] = _mm_unpackhi_epi16(a[2 * k], a[2 * k + 1]);
    }
    for (int k = 0; k < 2; k++) {
        a[4 * k] = _mm_unpacklo_epi32(b[4 * k], b[4 * k + 2]);
        a[4 * k + 1] = _mm_unpackhi_epi32(b[4 * k], b[4 * k + 2]);
        a[4 * k + 2] = _mm_unpacklo_epi32(b[4 * k + 1], b[4 * k + 3]);
        a[4 * k + 3] = _mm_unpackhi_epi32(b[4 * k + 1], b[4 * k + 3]);
    }
    for (size_t k = 0; k < 4; k++) {
        _mm_storeu_si128((__m128i *)(void *)(to + 2 * k * to_stride), _mm_unpacklo_epi64(a[k], a[k + 4]));
        _mm_storeu_si128((__m128i *)(void *)(to + (2 * k + 1) * to_stride), _mm_unpackhi_epi64(a[k], a[k + 4]));
    }
}
#elif DZ_ISA_NUMBER == DZ_ISA_NEON
DZ_OP void DZ_FN(transpose_8x8)(const int16_t *from, size_t from_stride, int16_t *to, size_t to_stride) {
    int16x8_t a[8], b[8];
    for (size_t k = 0; k < 8; k++) {
        a[k] = vld1q_s16(from + k * from_stride);
    }
    for (int k = 0; k < 4; k++) {
        b[2 * k] = vzip1q_s16(a[2 * k], a[2 * k + 1]);
        b[2 * k + 1] = vzip2q_s16(a[2 * k], a[2 * k + 1]);
    }
    int64x2_t c[8];
    for (int k = 0; k < 2; k++) {
        for (int i = 0; i < 2; i++) {
            const int32x4_t x = vreinterpretq_s32_s16(b[4 * k + i]);
            const int32x4_t y = vreinterpretq_s32_s16(b[4 * k + i + 2]);
            c[4 * k + 2 * i] = vreinterpretq_s64_s32(vzip1q_s32(x, y));
            c[4 * k + 2 * i + 1] = vreinterpretq_s64_s32(vzip2q_s32(x, y));
        }
    }
    for (size_t k = 0; k < 4; k++) {
        vst1q_s16(to + 2 * k * to_stride, vreinterpretq_s16_s64(vzip1q_s64(c[k], c[k + 4])));
        vst1q_s16(to + (2 * k + 1) * to_stride, vreinterpretq_s16_s64(vzip2q_s64(c[k], c[k + 4])));
    }
}
#else
DZ_OP void DZ_FN(transpose_8x8)(const int16_t *from, size_t from_stride, int16_t *to, size_t to_stride) {
    for (size_t i = 0; i < 8; i++) {
        for (size_t k = 0; k < 8; k++) {
            to[i * to_stride + k] = from[k * from_stride + i];
        }
    }
}
#endif

/* Transposes a matrix of rows x columns values. */
DZ_OP void DZ_FN(transpose)(const int16_t *restrict from, size_t from_stride, size_t rows, size_t columns,
                            int16_t *restrict to, size_t to_stride) {
    const size_t rows_8 = rows / 8 * 8;
    const size_t columns_8 = columns / 8 * 8;
    for (size_t c = 0; c < columns_8; c += 8) {
        for (size_t r = 0; r < rows_8; r += 8) {
            DZ_FN(transpose_8x8)(from + r * from_stride + c, from_stride, to + c * to_stride + r, to_stride);
        }
    }
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = r < rows_8 ? columns_8 : 0; c < columns; c++) {
            to[c * to_stride + r] = from[r * from_stride + c];
        }
    }
}

/*
 * One row of section 5.4: decodes the residuals in slots to values, or encodes
 * the values in slots to residuals, in place, and writes the values to the
 * newest row of the history. slots holds lanes values for each position.
 * rows[l] is the history row l rows back, and rows[0] the newest. shared holds
 * the last values of the shared signal. No position has a column beyond the
 * first used of its last 16 lanes, where used is 8 or 16.
 */
DZ_OP void DZ_FN(predict_row)(const predict_plan *plan, int16_t *const rows[MAX_TAP_LAG + 1], int16_t *slots,
                              DZ_FN(signals) *shared, int encode, const size_t lanes, const size_t tap_pairs,
                              const unsigned signals, const size_t used) {
    const size_t pairs = tap_pairs + (signals > 0);
    const int16_t *weights = plan->weights;
    const int32_t *offsets = plan->offsets;
    const int16_t *mask = plan->mask;
    const int16_t *shares = plan->shares;
    const tap_source *source = plan->sources;
    const size_t stride = plan->stride;
    const unsigned shift = plan->shift;
    const DZ_FN(total) half = DZ_FN(make_total)(shift > 0 ? 1 << (shift - 1) : 0);
    const DZ_FN(total) history_half = DZ_FN(make_total)(1 << (SIGNAL_FRACTION_BITS - 1));
    const DZ_FN(signal) zero = DZ_FN(to_signal)(DZ_FN(make_total)(0), 0);
    DZ_FN(signals) earlier = *shared;
    /* The decoder holds the newest of the 8 values apart from the others, which earlier then holds. */
    DZ_FN(signal) newest = DZ_FN(newest)(earlier);
    if (!encode && signals > 0) {
        earlier = DZ_FN(drop_newest)(earlier);
        for (size_t s = 0; s < plan->period; s += 4) {
            DZ_FN(known_sums)(slots + s * lanes, shares + s * lanes, lanes, signals, plan->feedback_1 + s, shift,
                              plan->known + s, plan->signal_1 + s);
        }
    }
    for (size_t s = 0; s < plan->period; s++) {
        int16_t *target = rows[0] + s * stride + HISTORY_PADDING;
        const int16_t *feedback = plan->feedback + s * MAX_SIGNALS;
        DZ_FN(signal) signal_0 = zero;
        DZ_FN(signal) signal_1 = zero;
        DZ_FN(total) next = half;
        if (signals > 0 && !encode) {
            const DZ_FN(running) sum = DZ_FN(earlier_sum)(earlier, plan->later_history + s * SIGNAL_HISTORY,
                                                          1 << (SIGNAL_FRACTION_BITS - 1));
            signal_0 = DZ_FN(limit)(DZ_FN(add_newest)(sum, newest, plan->newest_history + s), SIGNAL_FRACTION_BITS);
            earlier = DZ_FN(push_signal)(earlier, newest);
            newest = DZ_FN(limit)(DZ_FN(add_newest)(DZ_FN(load_running)(plan->known + s), signal_0, plan->feedback_0 + s),
                                  shift);
        }
        if (signals > 0 && encode) {
            const DZ_FN(total) sum = DZ_FN(dot_signals)(earlier, plan->signal_history + s * SIGNAL_HISTORY);
            signal_0 = DZ_FN(to_signal)(DZ_FN(add_totals)(sum, history_half), SIGNAL_FRACTION_BITS);
        }
        for (size_t b = 0; b < lanes; b += 16) {
            DZ_FN(sums) sums = DZ_FN(load_sums)(offsets);
            for (size_t k = 0; k < tap_pairs; k++) {
                const DZ_FN(vec) x = DZ_FN(load)(rows[source[2 * k].lag] + source[2 * k].offset + b);
                const DZ_FN(vec) y = DZ_FN(load)(rows[source[2 * k + 1].lag] + source[2 * k + 1].offset + b);
                sums = DZ_FN(add_products)(sums, x, y, weights + 32 * k);
            }
            const DZ_FN(vec) in = DZ_FN(load)(slots + b);
            if (signals == 1) {
                const tap_source last = source[2 * tap_pairs];
                sums = DZ_FN(add_products)(sums, DZ_FN(load)(rows[last.lag] + last.offset + b),
                                           DZ_FN(repeat)(signal_0), weights + 32 * tap_pairs);
            }
            if (signals == 2 && !encode) {
                sums = DZ_FN(add_both)(sums, DZ_FN(join)(plan->signal_1 + s, signal_0), weights + 32 * tap_pairs);
            }
            if (signals == 2 && encode) {
                const DZ_FN(vec) repeated_0 = DZ_FN(repeat)(signal_0);
                if (b == 0) {
                    /* The weights of signal 1 are 0 for the columns that give it, so their residuals do not depend on it. */
                    const DZ_FN(sums) without =
                        DZ_FN(add_products)(sums, DZ_FN(repeat)(zero), repeated_0, weights + 32 * tap_pairs);
                    const DZ_FN(vec) head = DZ_FN(sub)(in, DZ_FN(predictions)(without));
                    signal_1 = DZ_FN(to_signal)(DZ_FN(add_totals)(DZ_FN(dot_4)(head, shares), half), shift);
                }
                sums = DZ_FN(add_products)(sums, DZ_FN(repeat)(signal_1), repeated_0, weights + 32 * tap_pairs);
            }
            const DZ_FN(vec) p = DZ_FN(predictions)(sums);
            const DZ_FN(vec) value = encode ? in : DZ_FN(add)(in, p);
            /* The values outside the chunk stay 0. */
            if (!encode && used == 8 && b + 16 == lanes) {
                DZ_FN(store_half)(target + b, DZ_FN(and)(value, DZ_FN(load)(mask)));
            } else {
                DZ_FN(store)(target + b, DZ_FN(and)(value, DZ_FN(load)(mask)));
            }
            const DZ_FN(vec) residual = encode ? DZ_FN(sub)(in, p) : in;
            if (encode) {
                DZ_FN(store)(slots + b, residual);
            }
            if (signals > 0 && encode) {
                /* The shares are 0 outside the chunk. */
                next = DZ_FN(add_totals)(next, DZ_FN(dot_16)(residual, DZ_FN(load)(shares)));
                shares += 16;
            }
            offsets += 16;
            mask += 16;
            weights += 32 * pairs;
        }
        if (signals > 0 && encode) {
            next = DZ_FN(add_totals)(next, DZ_FN(dot_feedback)(signal_0, signal_1, feedback));
            earlier = DZ_FN(push_signal)(earlier, DZ_FN(to_signal)(next, shift));
        }
        slots += lanes;
        source += 2 * pairs;
    }
    *shared = signals > 0 && !encode ? DZ_FN(push_signal)(earlier, newest) : earlier;
}

/*
 * predict_row with the numbers of the most common plans, 8 taps and signals in
 * all, as constants, so that the compiler unrolls the loops.
 */
DZ_OP void DZ_FN(predict_with)(const predict_plan *plan, int16_t *const rows[MAX_TAP_LAG + 1], int16_t *slots,
                               DZ_FN(signals) *shared, int encode, const size_t used) {
    if (plan->signals == 0) {
        DZ_FN(predict_row)(plan, rows, slots, shared, encode, 16, 4, 0, used);
    } else if (plan->signals == 1) {
        DZ_FN(predict_row)(plan, rows, slots, shared, encode, 16, 3, 1, used);
    } else {
        DZ_FN(predict_row)(plan, rows, slots, shared, encode, 16, 3, 2, used);
    }
}

DZ_OP void DZ_FN(predict_any_row)(const predict_plan *plan, int16_t *const rows[MAX_TAP_LAG + 1], int16_t *slots,
                                  DZ_FN(signals) *shared, int encode) {
    if (plan->lanes != 16 || plan->pairs != 4) {
        DZ_FN(predict_row)(plan, rows, slots, shared, encode, plan->lanes, plan->tap_pairs, plan->signals, 16);
#if DZ_ISA_NUMBER != DZ_ISA_AVX2
    } else if (!encode && plan->periods <= 8) {
        DZ_FN(predict_with)(plan, rows, slots, shared, encode, 8);
#endif
    } else {
        DZ_FN(predict_with)(plan, rows, slots, shared, encode, 16);
    }
}

/* Sections 5.2 and 5.3: replaces the codes of one row by their values, without the corrections of exceptions. */
DZ_OP void DZ_FN(map_row)(const value_map *map, const int16_t *restrict codes, size_t columns, int16_t *restrict out) {
    if (map->kind == DZ_VALUE_MAP_RANKS) {
        /* The compiler makes vectors of the first loop, so that only the tables are read one value at a time. */
        uint32_t index[MAP_GROUP];
        for (size_t from = 0; from < columns; from += MAP_GROUP) {
            const size_t count = columns - from < MAP_GROUP ? columns - from : MAP_GROUP;
            const uint16_t *restrict tables = map->tables + map->group_start[from / MAP_GROUP];
            const uint32_t *restrict start = map->start + from;
            const uint16_t *restrict last = map->last + from;
            const uint16_t *restrict middle = map->middle + from;
            const int16_t *restrict in = codes + from;
            int16_t *restrict to = out + from;
            for (size_t j = 0; j < count; j++) {
                const uint16_t i = (uint16_t)((uint16_t)in[j] + middle[j]);
                index[j] = (uint32_t)(i < last[j] ? i : last[j]) + start[j];
            }
            size_t j = 0;
            for (; j + 4 <= count; j += 4) {
                to[j] = (int16_t)tables[index[j]];
                to[j + 1] = (int16_t)tables[index[j + 1]];
                to[j + 2] = (int16_t)tables[index[j + 2]];
                to[j + 3] = (int16_t)tables[index[j + 3]];
            }
            for (; j < count; j++) {
                to[j] = (int16_t)tables[index[j]];
            }
        }
    } else {
        const int16_t *restrict g = map->g;
        const int32_t *restrict d = map->d;
        const int32_t *restrict b = map->b;
        const int32_t *restrict e = map->e;
        /* Two loops, so that the first has only 16-bit values, of which a vector holds twice as many. */
        for (size_t from = 0; from < columns; from += MAP_GROUP) {
            const size_t end = columns - from < MAP_GROUP ? columns : from + MAP_GROUP;
            for (size_t j = from; j < end; j++) {
                out[j] = (int16_t)(uint16_t)((unsigned)(uint16_t)codes[j] * (uint16_t)g[j]);
            }
            for (size_t j = from; j < end; j++) {
                const int32_t k = codes[j];
                /* e XOR the sign of k is e or -e - 1. */
                const uint32_t sign = 0u - (uint32_t)(k < 0);
                const uint32_t u = (uint32_t)k * (uint32_t)d[j] + (uint32_t)b[j] + ((uint32_t)e[j] ^ sign);
                out[j] = (int16_t)(uint16_t)((uint16_t)out[j] + (uint32_t)shift_right_i32(u, STEP_FRACTION_BITS));
            }
        }
    }
}

/* The same for rows of few columns, by a map that repeats the columns, so that each of its rows is several of the rows. */
DZ_OP void DZ_FN(map_short_rows)(const value_map *map, int16_t *rows, size_t count, size_t columns) {
    uint64_t group_start = 0;
    uint32_t start[MAP_GROUP];
    uint16_t last[MAP_GROUP], middle[MAP_GROUP];
    int16_t g[MAP_GROUP];
    int32_t d[MAP_GROUP], b[MAP_GROUP], e[MAP_GROUP];
    const size_t width = MAP_GROUP / columns * columns;
    value_map wide = *map;
    if (map->kind == DZ_VALUE_MAP_RANKS) {
        group_start = map->group_start[0];
        for (size_t i = 0; i < width; i++) {
            start[i] = map->start[i % columns];
            last[i] = map->last[i % columns];
            middle[i] = map->middle[i % columns];
        }
        wide.group_start = &group_start;
        wide.start = start;
        wide.last = last;
        wide.middle = middle;
    } else {
        for (size_t i = 0; i < width; i++) {
            g[i] = map->g[i % columns];
            d[i] = map->d[i % columns];
            b[i] = map->b[i % columns];
            e[i] = map->e[i % columns];
        }
        wide.g = g;
        wide.d = d;
        wide.b = b;
        wide.e = e;
    }
    const size_t values = count * columns;
    for (size_t at = 0; at < values; at += width) {
        const size_t used = values - at < width ? values - at : width;
        int16_t out[MAP_GROUP];
        DZ_FN(map_row)(&wide, rows + at, used, out);
        memcpy(rows + at, out, used * sizeof(int16_t));
    }
}

/* The same for rows that follow each other, in place. work has room for one of them. */
DZ_TARGET static void DZ_FN(map_rows)(const value_map *map, int16_t *rows, size_t count, size_t columns, int16_t *work) {
    if (columns <= MAP_GROUP / 2) {
        DZ_FN(map_short_rows)(map, rows, count, columns);
        return;
    }
    for (size_t r = 0; r < count; r++) {
        DZ_FN(map_row)(map, rows + r * columns, columns, work);
        memcpy(rows + r * columns, work, columns * sizeof(int16_t));
    }
}

/*
 * The inverse of mode 2 and of the value map, if map is not NULL, for rows
 * first to last - 1 of a tile, which are written to out. The rows before first
 * are decoded into the history alone. inverted holds the bits that are inverted
 * in the values: the highest for uint16, and none for int16.
 */
DZ_TARGET static void DZ_FN(decode_predicted)(const predict_plan *plan, const value_map *map, const uint8_t *restrict low,
                                              const uint8_t *restrict high, size_t first, size_t last, int16_t *out,
                                              uint16_t inverted, tile_hash *hash) {
    const size_t columns = plan->columns;
    const uint8_t *hashed = (const uint8_t *)out;
    int16_t *in = plan->row_in + plan->first;
    int16_t *row = plan->row_out + plan->first;
    start_history(plan);
    DZ_FN(signals) shared = DZ_FN(no_signals)();
    for (size_t r = 0; r < last; r++) {
        for (size_t j = 0; j < columns; j++) {
            const uint32_t z = (uint32_t)low[r * columns + j] | (uint32_t)high[r * columns + j] << 8;
            in[j] = (int16_t)(uint16_t)((z >> 1) ^ (0u - (z & 1u)));
        }
        int16_t *rows[MAX_TAP_LAG + 1];
        history_rows(plan, r, rows);
        DZ_FN(transpose)(plan->row_in, plan->period, plan->used_lanes, plan->period, plan->slots, plan->lanes);
        DZ_FN(predict_any_row)(plan, rows, plan->slots, &shared, 0);
        if (r < first) {
            continue;
        }
        DZ_FN(transpose)(rows[0] + HISTORY_PADDING, plan->stride, plan->period, plan->used_lanes, plan->row_out,
                         plan->period);
        int16_t *target = out + (r - first) * columns;
        if (map == NULL) {
            memcpy(target, row, columns * sizeof(int16_t));
        } else {
            DZ_FN(map_row)(map, row, columns, target);
        }
        if (inverted != 0) {
            for (size_t j = 0; j < columns; j++) {
                target[j] = (int16_t)(uint16_t)((uint16_t)target[j] ^ inverted);
            }
        }
        if (hash != NULL) {
            hash_rows(hash, &hashed, target + columns, r + 1 == last);
        }
    }
}

/* Mode 2 and step 3 of section 5 on a tile of codes or values x, whose zigzagged residuals go to the two byte planes. */
DZ_TARGET static void DZ_FN(encode_predicted)(const predict_plan *plan, const int16_t *x, size_t count,
                                              uint8_t *restrict low, uint8_t *restrict high) {
    const size_t columns = plan->columns;
    const int16_t *residuals = plan->row_out + plan->first;
    start_history(plan);
    DZ_FN(signals) shared = DZ_FN(no_signals)();
    for (size_t r = 0; r < count; r++) {
        memcpy(plan->row_in + plan->first, x + r * columns, columns * sizeof(int16_t));
        int16_t *rows[MAX_TAP_LAG + 1];
        history_rows(plan, r, rows);
        DZ_FN(transpose)(plan->row_in, plan->period, plan->used_lanes, plan->period, plan->slots, plan->lanes);
        DZ_FN(predict_any_row)(plan, rows, plan->slots, &shared, 1);
        DZ_FN(transpose)(plan->slots, plan->lanes, plan->period, plan->used_lanes, plan->row_out, plan->period);
        for (size_t j = 0; j < columns; j++) {
            const uint16_t y = (uint16_t)residuals[j];
            low[r * columns + j] = (uint8_t)((unsigned)(y << 1) ^ (0u - (unsigned)(y >> 15)));
        }
        for (size_t j = 0; j < columns; j++) {
            const uint16_t y = (uint16_t)residuals[j];
            high[r * columns + j] = (uint8_t)(((unsigned)(y << 1) ^ (0u - (unsigned)(y >> 15))) >> 8);
        }
    }
}

/*
 * For fit.h: the sums of the products of STRIP_COLUMNS columns with those a
 * distance away, which are written to sums. a and b are in the layout of
 * add_covariances, and pairs is the number of pairs of rows. The values are at
 * most 2^14 - 1 in magnitude, so that the sums of 8 products fit in 32 bits.
 */
#if DZ_ISA_NUMBER == DZ_ISA_AVX2
DZ_OP void add_strip_avx2(const int16_t *a, const int16_t *b, size_t pairs, float *sums) {
    __m256 total[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
    for (size_t p = 0; p < pairs; p += 4) {
        __m256i part[2] = {_mm256_setzero_si256(), _mm256_setzero_si256()};
        const size_t end = p + 4 < pairs ? p + 4 : pairs;
        for (size_t q = p; q < end; q++) {
            const size_t at = q * 2 * PACKED_LINE;
            part[0] = _mm256_add_epi32(part[0], _mm256_madd_epi16(load_avx2(a + at), load_avx2(b + at)));
            part[1] = _mm256_add_epi32(part[1], _mm256_madd_epi16(load_avx2(a + at + 16), load_avx2(b + at + 16)));
        }
        total[0] = _mm256_add_ps(total[0], _mm256_cvtepi32_ps(part[0]));
        total[1] = _mm256_add_ps(total[1], _mm256_cvtepi32_ps(part[1]));
    }
    _mm256_storeu_ps(sums, total[0]);
    _mm256_storeu_ps(sums + 8, total[1]);
}
#elif DZ_ISA_NUMBER == DZ_ISA_SSE2
DZ_OP void add_strip_sse2(const int16_t *a, const int16_t *b, size_t pairs, float *sums) {
    __m128 total[4] = {_mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps()};
    for (size_t p = 0; p < pairs; p += 4) {
        __m128i part[4] = {_mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128()};
        const size_t end = p + 4 < pairs ? p + 4 : pairs;
        for (size_t q = p; q < end; q++) {
            const size_t at = q * 2 * PACKED_LINE;
            for (int i = 0; i < 4; i++) {
                part[i] = _mm_add_epi32(part[i], _mm_madd_epi16(load_half_sse2(a + at + 8 * i), load_half_sse2(b + at + 8 * i)));
            }
        }
        for (int i = 0; i < 4; i++) {
            total[i] = _mm_add_ps(total[i], _mm_cvtepi32_ps(part[i]));
        }
    }
    for (int i = 0; i < 4; i++) {
        _mm_storeu_ps(sums + 4 * i, total[i]);
    }
}
#elif DZ_ISA_NUMBER == DZ_ISA_NEON
DZ_OP void add_strip_neon(const int16_t *a, const int16_t *b, size_t pairs, float *sums) {
    float32x4_t total[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
    for (size_t p = 0; p < pairs; p += 4) {
        /* The products of the two rows of a pair stay apart, side by side, until the end. */
        int32x4_t low[4] = {vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0)};
        int32x4_t high[4] = {vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0)};
        const size_t end = p + 4 < pairs ? p + 4 : pairs;
        for (size_t q = p; q < end; q++) {
            const size_t at = q * 2 * PACKED_LINE;
            for (int i = 0; i < 4; i++) {
                const int16x8_t x = vld1q_s16(a + at + 8 * i);
                const int16x8_t y = vld1q_s16(b + at + 8 * i);
                low[i] = vmlal_s16(low[i], vget_low_s16(x), vget_low_s16(y));
                high[i] = vmlal_high_s16(high[i], x, y);
            }
        }
        for (int i = 0; i < 4; i++) {
            total[i] = vaddq_f32(total[i], vcvtq_f32_s32(vpaddq_s32(low[i], high[i])));
        }
    }
    for (int i = 0; i < 4; i++) {
        vst1q_f32(sums + 4 * i, total[i]);
    }
}
#else
DZ_OP void add_strip_plain(const int16_t *a, const int16_t *b, size_t pairs, float *sums) {
    memset(sums, 0, STRIP_COLUMNS * sizeof(float));
    for (size_t p = 0; p < pairs; p++) {
        const size_t at = p * 2 * PACKED_LINE;
        for (size_t i = 0; i < STRIP_COLUMNS; i++) {
            sums[i] += (float)(a[at + 2 * i] * b[at + 2 * i] + a[at + 2 * i + 1] * b[at + 2 * i + 1]);
        }
    }
}
#endif

/*
 * For fit.h: adds the products of the values of every two columns up to
 * COVARIANCE_DISTANCE apart, the second at each of FIT_LAGS lags, to the sums
 * for each lag, distance and first column. The first row of values is
 * FIT_LAGS rows before the first of the rows that are summed. A row holds zeros
 * on both sides of its columns, and has line values.
 */
DZ_TARGET static void DZ_FN(add_covariances)(const int16_t *values, size_t line, size_t rows, size_t columns,
                                             float *restrict sums) {
    /* A tile fits in the cache. The values of rows r and r + 1 are interleaved in line r. */
    int16_t packed[(TILE_ROWS + MAX_TAP_LAG) * PACKED_LINE];
    for (size_t first = 0; first < rows; first += TILE_ROWS) {
        const size_t count = rows - first < TILE_ROWS ? rows - first : TILE_ROWS;
        for (size_t j = 0; j < columns; j += TILE_COLUMNS) {
            const size_t width = columns - j < TILE_COLUMNS ? columns - j : TILE_COLUMNS;
            const size_t used = width + 2 * COVARIANCE_DISTANCE;
            for (size_t r = 0; r < count + MAX_TAP_LAG; r++) {
                const int16_t *a = values + (first + r + FIT_LAGS - MAX_TAP_LAG) * line + j - COVARIANCE_DISTANCE;
                int16_t *restrict out = packed + r * PACKED_LINE;
                /* The row after the last counts as zeros. */
                const int16_t *next = r + 1 < count + MAX_TAP_LAG ? a + line : NULL;
                for (size_t i = 0; i < used; i++) {
                    out[2 * i] = a[i];
                    out[2 * i + 1] = next != NULL ? next[i] : 0;
                }
                memset(out + 2 * used, 0, (PACKED_LINE - 2 * used) * sizeof(int16_t));
            }
            for (size_t l = 0; l < FIT_LAGS; l++) {
                for (size_t d = 0; d < COVARIANCE_WIDTH; d++) {
                    float *line_sums = sums + (l * COVARIANCE_WIDTH + d) * columns + j;
                    for (size_t i = 0; i < width; i += STRIP_COLUMNS) {
                        float strip[STRIP_COLUMNS];
                        const int16_t *a = packed + MAX_TAP_LAG * PACKED_LINE + 2 * (COVARIANCE_DISTANCE + i);
                        const int16_t *b = packed + (MAX_TAP_LAG - l) * PACKED_LINE + 2 * (d + i);
                        DZ_FN(add_strip)(a, b, (count + 1) / 2, strip);
                        for (size_t c = 0; c < STRIP_COLUMNS && i + c < width; c++) {
                            line_sums[i + c] += strip[c];
                        }
                    }
                }
            }
        }
    }
}

/* The sum of a[i] b[i] in 4 vectors, and y[i] += a x[i], for fit.h. */
#if DZ_ISA_NUMBER == DZ_ISA_AVX2
#define DZ_FLOATS 8
typedef __m256 DZ_FN(floats);
DZ_OP __m256 no_floats_avx2(void) { return _mm256_setzero_ps(); }
DZ_OP __m256 add_float_product_avx2(__m256 s, const float *a, const float *b) {
    return _mm256_add_ps(s, _mm256_mul_ps(_mm256_loadu_ps(a), _mm256_loadu_ps(b)));
}
DZ_OP __m256 add_floats_avx2(__m256 a, __m256 b) { return _mm256_add_ps(a, b); }
DZ_OP float sum_floats_avx2(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
}
#elif DZ_ISA_NUMBER == DZ_ISA_SSE2
#define DZ_FLOATS 4
typedef __m128 DZ_FN(floats);
DZ_OP __m128 no_floats_sse2(void) { return _mm_setzero_ps(); }
DZ_OP __m128 add_float_product_sse2(__m128 s, const float *a, const float *b) {
    return _mm_add_ps(s, _mm_mul_ps(_mm_loadu_ps(a), _mm_loadu_ps(b)));
}
DZ_OP __m128 add_floats_sse2(__m128 a, __m128 b) { return _mm_add_ps(a, b); }
DZ_OP float sum_floats_sse2(__m128 s) {
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
}
#elif DZ_ISA_NUMBER == DZ_ISA_NEON
#define DZ_FLOATS 4
typedef float32x4_t DZ_FN(floats);
DZ_OP float32x4_t no_floats_neon(void) { return vdupq_n_f32(0); }
DZ_OP float32x4_t add_float_product_neon(float32x4_t s, const float *a, const float *b) {
    return vfmaq_f32(s, vld1q_f32(a), vld1q_f32(b));
}
DZ_OP float32x4_t add_floats_neon(float32x4_t a, float32x4_t b) { return vaddq_f32(a, b); }
DZ_OP float sum_floats_neon(float32x4_t v) { return vaddvq_f32(v); }
#else
#define DZ_FLOATS 1
typedef float DZ_FN(floats);
DZ_OP float no_floats_plain(void) { return 0; }
DZ_OP float add_float_product_plain(float s, const float *a, const float *b) { return s + *a * *b; }
DZ_OP float add_floats_plain(float a, float b) { return a + b; }
DZ_OP float sum_floats_plain(float v) { return v; }
#endif

DZ_TARGET static float DZ_FN(dot_floats)(const float *restrict a, const float *restrict b, size_t n) {
    DZ_FN(floats) s0 = DZ_FN(no_floats)(), s1 = s0, s2 = s0, s3 = s0;
    const size_t whole = n / (4 * DZ_FLOATS);
    for (size_t k = 0; k < whole; k++) {
        const float *x = a + k * 4 * DZ_FLOATS;
        const float *y = b + k * 4 * DZ_FLOATS;
        s0 = DZ_FN(add_float_product)(s0, x, y);
        s1 = DZ_FN(add_float_product)(s1, x + DZ_FLOATS, y + DZ_FLOATS);
        s2 = DZ_FN(add_float_product)(s2, x + 2 * DZ_FLOATS, y + 2 * DZ_FLOATS);
        s3 = DZ_FN(add_float_product)(s3, x + 3 * DZ_FLOATS, y + 3 * DZ_FLOATS);
    }
    float sum = DZ_FN(sum_floats)(DZ_FN(add_floats)(DZ_FN(add_floats)(s0, s1), DZ_FN(add_floats)(s2, s3)));
    for (size_t k = 0; k < n % (4 * DZ_FLOATS); k++) {
        sum += a[whole * 4 * DZ_FLOATS + k] * b[whole * 4 * DZ_FLOATS + k];
    }
    return sum;
}

DZ_TARGET static void DZ_FN(add_scaled_floats)(float *restrict y, const float *restrict x, float a, size_t n) {
    for (size_t i = 0; i < n; i++) {
        y[i] += a * x[i];
    }
}

#undef DZ_FLOATS
#undef DZ_OP
#undef DZ_TARGET
#undef DZ_FN
#undef DZ_CAT
#undef DZ_CAT_
