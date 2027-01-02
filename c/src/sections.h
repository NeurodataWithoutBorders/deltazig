/*
 * The value maps and the prediction of SPEC.md sections 5.2 to 5.4: the
 * contents of the two sections of a chunk, and their use on the rows of a
 * tile. deltazig.c includes this file once.
 */

#define MAX_SLOT_PERIOD 256u
#define MAX_TAPS 16u
#define MAX_TAP_DISTANCE 16
#define MAX_TAP_LAG 4
#define WEIGHT_FRACTION_BITS 10
#define MAX_SIGNALS 2u
#define MAX_SIGNAL_SHIFT 14u
#define SIGNAL_HISTORY 8 /* the earlier values of the shared signal from which the next one is predicted */
#define SIGNAL_FRACTION_BITS 14
#define SECTION_LIMIT_FLOOR 65536 /* the content that a step map or a predictor may have in a chunk of any size */
#define HEAD_PERIODS 4 /* the periods whose columns give signal 1 */
#define STEP_FRACTION_BITS 20

/* The covariances from which fit.h fits a predictor: of columns up to COVARIANCE_DISTANCE apart, at FIT_LAGS lags. */
#define FIT_LAGS (MAX_TAP_LAG + 1)
#define COVARIANCE_DISTANCE 16
#define COVARIANCE_WIDTH (2 * COVARIANCE_DISTANCE + 1)
#define TILE_ROWS 128
#define TILE_COLUMNS 32
#define STRIP_COLUMNS 16
#define PACKED_LINE (2 * (TILE_COLUMNS + 2 * COVARIANCE_DISTANCE))

/* v >> bits of section 2, for a 32-bit value read as signed. */
static inline int32_t shift_right_i32(uint32_t v, unsigned bits) {
    const uint32_t sign = 0u - (v >> 31);
    return (int32_t)((v >> bits) | (sign & ~(UINT32_MAX >> bits)));
}

/* The columns whose ranks are replaced together, whose tables have at most 2^22 entries. */
#define MAP_GROUP 64

/* A value map whose content has been checked. The arrays have an entry for each column, but for tables. */
typedef struct value_map {
    int kind;
    /*
     * Ranks: the tables of all columns, where those of each group of MAP_GROUP
     * columns start, and where the table of a column starts in its group. Then
     * the index of the last entry of a column, and half of its size, rounded
     * down.
     */
    const uint16_t *tables;
    uint64_t *group_start;
    uint32_t *start;
    uint16_t *last;
    uint16_t *middle;
    /* The step: g, d, b and e of section 5.3, and the fields of the exceptions, in byte planes. */
    int32_t *d, *b, *e;
    int16_t *g; /* modulo 2^16 */
    uint64_t exceptions;
    const uint8_t *positions;
    const uint8_t *corrections;
} value_map;

/* The content of a predictor section that has been checked. */
typedef struct predictor {
    unsigned period, width, first, taps, signals, shift;
    const uint8_t *pairs;   /* the bytes of the taps */
    const uint8_t *weights; /* and of the other fields, in byte planes */
    const uint8_t *offsets;
    const uint8_t *means;
    const uint8_t *shares;  /* U, V and Z, if there are signals */
    const uint8_t *history;
    const uint8_t *feedback;
} predictor;

/*
 * The history holds, for each of its rows and each position in the slot
 * period, the values of the columns at that position, side by side, with 0
 * before the first and after the last. A tap reads the position of its source
 * modulo the period, moved by the number of periods between the two, which is
 * at most 16 because S >= 1 and |delta| <= 16.
 */
#define HISTORY_ROWS (MAX_TAP_LAG + 1)
#define HISTORY_PADDING 16

typedef struct tap_source {
    size_t offset; /* of the source of lane 0, from the start of a row of the history */
    size_t lag;
} tap_source;

/* A predictor laid out for the kernels, whose arrays lie in one buffer. */
typedef struct predict_plan {
    size_t columns;
    size_t period;
    size_t first;
    size_t periods;    /* the number of slot periods, which is the most columns of a position */
    size_t lanes;      /* the values stored for each position: periods rounded up to 16 */
    size_t used_lanes; /* the same, rounded up to 8 */
    size_t stride;     /* the values from one position to the next in the history */
    size_t pairs;      /* of the taps and the signals: see fill_plan */
    size_t tap_pairs;  /* the pairs of two taps, which come first */
    unsigned signals;  /* Ks and H */
    unsigned shift;
    int16_t *shares;   /* U for each cell */
    int16_t *signal_history;  /* V, SIGNAL_HISTORY values for each position */
    int16_t *feedback; /* Z, MAX_SIGNALS values for each position */
    /* The same for the decoder: V without its first weight, and 0 in the last place, and the others as unsigned 16 bits. */
    int16_t *later_history;
    int32_t *newest_history;
    int32_t *feedback_0;
    int32_t *feedback_1;
    int32_t *known; /* what known_sums writes for each position of a row */
    int32_t *signal_1;
    int16_t *weights;
    int32_t *offsets;
    int16_t *mask;     /* -1 for each lane that is a column of the chunk, and 0 for the others */
    int16_t *means;    /* a row of the history that holds the means */
    int16_t *history;
    tap_source *sources;
    int16_t *slots;
    int16_t *row_in; /* a row whose first value is at position 0, with zeros around the columns of the chunk */
    int16_t *row_out;
} predict_plan;

/* Sets rows[l] to the row of the history that is l rows before row r of the tile. */
static inline void history_rows(const predict_plan *plan, size_t r, int16_t *rows[MAX_TAP_LAG + 1]) {
    for (size_t l = 0; l < HISTORY_ROWS; l++) {
        rows[l] = plan->history + (r + HISTORY_ROWS - l) % HISTORY_ROWS * plan->period * plan->stride;
    }
}

static inline void start_history(const predict_plan *plan) {
    const size_t row = plan->period * plan->stride;
    for (size_t l = 0; l < HISTORY_ROWS; l++) {
        memcpy(plan->history + l * row, plan->means, row * sizeof(int16_t));
    }
}

/*
 * The instruction sets of the kernels. DZ_NO_SIMD leaves only the kernel in
 * plain C, and DZ_NO_AVX2 leaves out AVX2, so that the tests can run the
 * others on a processor that has it.
 */
#define DZ_ISA_PLAIN 0
#define DZ_ISA_SSE2 1
#define DZ_ISA_AVX2 2
#define DZ_ISA_NEON 3

#if defined(__GNUC__)
#define DZ_ALWAYS_INLINE inline __attribute__((always_inline))
#define DZ_NO_INLINE __attribute__((noinline))
#else
#define DZ_ALWAYS_INLINE inline
#define DZ_NO_INLINE
#endif

#if !defined(DZ_NO_SIMD) && defined(__GNUC__) && defined(__SSE2__)
#define DZ_HAS_SSE2
#include <emmintrin.h>
#if !defined(DZ_NO_AVX2)
#define DZ_HAS_AVX2
#include <immintrin.h>
#endif
#elif !defined(DZ_NO_SIMD) && defined(__aarch64__)
#define DZ_HAS_NEON
#include <arm_neon.h>
#endif

#if defined(DZ_HAS_AVX2)
#define DZ_ISA avx2
#define DZ_ISA_NUMBER DZ_ISA_AVX2
#include "predict_kernel.h"
#undef DZ_ISA
#undef DZ_ISA_NUMBER
#endif

/* The kernel for every processor that the library is built for. */
#if defined(DZ_HAS_SSE2)
#define DZ_ISA sse2
#define DZ_ISA_NUMBER DZ_ISA_SSE2
#elif defined(DZ_HAS_NEON)
#define DZ_ISA neon
#define DZ_ISA_NUMBER DZ_ISA_NEON
#else
#define DZ_ISA plain
#define DZ_ISA_NUMBER DZ_ISA_PLAIN
#endif
#include "predict_kernel.h"
#define DZ_BASE_CAT_(name, isa) name##_##isa
#define DZ_BASE_CAT(name, isa) DZ_BASE_CAT_(name, isa)
#define DZ_BASE(name) DZ_BASE_CAT(name, DZ_ISA)

#if defined(DZ_HAS_AVX2)
static int use_avx2(void) {
    return __builtin_cpu_supports("avx2") != 0;
}
#endif

/* Calls a function of the kernels for the processor that the library runs on. */
#if defined(DZ_HAS_AVX2)
#define DZ_DISPATCH(name, ...) (use_avx2() ? name##_avx2(__VA_ARGS__) : DZ_BASE(name)(__VA_ARGS__))
#else
#define DZ_DISPATCH(name, ...) DZ_BASE(name)(__VA_ARGS__)
#endif

static uint16_t read_u16(const uint8_t *p) {
    return (uint16_t)(p[0] | p[1] << 8);
}

/* Entry i of a field of n entries of size bytes in byte planes (section 6.1). */
static uint64_t read_planes(const uint8_t *p, size_t n, size_t size, size_t i) {
    uint64_t v = 0;
    for (size_t k = 0; k < size; k++) {
        v |= (uint64_t)p[k * n + i] << (8 * k);
    }
    return v;
}

static void write_planes(uint8_t *p, size_t n, size_t size, size_t i, uint64_t v) {
    for (size_t k = 0; k < size; k++) {
        p[k * n + i] = (uint8_t)(v >> (8 * k));
    }
}

static int32_t read_i32_planes(const uint8_t *p, size_t n, size_t i) {
    return (int32_t)(uint32_t)read_planes(p, n, 4, i);
}

static int16_t read_i16_planes(const uint8_t *p, size_t n, size_t i) {
    return (int16_t)(uint16_t)read_planes(p, n, 2, i);
}

/*
 * The most bytes that a step map or a predictor may take in a chunk of int16
 * values (sections 5.3 and 5.4), so that a short chunk cannot make a decoder
 * use much more memory than its values take. rows * columns * 2 fits in 64 bits.
 */
static uint64_t section_limit(uint64_t rows, uint64_t columns) {
    const uint64_t decoded_size = rows * columns * 2;
    return decoded_size > SECTION_LIMIT_FLOOR ? decoded_size : SECTION_LIMIT_FLOOR;
}

/* The largest content of a value map section that meets the limits of sections 5.2 and 5.3. rows * columns * 2 fits in 64 bits. */
static uint64_t largest_map_content(int kind, uint64_t rows, uint64_t columns) {
    if (kind == DZ_VALUE_MAP_RANKS) {
        return 2 * columns + 2 * columns * min_u64(rows, 65536);
    }
    return section_limit(rows, columns);
}

/* The bytes that parse_map needs for its arrays, for a content of size bytes, or 0 if they exceed 2^64 - 1. */
static uint64_t map_arrays_size(int kind, uint64_t size, uint64_t columns) {
    return kind == DZ_VALUE_MAP_RANKS ? 8 * ((columns + MAP_GROUP - 1) / MAP_GROUP) + 8 * columns + size : 14 * columns;
}

/* Section 7, condition 11: checks the content of a value map section and fills map, whose arrays go to arrays (aligned to 8 bytes). */
static int parse_map(int kind, const uint8_t *content, size_t size, uint64_t rows, size_t columns, uint8_t *arrays,
                     value_map *map) {
    memset(map, 0, sizeof(*map));
    map->kind = kind;
    if (kind == DZ_VALUE_MAP_RANKS) {
        if (size < 2 * columns) {
            return DZ_ERROR_SECTION;
        }
        map->group_start = (uint64_t *)(void *)arrays;
        map->start = (uint32_t *)(void *)(map->group_start + (columns + MAP_GROUP - 1) / MAP_GROUP);
        map->last = (uint16_t *)(void *)(map->start + columns);
        map->middle = map->last + columns;
        uint64_t entries = 0;
        for (size_t j = 0; j < columns; j++) {
            if (j % MAP_GROUP == 0) {
                map->group_start[j / MAP_GROUP] = entries;
            }
            map->start[j] = (uint32_t)(entries - map->group_start[j / MAP_GROUP]);
            map->last[j] = read_u16(content + 2 * j);
            map->middle[j] = (uint16_t)((map->last[j] + 1u) / 2);
            if (map->last[j] >= rows) {
                return DZ_ERROR_SECTION;
            }
            entries += map->last[j] + UINT64_C(1);
        }
        if ((size - 2 * columns) % 2 != 0 || (size - 2 * columns) / 2 != entries) {
            return DZ_ERROR_SECTION;
        }
        const uint8_t *in = content + 2 * columns;
        uint16_t *out = map->middle + columns;
        map->tables = out;
        for (size_t j = 0; j < columns; j++) {
            uint16_t value = 0;
            for (size_t i = 0; i <= map->last[j]; i++) {
                value = (uint16_t)(value + read_u16(in));
                in += 2;
                *out++ = value;
            }
        }
        return DZ_OK;
    }
    if (size < 12 * columns + 8) {
        return DZ_ERROR_SECTION;
    }
    map->d = (int32_t *)(void *)arrays;
    map->b = map->d + columns;
    map->e = map->b + columns;
    map->g = (int16_t *)(void *)(map->e + columns);
    for (size_t j = 0; j < columns; j++) {
        const int64_t a = read_i32_planes(content, columns, j);
        const int64_t half = INT64_C(1) << (STEP_FRACTION_BITS - 1);
        /* a + 2^19 is made positive before the division, so that it rounds down. */
        const int64_t g = (a + half + (INT64_C(1) << 32)) / (2 * half) - (INT64_C(1) << 32) / (2 * half);
        map->g[j] = (int16_t)(uint16_t)(uint64_t)g;
        map->d[j] = (int32_t)(a - g * 2 * half);
        map->b[j] = read_i32_planes(content + 4 * columns, columns, j);
        map->e[j] = read_i32_planes(content + 8 * columns, columns, j);
    }
    const uint8_t *rest = content + 12 * columns;
    const size_t rest_size = size - 12 * columns - 8;
    map->exceptions = read_le(rest, 8);
    if (rest_size % 9 != 0 || rest_size / 9 != map->exceptions) {
        return DZ_ERROR_SECTION;
    }
    const size_t count = (size_t)map->exceptions;
    map->positions = rest + 8;
    map->corrections = map->positions + 8 * count;
    uint64_t next = 0; /* the lowest position that the next exception may have */
    for (size_t i = 0; i < count; i++) {
        const uint64_t position = read_planes(map->positions, count, 8, i);
        if (position < next || position >= rows * columns) {
            return DZ_ERROR_SECTION;
        }
        next = position + 1;
    }
    return DZ_OK;
}

static size_t slot_of(const predictor *p, size_t column) {
    return (column % p->period + p->first) % p->period / p->width;
}

/* Section 7, condition 11: checks the content of a predictor section and fills p, whose fields point into the content. */
static int parse_predictor(const uint8_t *content, size_t size, size_t columns, predictor *p) {
    if (size < 12) {
        return DZ_ERROR_SECTION;
    }
    p->period = read_u16(content);
    p->width = read_u16(content + 2);
    p->first = read_u16(content + 4);
    p->taps = read_u16(content + 6);
    p->signals = read_u16(content + 8);
    p->shift = read_u16(content + 10);
    if (p->period == 0 || p->period > MAX_SLOT_PERIOD || p->period > columns || p->width == 0 || p->period % p->width != 0 ||
        p->first >= p->period || p->taps == 0 || p->taps > MAX_TAPS || p->signals > MAX_SIGNALS ||
        p->shift > (p->signals > 0 ? MAX_SIGNAL_SHIFT : 0)) {
        return DZ_ERROR_SECTION;
    }
    const size_t pairs = p->period / p->width * p->taps;
    const size_t weights = p->taps + p->signals;
    const uint64_t signal_fields =
        p->signals > 0 ? 2 * (uint64_t)columns + 2 * p->period * (SIGNAL_HISTORY + p->signals) : 0;
    if (size != 12 + 2 * (uint64_t)pairs + 2 * (uint64_t)weights * columns + 6 * (uint64_t)columns + signal_fields) {
        return DZ_ERROR_SECTION;
    }
    p->pairs = content + 12;
    p->weights = p->pairs + 2 * pairs;
    p->offsets = p->weights + 2 * weights * columns;
    p->means = p->offsets + 4 * columns;
    p->shares = p->means + 2 * columns;
    p->history = p->shares + (p->signals > 0 ? 2 * columns : 0);
    p->feedback = p->history + (p->signals > 0 ? 2 * SIGNAL_HISTORY * p->period : 0);
    for (size_t i = 0; i < pairs; i++) {
        const int delta = (int8_t)p->pairs[2 * i];
        if (delta < -MAX_TAP_DISTANCE || delta > MAX_TAP_DISTANCE || p->pairs[2 * i + 1] > MAX_TAP_LAG) {
            return DZ_ERROR_SECTION;
        }
    }
    for (size_t j = 0; j < columns; j++) {
        const size_t slot = slot_of(p, j);
        for (size_t k = 0; k < p->taps; k++) {
            const uint8_t *tap = p->pairs + 2 * (slot * p->taps + k);
            const int64_t source = (int64_t)j + (int8_t)tap[0];
            if (tap[1] == 0 && source >= 0 && source < (int64_t)columns && slot_of(p, (size_t)source) >= slot) {
                return DZ_ERROR_SECTION;
            }
        }
    }
    if (p->signals == 2) {
        for (size_t j = 0; j < columns && j + p->first < HEAD_PERIODS * (size_t)p->period; j++) {
            if (read_i16_planes(p->weights, weights * columns, (p->taps + 1) * columns + j) != 0) {
                return DZ_ERROR_SECTION;
            }
        }
    }
    return DZ_OK;
}

/* The period rounded up to a multiple of 4, because known_sums takes 4 positions. The positions added hold zeros. */
static inline uint64_t position_groups(uint64_t period) { return (period + 3) / 4 * 4; }

/* Sets the sizes of a plan for a predictor, and returns the size of its buffer. columns is at most 2^27. */
static uint64_t measure_plan(const predictor *p, size_t columns, predict_plan *plan) {
    memset(plan, 0, sizeof(*plan));
    const uint64_t periods = ((uint64_t)columns + p->first + p->period - 1) / p->period;
    const uint64_t lanes = (periods + 15) / 16 * 16;
    const uint64_t cells = position_groups(p->period) * lanes;
    const uint64_t row = p->period * (lanes + 2 * HISTORY_PADDING);
    plan->columns = columns;
    plan->period = p->period;
    plan->first = p->first;
    plan->signals = p->signals;
    plan->shift = p->shift;
    /* A single signal shares a pair with the last tap, and two signals have a pair of their own. */
    plan->tap_pairs = p->signals == 1 ? p->taps / 2 : (p->taps + 1) / 2;
    plan->pairs = plan->tap_pairs + (p->signals > 0);
    plan->periods = (size_t)periods;
    plan->lanes = (size_t)lanes;
    plan->used_lanes = (size_t)((periods + 7) / 8 * 8);
    plan->stride = (size_t)(lanes + 2 * HISTORY_PADDING);
    return align_up(plan->pairs * 2 * cells * 2) + align_up(cells * 4) + 5 * align_up(cells * 2) +
           (1 + HISTORY_ROWS) * align_up(row * 2) + align_up(p->period * plan->pairs * 2 * sizeof(tap_source)) +
           align_up(p->period * (2 * SIGNAL_HISTORY + MAX_SIGNALS) * sizeof(int16_t)) +
           5 * align_up(position_groups(p->period) * sizeof(int32_t));
}

/* Lays out a predictor in arrays, of the size that measure_plan returned, which starts at a multiple of 8 bytes. */
static void fill_plan(const predictor *p, uint8_t *arrays, size_t arrays_size, predict_plan *plan) {
    const size_t groups = (size_t)position_groups(plan->period);
    const size_t cells = groups * plan->lanes;
    const size_t row = plan->period * plan->stride;
    const size_t cell_values = (size_t)align_up(cells * 2) / 2;
    memset(arrays, 0, arrays_size);
    plan->sources = (tap_source *)(void *)arrays;
    arrays += align_up(plan->period * plan->pairs * 2 * sizeof(tap_source));
    plan->offsets = (int32_t *)(void *)arrays;
    arrays += align_up(cells * 4);
    plan->weights = (int16_t *)(void *)arrays;
    plan->mask = plan->weights + align_up(plan->pairs * 2 * cells * 2) / 2;
    plan->slots = plan->mask + cell_values;
    plan->row_in = plan->slots + cell_values;
    plan->row_out = plan->row_in + cell_values;
    plan->shares = plan->row_out + cell_values;
    plan->means = plan->shares + cell_values;
    plan->history = plan->means + align_up(row * 2) / 2;
    plan->signal_history = plan->history + HISTORY_ROWS * (align_up(row * 2) / 2);
    plan->later_history = plan->signal_history + plan->period * SIGNAL_HISTORY;
    plan->feedback = plan->later_history + plan->period * SIGNAL_HISTORY;
    arrays = (uint8_t *)plan->signal_history +
             align_up(plan->period * (2 * SIGNAL_HISTORY + MAX_SIGNALS) * sizeof(int16_t));
    const size_t group_values = (size_t)align_up(groups * sizeof(int32_t)) / 4;
    plan->newest_history = (int32_t *)(void *)arrays;
    plan->feedback_0 = plan->newest_history + group_values;
    plan->feedback_1 = plan->feedback_0 + group_values;
    plan->known = plan->feedback_1 + group_values;
    plan->signal_1 = plan->known + group_values;

#if defined(DZ_HAS_AVX2)
    const uint8_t *order = use_avx2() ? sum_order_avx2 : DZ_BASE(sum_order);
#else
    const uint8_t *order = DZ_BASE(sum_order);
#endif
    for (size_t i = 0; p->signals > 0 && i < plan->period * SIGNAL_HISTORY; i++) {
        plan->signal_history[i] = read_i16_planes(p->history, plan->period * SIGNAL_HISTORY, i);
    }
    for (size_t i = 0; i < plan->period * p->signals; i++) {
        plan->feedback[i / p->signals * MAX_SIGNALS + i % p->signals] =
            read_i16_planes(p->feedback, plan->period * p->signals, i);
    }
    for (size_t s = 0; s < plan->period; s++) {
        memcpy(plan->later_history + s * SIGNAL_HISTORY, plan->signal_history + s * SIGNAL_HISTORY + 1,
               (SIGNAL_HISTORY - 1) * sizeof(int16_t));
        plan->newest_history[s] = (uint16_t)plan->signal_history[s * SIGNAL_HISTORY];
        plan->feedback_0[s] = (uint16_t)plan->feedback[s * MAX_SIGNALS];
        plan->feedback_1[s] = (uint16_t)plan->feedback[s * MAX_SIGNALS + 1];
    }
    /*
     * The features of a position are the taps, then a tap of weight 0 if the
     * number of taps does not fill the pairs before the signals, and then
     * signal 1 and signal 0, or signal 0 alone.
     */
    const size_t features = 2 * plan->pairs;
    const size_t weights_count = p->taps + p->signals;
    for (size_t s = 0; s < plan->period; s++) {
        const size_t slot = s / p->width;
        for (size_t k = 0; k < features - p->signals; k++) {
            tap_source *source = &plan->sources[s * features + k];
            if (k >= p->taps) {
                /* The tap of weight 0 has the source of the tap before it. */
                *source = source[-1];
                continue;
            }
            const uint8_t *tap = p->pairs + 2 * (slot * p->taps + k);
            /* 16 periods are added so that the position of the source is not negative. */
            const size_t position = (size_t)((int)(s + 16 * plan->period) + (int8_t)tap[0]);
            source->lag = tap[1];
            source->offset = position % plan->period * plan->stride + HISTORY_PADDING + position / plan->period - 16;
        }
        for (size_t b = 0; b < plan->lanes; b += 16) {
            int32_t offsets[16] = {0};
            int16_t weights[MAX_TAPS + MAX_SIGNALS + 1][16] = {{0}};
            for (size_t i = 0; i < 16; i++) {
                const size_t cell = (b + i) * plan->period + s;
                if (cell < p->first || cell - p->first >= plan->columns) {
                    continue;
                }
                const size_t j = cell - p->first;
                offsets[i] = read_i32_planes(p->offsets, plan->columns, j);
                plan->mask[s * plan->lanes + b + i] = -1;
                plan->means[s * plan->stride + HISTORY_PADDING + b + i] = read_i16_planes(p->means, plan->columns, j);
                for (size_t k = 0; k < weights_count; k++) {
                    const size_t feature = k < p->taps ? k : features - 1 - (k - p->taps);
                    weights[feature][i] = read_i16_planes(p->weights, weights_count * plan->columns, k * plan->columns + j);
                }
                if (p->signals > 0) {
                    plan->shares[s * plan->lanes + b + i] = read_i16_planes(p->shares, plan->columns, j);
                }
            }
            for (size_t i = 0; i < 16; i++) {
                plan->offsets[s * plan->lanes + b + i] = offsets[order[i]];
            }
            for (size_t k = 0; k < plan->pairs; k++) {
                DZ_DISPATCH(pair_weights, weights[2 * k], weights[2 * k + 1],
                            plan->weights + 32 * ((s * plan->lanes + b) / 16 * plan->pairs + k));
            }
        }
    }
}

/*
 * Adds the corrections of the exceptions in rows first_row to
 * first_row + row_count - 1 of a chunk to their values, one row after the
 * other.
 */
static void correct_exceptions(const value_map *map, uint64_t first_row, uint64_t row_count, uint64_t columns,
                               int16_t *values) {
    const size_t count = (size_t)map->exceptions;
    size_t low = 0;
    size_t high = count;
    while (low < high) {
        const size_t middle = low + (high - low) / 2;
        if (read_planes(map->positions, count, 8, middle) < first_row * columns) {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    for (size_t i = low; i < count; i++) {
        const uint64_t position = read_planes(map->positions, count, 8, i) - first_row * columns;
        if (position >= row_count * columns) {
            break;
        }
        int16_t *value = &values[position];
        *value = (int16_t)(uint16_t)((uint16_t)*value + (uint16_t)(int8_t)map->corrections[i]);
    }
}
