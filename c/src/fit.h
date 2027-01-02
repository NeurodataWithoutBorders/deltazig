/*
 * The encoder's choices of SPEC.md section 8 for the value map and the
 * predictor of a chunk of int16 values, whose rows are consecutive. deltazig.c
 * includes this file once. Nothing here affects whether a chunk is decoded to
 * its values: the encoder computes the codes and the residuals with the
 * integer arithmetic of the decoder.
 */

/* The rows and columns for which an encoder looks for a predictor. The covariances take 3.3 kB for each column. */
#define MIN_FIT_ROWS 64
#define MAX_FIT_COLUMNS 4096
/* The largest sum over the columns of the ranges of their values for which an encoder looks for a value map. */
#define MAX_MAP_RANGE (UINT64_C(1) << 26)

/* The number of taps and signals, the largest distance and lag of a tap, and the columns of a slot from which its taps are chosen. */
#define FIT_TERMS 8
#define FIT_DISTANCE 8
#define FIT_COLUMNS 32
/* Covariances are needed between two sources, whose distance is at most twice that of a tap. */
/* The value to predict, each distance at each lag, and the two signals. */
#define MAX_TAP_FEATURES (1 + FIT_LAGS * (2 * FIT_DISTANCE + 1))
#define MAX_FEATURES (MAX_TAP_FEATURES + 2)

/*
 * The predictor is fitted to blocks of FIT_ROWS rows, one for every FIT_STEP
 * rows of the chunk, but at least FEWEST_BLOCKS if they fit, and at most
 * FIT_BLOCKS, or fewer in a chunk of more than 512 columns. FIT_HISTORY rows
 * come before the rows of a block.
 */
#define FIT_ROWS 256
#define FIT_STEP 2000
#define FIT_BLOCKS 32
#define FEWEST_BLOCKS 8
#define FIT_HISTORY (MAX_TAP_LAG + 1)
#define BLOCK_ROWS (FIT_HISTORY + FIT_ROWS)
#define MAX_CENTERED 16383

typedef struct fit_blocks {
    size_t count, step;
    size_t rows; /* FIT_ROWS, or fewer in the one block of a short chunk */
} fit_blocks;

static fit_blocks choose_blocks(size_t rows, size_t columns) {
    const size_t most = columns <= 512 ? FIT_BLOCKS : FIT_BLOCKS * 512 / columns;
    fit_blocks blocks = {1, FIT_STEP, rows - FIT_HISTORY};
    if (rows >= BLOCK_ROWS) {
        const size_t fitting = rows / BLOCK_ROWS;
        const size_t fewest = fitting < FEWEST_BLOCKS ? fitting : FEWEST_BLOCKS;
        blocks.rows = FIT_ROWS;
        blocks.count = (rows - BLOCK_ROWS) / FIT_STEP + 1;
        blocks.count = blocks.count < fewest ? fewest : blocks.count;
        blocks.count = blocks.count > most ? most : blocks.count;
        if (blocks.count > 1 && (blocks.count == most || blocks.count == fewest)) {
            blocks.step = (rows - BLOCK_ROWS) / (blocks.count - 1);
        }
    }
    return blocks;
}

/* A column's values in the chunk: the distinct ones in increasing order, and the code of each. */
typedef struct distinct_values {
    int16_t *values;
    int16_t *codes;
    int count;
} distinct_values;

/* The step map of one column (section 5.3). */
typedef struct column_step {
    int32_t a, b, e;
} column_step;

#define STEP_UNIT (INT64_C(1) << STEP_FRACTION_BITS)

/*
 * Looks for an offset with which the step a, near the line center + a k,
 * gives every distinct value of a column for an integer code, but for at most
 * exceptions of them. The values are taken from the smallest magnitude up, so
 * that the values that do not fit are the largest, for which the arithmetic of
 * the software that wrote them was the least exact. Returns 1, and sets the
 * codes and the step, if there is one whose sums fit in 32 bits.
 */
static int fit_offset(distinct_values *column, double a, double center, int32_t e, int exceptions, column_step *step) {
    const int16_t *v = column->values;
    const int n = column->count;
    const int64_t first_code = llrint(center / a);
    const int64_t fixed = llrint(a * (double)STEP_UNIT);
    int64_t low = INT64_MIN;
    int64_t high = INT64_MAX;
    int down = 0;
    while (down < n - 1 && abs(v[down + 1]) <= abs(v[down])) {
        down++;
    }
    int up = down + 1;
    int outside = 0;
    for (int i = 0; i < n; i++) {
        const int at = up >= n || (down >= 0 && abs(v[down]) <= abs(v[up])) ? down-- : up++;
        const int64_t k = llrint((v[at] - center) / a) + first_code;
        if (k < INT16_MIN || k > INT16_MAX) {
            return 0;
        }
        column->codes[at] = (int16_t)k;
        const int64_t lowest = v[at] * STEP_UNIT - fixed * k - (k < 0 ? -(int64_t)e - 1 : e);
        const int64_t new_low = lowest > low ? lowest : low;
        const int64_t new_high = lowest + STEP_UNIT - 1 < high ? lowest + STEP_UNIT - 1 : high;
        if (new_low > new_high) {
            if (++outside > exceptions || i < n / 4) {
                return 0;
            }
        } else {
            low = new_low;
            high = new_high;
        }
    }
    const int64_t offset = low + (high - low) / 2;
    if (fixed > INT32_MAX || offset < INT32_MIN || offset > INT32_MAX) {
        return 0;
    }
    const int64_t d = fixed - (fixed + STEP_UNIT / 2) / STEP_UNIT * STEP_UNIT;
    for (int i = 0; i < n; i++) {
        const int64_t k = column->codes[i];
        const int64_t u = d * k + offset + (k < 0 ? -(int64_t)e - 1 : e);
        if (u < INT32_MIN || u > INT32_MAX) {
            return 0;
        }
    }
    step->a = (int32_t)fixed;
    step->b = (int32_t)offset;
    step->e = e;
    return 1;
}

/* fit_offset with no exception, and with rounding terms from 0 up. */
static int fit_exactly(distinct_values *column, double a, double center, column_step *step) {
    return fit_offset(column, a, center, 0, 0, step) ||
           fit_offset(column, a, center, (int32_t)(STEP_UNIT / 256), 0, step) ||
           fit_offset(column, a, center, (int32_t)(STEP_UNIT / 160), 0, step);
}

/* The values of a column must lie on a grid whose step is at least this. */
#define MIN_STEP 1.5
#define MAX_COUNTED_GAP 64

/*
 * Looks for the step map of a column of at least 16 distinct values. *known is
 * the step of an earlier column, or 0, which is tried first and set to the
 * step that is found, because the columns of a recording have nearly equal
 * steps.
 */
static int find_step(distinct_values *column, double *known, column_step *step) {
    const int16_t *v = column->values;
    const int n = column->count;
    /* The most common gap between consecutive values is the step, rounded. */
    int counts[MAX_COUNTED_GAP] = {0};
    for (int i = 1; i < n; i++) {
        const int gap = v[i] - v[i - 1];
        if (gap < MAX_COUNTED_GAP) {
            counts[gap]++;
        }
    }
    int gap = 1;
    for (int g = 2; g < MAX_COUNTED_GAP; g++) {
        gap = counts[g] > counts[gap] ? g : gap;
    }
    if (gap < 2) {
        return 0;
    }
    /* The longest run of values with that gap, to within 1, has no missing code. */
    int first = 0;
    int length = 0;
    for (int i = 1, start = 0; i <= n; i++) {
        if (i == n || abs(v[i] - v[i - 1] - gap) > 1) {
            if (i - start > length) {
                length = i - start;
                first = start;
            }
            start = i;
        }
    }
    if (length < 12) {
        return 0;
    }
    double center = v[first + length / 2];
    if (*known > 0 && fit_exactly(column, *known, center, step)) {
        return 1;
    }
    /* A line is fitted to the run, and then to a range of values that doubles until it holds them all. */
    int end = first + length;
    double a = (double)(v[end - 1] - v[first]) / (length - 1);
    for (int round = 0; round < 24; round++) {
        double sum_k = 0, sum_v = 0, sum_kk = 0, sum_kv = 0;
        const double count = end - first;
        for (int i = first; i < end; i++) {
            const double y = v[i] - center;
            const double k = rint(y / a);
            sum_k += k;
            sum_v += y;
            sum_kk += k * k;
            sum_kv += k * y;
        }
        a = (count * sum_kv - sum_k * sum_v) / (count * sum_kk - sum_k * sum_k);
        if (!(a > MIN_STEP)) {
            return 0;
        }
        center += (sum_v - a * sum_k) / count;
        if (first == 0 && end == n) {
            break;
        }
        const double reach = 2 * fmax(v[end - 1] - center, center - v[first]);
        while (first > 0 && v[first - 1] >= center - reach) {
            first--;
        }
        while (end < n && v[end] <= center + reach) {
            end++;
        }
    }
    /* The step for which the distances of the values from the line spread the least, by a ternary search. */
    const int64_t first_code = llrint(center / a);
    double largest = 1;
    for (int i = 0; i < n; i++) {
        const int64_t k = llrint((v[i] - center) / a) + first_code;
        if (k < INT16_MIN || k > INT16_MAX) {
            return 0;
        }
        column->codes[i] = (int16_t)k;
        largest = fmax(largest, fabs((double)k));
    }
    double low = a - 0.5 / largest;
    double high = a + 0.5 / largest;
    for (int round = 0; round < 36 && high - low >= 1e-7; round++) {
        const double tried[2] = {low + (high - low) * 0.4, low + (high - low) * 0.6};
        double spread[2];
        for (int t = 0; t < 2; t++) {
            double least = INFINITY, most = -INFINITY;
            for (int i = 0; i < n; i++) {
                const double distance = v[i] - tried[t] * column->codes[i];
                least = distance < least ? distance : least;
                most = distance > most ? distance : most;
            }
            spread[t] = most - least;
        }
        if (spread[0] <= spread[1]) {
            high = tried[1];
        } else {
            low = tried[0];
        }
        /* The values on a grid spread by less than 1, because each was rounded. */
        if (round > 4 && fmin(spread[0], spread[1]) > 1.05) {
            return 0;
        }
    }
    a = (low + high) / 2;
    if (fit_exactly(column, a, (double)first_code * a, step)) {
        *known = a;
        return 1;
    }
    return (*known > 0 && fit_offset(column, *known, (double)first_code * *known, 0, n / 50, step)) ||
           fit_offset(column, a, (double)first_code * a, 0, n / 50, step);
}

/* The values that occur in each column, as flags, and the code of each value. */
typedef struct column_ranges {
    int16_t *lowest, *highest;
    uint32_t *start;    /* of the column's range in used and codes */
    uint8_t *used;
    int16_t *codes;
    uint64_t total;     /* the sum of the lengths of the ranges */
    uint64_t distinct;  /* the number of values that occur, over all columns */
} column_ranges;

static void free_ranges(column_ranges *ranges) {
    free(ranges->lowest);
    free(ranges->start);
    free(ranges->used);
    free(ranges->codes);
}

/* The places in used and codes of the values of columns from to from + count - 1 of a row. The total is at most MAX_MAP_RANGE. */
static void place_values(const column_ranges *ranges, const int16_t *row, size_t from, size_t count,
                         uint32_t *restrict at) {
    const uint32_t *start = ranges->start + from;
    const int16_t *lowest = ranges->lowest + from;
    for (size_t i = 0; i < count; i++) {
        at[i] = start[i] + (uint32_t)(row[from + i] - lowest[i]);
    }
}

/* Fills ranges, but for the codes. Returns DZ_ERROR_ALLOCATION if memory cannot be allocated. */
static int find_ranges(const int16_t *x, size_t rows, size_t columns, column_ranges *ranges) {
    memset(ranges, 0, sizeof(*ranges));
    ranges->lowest = malloc(2 * columns * sizeof(int16_t));
    ranges->start = malloc(columns * sizeof(uint32_t));
    if (ranges->lowest == NULL || ranges->start == NULL) {
        return DZ_ERROR_ALLOCATION;
    }
    int16_t *restrict lowest = ranges->lowest;
    int16_t *restrict highest = ranges->highest = lowest + columns;
    memcpy(lowest, x, columns * sizeof(int16_t));
    memcpy(highest, x, columns * sizeof(int16_t));
    for (size_t r = 1; r < rows; r++) {
        const int16_t *row = x + r * columns;
        for (size_t j = 0; j < columns; j++) {
            lowest[j] = row[j] < lowest[j] ? row[j] : lowest[j];
            highest[j] = row[j] > highest[j] ? row[j] : highest[j];
        }
    }
    for (size_t j = 0; j < columns; j++) {
        ranges->start[j] = (uint32_t)ranges->total;
        ranges->total += (uint64_t)(highest[j] - lowest[j]) + 1;
    }
    if (ranges->total > MAX_MAP_RANGE) {
        return DZ_OK;
    }
    ranges->used = calloc((size_t)ranges->total, 1);
    ranges->codes = malloc((size_t)ranges->total * sizeof(int16_t));
    if (ranges->used == NULL || ranges->codes == NULL) {
        return DZ_ERROR_ALLOCATION;
    }
    uint8_t *restrict used = ranges->used;
    for (size_t r = 0; r < rows; r++) {
        const int16_t *row = x + r * columns;
        for (size_t from = 0; from < columns; from += MAP_GROUP) {
            const size_t count = columns - from < MAP_GROUP ? columns - from : MAP_GROUP;
            uint32_t at[MAP_GROUP];
            place_values(ranges, row, from, count, at);
            for (size_t i = 0; i < count; i++) {
                used[at[i]] = 1;
            }
        }
    }
    const size_t total = (size_t)ranges->total;
    uint64_t distinct = 0;
    for (size_t i = 0; i < total; i++) {
        distinct += used[i];
    }
    ranges->distinct = distinct;
    return DZ_OK;
}

/* Writes the codes of rows x of a chunk to codes. */
static void apply_codes(const column_ranges *ranges, const int16_t *x, size_t rows, size_t columns, int16_t *codes) {
    for (size_t r = 0; r < rows; r++) {
        for (size_t from = 0; from < columns; from += MAP_GROUP) {
            const size_t count = columns - from < MAP_GROUP ? columns - from : MAP_GROUP;
            int16_t *restrict out = codes + r * columns + from;
            uint32_t at[MAP_GROUP];
            place_values(ranges, x + r * columns, from, count, at);
            for (size_t i = 0; i < count; i++) {
                out[i] = ranges->codes[at[i]];
            }
        }
    }
}

/* Sets the codes of ranges to the ranks, and writes the content of their section, of 2 (columns + distinct) bytes. */
static void write_ranks(const column_ranges *ranges, size_t columns, uint8_t *content) {
    uint8_t *entries = content + 2 * columns;
    for (size_t j = 0; j < columns; j++) {
        const uint64_t length = (uint64_t)(ranges->highest[j] - ranges->lowest[j]) + 1;
        const uint8_t *used = ranges->used + ranges->start[j];
        int32_t count = 0;
        for (uint64_t i = 0; i < length; i++) {
            count += used[i];
        }
        write_le(content + 2 * j, (uint64_t)(count - 1), 2);
        int32_t code = -(count / 2);
        int32_t previous = 0;
        for (uint64_t i = 0; i < length; i++) {
            if (used[i]) {
                const int32_t value = ranges->lowest[j] + (int32_t)i;
                ranges->codes[ranges->start[j] + i] = (int16_t)code++;
                write_le(entries, (uint16_t)(value - previous), 2);
                entries += 2;
                previous = value;
            }
        }
    }
}

/*
 * Looks for a step map of the chunk, and sets the codes of ranges. A column of
 * fewer than 16 distinct values that no step of another column fits keeps its
 * values, with a step of 1. Returns 1 if there is one, 0 if there is none, and
 * a status code if memory cannot be allocated.
 */
static int find_steps(const column_ranges *ranges, size_t columns, column_step *steps) {
    int16_t *values = malloc(2 * 65536 * sizeof(int16_t));
    uint8_t *found = calloc(columns, 1);
    int result = values == NULL || found == NULL ? DZ_ERROR_ALLOCATION : 1;
    double known = 0;
    size_t fitted = 0;
    /* The second pass is for the columns of few values before the first column with a step. */
    for (int pass = 0; pass < 2 && result == 1; pass++) {
        for (size_t j = 0; j < columns && result == 1; j++) {
            if (found[j]) {
                continue;
            }
            const uint8_t *used = ranges->used + ranges->start[j];
            int16_t *codes = ranges->codes + ranges->start[j];
            const int length = ranges->highest[j] - ranges->lowest[j] + 1;
            distinct_values column = {values, values + 65536, 0};
            for (int i = 0; i < length; i++) {
                if (used[i]) {
                    column.values[column.count++] = (int16_t)(ranges->lowest[j] + i);
                }
            }
            if (column.count >= 16) {
                found[j] = (uint8_t)find_step(&column, &known, &steps[j]);
                result = found[j];
            } else if (known > 0) {
                found[j] = (uint8_t)fit_exactly(&column, known, column.values[column.count / 2], &steps[j]);
            }
            fitted += found[j];
            if (!found[j]) {
                steps[j].a = (int32_t)STEP_UNIT;
                steps[j].b = steps[j].e = 0;
                memcpy(column.codes, column.values, (size_t)column.count * sizeof(int16_t));
            }
            for (int i = 0; i < column.count; i++) {
                codes[column.values[i] - ranges->lowest[j]] = column.codes[i];
            }
        }
        if (fitted == 0 || fitted == columns) {
            break;
        }
    }
    free(values);
    free(found);
    return result == 1 ? 2 * fitted >= columns : result;
}

/* Writes the fields of a step map before the exceptions. */
static void write_steps(const column_step *steps, size_t columns, uint8_t *content) {
    for (size_t j = 0; j < columns; j++) {
        write_planes(content, columns, 4, j, (uint32_t)steps[j].a);
        write_planes(content + 4 * columns, columns, 4, j, (uint32_t)steps[j].b);
        write_planes(content + 8 * columns, columns, 4, j, (uint32_t)steps[j].e);
    }
}

/* The largest number of exceptions for which a step map is used. */
static size_t most_exceptions(size_t rows, size_t columns) {
    return rows * columns / 2000 + 16;
}

/*
 * Compares the values of the codes of a chunk with its values x, and writes the
 * exceptions after the steps in content, whose size it sets. Returns 0 if they
 * are too many, or one is too far from its value, and a negative status code if
 * memory cannot be allocated.
 */
static int write_exceptions(const int16_t *x, const int16_t *codes, size_t rows, size_t columns, uint8_t *content,
                            size_t *size) {
    const size_t most = most_exceptions(rows, columns);
    uint8_t *arrays = malloc((size_t)map_arrays_size(DZ_VALUE_MAP_STEP, 0, columns));
    int16_t *row = malloc(2 * columns * sizeof(int16_t)); /* and the work of map_rows */
    uint64_t *positions = malloc(most * sizeof(uint64_t));
    int8_t *corrections = malloc(most);
    int result = arrays == NULL || row == NULL || positions == NULL || corrections == NULL ? DZ_ERROR_ALLOCATION : 1;
    size_t count = 0;
    value_map map;
    if (result == 1) {
        write_le(content + 12 * columns, 0, 8);
        parse_map(DZ_VALUE_MAP_STEP, content, 12 * columns + 8, rows, columns, arrays, &map);
    }
    for (size_t r = 0; r < rows && result == 1; r++) {
        memcpy(row, codes + r * columns, columns * sizeof(int16_t));
        DZ_DISPATCH(map_rows, &map, row, 1, columns, row + columns);
        if (memcmp(row, x + r * columns, columns * sizeof(int16_t)) == 0) {
            continue;
        }
        for (size_t j = 0; j < columns && result == 1; j++) {
            const int difference = x[r * columns + j] - row[j];
            if (difference == 0) {
                continue;
            }
            if (count == most || difference < INT8_MIN || difference > INT8_MAX) {
                result = 0;
            } else {
                positions[count] = r * columns + j;
                corrections[count++] = (int8_t)difference;
            }
        }
    }
    if (result == 1) {
        uint8_t *out = content + 12 * columns;
        write_le(out, count, 8);
        for (size_t i = 0; i < count; i++) {
            write_planes(out + 8, count, 8, i, positions[i]);
            out[8 + 8 * count + i] = (uint8_t)corrections[i];
        }
        *size = 12 * columns + 8 + 9 * count;
    }
    free(arrays);
    free(row);
    free(positions);
    free(corrections);
    return result;
}

/*
 * The share of a chunk that ranks are expected to save: the number of bits by
 * which the unused codes near the middle of each column's values lengthen it,
 * over the bits of a difference in time.
 */
static double expected_saving(const int16_t *x, size_t rows, size_t columns, const column_ranges *ranges) {
    const size_t sample = 61; /* every 61st row is used */
    double saved = 0;
    double bits = 0;
    for (size_t j = 0; j < columns; j++) {
        double sum = 0, squares = 0, differences = 0;
        size_t count = 0;
        for (size_t r = 0; r < rows; r += sample) {
            const double v = x[r * columns + j];
            const double d = r == 0 ? 0 : v - x[(r - 1) * columns + j];
            sum += v;
            squares += v * v;
            differences += d * d;
            count++;
        }
        const double mean = sum / (double)count;
        const double deviation = sqrt(fmax(squares / (double)count - mean * mean, 0));
        const int low = (int)fmax(ranges->lowest[j], mean - deviation);
        const int high = (int)fmin(ranges->highest[j], mean + deviation);
        int used = 0;
        for (int v = low; v <= high; v++) {
            used += ranges->used[ranges->start[j] + (uint64_t)(v - ranges->lowest[j])];
        }
        saved += used > 0 ? log2((high - low + 1.0) / used) : 1;
        /* The entropy of a normal distribution of this variance is half the log2 of 2 pi e times the variance. */
        bits += 0.5 * log2(17.08 * differences / (double)count + 1);
    }
    return bits > saved ? saved / (bits - saved) : 1;
}

/*
 * expected_saving with the values that occur in a sample of the rows, one from
 * each block of at most MAP_SAMPLE_BLOCK, which leaves at least MAP_SAMPLE_ROWS
 * rows in a chunk of twice as many or more. The place in the block changes, so that the
 * sample does not follow a period of the data. A value that no row of the chunk
 * has is in no sample either, so a sample seldom makes the saving look smaller
 * than it is, and often makes it look larger. Returns -1 if memory cannot be
 * allocated.
 */
#define MAP_SAMPLE_BLOCK 16
#define MAP_SAMPLE_ROWS 512
static double sampled_saving(const int16_t *x, size_t rows, size_t columns) {
    const size_t block = rows / MAP_SAMPLE_ROWS < MAP_SAMPLE_BLOCK ? rows / MAP_SAMPLE_ROWS : MAP_SAMPLE_BLOCK;
    const size_t count = rows / block;
    int16_t *sample = malloc(count * columns * sizeof(int16_t));
    if (sample == NULL) {
        return -1;
    }
    for (size_t i = 0; i < count; i++) {
        /* The place of row i in its block, from the high bits of a product modulo 2^32. */
        const size_t place = (size_t)(((uint64_t)((uint32_t)i * UINT32_C(2654435769)) * block) >> 32);
        memcpy(sample + i * columns, x + (i * block + place) * columns, columns * sizeof(int16_t));
    }
    column_ranges ranges;
    double saving = -1;
    if (find_ranges(sample, count, columns, &ranges) == DZ_OK) {
        saving = ranges.total > MAX_MAP_RANGE ? 0 : expected_saving(x, rows, columns, &ranges);
    }
    free_ranges(&ranges);
    free(sample);
    return saving;
}

/* The slot order of a predictor: S, W and F of section 5.4. */
typedef struct slot_order {
    unsigned period, width, first;
} slot_order;

/*
 * Covariances of the values of a chunk: at(k, l, d, j) is the mean over rows r
 * of (x[r - k][j] - mean of column j) (x[r - k - l][j + d] - mean of column
 * j + d), or 0 if column j + d is outside the chunk.
 */
typedef struct covariances {
    size_t columns;
    float *means;
    float *values;
} covariances;

static float *covariance_line(const covariances *cov, int k, int l, int d) {
    return cov->values +
           (size_t)((k * FIT_LAGS + l) * COVARIANCE_WIDTH + d + COVARIANCE_DISTANCE) * cov->columns;
}

/* The covariance of the values at column c + delta_a, lag_a rows back, and at column c + delta_b, lag_b rows back. */
static float covariance(const covariances *cov, size_t c, int delta_a, int lag_a, int delta_b, int lag_b) {
    const int64_t a = (int64_t)c + delta_a;
    const int64_t b = (int64_t)c + delta_b;
    if (a < 0 || b < 0 || a >= (int64_t)cov->columns || b >= (int64_t)cov->columns) {
        return 0;
    }
    if (lag_b >= lag_a) {
        return covariance_line(cov, lag_a, lag_b - lag_a, delta_b - delta_a)[a];
    }
    return covariance_line(cov, lag_b, lag_a - lag_b, delta_a - delta_b)[b];
}

/* Adds to (sign 1) or takes from (sign -1) the sums of a k and an l the products of row r of a block, for every distance. */
static void add_row_products(const covariances *cov, const int16_t *rows, size_t line, size_t r, int k, int l,
                             float sign) {
    const int16_t *a = rows + r * line + COVARIANCE_DISTANCE;
    const int16_t *b = a - (size_t)l * line;
    for (int d = -COVARIANCE_DISTANCE; d <= COVARIANCE_DISTANCE; d++) {
        float *restrict sums = covariance_line(cov, k, l, d);
        for (size_t j = 0; j < cov->columns; j++) {
            sums[j] += sign * (float)(a[j] * b[(ptrdiff_t)j + d]);
        }
    }
}

static void free_covariances(covariances *cov) {
    free(cov->means);
    free(cov->values);
}

/*
 * rows is at least MIN_FIT_ROWS. The values are centered on the mean of their
 * column, rounded to an integer, and limited to MAX_CENTERED, so that 8 products
 * fit in 32 bits. The sum over the rows of a block for k = 0 is taken over all
 * of them, and that for each other k differs from it by the products of the k
 * rows before the block and of its last k rows.
 */
static int find_covariances(const int16_t *x, size_t rows, size_t columns, fit_blocks blocks, covariances *cov) {
    const size_t line = columns + 2 * COVARIANCE_DISTANCE;
    const size_t lines = COVARIANCE_WIDTH * columns;
    cov->columns = columns;
    cov->means = malloc(columns * sizeof(float));
    cov->values = calloc(FIT_LAGS * FIT_LAGS * lines, sizeof(float));
    /* The rows of a block are padded with the zeros of the columns outside the chunk. */
    int16_t *centered = calloc((FIT_HISTORY + blocks.rows) * line, sizeof(int16_t));
    int32_t *sums = calloc(columns, sizeof(int32_t));
    int64_t *totals = calloc(columns, sizeof(int64_t));
    int status = cov->means == NULL || cov->values == NULL || centered == NULL || sums == NULL || totals == NULL
                     ? DZ_ERROR_ALLOCATION
                     : DZ_OK;
    if (status == DZ_OK) {
        for (size_t first = 0; first < rows; first += 32768) {
            const size_t end = (size_t)min_u64(first + 32768, rows);
            memset(sums, 0, columns * sizeof(int32_t));
            for (size_t r = first; r < end; r++) {
                for (size_t j = 0; j < columns; j++) {
                    sums[j] += x[r * columns + j];
                }
            }
            for (size_t j = 0; j < columns; j++) {
                totals[j] += sums[j];
            }
        }
        for (size_t j = 0; j < columns; j++) {
            cov->means[j] = (float)((double)totals[j] / (double)rows);
            sums[j] = (int32_t)lrintf(cov->means[j]);
        }
        /* totals then holds the sums of the centered values over the rows of the blocks. */
        memset(totals, 0, columns * sizeof(int64_t));
        const size_t block_rows = FIT_HISTORY + blocks.rows;
        for (size_t i = 0; i < blocks.count; i++) {
            for (size_t r = 0; r < block_rows; r++) {
                const int16_t *restrict row = x + (i * blocks.step + r) * columns;
                int16_t *restrict out = centered + r * line + COVARIANCE_DISTANCE;
                for (size_t j = 0; j < columns; j++) {
                    const int32_t v = row[j] - sums[j];
                    out[j] = (int16_t)(v > MAX_CENTERED ? MAX_CENTERED : v < -MAX_CENTERED ? -MAX_CENTERED : v);
                }
            }
            for (size_t j = 0; j < columns; j++) {
                int32_t sum = 0;
                for (size_t r = FIT_HISTORY; r < block_rows; r++) {
                    sum += centered[r * line + COVARIANCE_DISTANCE + j];
                }
                totals[j] += sum;
            }
            DZ_DISPATCH(add_covariances, centered + COVARIANCE_DISTANCE, line, blocks.rows, columns, cov->values);
            for (int k = 1; k < FIT_LAGS; k++) {
                for (int l = 0; l + k < FIT_LAGS; l++) {
                    for (size_t u = 1; u <= (size_t)k; u++) {
                        add_row_products(cov, centered, line, FIT_HISTORY - u, k, l, 1);
                        add_row_products(cov, centered, line, block_rows - u, k, l, -1);
                    }
                }
            }
        }
        const float scale = 1 / (float)(blocks.count * blocks.rows);
        for (int k = FIT_LAGS - 1; k >= 0; k--) {
            for (int l = 0; l + k < FIT_LAGS; l++) {
                for (int d = -COVARIANCE_DISTANCE; d <= COVARIANCE_DISTANCE; d++) {
                    float *values = covariance_line(cov, k, l, d);
                    const float *all = covariance_line(cov, 0, l, d);
                    for (size_t j = 0; j < columns; j++) {
                        const int64_t other = (int64_t)j + d;
                        float value = (k > 0 ? values[j] + all[j] : values[j]) * scale;
                        if (other >= 0 && other < (int64_t)columns) {
                            /* The sum of (x - a) (y - b), where a and b are what rounding took from the means. */
                            const float a = cov->means[j] - (float)sums[j];
                            const float b = cov->means[other] - (float)sums[other];
                            value += a * b - a * (float)totals[other] * scale - b * (float)totals[j] * scale;
                        }
                        values[j] = value;
                    }
                }
            }
        }
    }
    free(centered);
    free(sums);
    free(totals);
    return status;
}

/* A predictor before it is written: the slot order, the taps, in the order in which they were chosen, and the signals. */
typedef struct fitted_predictor {
    slot_order order;
    int taps, signals;
    int8_t deltas[MAX_SLOT_PERIOD][FIT_TERMS];
    uint8_t lags[MAX_SLOT_PERIOD][FIT_TERMS];
    double bits; /* the expected length of a residual, summed over the columns */
} fitted_predictor;

/*
 * What decoding time is worth in length. A predictor may take 1% longer to
 * decode if that makes the chunk about 0.025% shorter. Shared signals cost SIGNAL_COST of the length, and each
 * value computed for a column, among them those of the lanes that hold no
 * column, costs CELL_COST. More than MOST_CELLS are not counted, and none in a
 * chunk of at most FEW_COLUMNS, so that the length decides where most lanes are
 * empty.
 */
#ifndef SIGNAL_COST
#define SIGNAL_COST 0.0025
#endif
#ifndef CELL_COST
#define CELL_COST 0.0075
#endif
#define MOST_CELLS 2
#define FEW_COLUMNS 192

/* The expected length of the values that a predictor leaves, in bits, with what its decoding costs added. */
static double predictor_cost(const fitted_predictor *fit, size_t columns) {
    /* The entropy of a normal distribution is 2.05 bits plus the logarithm that bits holds. */
    const double length = fit->bits + 2.05 * (double)columns;
    const size_t periods = (columns + fit->order.first + fit->order.period - 1) / fit->order.period;
    const double cells = (double)((periods + 15) / 16 * 16 * fit->order.period) / (double)columns;
    const double cell_cost = columns > FEW_COLUMNS ? CELL_COST * fmin(cells, MOST_CELLS) : 0;
    return length * (1 + cell_cost + (fit->signals > 0 ? SIGNAL_COST : 0));
}

static unsigned order_slot(slot_order order, size_t column) {
    return (unsigned)((column + order.first) % order.period) / order.width;
}

/* Whether distance delta with a lag of 0 is allowed for every column of a slot. */
static int allowed_in_row(slot_order order, size_t columns, unsigned slot, int delta) {
    for (size_t j = 0; j < columns; j++) {
        const int64_t source = (int64_t)j + delta;
        if (order_slot(order, j) == slot && source >= 0 && source < (int64_t)columns &&
            order_slot(order, (size_t)source) >= slot) {
            return 0;
        }
    }
    return 1;
}

static size_t slot_count(slot_order order) {
    return order.period / order.width;
}

/* The first column at a position of the slot period, which may be outside the chunk. The others follow every period columns. */
static size_t first_column(slot_order order, size_t position) {
    return position >= order.first ? position - order.first : position + order.period - order.first;
}

static size_t position_of(slot_order order, size_t column) {
    return (column + order.first) % order.period;
}

/* Signal 1 is computed from the columns of the first periods, and does not predict them. */
static int is_head(slot_order order, size_t column) {
    return (column + order.first) / order.period < HEAD_PERIODS;
}

/* The columns of a slot from which its shares in the signals are found, at most. */
#define MAX_SLOT_COLUMNS 128

/*
 * The signals of the rows of the blocks, with a shared signal and its weights
 * in floating point. Each array holds BLOCK_ROWS values for each column or
 * each position of each block, one after the other in time.
 */
typedef struct signal_fit {
    slot_order order;
    size_t columns, blocks;
    float *values;    /* for each column: the values, less the mean of the column */
    float *missed;    /* for each column: what the taps leave of them */
    float *shared;    /* for each position: the shared signal */
    float *predicted; /* signal 0 */
    float *head;      /* signal 1, less its part that is proportional to signal 0 */
    float *shares;    /* U, before it is scaled */
    float *weights;   /* for each column: FIT_TERMS weights of taps, then those of signals 0 and 1 */
    float *variance;  /* of the residuals of each column */
    float (*history)[SIGNAL_HISTORY]; /* V for each position */
    float (*squares)[3]; /* for each position: the covariances of signals 0 and 0, 0 and 1, and 1 and 1 */
    float *with_taps;    /* for each column: the covariances of each signal with the value and the taps */
} signal_fit;

/* The covariances in with_taps for a column and a signal. */
#define SIGNAL_PAIRS (FIT_TERMS + 1)

#define COLUMN_WEIGHTS (FIT_TERMS + 2)

/* The rows of column or position i of a block, in an array that holds width of them for each block. */
static float *series(float *array, size_t block, size_t width, size_t i) {
    return array + (block * width + i) * BLOCK_ROWS;
}

static float dot_rows(const float *a, const float *b) {
    return DZ_DISPATCH(dot_floats, a, b, FIT_ROWS);
}

/* The covariance of signals g and h at the position of a column. */
static float signals_covariance(const signal_fit *fit, int g, int h, size_t column) {
    if ((g == 1 || h == 1) && is_head(fit->order, column)) {
        return 0;
    }
    return fit->squares[position_of(fit->order, column)][g + h];
}

/*
 * The sums of the products of the signals and the value of a column, moved by
 * each of count pairs of a distance and a lag, for each of n columns:
 * out[(g * count + f) * stride + i] for signal g, pair f and column i. The
 * blocks are taken one after the other, so that the values of one stay in the
 * cache.
 */
static void signal_covariances(const signal_fit *fit, int signals, const size_t *column, size_t n, const int *delta,
                               const int *lag, size_t count, size_t stride, float *out) {
    const float scale = 1 / (float)(fit->blocks * FIT_ROWS);
    for (size_t f = 0; f < (size_t)signals * count; f++) {
        memset(out + f * stride, 0, n * sizeof(float));
    }
    for (size_t b = 0; b < fit->blocks; b++) {
        for (size_t i = 0; i < n; i++) {
            const size_t position = position_of(fit->order, column[i]);
            for (int g = 0; g < signals && !(g == 1 && is_head(fit->order, column[i])); g++) {
                const float *signal = series(g == 0 ? fit->predicted : fit->head, b, fit->order.period, position);
                for (size_t f = 0; f < count; f++) {
                    const int64_t source = (int64_t)column[i] + delta[f];
                    if (source >= 0 && source < (int64_t)fit->columns) {
                        out[((size_t)g * count + f) * stride + i] +=
                            scale * dot_rows(signal + FIT_HISTORY,
                                             series(fit->values, b, fit->columns, (size_t)source) + FIT_HISTORY - lag[f]);
                    }
                }
            }
        }
    }
}

/* The memory of choose_taps, for up to FIT_COLUMNS columns of a slot. */
typedef struct tap_workspace {
    size_t used;                /* the number of columns */
    size_t column[FIT_COLUMNS];
    size_t features;            /* the value itself, which is feature 0, and the taps */
    int delta[MAX_FEATURES], lag[MAX_FEATURES];
    float left[MAX_FEATURES][FIT_COLUMNS];     /* the variance of a feature that the chosen ones do not explain */
    float variance[MAX_FEATURES][FIT_COLUMNS];
    float with_value[MAX_FEATURES][FIT_COLUMNS]; /* its covariance with the value, less what they explain */
    float explained[FIT_TERMS][MAX_FEATURES][FIT_COLUMNS]; /* the covariance of each feature with each chosen one */
    float inverse[FIT_TERMS][FIT_COLUMNS];
    float with_signals[2 * MAX_TAP_FEATURES][FIT_COLUMNS]; /* the covariances of each signal with the value and the taps */
} tap_workspace;

/* The covariances of features a and b in the columns of work. Features work->features and the next are signals 0 and 1. */
static void feature_covariances(const covariances *cov, const signal_fit *signals, const tap_workspace *work, size_t a,
                                size_t b, float *out) {
    const size_t n = work->features;
    for (size_t i = 0; i < FIT_COLUMNS; i++) {
        if (i >= work->used) {
            out[i] = 0;
        } else if (a < n && b < n) {
            out[i] = covariance(cov, work->column[i], work->delta[a], work->lag[a], work->delta[b], work->lag[b]);
        } else if (a >= n && b >= n) {
            out[i] = signals_covariance(signals, (int)(a - n), (int)(b - n), work->column[i]);
        } else {
            const size_t signal = a >= n ? a : b;
            const size_t tap = a >= n ? b : a;
            out[i] = work->with_signals[(signal - n) * n + tap][i];
        }
    }
}

/* The sum over the columns of the logarithm of the variance that is left if feature f is added to the chosen ones. */
static double feature_score(const tap_workspace *work, size_t f) {
    double score = 0;
    float product = 1;
    for (size_t i = 0; i < work->used; i++) {
        float variance = work->left[0][i];
        if (work->left[f][i] > 1e-4f * work->variance[f][i] + 1e-6f) {
            variance -= work->with_value[f][i] * work->with_value[f][i] / work->left[f][i];
        }
        /* Rounding to integers adds a variance of 1/12. */
        product *= (variance < 1e-3f ? 1e-3f : variance) + 0.0833f;
        if (i % 8 == 7 || i + 1 == work->used) {
            score += log(product);
            product = 1;
        }
    }
    return score;
}

/*
 * Chooses the taps of every slot of an order, of up to the given distance. The taps of a slot are chosen one
 * after the other. Each is the one that lowers the sum over up to FIT_COLUMNS
 * columns of the logarithm of the variance that is left, given those before it.
 * If signals is not NULL, signal 0 takes the first of the FIT_TERMS places, and
 * signal 1 the last if that leaves less than a tap does, summed over the slots.
 */
static void choose_taps(const covariances *cov, slot_order order, int distance, const signal_fit *signals,
                        tap_workspace *work, fitted_predictor *fit) {
    const size_t columns = cov->columns;
    double bits[2] = {0, 0}; /* with a tap in the last place, and with signal 1 */
    fit->order = order;
    for (unsigned slot = 0; slot < slot_count(order); slot++) {
        for (int k = 0; k < FIT_TERMS; k++) {
            fit->deltas[slot][k] = 0;
            fit->lags[slot][k] = 1;
        }
        size_t in_slot = 0;
        for (size_t j = 0; j < columns; j++) {
            in_slot += order_slot(order, j) == slot;
        }
        if (in_slot == 0) {
            continue;
        }
        /* Up to FIT_COLUMNS columns of the slot, evenly spaced. */
        const size_t used = work->used = (size_t)min_u64(in_slot, FIT_COLUMNS);
        size_t seen = 0;
        size_t taken = 0;
        for (size_t j = 0; j < columns && taken < used; j++) {
            if (order_slot(order, j) == slot && seen++ == taken * in_slot / used) {
                work->column[taken++] = j;
            }
        }
        size_t n = 1;
        work->delta[0] = work->lag[0] = 0;
        for (int l = 0; l < FIT_LAGS; l++) {
            for (int d = -distance; d <= distance; d++) {
                size_t inside = 0;
                for (size_t i = 0; i < used; i++) {
                    inside += (int64_t)work->column[i] + d >= 0 && (int64_t)work->column[i] + d < (int64_t)columns;
                }
                if (l == 0 && (d == 0 || 5 * inside < 4 * used || !allowed_in_row(order, columns, slot, d))) {
                    continue;
                }
                work->delta[n] = d;
                work->lag[n++] = l;
            }
        }
        work->features = n;
        const size_t features = signals != NULL ? n + 2 : n;
        if (signals != NULL) {
            signal_covariances(signals, 2, work->column, used, work->delta, work->lag, n, FIT_COLUMNS,
                               work->with_signals[0]);
        }
        for (size_t f = 0; f < features; f++) {
            feature_covariances(cov, signals, work, f, f, work->left[f]);
            memcpy(work->variance[f], work->left[f], sizeof(work->left[f]));
            feature_covariances(cov, signals, work, 0, f, work->with_value[f]);
        }
        uint8_t chosen[MAX_FEATURES] = {0};
        double best = 0;
        double with_head = 0;
        for (int k = 0; k < FIT_TERMS; k++) {
            size_t added = 0;
            if (signals != NULL && k == 0) {
                added = n;
            }
            for (size_t f = 1; f < n && !(signals != NULL && k == 0); f++) {
                if (chosen[f]) {
                    continue;
                }
                const double score = feature_score(work, f);
                if (added == 0 || score < best) {
                    best = score;
                    added = f;
                }
            }
            if (signals != NULL && k == FIT_TERMS - 1) {
                with_head = feature_score(work, n + 1);
            }
            if (added < n) {
                chosen[added] = 1;
                const int place = signals != NULL ? k - 1 : k;
                fit->deltas[slot][place] = (int8_t)work->delta[added];
                fit->lags[slot][place] = (uint8_t)work->lag[added];
            }
            if (k == FIT_TERMS - 1) {
                break;
            }
            /* The part of every feature that the added one explains is removed. */
            for (size_t i = 0; i < FIT_COLUMNS; i++) {
                const float left = work->left[added][i];
                work->inverse[k][i] = left > 1e-4f * work->variance[added][i] + 1e-6f ? 1 / left : 0;
            }
            for (size_t f = 0; f < features; f++) {
                float *with_added = work->explained[k][f];
                feature_covariances(cov, signals, work, f, added, with_added);
                for (int earlier = 0; earlier < k; earlier++) {
                    for (size_t i = 0; i < FIT_COLUMNS; i++) {
                        with_added[i] -= work->explained[earlier][f][i] * work->explained[earlier][added][i] *
                                         work->inverse[earlier][i];
                    }
                }
            }
            for (size_t f = features; f-- > 0;) {
                const float *with_added = work->explained[k][f];
                for (size_t i = 0; i < FIT_COLUMNS; i++) {
                    const float part = with_added[i] * work->inverse[k][i];
                    work->left[f][i] -= part * with_added[i];
                    work->with_value[f][i] -= part * work->explained[k][0][i];
                }
            }
        }
        const double scale = 0.5 / 0.69314718055994531 * (double)in_slot / (double)used;
        bits[0] += best * scale;
        bits[1] += with_head * scale;
    }
    fit->signals = signals == NULL ? 0 : bits[1] < bits[0] ? 2 : 1;
    fit->taps = FIT_TERMS - fit->signals;
    fit->bits = fit->signals == 2 ? bits[1] : bits[0];
}

/*
 * Solves the n equations of the rows of m, whose column n is the right side,
 * for a symmetric matrix with positive values on its diagonal. Returns 0 if
 * the matrix is singular.
 */
static int solve(double *m, int n, double *out) {
    const int width = n + 1;
    for (int a = 0; a < n; a++) {
        if (!(m[a * width + a] > 0)) {
            return 0;
        }
        for (int b = a + 1; b < n; b++) {
            const double factor = m[b * width + a] / m[a * width + a];
            for (int c = a; c <= n; c++) {
                m[b * width + c] -= factor * m[a * width + c];
            }
        }
    }
    for (int a = n - 1; a >= 0; a--) {
        double v = m[a * width + n];
        for (int b = a + 1; b < n; b++) {
            v -= m[a * width + b] * out[b];
        }
        out[a] = v / m[a * width + a];
    }
    return 1;
}

/* Sets with_taps for the taps of fit. */
static void find_tap_covariances(signal_fit *signal, const fitted_predictor *fit) {
    size_t column[MAX_SLOT_COLUMNS];
    int delta[SIGNAL_PAIRS] = {0};
    int lag[SIGNAL_PAIRS] = {0};
    float products[MAX_SIGNALS * SIGNAL_PAIRS * MAX_SLOT_COLUMNS];
    const size_t count = (size_t)fit->taps + 1;
    for (unsigned slot = 0; slot < slot_count(fit->order); slot++) {
        size_t n = 0;
        for (size_t j = 0; j < signal->columns; j++) {
            if (order_slot(fit->order, j) == slot) {
                column[n++] = j;
            }
        }
        for (size_t k = 1; k < count; k++) {
            delta[k] = fit->deltas[slot][k - 1];
            lag[k] = fit->lags[slot][k - 1];
        }
        signal_covariances(signal, fit->signals, column, n, delta, lag, count, MAX_SLOT_COLUMNS, products);
        for (size_t i = 0; i < n; i++) {
            for (size_t f = 0; f < (size_t)fit->signals * count; f++) {
                signal->with_taps[(column[i] * MAX_SIGNALS + f / count) * SIGNAL_PAIRS + f % count] =
                    products[f * MAX_SLOT_COLUMNS + i];
            }
        }
    }
}

/*
 * The weights of a column that minimize the variance of its residuals, for the
 * first taps of its slot and for the first signals (0 to 2). The matrix is
 * regularized, so that it can be inverted if two sources are equal or
 * constant. Returns the variance that is left.
 */
static float fit_weights(const covariances *cov, const fitted_predictor *fit, int taps, int signals,
                         const signal_fit *signal, size_t column, float *weights) {
    const int8_t *delta = fit->deltas[order_slot(fit->order, column)];
    const uint8_t *lag = fit->lags[order_slot(fit->order, column)];
    const int n = taps + signals - (signals == 2 && is_head(fit->order, column));
    double m[FIT_TERMS * (FIT_TERMS + 1)];
    double right[FIT_TERMS];
    double solution[FIT_TERMS];
    double trace = 0;
    for (int a = 0; a < n; a++) {
        double *row = m + a * (n + 1);
        for (int b = 0; b < n; b++) {
            if (a < taps && b < taps) {
                row[b] = covariance(cov, column, delta[a], lag[a], delta[b], lag[b]);
            } else if (a >= taps && b >= taps) {
                row[b] = signals_covariance(signal, a - taps, b - taps, column);
            } else {
                const int tap = a < taps ? a : b;
                row[b] = signal->with_taps[(column * MAX_SIGNALS + (size_t)((a < taps ? b : a) - taps)) * SIGNAL_PAIRS +
                                           (size_t)tap + 1];
            }
        }
        right[a] = row[n] = a < taps ? covariance(cov, column, 0, 0, delta[a], lag[a])
                                     : signal->with_taps[(column * MAX_SIGNALS + (size_t)(a - taps)) * SIGNAL_PAIRS];
        trace += row[a];
    }
    for (int a = 0; a < n; a++) {
        m[a * (n + 1) + a] += (a < taps ? 1e-5 * trace / n : 0) + 1e-4;
    }
    memset(weights, 0, COLUMN_WEIGHTS * sizeof(float));
    const float variance = covariance(cov, column, 0, 0, 0, 0);
    if (!solve(m, n, solution)) {
        return variance;
    }
    double left = variance;
    for (int a = 0; a < n; a++) {
        left -= solution[a] * right[a];
        weights[a < taps ? a : FIT_TERMS + a - taps] = (float)solution[a];
    }
    return (float)left;
}

/*
 * The share of each column of a slot in the noise that its columns have in
 * common, from the correlations of what the taps leave: the covariances of one
 * common factor, found in four steps of a power iteration.
 */
static double find_shares(signal_fit *fit, unsigned slot, float *correlations) {
    size_t column[MAX_SLOT_COLUMNS];
    size_t n = 0;
    for (size_t j = 0; j < fit->columns; j++) {
        if (order_slot(fit->order, j) == slot) {
            column[n++] = j;
        }
    }
    float deviation[MAX_SLOT_COLUMNS];
    float weight[MAX_SLOT_COLUMNS];
    float next[MAX_SLOT_COLUMNS];
    double deviations = 0;
    memset(correlations, 0, n * n * sizeof(float));
    for (size_t block = 0; block < fit->blocks; block++) {
        for (size_t a = 0; a < n; a++) {
            for (size_t b = a; b < n; b++) {
                correlations[a * n + b] += dot_rows(series(fit->missed, block, fit->columns, column[a]) + FIT_HISTORY,
                                                    series(fit->missed, block, fit->columns, column[b]) + FIT_HISTORY);
            }
        }
    }
    for (size_t a = 0; a < n; a++) {
        for (size_t b = a; b < n; b++) {
            correlations[a * n + b] /= (float)(fit->blocks * FIT_ROWS);
        }
        deviation[a] = sqrtf(correlations[a * n + a]) + 0.3f;
        deviations += deviation[a];
        weight[a] = 1;
    }
    for (size_t a = 0; a < n; a++) {
        correlations[a * n + a] = 0;
        for (size_t b = a + 1; b < n; b++) {
            correlations[a * n + b] /= deviation[a] * deviation[b];
            correlations[b * n + a] = correlations[a * n + b];
        }
    }
    double strength = 0;
    for (int round = 0; round < 4; round++) {
        double total = 0;
        for (size_t a = 0; a < n; a++) {
            next[a] = DZ_DISPATCH(dot_floats, correlations + a * n, weight, n);
            total += next[a];
        }
        double squares = 0;
        if (round == 3) {
            double fourth_powers = 0;
            for (size_t a = 0; a < n; a++) {
                squares += weight[a] * next[a];
                fourth_powers += pow(weight[a], 4);
            }
            /* The diagonal, which was set to 0, would have added the fourth powers. */
            strength = squares / (1 - fourth_powers + 1e-9);
            break;
        }
        for (size_t a = 0; a < n; a++) {
            weight[a] = fmaxf(total > 0 ? next[a] : -next[a], 0);
            squares += weight[a] * weight[a];
        }
        const float norm = (float)sqrt(squares) + 1e-9f;
        for (size_t a = 0; a < n; a++) {
            weight[a] /= norm;
        }
    }
    for (size_t a = 0; a < n; a++) {
        const double loading = fmin(weight[a] * sqrt(fmax(strength, 0)), 0.95) + 0.02;
        fit->shares[column[a]] = (float)(loading / (1 - loading * loading) / deviation[a]);
    }
    return deviations;
}

/* Computes the signals and the weights V from the first taps of fit, whose weights are in signal. */
static void find_signals(signal_fit *signal, const fitted_predictor *fit, int taps, float *correlations) {
    const size_t period = signal->order.period;
    const size_t columns = signal->columns;
    const double samples = (double)(signal->blocks * FIT_ROWS);
    for (size_t b = 0; b < signal->blocks; b++) {
        for (size_t j = 0; j < columns; j++) {
            const unsigned slot = order_slot(signal->order, j);
            float *missed = series(signal->missed, b, columns, j);
            memcpy(missed, series(signal->values, b, columns, j), BLOCK_ROWS * sizeof(float));
            for (int k = 0; k < taps; k++) {
                const int64_t source = (int64_t)j + fit->deltas[slot][k];
                if (source >= 0 && source < (int64_t)columns) {
                    DZ_DISPATCH(add_scaled_floats, missed + MAX_TAP_LAG,
                                series(signal->values, b, columns, (size_t)source) + MAX_TAP_LAG -
                                    fit->lags[slot][k],
                                -signal->weights[j * COLUMN_WEIGHTS + (size_t)k], BLOCK_ROWS - MAX_TAP_LAG);
                }
            }
        }
    }
    double deviations = 0;
    for (unsigned slot = 0; slot < slot_count(signal->order); slot++) {
        deviations += find_shares(signal, slot, correlations);
    }
    /* The shared signal is scaled to a deviation of 32, or that of a mean column, so that rounding it to an integer costs little. */
    const double target = fmax(32, deviations / (double)columns);
    for (size_t s = 0; s < period; s++) {
        double sum = 0;
        for (size_t b = 0; b < signal->blocks; b++) {
            float *shared = series(signal->shared, b, period, s);
            memset(shared, 0, BLOCK_ROWS * sizeof(float));
            for (size_t j = first_column(signal->order, s); j < columns; j += period) {
                DZ_DISPATCH(add_scaled_floats, shared + MAX_TAP_LAG,
                            series(signal->missed, b, columns, j) + MAX_TAP_LAG, signal->shares[j],
                            BLOCK_ROWS - MAX_TAP_LAG);
            }
            sum += dot_rows(shared + FIT_HISTORY, shared + FIT_HISTORY);
        }
        double scale = target / (sqrt(sum / samples) + 1e-6);
        scale = scale > 1e4 ? 0 : scale;
        for (size_t j = first_column(signal->order, s); j < columns; j += period) {
            signal->shares[j] *= (float)scale;
        }
        for (size_t i = 0; i < signal->blocks * BLOCK_ROWS; i++) {
            const size_t b = i / BLOCK_ROWS;
            series(signal->shared, b, period, s)[i % BLOCK_ROWS] *= (float)scale;
        }
    }
    for (size_t s = 0; s < period; s++) {
        /* The source of each of the 8 earlier values: a position in the same row, or in the row before. */
        size_t position[SIGNAL_HISTORY];
        size_t lag[SIGNAL_HISTORY];
        double m[SIGNAL_HISTORY * (SIGNAL_HISTORY + 1)];
        double solution[SIGNAL_HISTORY] = {0};
        double trace = 0;
        for (size_t a = 0; a < SIGNAL_HISTORY; a++) {
            position[a] = (s + period - 1 - a) % period;
            lag[a] = s < a + 1;
        }
        for (size_t a = 0; a < SIGNAL_HISTORY; a++) {
            for (size_t c = a; c <= SIGNAL_HISTORY; c++) {
                double sum = 0;
                for (size_t b = 0; b < signal->blocks; b++) {
                    const size_t other = c < SIGNAL_HISTORY ? position[c] : s;
                    sum += dot_rows(series(signal->shared, b, period, position[a]) + FIT_HISTORY - lag[a],
                                    series(signal->shared, b, period, other) + FIT_HISTORY -
                                        (c < SIGNAL_HISTORY ? lag[c] : 0));
                }
                m[a * (SIGNAL_HISTORY + 1) + c] = sum;
                if (c < SIGNAL_HISTORY) {
                    m[c * (SIGNAL_HISTORY + 1) + a] = sum;
                }
            }
            trace += m[a * (SIGNAL_HISTORY + 1) + a];
        }
        for (size_t a = 0; a < SIGNAL_HISTORY; a++) {
            m[a * (SIGNAL_HISTORY + 1) + a] += 1e-3 * trace / SIGNAL_HISTORY + 1e-3;
        }
        if (!solve(m, SIGNAL_HISTORY, solution)) {
            memset(solution, 0, sizeof(solution));
        }
        double magnitude = 0;
        for (size_t a = 0; a < SIGNAL_HISTORY; a++) {
            magnitude += fabs(solution[a]);
        }
        /* The sum of the products with 14 fraction bits then fits in 32 bits. */
        const double limit = magnitude > 3.9 ? 3.9 / magnitude : 1;
        for (size_t a = 0; a < SIGNAL_HISTORY; a++) {
            signal->history[s][a] = (float)fmax(-1.99, fmin(1.99, solution[a] * limit));
        }
        double squares = 1e-9;
        double with_head = 0;
        for (size_t b = 0; b < signal->blocks; b++) {
            float *predicted = series(signal->predicted, b, period, s);
            float *head = series(signal->head, b, period, s);
            memset(predicted, 0, BLOCK_ROWS * sizeof(float));
            memset(head, 0, BLOCK_ROWS * sizeof(float));
            for (size_t a = 0; a < SIGNAL_HISTORY; a++) {
                DZ_DISPATCH(add_scaled_floats, predicted + FIT_HISTORY,
                            series(signal->shared, b, period, position[a]) + FIT_HISTORY - lag[a],
                            signal->history[s][a], FIT_ROWS);
            }
            for (size_t j = first_column(signal->order, s); j < columns && is_head(signal->order, j); j += period) {
                DZ_DISPATCH(add_scaled_floats, head + FIT_HISTORY,
                            series(signal->missed, b, columns, j) + FIT_HISTORY, signal->shares[j], FIT_ROWS);
            }
            squares += dot_rows(predicted + FIT_HISTORY, predicted + FIT_HISTORY);
            with_head += dot_rows(predicted + FIT_HISTORY, head + FIT_HISTORY);
        }
        for (size_t b = 0; b < signal->blocks; b++) {
            /* The residuals of the first columns do not hold the part of signal 0 that their weights remove. */
            DZ_DISPATCH(add_scaled_floats, series(signal->head, b, period, s) + FIT_HISTORY,
                        series(signal->predicted, b, period, s) + FIT_HISTORY, (float)(-with_head / squares),
                        FIT_ROWS);
        }
        for (int pair = 0; pair < 3; pair++) {
            float *first = pair == 2 ? signal->head : signal->predicted;
            float *second = pair == 0 ? signal->predicted : signal->head;
            float sum = 0;
            for (size_t b = 0; b < signal->blocks; b++) {
                sum += dot_rows(series(first, b, period, s) + FIT_HISTORY, series(second, b, period, s) + FIT_HISTORY);
            }
            signal->squares[s][pair] = sum / (float)samples;
        }
    }
}

static void free_signals(signal_fit *signal) {
    free(signal->values);
    free(signal->history);
    free(signal->squares);
}

/* Allocates the arrays of signal, and fills the values. */
static int start_signals(const int16_t *x, const covariances *cov, fit_blocks blocks, slot_order order,
                         signal_fit *signal) {
    const size_t columns = cov->columns;
    const size_t by_column = blocks.count * columns * BLOCK_ROWS;
    const size_t by_position = blocks.count * order.period * BLOCK_ROWS;
    memset(signal, 0, sizeof(*signal));
    signal->order = order;
    signal->columns = columns;
    signal->blocks = blocks.count;
    signal->values = malloc((2 * by_column + 3 * by_position + (2 + COLUMN_WEIGHTS + MAX_SIGNALS * SIGNAL_PAIRS) * columns) * sizeof(float));
    signal->history = malloc(order.period * sizeof(*signal->history));
    signal->squares = malloc(order.period * sizeof(*signal->squares));
    if (signal->values == NULL || signal->history == NULL || signal->squares == NULL) {
        return DZ_ERROR_ALLOCATION;
    }
    signal->missed = signal->values + by_column;
    signal->shared = signal->missed + by_column;
    signal->predicted = signal->shared + by_position;
    signal->head = signal->predicted + by_position;
    signal->shares = signal->head + by_position;
    signal->variance = signal->shares + columns;
    signal->weights = signal->variance + columns;
    signal->with_taps = signal->weights + COLUMN_WEIGHTS * columns;
    for (size_t b = 0; b < blocks.count; b++) {
        for (size_t first = 0; first < BLOCK_ROWS; first += 16) {
            const size_t end = (size_t)min_u64(first + 16, BLOCK_ROWS);
            for (size_t j = 0; j < columns; j++) {
                float *values = series(signal->values, b, columns, j);
                for (size_t r = first; r < end; r++) {
                    values[r] = (float)x[(b * blocks.step + r) * columns + j] - cov->means[j];
                }
            }
        }
    }
    return DZ_OK;
}

/*
 * The weights and the signals of a predictor depend on each other, so they are
 * fitted in turn, until a pass saves less than PASS_GAIN bits per value.
 * Signals are used if they lower the cost of the predictor below that of least,
 * which is then replaced.
 */
#define FIRST_DISTANCE 3
#define MAX_PASSES 6
#define PASS_GAIN 0.003

/*
 * Adds signals to fit, which has FIT_TERMS taps, if they pay. signal then holds
 * the signals and the weights.
 */
static void fit_signals(const covariances *cov, tap_workspace *work, float *correlations, signal_fit *signal,
                        slot_order order, fitted_predictor *least) {
    const size_t columns = cov->columns;
    fitted_predictor with = {0};
    /* Taps far away can stand in for the shared signal, so the signals are first sought in what near taps leave. */
    choose_taps(cov, order, FIRST_DISTANCE, NULL, work, &with);
    for (size_t j = 0; j < columns; j++) {
        fit_weights(cov, &with, FIT_TERMS - 1, 0, NULL, j, signal->weights + j * COLUMN_WEIGHTS);
    }
    find_signals(signal, &with, FIT_TERMS - 1, correlations);
    choose_taps(cov, order, FIT_DISTANCE, signal, work, &with);
    if (predictor_cost(&with, columns) >= predictor_cost(least, columns)) {
        return;
    }
    *least = with;
    fitted_predictor *fit = least;
    double before = 0;
    for (int pass = 0; pass < MAX_PASSES; pass++) {
        double bits = 0;
        find_tap_covariances(signal, fit);
        for (size_t j = 0; j < columns; j++) {
            const float left =
                fit_weights(cov, fit, fit->taps, fit->signals, signal, j, signal->weights + j * COLUMN_WEIGHTS);
            bits += 0.5 / 0.69314718055994531 * log(fmax(left, 0) + 0.0833);
        }
        if (pass == MAX_PASSES - 1 || (pass > 0 && before - bits < PASS_GAIN * (double)columns)) {
            break;
        }
        before = bits;
        find_signals(signal, fit, fit->taps, correlations);
    }
}

static size_t fitted_content_size(const fitted_predictor *fit, size_t columns) {
    const size_t period = fit->order.period;
    const size_t signals = (size_t)fit->signals;
    return 12 + 2 * slot_count(fit->order) * (size_t)fit->taps + (2 * FIT_TERMS + 6) * columns +
           (signals > 0 ? 2 * columns + 2 * period * (SIGNAL_HISTORY + signals) : 0);
}

/* v rounded to an integer of at most the given magnitude, and -limit if v is not a number. */
static int32_t round_within(double v, double limit) {
    return (int32_t)lrint(v > -limit ? fmin(v, limit) : -limit);
}

/* Writes the content of a predictor section. signal holds the weights, and if fit has signals, the signals. */
static void write_predictor(const covariances *cov, const fitted_predictor *fit, const signal_fit *signal,
                            uint8_t *content) {
    const slot_order order = fit->order;
    const size_t columns = cov->columns;
    const size_t taps = (size_t)fit->taps;
    const size_t signals = (size_t)fit->signals;
    const double unit = 1 << WEIGHT_FRACTION_BITS;
    const double largest = 32000;
    /* The scale of the shares: the largest power of 2 for which those of no position add up to more than largest. */
    double most = 1e-9;
    for (size_t s = 0; s < order.period && signals > 0; s++) {
        double sum = 0;
        for (size_t j = first_column(order, s); j < columns; j += order.period) {
            sum += fabs(signal->shares[j]);
        }
        most = fmax(most, sum);
    }
    const int shift = signals > 0 ? (int)fmax(0, fmin(MAX_SIGNAL_SHIFT, floor(log2(largest / most)))) : 0;
    const double scale = fmin(1 << shift, largest / most);
    write_le(content, order.period, 2);
    write_le(content + 2, order.width, 2);
    write_le(content + 4, order.first, 2);
    write_le(content + 6, taps, 2);
    write_le(content + 8, signals, 2);
    write_le(content + 10, (uint64_t)shift, 2);
    uint8_t *out = content + 12;
    for (size_t slot = 0; slot < slot_count(order); slot++) {
        for (size_t k = 0; k < taps; k++) {
            *out++ = (uint8_t)fit->deltas[slot][k];
            *out++ = fit->lags[slot][k];
        }
    }
    uint8_t *weights = out;
    uint8_t *offsets = weights + 2 * FIT_TERMS * columns;
    uint8_t *means = offsets + 4 * columns;
    uint8_t *shares = means + 2 * columns;
    uint8_t *history = shares + 2 * columns;
    uint8_t *feedback = history + 2 * SIGNAL_HISTORY * order.period;
    for (size_t j = 0; j < columns; j++) {
        const float *weight = signal->weights + j * COLUMN_WEIGHTS;
        double offset = cov->means[j];
        for (size_t k = 0; k < FIT_TERMS; k++) {
            const int32_t q = round_within(weight[k < taps ? k : FIT_TERMS + k - taps] * unit, largest);
            write_planes(weights, FIT_TERMS * columns, 2, k * columns + j, (uint16_t)q);
            const int64_t source = k < taps ? (int64_t)j + fit->deltas[order_slot(order, j)][k] : -1;
            if (source >= 0 && source < (int64_t)columns) {
                offset -= q * (double)cov->means[source] / unit;
            }
        }
        /* A prediction is rounded down, so half of a unit is added. */
        write_planes(offsets, columns, 4, j, (uint32_t)round_within(offset * unit + unit / 2, 1e9));
        write_planes(means, columns, 2, j, (uint16_t)lrint(cov->means[j]));
        if (signals > 0) {
            write_planes(shares, columns, 2, j, (uint16_t)round_within(signal->shares[j] * scale, largest));
        }
    }
    for (size_t s = 0; s < order.period && signals > 0; s++) {
        for (size_t i = 0; i < SIGNAL_HISTORY; i++) {
            const int32_t q = round_within(signal->history[s][i] * (1 << SIGNAL_FRACTION_BITS), 32767);
            write_planes(history, order.period * SIGNAL_HISTORY, 2, s * SIGNAL_HISTORY + i, (uint16_t)q);
        }
        for (size_t g = 0; g < signals; g++) {
            double sum = 0;
            for (size_t j = first_column(order, s); j < columns; j += order.period) {
                sum += (double)read_i16_planes(shares, columns, j) *
                       read_i16_planes(weights, FIT_TERMS * columns, (taps + g) * columns + j) / unit;
            }
            write_planes(feedback, order.period * signals, 2, s * signals + g, (uint16_t)round_within(sum, largest));
        }
    }
}

/*
 * Lists the slot orders to compare (section 8): that of the caller, or those of
 * Neuropixels 1.0 and 2.0, and for rows of few columns, for which a short period
 * is faster to decode, a period of 8 in which every column is a slot. The orders
 * of the probes are left out if their vectors would be mostly empty. If first
 * is DZ_SLOT_FIRST_FIND, every multiple of 8 is tried for a period that does not
 * divide the columns.
 */
static unsigned list_orders(slot_order given, size_t columns, slot_order *orders) {
    const slot_order known[3] = {{24, 2, 0}, {32, 2, 0}, {8, 1, 0}};
    const unsigned from = given.period == 0 && columns <= FEW_COLUMNS ? 2 : 0;
    const unsigned end = given.period != 0 ? 1 : columns <= FEW_COLUMNS ? 3 : 2;
    unsigned count = 0;
    for (unsigned i = from; i < end; i++) {
        slot_order order = given.period != 0 ? given : known[i];
        if (order.period > columns && given.period == 0) {
            order.period = (unsigned)columns; /* at most 8, with a width of 1 */
        }
        if (given.first != DZ_SLOT_FIRST_FIND) {
            order.first = given.first;
            if (order.first < order.period) {
                orders[count++] = order;
            }
            continue;
        }
        for (order.first = 0; order.first < order.period && (order.first == 0 || columns % order.period != 0);
             order.first += 8) {
            orders[count++] = order;
        }
    }
    return count;
}

#define MAX_ORDERS (MAX_SLOT_PERIOD / 8)

/* The most columns that a slot of an order has. */
static size_t largest_slot(slot_order order, size_t columns) {
    size_t most = 0;
    for (unsigned slot = 0; slot < slot_count(order); slot++) {
        size_t count = 0;
        for (size_t j = 0; j < columns; j++) {
            count += order_slot(order, j) == slot;
        }
        most = count > most ? count : most;
    }
    return most;
}

/*
 * Fits a predictor to the rows x of a chunk, which hold its codes if it has a
 * value map, with signals only if try_signals is not 0. Sets *content to the
 * content of its section, which the caller frees, and *size to its size, or
 * leaves *content NULL if no order fits.
 */
static int fit_predictor(const int16_t *x, size_t rows, size_t columns, slot_order given, int try_signals,
                         uint8_t **content, size_t *size) {
    covariances cov = {0};
    slot_order orders[MAX_ORDERS];
    const unsigned count = list_orders(given, columns, orders);
    const fit_blocks blocks = choose_blocks(rows, columns);
    signal_fit signal = {0};
    fitted_predictor *fits = malloc(MAX_ORDERS * sizeof(*fits));
    tap_workspace *work = malloc(sizeof(*work));
    float *correlations = malloc(MAX_SLOT_COLUMNS * MAX_SLOT_COLUMNS * sizeof(float));
    int status = fits == NULL || work == NULL || correlations == NULL
                     ? DZ_ERROR_ALLOCATION
                     : find_covariances(x, rows, columns, blocks, &cov);
    if (status == DZ_OK && count > 0) {
        /* The order that predicts best is the one to seek signals in, and may differ from the one that costs least without. */
        unsigned best = 0;
        unsigned least = 0;
        for (unsigned i = 0; i < count; i++) {
            choose_taps(&cov, orders[i], FIT_DISTANCE, NULL, work, &fits[i]);
            best = fits[i].bits < fits[best].bits ? i : best;
            least = predictor_cost(&fits[i], columns) < predictor_cost(&fits[least], columns) ? i : least;
        }
        const slot_order order = fits[best].order;
        fitted_predictor *fit = &fits[least];
        /* The shared signal needs whole blocks, 8 positions for its earlier values, and several columns to average. */
        const int possible = try_signals && blocks.rows == FIT_ROWS && order.period >= SIGNAL_HISTORY &&
                             columns >= HEAD_PERIODS * (size_t)order.period &&
                             largest_slot(order, columns) <= MAX_SLOT_COLUMNS;
        const fit_blocks none = {0, 0, 0};
        status = start_signals(x, &cov, possible ? blocks : none, order, &signal);
        if (status == DZ_OK && possible) {
            fit_signals(&cov, work, correlations, &signal, order, fit);
        }
        if (status == DZ_OK) {
            for (size_t j = 0; j < columns && fit->signals == 0; j++) {
                fit_weights(&cov, fit, FIT_TERMS, 0, NULL, j, signal.weights + j * COLUMN_WEIGHTS);
            }
            *size = fitted_content_size(fit, columns);
            *content = malloc(*size);
            if (*content == NULL) {
                status = DZ_ERROR_ALLOCATION;
            } else {
                write_predictor(&cov, fit, &signal, *content);
            }
        }
    }
    free_signals(&signal);
    free(fits);
    free(work);
    free(correlations);
    free_covariances(&cov);
    return status;
}

/*
 * One set of weights for all columns, for chunks whose columns are alike, such
 * as images. The slots are SHARED_PERIOD columns with a width of 1, and differ
 * only in the taps that they allow in the row to be predicted. The weights are
 * fitted to samples of SHARED_RUN columns that follow each other in a row.
 */
#define SHARED_PERIOD 16
#define SHARED_DISTANCE 3
#define SHARED_RUN 16
#define SHARED_RUNS 2048
/* The value to predict, the distances to the left in its row, and each distance at the other lags. */
#define SHARED_FEATURES (1 + SHARED_DISTANCE + (FIT_LAGS - 1) * (2 * SHARED_DISTANCE + 1))
/* The least distance between the lowest value of a chunk and the next one for which the lowest marks missing values. */
#define FILL_DISTANCE 100
/* The part of the values that a mark of missing values takes at least, as a power of 2 to divide by. */
#define FILL_SHARE_SHIFT 10

typedef struct shared_fit {
    int delta[SHARED_FEATURES], lag[SHARED_FEATURES];
    double products[SHARED_FEATURES][SHARED_FEATURES];
    int32_t mean;
} shared_fit;

/* Whether the lowest value of a chunk marks missing values, as -999 or -9999 often does. Sets *fill to it. */
static int find_fill(const int16_t *x, size_t count, int16_t *fill) {
    int16_t lowest = INT16_MAX;
    for (size_t i = 0; i < count; i++) {
        lowest = x[i] < lowest ? x[i] : lowest;
    }
    int16_t next = INT16_MAX;
    size_t found = 0;
    for (size_t i = 0; i < count; i++) {
        const int16_t other = x[i] == lowest ? INT16_MAX : x[i];
        found += x[i] == lowest;
        next = other < next ? other : next;
    }
    *fill = lowest;
    return found > count >> FILL_SHARE_SHIFT && found < count && next - lowest > FILL_DISTANCE;
}

/*
 * Takes the samples and their products. A run is left out if it or a source
 * of it is missing. Returns DZ_OK, 1 if there are too few samples, or a
 * negative status code.
 */
static int sample_products(const int16_t *x, size_t rows, size_t columns, shared_fit *fit) {
    const size_t per_row = (columns - 2 * SHARED_DISTANCE) / SHARED_RUN;
    const size_t first_row = FIT_LAGS - 1;
    const size_t available = (rows - first_row) * per_row;
    const size_t runs = (size_t)min_u64(available, SHARED_RUNS);
    int16_t fill;
    const int has_fill = find_fill(x, rows * columns, &fill);
    double sample[SHARED_RUN][SHARED_FEATURES];
    const int16_t **kept = malloc(SHARED_RUNS * sizeof(*kept));
    if (kept == NULL) {
        return DZ_ERROR_ALLOCATION;
    }
    size_t count = 0;
    double sum = 0;
    for (size_t i = 0; i < runs; i++) {
        /* One run in each of runs equal parts of the rows, at places spread by the golden ratio. */
        const size_t r = first_row + (size_t)((uint64_t)i * (rows - first_row) / runs);
        const size_t place = runs == available ? i % per_row : (size_t)(((uint64_t)((uint32_t)i * UINT32_C(2654435769)) * per_row) >> 32);
        const int16_t *run = x + r * columns + SHARED_DISTANCE + place * SHARED_RUN;
        int missing = 0;
        for (size_t l = 0; l < FIT_LAGS && has_fill; l++) {
            const int16_t *source = run - l * columns - SHARED_DISTANCE;
            for (size_t c = 0; c < SHARED_RUN + 2 * SHARED_DISTANCE; c++) {
                missing |= source[c] == fill;
            }
        }
        if (!missing) {
            kept[count++] = run;
            for (size_t c = 0; c < SHARED_RUN; c++) {
                sum += run[c];
            }
        }
    }
    if (count >= SHARED_FEATURES) {
        fit->mean = (int32_t)lrint(sum / (double)(count * SHARED_RUN));
        for (size_t i = 0; i < count; i++) {
            for (size_t f = 0; f < SHARED_FEATURES; f++) {
                const int16_t *source = kept[i] - (size_t)fit->lag[f] * columns + fit->delta[f];
                for (size_t c = 0; c < SHARED_RUN; c++) {
                    sample[c][f] = source[c] - fit->mean;
                }
            }
            for (size_t c = 0; c < SHARED_RUN; c++) {
                for (size_t a = 0; a < SHARED_FEATURES; a++) {
                    for (size_t b = 0; b <= a; b++) {
                        fit->products[a][b] += sample[c][a] * sample[c][b];
                    }
                }
            }
        }
        for (size_t a = 0; a < SHARED_FEATURES; a++) {
            for (size_t b = 0; b < a; b++) {
                fit->products[b][a] = fit->products[a][b];
            }
        }
    }
    free(kept);
    return count >= SHARED_FEATURES ? DZ_OK : 1;
}

/* The sum of the squares that n features with the given weights leave. */
static double left_by(const shared_fit *fit, const int *feature, int n, const double *weights) {
    double left = fit->products[0][0];
    for (int a = 0; a < n; a++) {
        left -= 2 * weights[a] * fit->products[0][feature[a]];
        for (int b = 0; b < n; b++) {
            left += weights[a] * weights[b] * fit->products[feature[a]][feature[b]];
        }
    }
    return left;
}

/*
 * The weights of n features that leave the least, and what they leave. If
 * whole is not 0, the weights add up to 1.
 */
static double solve_shared(const shared_fit *fit, const int *feature, int n, int whole, double *weights) {
    double m[FIT_TERMS * (FIT_TERMS + 1)];
    double ones[FIT_TERMS];
    for (int right = 0; right <= whole; right++) {
        for (int a = 0; a < n; a++) {
            for (int b = 0; b < n; b++) {
                m[a * (n + 1) + b] = fit->products[feature[a]][feature[b]];
            }
            m[a * (n + 1) + a] *= 1 + 1e-10;
            m[a * (n + 1) + a] += 1e-6;
            m[a * (n + 1) + n] = right ? 1 : fit->products[0][feature[a]];
        }
        if (!solve(m, n, right ? ones : weights)) {
            return HUGE_VAL;
        }
    }
    if (whole) {
        double missing = 1;
        double sum = 0;
        for (int a = 0; a < n; a++) {
            missing -= weights[a];
            sum += ones[a];
        }
        for (int a = 0; a < n; a++) {
            weights[a] += missing * ones[a] / sum;
        }
    }
    return left_by(fit, feature, n, weights);
}

/* What weights leave once they are rounded to multiples of 1 / 1024, of which the largest takes the rest of a sum of 1 if whole is not 0. */
static double round_shared(const shared_fit *fit, const int *feature, int n, int whole, double *weights) {
    const double unit = 1 << WEIGHT_FRACTION_BITS;
    double sum = 0;
    int largest = 0;
    for (int a = 0; a < n; a++) {
        weights[a] = round_within(weights[a] * unit, 32000) / unit;
        sum += weights[a];
        largest = fabs(weights[a]) > fabs(weights[largest]) ? a : largest;
    }
    if (whole) {
        weights[largest] += 1 - sum;
    }
    return left_by(fit, feature, n, weights);
}

/* The weights of n features, rounded, with a sum of 1 if that leaves less. All are 0 if none can be found. */
static void weigh_shared(const shared_fit *fit, const int *feature, int n, float *weights) {
    double least = HUGE_VAL;
    memset(weights, 0, COLUMN_WEIGHTS * sizeof(float));
    for (int whole = 0; whole <= 1 && n > 0; whole++) {
        double tried[FIT_TERMS];
        if (solve_shared(fit, feature, n, whole, tried) == HUGE_VAL) {
            continue;
        }
        const double left = round_shared(fit, feature, n, whole, tried);
        if (left < least) {
            least = left;
            for (int a = 0; a < n; a++) {
                weights[a] = (float)tried[a];
            }
        }
    }
}

/*
 * Chooses the features of a slot, one after the other. Each is the one that
 * leaves the least, given those before it.
 */
static void choose_features(const shared_fit *fit, int slot, int *chosen) {
    uint8_t used[SHARED_FEATURES] = {1};
    for (int f = 1; f < SHARED_FEATURES; f++) {
        used[f] = fit->lag[f] == 0 && slot + fit->delta[f] < 0;
    }
    for (int k = 0; k < FIT_TERMS; k++) {
        double least = HUGE_VAL;
        int best = SHARED_FEATURES - 1;
        while (used[best]) {
            best--;
        }
        for (int f = 1; f < SHARED_FEATURES; f++) {
            double weights[FIT_TERMS];
            if (used[f]) {
                continue;
            }
            chosen[k] = f;
            const double left = solve_shared(fit, chosen, k + 1, 0, weights);
            if (left < least) {
                least = left;
                best = f;
            }
        }
        chosen[k] = best;
        used[best] = 1;
    }
}

/* fit_predictor for one set of weights. Leaves *content NULL if the chunk has too few columns, rows or values that are not missing. */
static int fit_shared(const int16_t *x, size_t rows, size_t columns, uint8_t **content, size_t *size) {
    if (columns < 2 * SHARED_PERIOD) {
        return DZ_OK;
    }
    shared_fit fit = {0};
    size_t n = 1;
    for (int l = 0; l < FIT_LAGS; l++) {
        for (int d = -SHARED_DISTANCE; d <= (l == 0 ? -1 : SHARED_DISTANCE); d++) {
            fit.delta[n] = d;
            fit.lag[n++] = l;
        }
    }
    int status = sample_products(x, rows, columns, &fit);
    if (status != DZ_OK) {
        return status == 1 ? DZ_OK : status;
    }
    fitted_predictor *out = calloc(1, sizeof(*out));
    covariances cov = {columns, malloc(columns * sizeof(float)), NULL};
    signal_fit signal = {0};
    signal.weights = malloc(columns * COLUMN_WEIGHTS * sizeof(float));
    if (out == NULL || cov.means == NULL || signal.weights == NULL) {
        status = DZ_ERROR_ALLOCATION;
    } else {
        out->order = (slot_order){SHARED_PERIOD, 1, 0};
        out->taps = FIT_TERMS;
        int chosen[FIT_TERMS] = {0};
        float slot_weights[COLUMN_WEIGHTS];
        for (int slot = 0; slot < SHARED_PERIOD; slot++) {
            /* From slot SHARED_DISTANCE on, every distance to the left is allowed, so the slots are the same. */
            if (slot <= SHARED_DISTANCE) {
                choose_features(&fit, slot, chosen);
                weigh_shared(&fit, chosen, FIT_TERMS, slot_weights);
            }
            for (int k = 0; k < FIT_TERMS; k++) {
                out->deltas[slot][k] = (int8_t)fit.delta[chosen[k]];
                out->lags[slot][k] = (uint8_t)fit.lag[chosen[k]];
            }
            for (size_t j = (size_t)slot; j < columns; j += SHARED_PERIOD) {
                float *weights = signal.weights + j * COLUMN_WEIGHTS;
                memcpy(weights, slot_weights, sizeof(slot_weights));
                if (j >= SHARED_DISTANCE && j + SHARED_DISTANCE < columns) {
                    continue;
                }
                /* A column at an edge has weights of its own for the sources that exist. */
                int inside[FIT_TERMS];
                int place[FIT_TERMS];
                int count = 0;
                for (int k = 0; k < FIT_TERMS; k++) {
                    const int64_t source = (int64_t)j + out->deltas[slot][k];
                    if (source >= 0 && source < (int64_t)columns) {
                        inside[count] = chosen[k];
                        place[count++] = k;
                    }
                }
                float few[COLUMN_WEIGHTS];
                weigh_shared(&fit, inside, count, few);
                memset(weights, 0, COLUMN_WEIGHTS * sizeof(float));
                for (int k = 0; k < count; k++) {
                    weights[place[k]] = few[k];
                }
            }
        }
        for (size_t j = 0; j < columns; j++) {
            cov.means[j] = (float)fit.mean;
        }
        *size = fitted_content_size(out, columns);
        *content = malloc(*size);
        if (*content == NULL) {
            status = DZ_ERROR_ALLOCATION;
        } else {
            write_predictor(&cov, out, &signal, *content);
        }
    }
    free(out);
    free(cov.means);
    free(signal.weights);
    return status;
}
