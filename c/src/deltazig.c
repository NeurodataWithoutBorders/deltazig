/* The deltazig library: encoding and decoding of chunks of SPEC.md version 0.1. */

#include "deltazig.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <zstd.h>

/* XXH3 is compiled into this file, with no symbols of its own and no allocation. */
#define XXH_INLINE_ALL
#define XXH_NO_STDLIB
/* Each update keeps the sums on the stack, as gcc does by default. With clang on an M1, hashing then takes about half as long. */
#define XXH3_STREAM_USE_STACK 1
#ifdef DZ_NO_SIMD
#define XXH_VECTOR XXH_SCALAR
#endif
#include <xxhash.h>

#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "deltazig is built for little-endian processors only"
#endif

/* The number of rows that load_rows and store_rows copy at a time. */
#define ROWS_PER_COPY 32u

/* What mode 1 does to a row: nothing, the transform of one axis that takes the whole row, or that of section 5.1 in general. */
typedef enum haar_kind { HAAR_IDENTITY, HAAR_WHOLE_ROW, HAAR_ALONG_AXES } haar_kind;

/*
 * The Haar transform of a row (section 5.1). The axes are those of the row,
 * without the axes of one element, and with neighboring axes that are not Haar
 * axes joined into one, which changes neither the positions nor the values.
 * ndim is at least 2 if kind is HAAR_ALONG_AXES, because a plan of one axis is
 * HAAR_WHOLE_ROW.
 */
typedef struct haar_plan {
    haar_kind kind;
    unsigned ndim;
    int levels;
    size_t length[DZ_MAX_NDIM];
    size_t stride[DZ_MAX_NDIM];
    uint8_t haar[DZ_MAX_NDIM];
} haar_plan;

/* The active length of an axis at a level (level 0 is the first): its length halved level times, rounded up. */
static size_t active_length(const haar_plan *plan, int level, unsigned axis) {
    size_t n = plan->length[axis];
    return plan->haar[axis] ? ((n - 1) >> level) + 1 : n;
}

static size_t region_offset(const haar_plan *plan, const size_t *index) {
    size_t offset = 0;
    for (unsigned d = 0; d < plan->ndim; d++) {
        offset += index[d] * plan->stride[d];
    }
    return offset;
}

/*
 * Moves index to the next position of the active region of a level along the
 * axes other than axis and the last one, or returns 0 after the last position.
 */
static int next_line(const haar_plan *plan, int level, unsigned axis, size_t *index) {
    for (unsigned d = plan->ndim - 1; d-- > 0;) {
        if (d == axis) {
            continue;
        }
        if (++index[d] < active_length(plan, level, d)) {
            return 1;
        }
        index[d] = 0;
    }
    return 0;
}

/*
 * The hash of section 6.2 of a tile. The decoder adds rows to it soon after it
 * writes them, while they are in the L1 cache.
 */
typedef struct tile_hash {
    XXH3_state_t state;
} tile_hash;

/* The bytes of decoded rows that are added to the hash at a time, or one row if that is more. */
#define HASHED_BYTES 8192u

static void hash_bytes(tile_hash *hash, const void *bytes, size_t size) {
    XXH3_64bits_update(&hash->state, bytes, size);
}

/* Starts the hash of a tile with the header of its chunk. */
static void start_hash(tile_hash *hash, const uint8_t *header, size_t header_size) {
    XXH3_INITSTATE(&hash->state);
    XXH3_64bits_reset(&hash->state);
    hash_bytes(hash, header, header_size);
}

static uint32_t finish_hash(const tile_hash *hash) {
    return (uint32_t)XXH3_64bits_digest(&hash->state);
}

/*
 * Called after each row that a kernel decodes: end is the end of the row, and
 * *hashed that of the last row that is in the hash. The rows are consecutive.
 */
static inline void hash_rows(tile_hash *hash, const uint8_t **hashed, const void *end, int is_last) {
    const size_t size = (size_t)((const uint8_t *)end - *hashed);
    if (size >= HASHED_BYTES || is_last) {
        hash_bytes(hash, *hashed, size);
        *hashed = end;
    }
}

#define DZ_BITS 8
#include "kernels.h"
#undef DZ_BITS
#define DZ_BITS 16
#include "kernels.h"
#undef DZ_BITS
#define DZ_BITS 32
#include "kernels.h"
#undef DZ_BITS
#define DZ_BITS 64
#include "kernels.h"
#undef DZ_BITS

#define FIXED_HEADER_SIZE 24u
#define MAX_TILE_ELEMENTS (UINT64_C(1) << 27)
#define ZSTD_FRAME_MAGIC UINT32_C(0xFD2FB528)
#define MAX_ZSTD_WINDOW (UINT64_C(1) << 27)
#define CODING_STORED 0
#define CODING_ZERO 1
#define CODING_ZSTD 2
/* Each part of a workspace starts at a multiple of this many bytes from its start, which malloc aligns for any element type. */
#define PART_OFFSET_MULTIPLE 64u

/* A buffer that grows and keeps its memory for the next chunk. */
typedef struct buffer {
    uint8_t *data;
    size_t size;
} buffer;

struct dz_context {
    ZSTD_DCtx *dctx;
    ZSTD_CCtx *cctx;
    buffer work;
    buffer map;       /* the content of a value map section, and the arrays of its value_map */
    buffer predictor; /* the content of a predictor section */
    buffer plan;      /* the arrays of a predict_plan */
};

dz_context *dz_context_create(void) {
    dz_context *context = calloc(1, sizeof(*context));
    if (context == NULL) {
        return NULL;
    }
    context->dctx = ZSTD_createDCtx();
    context->cctx = ZSTD_createCCtx();
    if (context->dctx == NULL || context->cctx == NULL) {
        dz_context_free(context);
        return NULL;
    }
    return context;
}

void dz_context_free(dz_context *context) {
    if (context == NULL) {
        return;
    }
    ZSTD_freeDCtx(context->dctx);
    ZSTD_freeCCtx(context->cctx);
    free(context->work.data);
    free(context->map.data);
    free(context->predictor.data);
    free(context->plan.data);
    free(context);
}

const char *dz_status_string(int status) {
    switch (status) {
    case DZ_OK: return "success";
    case DZ_ERROR_CHUNK_TOO_SHORT: return "the chunk is shorter than 24 bytes";
    case DZ_ERROR_MAGIC_OR_VERSION: return "the magic does not match, or the version is not supported";
    case DZ_ERROR_HEADER_FIELD: return "dtype, ndim, delta_axis, value_map, predictor, checksum, haar_axes or block_rows is invalid";
    case DZ_ERROR_HEADER_TOO_SHORT: return "the chunk is shorter than the header";
    case DZ_ERROR_SHAPE: return "a dimension is 0, or the number of elements or the decoded size exceeds 2^64 - 1";
    case DZ_ERROR_TILES: return "group_columns differs from C, or a tile has more than 2^27 elements";
    case DZ_ERROR_DIRECTORY: return "the header, the sections and the directory exceed 2^64 - 1 bytes, or the chunk is shorter than them";
    case DZ_ERROR_UNKNOWN_MODE_OR_CODING: return "a mode or a plane coding is not known or not allowed, or a reserved bit of a transform byte is set";
    case DZ_ERROR_PLANE_LENGTH: return "a stored or zero plane has the wrong length";
    case DZ_ERROR_PAYLOAD_LENGTH: return "the sum of the lengths of the low bits and the planes differs from the length of the payload";
    case DZ_ERROR_SECTION: return "the value map section or the predictor section is not valid";
    case DZ_ERROR_ZSTD_PLANE: return "a zstd plane is not valid";
    case DZ_ERROR_CHECKSUM: return "the values of a tile do not have the checksum of its directory entry";
    case DZ_ERROR_OUTPUT_TOO_SMALL: return "the output buffer is too small";
    case DZ_ERROR_ALLOCATION: return "memory could not be allocated";
    case DZ_ERROR_ARGUMENT: return "an argument is not valid";
    case DZ_ERROR_SIZE_LIMIT: return "a size does not fit in size_t";
    case DZ_ERROR_ZSTD_COMPRESS: return "zstd compression failed";
    default: return "unknown status";
    }
}

/* Little-endian integers and arithmetic without wrapping around. */

static uint32_t read_u32(const uint8_t *p) {
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

static uint64_t read_le(const uint8_t *p, size_t size) {
    uint64_t v = 0;
    for (size_t i = 0; i < size; i++) {
        v |= (uint64_t)p[i] << (8 * i);
    }
    return v;
}

static void write_le(uint8_t *p, uint64_t v, size_t size) {
    for (size_t i = 0; i < size; i++) {
        p[i] = (uint8_t)(v >> (8 * i));
    }
}

/* Sets *out to a * b and returns 0, or returns 1 if the product exceeds 2^64 - 1. */
static int mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0 && b > UINT64_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static int add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (b > UINT64_MAX - a) {
        return 1;
    }
    *out = a + b;
    return 0;
}

static uint64_t min_u64(uint64_t a, uint64_t b) {
    return a < b ? a : b;
}

static uint64_t align_up(uint64_t n) {
    return (n + PART_OFFSET_MULTIPLE - 1) / PART_OFFSET_MULTIPLE * PART_OFFSET_MULTIPLE;
}

#include "sections.h"

static int valid_dtype(uint8_t dtype) {
    return (dtype & 0xEC) == 0;
}

static unsigned dtype_bytes(uint8_t dtype) {
    return 1u << (dtype & 3);
}

/* The number of rows of tile t (section 4). With G = C, tile t is row block t. */
static uint64_t tile_rows(const dz_info *info, uint64_t t) {
    return min_u64(info->block_rows, info->rows - t * info->block_rows);
}

/* The size of an entry of the tile directory (section 6.2). */
static unsigned directory_entry_size(unsigned planes, int checksum) {
    return 1u + 5u * planes + (checksum ? 4u : 0u);
}

/* Section 7, condition 3: whether the axes are valid for a chunk of ndim dimensions, from 1 to 32. */
static int valid_axes(unsigned ndim, uint8_t delta_axis, uint32_t haar_axes) {
    if ((uint64_t)haar_axes >> ndim != 0) {
        return 0;
    }
    return delta_axis == DZ_NO_DELTA_AXIS || (delta_axis < ndim && ((haar_axes >> delta_axis) & 1u) == 0);
}

/*
 * The products of the dimensions before and after the difference axis, whose
 * product is C. Without a difference axis, the chunk is one row, in C order.
 */
static void row_layout(unsigned ndim, const uint64_t *shape, uint8_t delta_axis, uint64_t *outer, uint64_t *inner) {
    *outer = 1;
    *inner = 1;
    for (unsigned d = 0; d < ndim; d++) {
        if (delta_axis == DZ_NO_DELTA_AXIS || d > delta_axis) {
            *inner *= shape[d];
        } else if (d < delta_axis) {
            *outer *= shape[d];
        }
    }
}

/* The transform of mode 1 for the rows of a chunk with valid axes and rows of at most 2^27 elements. */
static haar_plan plan_haar(unsigned ndim, const uint64_t *shape, uint8_t delta_axis, uint32_t haar_axes) {
    haar_plan plan;
    memset(&plan, 0, sizeof(plan));
    unsigned count = 0;
    for (unsigned d = 0; d < ndim; d++) {
        if (d == delta_axis || shape[d] == 1) {
            continue;
        }
        uint8_t haar = (haar_axes >> d) & 1u;
        if (haar) {
            int levels = 0;
            for (uint64_t n = shape[d]; n >= 2; n -= n / 2) {
                levels++;
            }
            plan.levels = levels > plan.levels ? levels : plan.levels;
            count++;
        } else if (plan.ndim > 0 && !plan.haar[plan.ndim - 1]) {
            plan.length[plan.ndim - 1] *= (size_t)shape[d];
            continue;
        }
        plan.length[plan.ndim] = (size_t)shape[d];
        plan.haar[plan.ndim] = haar;
        plan.ndim++;
    }
    size_t stride = 1;
    for (unsigned d = plan.ndim; d-- > 0;) {
        plan.stride[d] = stride;
        stride *= plan.length[d];
    }
    plan.kind = count == 0 ? HAAR_IDENTITY : plan.ndim == 1 ? HAAR_WHOLE_ROW : HAAR_ALONG_AXES;
    return plan;
}

/* The fields of a transform byte (section 6.2), and the length of the low bits of n values (section 6.3). */
static int transform_mode(uint8_t transform) {
    return transform & 3;
}

static unsigned transform_split(uint8_t transform) {
    return (transform >> 2) & 7u;
}

static uint64_t low_bits_length(uint64_t n, unsigned split) {
    return (n * split + 7) / 8; /* n <= 2^27 */
}

/*
 * Section 6.3: the low split bits of each of n bytes of plane 0, packed with
 * value i at bit i * split. Groups of 8 values take split bytes, written from
 * a 64-bit integer in little-endian byte order.
 */
static void pack_low_bits(const uint8_t *restrict plane, size_t n, unsigned split, uint8_t *restrict out) {
    const unsigned mask = (1u << split) - 1;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t bits = 0;
        for (unsigned j = 0; j < 8; j++) {
            bits |= (uint64_t)(plane[i + j] & mask) << (j * split);
        }
        memcpy(out, &bits, split);
        out += split;
    }
    if (i < n) {
        uint64_t bits = 0;
        for (unsigned j = 0; i + j < n; j++) {
            bits |= (uint64_t)(plane[i + j] & mask) << (j * split);
        }
        memcpy(out, &bits, ((n - i) * split + 7) / 8);
    }
}

/*
 * Section 5, step 4, on the byte planes of a tile of n values: packs the low
 * bits into low, and replaces the planes of z by those of h = z >>> split.
 * Byte k of h takes the high bits of byte k of z and the low bits of byte
 * k + 1, so the planes are rewritten from plane 0 up.
 */
static void split_planes(uint8_t *const *planes, unsigned count, size_t n, unsigned split, uint8_t *low) {
    pack_low_bits(planes[0], n, split, low);
    for (unsigned k = 0; k + 1 < count; k++) {
        uint8_t *restrict plane = planes[k];
        const uint8_t *restrict above = planes[k + 1];
        for (size_t i = 0; i < n; i++) {
            plane[i] = (uint8_t)((plane[i] >> split) | (above[i] << (8 - split)));
        }
    }
    uint8_t *top = planes[count - 1];
    for (size_t i = 0; i < n; i++) {
        top[i] = (uint8_t)(top[i] >> split);
    }
}

/*
 * The inverse of split_planes: replaces the planes of h by those of
 * z = ((h << split) mod 2^w) OR l, with l read from the packed low bits.
 * Byte k of z takes the low bits of byte k of h and the high bits of byte
 * k - 1, so the planes are rewritten from the top down. The bits that the
 * shift moves out of the top plane are discarded.
 */
static void merge_planes(uint8_t *const *planes, unsigned count, size_t n, unsigned split, const uint8_t *low) {
    for (unsigned k = count - 1; k >= 1; k--) {
        uint8_t *restrict plane = planes[k];
        const uint8_t *restrict below = planes[k - 1];
        for (size_t i = 0; i < n; i++) {
            plane[i] = (uint8_t)((plane[i] << split) | (below[i] >> (8 - split)));
        }
    }
    const unsigned mask = (1u << split) - 1;
    uint8_t *restrict plane = planes[0];
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t bits = 0;
        memcpy(&bits, low, split);
        low += split;
        for (unsigned j = 0; j < 8; j++) {
            plane[i + j] = (uint8_t)(((unsigned)plane[i + j] << split) | (unsigned)((bits >> (j * split)) & mask));
        }
    }
    if (i < n) {
        uint64_t bits = 0;
        memcpy(&bits, low, ((n - i) * split + 7) / 8);
        for (unsigned j = 0; i + j < n; j++) {
            plane[i + j] = (uint8_t)(((unsigned)plane[i + j] << split) | (unsigned)((bits >> (j * split)) & mask));
        }
    }
}

/* Section 7, conditions 1 to 6: the header. */
static int check_header(const uint8_t *chunk, size_t size, dz_info *info, size_t *header_size) {
    if (size < FIXED_HEADER_SIZE) {
        return DZ_ERROR_CHUNK_TOO_SHORT;
    }
    if (memcmp(chunk, "DZIG", 4) != 0 || chunk[4] != DZ_FORMAT_VERSION_MAJOR ||
        chunk[5] != DZ_FORMAT_VERSION_MINOR) {
        return DZ_ERROR_MAGIC_OR_VERSION;
    }
    memset(info, 0, sizeof(*info));
    info->dtype = chunk[6];
    info->ndim = chunk[7];
    info->delta_axis = chunk[8];
    info->value_map = chunk[9];
    info->predictor = chunk[10];
    info->checksum = chunk[11];
    info->block_rows = read_u32(chunk + 12);
    info->group_columns = read_u32(chunk + 16);
    info->haar_axes = read_u32(chunk + 20);
    if (!valid_dtype(info->dtype) || info->ndim == 0 || info->ndim > DZ_MAX_NDIM ||
        !valid_axes(info->ndim, info->delta_axis, info->haar_axes) || info->value_map > DZ_VALUE_MAP_STEP ||
        info->predictor > 1 || ((info->value_map != 0 || info->predictor != 0) && info->dtype != DZ_INT16 && info->dtype != DZ_UINT16) ||
        info->checksum > 1 || info->block_rows == 0) {
        return DZ_ERROR_HEADER_FIELD;
    }
    *header_size = FIXED_HEADER_SIZE + 8u * info->ndim;
    if (size < *header_size) {
        return DZ_ERROR_HEADER_TOO_SHORT;
    }
    uint64_t elements = 1;
    int overflow = 0;
    for (unsigned d = 0; d < info->ndim; d++) {
        info->shape[d] = read_le(chunk + FIXED_HEADER_SIZE + 8u * d, 8);
        if (info->shape[d] == 0) {
            return DZ_ERROR_SHAPE;
        }
    }
    for (unsigned d = 0; d < info->ndim && !overflow; d++) {
        overflow = mul_u64(elements, info->shape[d], &elements);
    }
    if (overflow || mul_u64(elements, dtype_bytes(info->dtype), &info->decoded_size)) {
        return DZ_ERROR_SHAPE;
    }
    info->rows = info->delta_axis == DZ_NO_DELTA_AXIS ? 1 : info->shape[info->delta_axis];
    info->columns = elements / info->rows;
    if (info->group_columns != info->columns) {
        return DZ_ERROR_TILES;
    }
    /* columns = G < 2^32 and min(N, B) < 2^32, so the product fits. */
    if (min_u64(info->rows, info->block_rows) * info->columns > MAX_TILE_ELEMENTS) {
        return DZ_ERROR_TILES;
    }
    info->tiles = (info->rows - 1) / info->block_rows + 1;
    return DZ_OK;
}

/* Where the parts of a chunk after its header lie. A section that the chunk does not have has a frame of length 0. */
typedef struct chunk_parts {
    size_t map_frame, map_length;
    size_t predictor_frame, predictor_length;
    size_t directory, payload;
} chunk_parts;

/* Reads the length of a section at *position, sets the start and the length of its frame, and moves *position past it. */
static int find_section(const uint8_t *chunk, size_t size, size_t *position, size_t *frame, size_t *length) {
    if (size - *position < 8) {
        return DZ_ERROR_DIRECTORY;
    }
    uint64_t declared = read_le(chunk + *position, 8);
    *position += 8;
    if (declared > size - *position) {
        return DZ_ERROR_DIRECTORY;
    }
    *frame = *position;
    *length = (size_t)declared;
    *position += *length;
    return DZ_OK;
}

/* Section 7, conditions 7 to 10: the lengths of the sections, and the directory. */
static int check_directory(const uint8_t *chunk, size_t size, const dz_info *info, size_t header_size,
                           chunk_parts *parts) {
    memset(parts, 0, sizeof(*parts));
    size_t start = header_size;
    int status = DZ_OK;
    if (info->value_map != DZ_VALUE_MAP_NONE) {
        status = find_section(chunk, size, &start, &parts->map_frame, &parts->map_length);
    }
    if (status == DZ_OK && info->predictor != 0) {
        status = find_section(chunk, size, &start, &parts->predictor_frame, &parts->predictor_length);
    }
    if (status != DZ_OK) {
        return status;
    }
    unsigned planes = dtype_bytes(info->dtype);
    uint64_t entry_size = directory_entry_size(planes, info->checksum);
    uint64_t directory_size, end;
    if (mul_u64(info->tiles, entry_size, &directory_size) ||
        add_u64(start, directory_size, &end) || size < end) {
        return DZ_ERROR_DIRECTORY;
    }
    /* end <= size, so every offset below fits in size_t. */
    const uint8_t *directory = chunk + start;
    const int last_mode = info->predictor != 0 ? DZ_MODE_PREDICT : DZ_MODE_HAAR;
    for (uint64_t t = 0; t < info->tiles; t++) {
        const uint8_t *entry = directory + t * entry_size;
        if (transform_mode(entry[0]) > last_mode || (entry[0] >> 5) != 0) {
            return DZ_ERROR_UNKNOWN_MODE_OR_CODING;
        }
        for (unsigned k = 0; k < planes; k++) {
            if (entry[1 + 5 * k] > CODING_ZSTD) {
                return DZ_ERROR_UNKNOWN_MODE_OR_CODING;
            }
        }
    }
    for (uint64_t t = 0; t < info->tiles; t++) {
        const uint8_t *entry = directory + t * entry_size;
        uint64_t plane_size = tile_rows(info, t) * info->columns;
        for (unsigned k = 0; k < planes; k++) {
            uint8_t coding = entry[1 + 5 * k];
            uint32_t length = read_u32(entry + 2 + 5 * k);
            if ((coding == CODING_STORED && length != plane_size) || (coding == CODING_ZERO && length != 0)) {
                return DZ_ERROR_PLANE_LENGTH;
            }
        }
    }
    uint64_t total = 0;
    for (uint64_t t = 0; t < info->tiles; t++) {
        const uint8_t *entry = directory + t * entry_size;
        if (add_u64(total, low_bits_length(tile_rows(info, t) * info->columns, transform_split(entry[0])), &total)) {
            return DZ_ERROR_PAYLOAD_LENGTH;
        }
        for (unsigned k = 0; k < planes; k++) {
            if (add_u64(total, read_u32(entry + 2 + 5 * k), &total)) {
                return DZ_ERROR_PAYLOAD_LENGTH;
            }
        }
    }
    if (total != size - end) {
        return DZ_ERROR_PAYLOAD_LENGTH;
    }
    parts->directory = start;
    parts->payload = (size_t)end;
    return DZ_OK;
}

int dz_inspect(const void *chunk, size_t chunk_size, dz_info *info) {
    dz_info local;
    size_t header_size;
    chunk_parts parts;
    if (chunk == NULL && chunk_size != 0) {
        return DZ_ERROR_ARGUMENT;
    }
    if (info == NULL) {
        info = &local;
    }
    int status = check_header(chunk, chunk_size, info, &header_size);
    if (status == DZ_OK) {
        status = check_directory(chunk, chunk_size, info, header_size, &parts);
    }
    return status;
}

/*
 * Section 6.3: checks the conditions on a zstd frame that takes length bytes,
 * and sets *content to the content size that it declares. Returns 0 if a
 * condition does not hold.
 */
static int check_zstd_frame(const uint8_t *data, size_t length, uint64_t *content) {
    if (length < 5 || read_u32(data) != ZSTD_FRAME_MAGIC) {
        return 0;
    }
    uint8_t descriptor = data[4];
    unsigned content_size_flag = descriptor >> 6;
    unsigned single_segment = (descriptor >> 5) & 1u;
    unsigned reserved_bit = (descriptor >> 3) & 1u;
    unsigned dictionary_id_flag = descriptor & 3u;
    if (reserved_bit) {
        return 0;
    }
    size_t position = 5;
    uint64_t window_size = 0;
    if (!single_segment) {
        if (position >= length) {
            return 0;
        }
        uint8_t window_descriptor = data[position++];
        uint64_t window_base = UINT64_C(1) << (10 + (window_descriptor >> 3));
        window_size = window_base + (window_base / 8) * (window_descriptor & 7u);
    }
    static const size_t dictionary_id_sizes[4] = {0, 1, 2, 4};
    size_t dictionary_id_size = dictionary_id_sizes[dictionary_id_flag];
    if (length - position < dictionary_id_size) {
        return 0;
    }
    if (read_le(data + position, dictionary_id_size) != 0) {
        return 0;
    }
    position += dictionary_id_size;
    static const size_t content_size_sizes[4] = {0, 2, 4, 8};
    size_t content_size_size = content_size_sizes[content_size_flag];
    if (content_size_flag == 0 && single_segment) {
        content_size_size = 1;
    }
    if (content_size_size == 0 || length - position < content_size_size) {
        return 0;
    }
    uint64_t content_size = read_le(data + position, content_size_size);
    if (content_size_size == 2) {
        content_size += 256;
    }
    if (single_segment) {
        window_size = content_size;
    }
    if (window_size > MAX_ZSTD_WINDOW) {
        return 0;
    }
    size_t frame_size = ZSTD_findFrameCompressedSize(data, length);
    if (ZSTD_isError(frame_size) || frame_size != length) {
        return 0;
    }
    *content = content_size;
    return 1;
}

/* Decodes a frame that check_zstd_frame has checked into out, of the size of its content. Returns 0 if it is not valid. */
static int decode_zstd_frame(dz_context *context, const uint8_t *data, size_t length, size_t content, uint8_t *out) {
    size_t decoded = ZSTD_decompressDCtx(context->dctx, out, content, data, length);
    return !ZSTD_isError(decoded) && decoded == content;
}

/* Makes a buffer hold at least size bytes, whose values are not kept. */
static int reserve(buffer *b, uint64_t size) {
    if (size > SIZE_MAX) {
        return DZ_ERROR_SIZE_LIMIT;
    }
    if (size <= b->size) {
        return DZ_OK;
    }
    uint8_t *data = malloc((size_t)size);
    if (data == NULL) {
        return DZ_ERROR_ALLOCATION;
    }
    free(b->data);
    b->data = data;
    b->size = (size_t)size;
    return DZ_OK;
}

/* load_rows and store_rows of kernels.h, for elements of planes bytes. */
static void load_tile(const uint8_t *x, size_t outer, size_t length, size_t inner, size_t rows, unsigned planes,
                      void *out) {
    switch (planes) {
    case 1: load_rows_8(x, outer, length, inner, rows, out); break;
    case 2: load_rows_16((const uint16_t *)x, outer, length, inner, rows, out); break;
    case 4: load_rows_32((const uint32_t *)x, outer, length, inner, rows, out); break;
    default: load_rows_64((const uint64_t *)x, outer, length, inner, rows, out); break;
    }
}

static void store_tile(const void *in, size_t outer, size_t length, size_t inner, size_t rows, unsigned planes,
                       uint8_t *x) {
    switch (planes) {
    case 1: store_rows_8(in, outer, length, inner, rows, x); break;
    case 2: store_rows_16(in, outer, length, inner, rows, (uint16_t *)x); break;
    case 4: store_rows_32(in, outer, length, inner, rows, (uint32_t *)x); break;
    default: store_rows_64(in, outer, length, inner, rows, (uint64_t *)x); break;
    }
}

/* Section 7, condition 11, for the value map section of a chunk that check_directory has checked. */
static int decode_map(dz_context *context, const uint8_t *frame, size_t length, const dz_info *info, value_map *map) {
    uint64_t size;
    if (!check_zstd_frame(frame, length, &size) || size > largest_map_content(info->value_map, info->rows, info->columns)) {
        return DZ_ERROR_SECTION;
    }
    uint64_t arrays_size = map_arrays_size(info->value_map, size, info->columns);
    uint64_t total;
    if (add_u64(arrays_size, size, &total)) {
        return DZ_ERROR_SIZE_LIMIT;
    }
    int status = reserve(&context->map, total);
    if (status != DZ_OK) {
        return status;
    }
    uint8_t *content = context->map.data + (size_t)arrays_size;
    if (!decode_zstd_frame(context, frame, length, (size_t)size, content)) {
        return DZ_ERROR_SECTION;
    }
    return parse_map(info->value_map, content, (size_t)size, info->rows, (size_t)info->columns, context->map.data, map);
}

/* Lays out a predictor for the kernels, in the plan buffer of the context. */
static int make_plan(dz_context *context, const predictor *p, size_t columns, predict_plan *plan) {
    uint64_t size = measure_plan(p, columns, plan);
    /* The arrays start at a multiple of 64 bytes, so that no vector of them is in two cache lines. */
    int status = reserve(&context->plan, size + 63);
    if (status == DZ_OK) {
        uint8_t *data = context->plan.data;
        fill_plan(p, data + (64 - (uintptr_t)data % 64) % 64, (size_t)size, plan);
    }
    return status;
}

/* The same as decode_map for the predictor section, whose content stays in the predictor buffer of the context. */
static int decode_predictor(dz_context *context, const uint8_t *frame, size_t length, uint64_t rows,
                            size_t columns, predictor *p) {
    uint64_t size;
    if (!check_zstd_frame(frame, length, &size) || size > section_limit(rows, columns)) {
        return DZ_ERROR_SECTION;
    }
    int status = reserve(&context->predictor, size);
    if (status != DZ_OK) {
        return status;
    }
    if (!decode_zstd_frame(context, frame, length, (size_t)size, context->predictor.data)) {
        return DZ_ERROR_SECTION;
    }
    return parse_predictor(context->predictor.data, (size_t)size, columns, p);
}

/* The highest bit of a 16-bit value. Inverting it adds 2^15, or subtracts it, modulo 2^16. */
#define HIGHEST_BIT 0x8000u

static void invert_bits(const uint16_t *in, uint16_t *out, size_t count, uint16_t bits) {
    for (size_t i = 0; i < count; i++) {
        out[i] = (uint16_t)(in[i] ^ bits);
    }
}

static int decode_rows(dz_context *context, const uint8_t *chunk, size_t chunk_size, uint64_t first_row,
                       uint64_t row_count, int whole_chunk, uint8_t *values, size_t values_capacity,
                       dz_info *info) {
    size_t header_size;
    chunk_parts parts;
    int status = check_header(chunk, chunk_size, info, &header_size);
    if (status != DZ_OK) {
        return status;
    }
    status = check_directory(chunk, chunk_size, info, header_size, &parts);
    if (status != DZ_OK) {
        return status;
    }
    if (whole_chunk) {
        row_count = info->rows;
    }
    unsigned planes = dtype_bytes(info->dtype);
    if (first_row > info->rows || row_count > info->rows - first_row ||
        (uintptr_t)values % planes != 0) {
        return DZ_ERROR_ARGUMENT;
    }
    uint64_t row_bytes = info->columns * planes; /* at most the decoded size */
    uint64_t output_size;
    if (mul_u64(row_count, row_bytes, &output_size) || output_size > values_capacity) {
        return DZ_ERROR_OUTPUT_TOO_SMALL;
    }
    value_map map_storage;
    const value_map *map = NULL;
    if (info->value_map != DZ_VALUE_MAP_NONE) {
        status = decode_map(context, chunk + parts.map_frame, parts.map_length, info, &map_storage);
        if (status != DZ_OK) {
            return status;
        }
        map = &map_storage;
    }
    predictor fields;
    predict_plan prediction;
    if (info->predictor != 0) {
        status = decode_predictor(context, chunk + parts.predictor_frame, parts.predictor_length, info->rows,
                                  (size_t)info->columns, &fields);
        if (status == DZ_OK) {
            status = make_plan(context, &fields, (size_t)info->columns, &prediction);
        }
        if (status != DZ_OK) {
            return status;
        }
    }
    /* Sections 5.2 to 5.4 are for signed values, so 2^15 is added to those of a uint16 chunk that uses them. */
    const uint16_t inverted = info->dtype == DZ_UINT16 && (info->value_map != 0 || info->predictor != 0) ? HIGHEST_BIT : 0;
    if (row_count == 0) {
        return DZ_OK;
    }

    /*
     * Workspace: a buffer for each plane, the rows of decode_tile, two rows of
     * acc, and, if the rows are not consecutive in the output, the decoded rows
     * of a tile. A tile and a row hold at most 2^27 elements, so each size is less
     * than 2^34 bytes, but the total can exceed SIZE_MAX where size_t has 32 bits.
     */
    uint64_t outer, inner;
    row_layout(info->ndim, info->shape, info->delta_axis, &outer, &inner);
    haar_plan plan = plan_haar(info->ndim, info->shape, info->delta_axis, info->haar_axes);
    uint64_t tile_elements = min_u64(info->rows, info->block_rows) * info->columns;
    uint64_t plane_stride = align_up(tile_elements);
    uint64_t row_work = align_up((2 * info->columns + 4) * planes);
    uint64_t acc_size = align_up(2 * row_bytes);
    /* A checksum is that of a whole tile, so a tile of which only some rows are asked for is decoded to the workspace. */
    const uint64_t last_end = min_u64(info->rows, ((first_row + row_count - 1) / info->block_rows + 1) * info->block_rows);
    const int cut = first_row % info->block_rows != 0 || first_row + row_count != last_end;
    uint64_t rows_size = outer > 1 || (info->checksum && cut) ? align_up(tile_elements * planes) : 0;
    uint64_t work_size = planes * plane_stride + row_work + acc_size + rows_size;
    status = reserve(&context->work, work_size);
    if (status != DZ_OK) {
        return status;
    }
    uint8_t *work = context->work.data;
    void *row = work + (size_t)(planes * plane_stride);
    void *acc = work + (size_t)(planes * plane_stride + row_work);
    void *tile_values = work + (size_t)(planes * plane_stride + row_work + acc_size);

    uint64_t entry_size = directory_entry_size(planes, info->checksum);
    const uint8_t *directory = chunk + parts.directory;
    uint64_t end_row = first_row + row_count;
    uint64_t first_tile = first_row / info->block_rows;
    uint64_t last_tile = (end_row - 1) / info->block_rows;
    size_t offset = parts.payload;
    int checksums_match = 1;
    /* check_directory has checked that the low bits and the planes of every tile end within the chunk. */
    for (uint64_t t = 0; t < first_tile; t++) {
        const uint8_t *entry = directory + t * entry_size;
        offset += (size_t)low_bits_length(tile_rows(info, t) * info->columns, transform_split(entry[0]));
        for (unsigned k = 0; k < planes; k++) {
            offset += read_u32(entry + 2 + 5 * k);
        }
    }
    for (uint64_t t = first_tile; t <= last_tile; t++) {
        const uint8_t *entry = directory + t * entry_size;
        const haar_plan *tile_plan = transform_mode(entry[0]) == DZ_MODE_HAAR ? &plan : NULL;
        unsigned split = transform_split(entry[0]);
        uint64_t tile_start = t * info->block_rows;
        uint64_t rows = tile_rows(info, t);
        size_t plane_size = (size_t)(rows * info->columns);
        const uint8_t *low = chunk + offset;
        offset += (size_t)low_bits_length(plane_size, split);
        const uint8_t *plane_data[8];
        uint8_t *buffers[8];
        for (unsigned k = 0; k < planes; k++) {
            uint8_t coding = entry[1 + 5 * k];
            uint32_t length = read_u32(entry + 2 + 5 * k);
            uint8_t *plane_buffer = work + (size_t)(k * plane_stride);
            buffers[k] = plane_buffer;
            if (coding == CODING_STORED && split == 0) {
                plane_data[k] = chunk + offset;
            } else if (coding == CODING_STORED) {
                memcpy(plane_buffer, chunk + offset, plane_size);
                plane_data[k] = plane_buffer;
            } else if (coding == CODING_ZERO) {
                memset(plane_buffer, 0, plane_size);
                plane_data[k] = plane_buffer;
            } else {
                uint64_t content;
                if (!check_zstd_frame(chunk + offset, length, &content) || content != plane_size ||
                    !decode_zstd_frame(context, chunk + offset, length, plane_size, plane_buffer)) {
                    return DZ_ERROR_ZSTD_PLANE;
                }
                plane_data[k] = plane_buffer;
            }
            offset += length;
        }
        if (split != 0) {
            /* Every plane is now in its buffer. */
            merge_planes(buffers, planes, plane_size, split, low);
        }
        /* first and last are at most rows, which is at most 2^27. */
        size_t first = (size_t)(first_row > tile_start ? first_row - tile_start : 0);
        size_t last = (size_t)min_u64(rows, end_row - tile_start);
        /* Where row first of the tile starts in values, and where decode_tile writes the rows. */
        uint8_t *destination = values + (size_t)((tile_start + first - first_row) * inner * planes);
        size_t columns = (size_t)info->columns;
        /* The rows that are decoded, which start at out. */
        const int whole = info->checksum || (first == 0 && last == rows);
        const size_t from = whole ? 0 : first;
        const size_t to = whole ? (size_t)rows : last;
        const int apart = outer > 1 || to - from != last - first;
        uint8_t *out = apart ? tile_values : destination;
        /* The kernels hash the rows that they write, which are the values of the chunk unless a later step changes them. */
        const int predicted = transform_mode(entry[0]) == DZ_MODE_PREDICT;
        tile_hash hash;
        tile_hash *kernel_hash = NULL;
        if (info->checksum) {
            start_hash(&hash, chunk, header_size);
            const int complete = predicted ? map == NULL || map->exceptions == 0 : map == NULL && inverted == 0;
            kernel_hash = complete ? &hash : NULL;
        }
        if (predicted) {
            DZ_DISPATCH(decode_predicted, &prediction, map, plane_data[0], plane_data[1], from, to, (int16_t *)(void *)out,
                        inverted, kernel_hash);
        } else {
            switch (planes) {
            case 1: decode_tile_8(plane_data, columns, tile_plan, from, to, out, row, acc, kernel_hash); break;
            case 2: decode_tile_16(plane_data, columns, tile_plan, from, to, (uint16_t *)(void *)out, row, acc, kernel_hash); break;
            case 4: decode_tile_32(plane_data, columns, tile_plan, from, to, (uint32_t *)(void *)out, row, acc, kernel_hash); break;
            default: decode_tile_64(plane_data, columns, tile_plan, from, to, (uint64_t *)(void *)out, row, acc, kernel_hash); break;
            }
            if (map != NULL) {
                DZ_DISPATCH(map_rows, map, (int16_t *)(void *)out, to - from, columns, row);
            }
            if (inverted != 0) {
                invert_bits((uint16_t *)(void *)out, (uint16_t *)(void *)out, (to - from) * columns, inverted);
            }
        }
        if (map != NULL && map->exceptions != 0) {
            correct_exceptions(map, tile_start + from, to - from, columns, (int16_t *)(void *)out);
        }
        if (info->checksum) {
            if (kernel_hash == NULL) {
                hash_bytes(&hash, out, plane_size * planes);
            }
            if (finish_hash(&hash) != read_u32(entry + entry_size - 4)) {
                checksums_match = 0;
            }
        }
        const uint8_t *asked = out + (first - from) * (size_t)row_bytes;
        if (apart && outer == 1) {
            memcpy(destination, asked, (last - first) * (size_t)row_bytes);
        } else if (apart) {
            store_tile(asked, (size_t)outer, (size_t)row_count, (size_t)inner, last - first, planes, destination);
        }
    }
    return checksums_match ? DZ_OK : DZ_ERROR_CHECKSUM;
}

int dz_decode(dz_context *context, const void *chunk, size_t chunk_size, void *values, size_t values_capacity,
              dz_info *info) {
    dz_info local;
    if (context == NULL || (chunk == NULL && chunk_size != 0) || (values == NULL && values_capacity != 0)) {
        return DZ_ERROR_ARGUMENT;
    }
    return decode_rows(context, chunk, chunk_size, 0, 0, 1, values, values_capacity, info ? info : &local);
}

int dz_decode_rows(dz_context *context, const void *chunk, size_t chunk_size, uint64_t first_row,
                   uint64_t row_count, void *values, size_t values_capacity, dz_info *info) {
    dz_info local;
    if (context == NULL || (chunk == NULL && chunk_size != 0) || (values == NULL && values_capacity != 0)) {
        return DZ_ERROR_ARGUMENT;
    }
    return decode_rows(context, chunk, chunk_size, first_row, row_count, 0, values, values_capacity,
                       info ? info : &local);
}

/* Encoding. */

#include "fit.h"

dz_encode_options dz_default_options(void) {
    dz_encode_options options = {0, DZ_MODE_TRIAL, 1, 0, DZ_SPLIT_TRIAL, 0, DZ_HAAR_AXES_DEFAULT,
                                 DZ_VALUE_MAP_AUTO, DZ_PREDICTOR_OFF, 0, 0, DZ_SLOT_FIRST_FIND};
    return options;
}

/* Checks the type, shape and difference axis of a chunk to encode, and sets the numbers of rows and columns. */
static int check_shape(uint8_t dtype, uint8_t ndim, const uint64_t *shape, uint8_t delta_axis, uint64_t *rows,
                       uint64_t *columns) {
    if (!valid_dtype(dtype) || ndim == 0 || ndim > DZ_MAX_NDIM || shape == NULL ||
        !valid_axes(ndim, delta_axis, 0)) {
        return DZ_ERROR_ARGUMENT;
    }
    uint64_t elements = 1;
    for (unsigned d = 0; d < ndim; d++) {
        if (shape[d] == 0 || mul_u64(elements, shape[d], &elements)) {
            return DZ_ERROR_ARGUMENT;
        }
    }
    uint64_t size;
    if (mul_u64(elements, dtype_bytes(dtype), &size)) {
        return DZ_ERROR_ARGUMENT;
    }
    *rows = delta_axis == DZ_NO_DELTA_AXIS ? 1 : shape[delta_axis];
    *columns = elements / *rows;
    if (*columns > MAX_TILE_ELEMENTS) {
        return DZ_ERROR_ARGUMENT;
    }
    if (size > SIZE_MAX) {
        return DZ_ERROR_SIZE_LIMIT;
    }
    return DZ_OK;
}

uint32_t dz_recommended_block_rows(uint8_t dtype, uint8_t ndim, const uint64_t *shape, uint8_t delta_axis) {
    uint64_t chunk_rows, columns;
    if (check_shape(dtype, ndim, shape, delta_axis, &chunk_rows, &columns) != DZ_OK) {
        return 0;
    }
    uint64_t row_bytes = columns * dtype_bytes(dtype);
    uint64_t by_cache = min_u64(2000, 1536000 / row_bytes);
    uint64_t by_tile_bytes = (65536 + row_bytes - 1) / row_bytes;
    uint64_t rows = by_cache > by_tile_bytes ? by_cache : by_tile_bytes;
    rows = rows > 64 ? rows : 64;
    rows = min_u64(rows, MAX_TILE_ELEMENTS / columns);
    rows = min_u64(rows, chunk_rows);
    /* Tiles of nearly equal length, as many as tiles of the longest length would need. */
    uint64_t tiles = (chunk_rows - 1) / rows + 1;
    return (uint32_t)((chunk_rows - 1) / tiles + 1);
}

size_t dz_encoded_size_bound(uint8_t dtype, uint8_t ndim, const uint64_t *shape, uint8_t delta_axis,
                             uint32_t block_rows) {
    uint64_t rows, columns;
    if (check_shape(dtype, ndim, shape, delta_axis, &rows, &columns) != DZ_OK) {
        return 0;
    }
    if (block_rows == 0) {
        block_rows = dz_recommended_block_rows(dtype, ndim, shape, delta_axis);
    }
    if (min_u64(rows, block_rows) * columns > MAX_TILE_ELEMENTS) {
        return 0;
    }
    uint64_t tiles = (rows - 1) / block_rows + 1;
    uint64_t directory;
    uint64_t data = rows * columns * dtype_bytes(dtype); /* fits, by check_shape */
    uint64_t total;
    if (mul_u64(tiles, directory_entry_size(dtype_bytes(dtype), 1), &directory) ||
        add_u64(FIXED_HEADER_SIZE + 8u * ndim, directory, &total) || add_u64(total, data, &total) ||
        total > SIZE_MAX) {
        return 0;
    }
    return (size_t)total;
}

/* The split, the low bits, and the coding and the data of each plane of one encoded tile. */
typedef struct coded_tile {
    unsigned split;
    size_t low_length;
    const uint8_t *low;
    uint8_t coding[8];
    size_t length[8];
    const uint8_t *data[8];
    uint64_t total;
} coded_tile;

/* Steps 1 and 2 of section 5 in one mode: haar is read in mode 1 only, and prediction in mode 2 only. */
typedef struct tile_transform {
    int mode;
    const haar_plan *haar;
    const predict_plan *prediction;
} tile_transform;

/* Section 5, steps 1 to 3: transforms one tile into the plane buffers, as the byte planes of z. */
static void transform_tile(const uint8_t *x, size_t rows, size_t columns, unsigned planes, const tile_transform *with,
                           uint8_t *const *plane_buffers, void *row) {
    if (with->mode == DZ_MODE_PREDICT) {
        DZ_DISPATCH(encode_predicted, with->prediction, (const int16_t *)(const void *)x, rows, plane_buffers[0],
                    plane_buffers[1]);
        return;
    }
    const haar_plan *plan = with->mode == DZ_MODE_HAAR ? with->haar : NULL;
    switch (planes) {
    case 1: encode_tile_8(x, rows, columns, plan, plane_buffers, row); break;
    case 2: encode_tile_16((const uint16_t *)x, rows, columns, plan, plane_buffers, row); break;
    case 4: encode_tile_32((const uint32_t *)x, rows, columns, plan, plane_buffers, row); break;
    default: encode_tile_64((const uint64_t *)x, rows, columns, plan, plane_buffers, row); break;
    }
}

/*
 * The number of the n values of a tile with z >>> split >= 256, from the byte
 * planes of z: those whose byte 1 is at least 2^split, or whose higher bytes
 * are not all 0.
 */
static size_t count_above(uint8_t *const *planes, unsigned count, size_t n, unsigned split) {
    const uint8_t *restrict plane1 = planes[1];
    const unsigned threshold = 1u << split;
    size_t above = 0;
    if (count == 2) {
        /* Blocks of 4096 values, whose counts fit in 16 bits, so that the compiler can count 16 values at once. */
        for (size_t start = 0; start < n; start += 4096) {
            size_t end = n - start < 4096 ? n : start + 4096;
            uint16_t block = 0;
            for (size_t i = start; i < end; i++) {
                block = (uint16_t)(block + (plane1[i] >= threshold));
            }
            above += block;
        }
        return above;
    }
    for (size_t i = 0; i < n; i++) {
        unsigned upper = 0;
        for (unsigned k = 2; k < count; k++) {
            upper |= planes[k][i];
        }
        above += upper != 0 || plane1[i] >= threshold;
    }
    return above;
}

/*
 * The split that section 8 recommends for a tile of n values, from the byte
 * planes of z, before the limit on the tile's length. The counts of the second
 * step are taken from four histograms of interleaved values, so that
 * consecutive increments of the same count do not wait for each other.
 */
static unsigned recommended_split(uint8_t *const *planes, unsigned count, size_t n) {
    if (count == 1) {
        return 0;
    }
    unsigned split = 0;
    while (split < 7 && 100 * (uint64_t)count_above(planes, count, n, split) > n) {
        split++;
    }
    if (split == 0) {
        return 0;
    }
    uint32_t histograms[4][128] = {{0}}; /* n <= 2^27 */
    const uint8_t *restrict plane0 = planes[0];
    const unsigned mask = (1u << split) - 1;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        histograms[0][plane0[i] & mask]++;
        histograms[1][plane0[i + 1] & mask]++;
        histograms[2][plane0[i + 2] & mask]++;
        histograms[3][plane0[i + 3] & mask]++;
    }
    for (; i < n; i++) {
        histograms[0][plane0[i] & mask]++;
    }
    uint64_t low[128];
    for (unsigned v = 0; v < 128; v++) {
        low[v] = (uint64_t)histograms[0][v] + histograms[1][v] + histograms[2][v] + histograms[3][v];
    }
    /* n <= 2^27, so n^2 <= 2^54, and 2^s times the sum of squares is at most 2^7 n^2. */
    uint64_t n2 = (uint64_t)n * n;
    for (; split > 0; split--) {
        uint64_t squares = 0;
        for (unsigned u = 0; u < (1u << split); u++) {
            uint64_t c = 0;
            for (unsigned v = u; v <= mask; v += 1u << split) {
                c += low[v];
            }
            squares += c * c;
        }
        if ((squares << split) <= n2 + n2 / 8) {
            break;
        }
    }
    return split;
}

/*
 * Section 5, step 4, and section 6.3: splits the planes of z in the plane
 * buffers, if split is not 0, and codes the low bits and each plane as
 * section 8 recommends into the slots of arena, each of slot_size bytes. The
 * low bits take slot planes.
 */
static int code_tile(dz_context *context, uint8_t *const *plane_buffers, size_t plane_size, unsigned planes,
                     unsigned split, uint8_t *arena, size_t slot_size, coded_tile *coded) {
    coded->split = split;
    coded->low = arena + planes * slot_size;
    coded->low_length = (size_t)low_bits_length(plane_size, split);
    if (split != 0) {
        split_planes(plane_buffers, planes, plane_size, split, arena + planes * slot_size);
    }
    coded->total = coded->low_length;
    for (unsigned k = 0; k < planes; k++) {
        const uint8_t *plane = plane_buffers[k];
        uint8_t *slot = arena + k * slot_size;
        size_t i = 0;
        while (i < plane_size && plane[i] == 0) {
            i++;
        }
        if (i == plane_size) {
            coded->coding[k] = CODING_ZERO;
            coded->length[k] = 0;
            coded->data[k] = slot;
            continue;
        }
        size_t compressed = ZSTD_compress2(context->cctx, slot, slot_size, plane, plane_size);
        if (ZSTD_isError(compressed)) {
            return DZ_ERROR_ZSTD_COMPRESS;
        }
        if (compressed < plane_size) {
            coded->coding[k] = CODING_ZSTD;
            coded->length[k] = compressed;
        } else {
            memcpy(slot, plane, plane_size);
            coded->coding[k] = CODING_STORED;
            coded->length[k] = plane_size;
        }
        coded->data[k] = slot;
        coded->total += coded->length[k];
    }
    return DZ_OK;
}

/*
 * Transforms one tile, and codes it with s = 0, or with the split of section
 * 8's rule if use_rule is set. A tile that the split makes longer than its
 * values is encoded with s = 0 (section 8).
 */
static int encode_tile(dz_context *context, const uint8_t *x, size_t rows, size_t columns, unsigned planes,
                       const tile_transform *with, int use_rule, uint8_t *const *plane_buffers, void *row,
                       uint8_t *arena, size_t slot_size, coded_tile *coded) {
    size_t plane_size = rows * columns;
    transform_tile(x, rows, columns, planes, with, plane_buffers, row);
    unsigned split = use_rule ? recommended_split(plane_buffers, planes, plane_size) : 0;
    int status = code_tile(context, plane_buffers, plane_size, planes, split, arena, slot_size, coded);
    if (status == DZ_OK && split != 0 && coded->total > (uint64_t)plane_size * planes) {
        transform_tile(x, rows, columns, planes, with, plane_buffers, row);
        status = code_tile(context, plane_buffers, plane_size, planes, 0, arena, slot_size, coded);
    }
    return status;
}

/*
 * What encode_chunk writes beyond the choices of the options: the frames of
 * the sections, and the rows of the codes if the chunk has a value map. The
 * frame of the predictor is NULL if the chunk has none.
 */
typedef struct chunk_sections {
    int map_kind;
    uint8_t *map_frame;
    size_t map_length;
    const int16_t *codes; /* consecutive rows of what mode 2 encodes, or NULL to encode the values in modes 0 and 1 */
    const void *rows;     /* the values of the chunk in consecutive rows, if codes is not NULL */
    uint8_t *predictor_frame;
    size_t predictor_length;
    int shared_weights; /* the predictor has one set of weights for all columns */
    const predict_plan *prediction;
} chunk_sections;

/*
 * Mode 2 is used if it makes the first tile, with its share of the predictor
 * section, at least this much shorter than the better of modes 0 and 1 does,
 * because a chunk in mode 2 takes about twice as long to decode.
 */
#define PREDICTOR_GAIN 0.02
/* The same for one set of weights for all columns, which suits images. Modes 0 and 1 decode their noisier tiles about twice as fast. */
#define SHARED_PREDICTOR_GAIN 0.03

/*
 * The least columns of a chunk for which mode 2 is compared with modes 0 and 1.
 * Mode 2 computes the columns of a position of the slot period in vectors of 16
 * values, however few there are, so narrower chunks take longer to decode.
 * Chunks of fewer columns than LEAST_SHORT_PREDICTED_COLUMNS are compared only
 * if modes 0 and 1 take at least NARROW_BITS / 4 bits for each value, because
 * mode 2 decodes shorter values more slowly than modes 0 and 1 do.
 */
#define LEAST_PREDICTED_COLUMNS 64
#define LEAST_SHORT_PREDICTED_COLUMNS 96
#define NARROW_BITS 25
/* The largest number of rows that are encoded to count the bits. */
#define NARROW_TRIED_ROWS 4096

/* The trials of the first tile: the shortest coded tile so far, in arenas[0], and what gave it. */
typedef struct tile_trial {
    coded_tile kept;
    int mode;
    int use_rule; /* the later tiles use the split of section 8's rule */
    uint8_t *arenas[2];
} tile_trial;

/* Keeps the tile that was coded into arenas[1]. */
static void keep_tile(tile_trial *trial, const coded_tile *coded, int mode) {
    uint8_t *arena = trial->arenas[0];
    trial->arenas[0] = trial->arenas[1];
    trial->arenas[1] = arena;
    trial->kept = *coded;
    trial->mode = mode;
}

/*
 * Codes the kept tile, whose planes are in plane_buffers, again with the rule's
 * split, unless the rule gives s = 0. The rule's tile is the kept tile if the
 * rule gives s = 0, or if the split makes the tile longer than its values. If
 * compare is not 0, the rule is used for the chunk only if its tile is not
 * longer than the kept tile, and otherwise it is used for every tile.
 */
static int try_split(dz_context *context, uint8_t *const *plane_buffers, size_t plane_size, unsigned planes, int compare,
                     size_t slot_size, tile_trial *trial) {
    const unsigned split = recommended_split(plane_buffers, planes, plane_size);
    trial->use_rule = 1;
    if (split == 0) {
        return DZ_OK;
    }
    coded_tile with_rule;
    int status = code_tile(context, plane_buffers, plane_size, planes, split, trial->arenas[1], slot_size, &with_rule);
    if (status == DZ_OK && with_rule.total <= (uint64_t)plane_size * planes) {
        trial->use_rule = !compare || with_rule.total <= trial->kept.total;
        if (trial->use_rule) {
            keep_tile(trial, &with_rule, trial->mode);
        }
    }
    return status;
}

/* Writes the length and the frame of a section, and returns the position after it. */
static size_t write_section(uint8_t *out, size_t position, const uint8_t *frame, size_t length) {
    write_le(out + position, length, 8);
    memcpy(out + position + 8, frame, length);
    return position + 8 + length;
}

/*
 * dz_encode with the sections given. With DZ_PREDICTOR_TRIAL, the predictor is
 * compared with the other modes on the first tile, and its section is written
 * only if mode 2 is chosen.
 */
static int encode_chunk(dz_context *context, const void *values, uint8_t dtype, uint8_t ndim, const uint64_t *shape,
                        const dz_encode_options *options, const chunk_sections *sections, void *chunk,
                        size_t chunk_capacity, size_t *chunk_size) {
    uint64_t chunk_rows, columns;
    if (context == NULL || values == NULL || chunk == NULL || chunk_size == NULL ||
        (options->mode != DZ_MODE_TRIAL && options->mode != 0 && options->mode != 1) ||
        (options->split != DZ_SPLIT_TRIAL && options->split != DZ_SPLIT_NONE && options->split != DZ_SPLIT_RULE)) {
        return DZ_ERROR_ARGUMENT;
    }
    int status = check_shape(dtype, ndim, shape, options->delta_axis, &chunk_rows, &columns);
    if (status != DZ_OK) {
        return status;
    }
    uint32_t haar_axes = options->haar_axes;
    if (haar_axes == DZ_HAAR_AXES_DEFAULT) {
        haar_axes = UINT32_MAX >> (32 - ndim);
        if (options->delta_axis != DZ_NO_DELTA_AXIS) {
            haar_axes &= ~(UINT32_C(1) << options->delta_axis);
        }
    }
    if (!valid_axes(ndim, options->delta_axis, haar_axes)) {
        return DZ_ERROR_ARGUMENT;
    }
    if ((uintptr_t)values % dtype_bytes(dtype) != 0) {
        return DZ_ERROR_ARGUMENT;
    }
    uint32_t block_rows = options->block_rows ? options->block_rows : dz_recommended_block_rows(dtype, ndim, shape, options->delta_axis);
    uint64_t max_rows = min_u64(chunk_rows, block_rows);
    if (max_rows * columns > MAX_TILE_ELEMENTS) {
        return DZ_ERROR_ARGUMENT;
    }
    uint64_t outer, inner;
    row_layout(ndim, shape, options->delta_axis, &outer, &inner);
    if (sections->codes != NULL) {
        /* A chunk with a predictor and no value map has only tiles in mode 2, and without it, the values are encoded as they are. */
        values = sections->map_kind != DZ_VALUE_MAP_NONE ? sections->codes : sections->rows;
        outer = 1;
        inner = columns;
    }
    haar_plan plan = plan_haar(ndim, shape, options->delta_axis, haar_axes);
    /*
     * If every Haar axis has one element, or there is none, the Haar transform
     * changes no value, so both modes give tiles of the same length, and the
     * trial chooses mode 0 without encoding the first tile twice.
     */
    int mode = options->mode == DZ_MODE_TRIAL && plan.kind == HAAR_IDENTITY ? 0 : options->mode;
    int predict_trial = sections->predictor_frame != NULL && options->predictor == DZ_PREDICTOR_TRIAL;
    if (sections->predictor_frame != NULL && !predict_trial) {
        mode = DZ_MODE_PREDICT;
    }
    int trial = mode == DZ_MODE_TRIAL;
    unsigned planes = dtype_bytes(dtype);
    /* With one byte plane, the rule gives s = 0, so the trial of the split would compare a tile with itself. */
    int use_rule = options->split == DZ_SPLIT_RULE;
    int split_trial = options->split == DZ_SPLIT_TRIAL && planes > 1;
    uint64_t tiles = (chunk_rows - 1) / block_rows + 1;
    /* The map section is part of every chunk that has codes, and the predictor section only of those in mode 2. */
    size_t header_size = FIXED_HEADER_SIZE + 8u * ndim;
    size_t map_size = sections->map_kind != DZ_VALUE_MAP_NONE ? 8 + sections->map_length : 0;
    size_t entry_size = directory_entry_size(planes, options->checksum != 0);
    /* With one-byte elements, one column and B = 1, the directory is larger than the values. */
    uint64_t directory_size, directory_end64;
    if (mul_u64(tiles, entry_size, &directory_size) || add_u64(header_size + map_size, directory_size, &directory_end64) ||
        directory_end64 > SIZE_MAX) {
        return DZ_ERROR_SIZE_LIMIT;
    }
    if (chunk_capacity < directory_end64) {
        return DZ_ERROR_OUTPUT_TOO_SMALL;
    }

    /*
     * Workspace: a buffer for each plane, the rows of encode_tile, the values of
     * a tile if its rows are not consecutive in the chunk, and an arena of the
     * coded planes and the low bits of a tile, twice for the trials of the
     * first tile, which keep the shortest tile so far in one arena and code the
     * next candidate in the other, and three times if mode 2 is one of them,
     * whose own trials need two. A tile and a row hold at most 2^27
     * elements, so each size is less than 2^36 bytes, but the total can exceed
     * SIZE_MAX where size_t has 32 bits.
     */
    size_t tile_elements = (size_t)(max_rows * columns);
    uint64_t plane_buffer = align_up(tile_elements);
    uint64_t row_buffer = align_up((3 * columns + 4) * planes);
    uint64_t rows_buffer = outer > 1 ? align_up((uint64_t)tile_elements * planes) : 0;
    uint64_t slot_bytes = align_up(ZSTD_compressBound(tile_elements));
    uint64_t arena_size = (planes + 1) * slot_bytes;
    unsigned arena_count = predict_trial ? 3u : trial || split_trial ? 2u : 1u;
    uint64_t work_size = planes * plane_buffer + row_buffer + rows_buffer + arena_count * arena_size;
    size_t slot_size = (size_t)slot_bytes;
    status = reserve(&context->work, work_size);
    if (status != DZ_OK) {
        return status;
    }
    uint8_t *work = context->work.data;
    uint8_t *plane_buffers[8];
    for (unsigned k = 0; k < planes; k++) {
        plane_buffers[k] = work + (size_t)(k * plane_buffer);
    }
    void *row = work + (size_t)(planes * plane_buffer);
    uint8_t *tile_values = work + (size_t)(planes * plane_buffer + row_buffer);
    uint8_t *arena = tile_values + (size_t)rows_buffer;

    ZSTD_CCtx_reset(context->cctx, ZSTD_reset_session_and_parameters);
    if (ZSTD_isError(ZSTD_CCtx_setParameter(context->cctx, ZSTD_c_compressionLevel, options->zstd_level)) ||
        ZSTD_isError(ZSTD_CCtx_setParameter(context->cctx, ZSTD_c_checksumFlag, 0)) ||
        ZSTD_isError(ZSTD_CCtx_setParameter(context->cctx, ZSTD_c_contentSizeFlag, 1)) ||
        ZSTD_isError(ZSTD_CCtx_setParameter(context->cctx, ZSTD_c_dictIDFlag, 0))) {
        return DZ_ERROR_ARGUMENT;
    }

    uint8_t *out = chunk;
    memcpy(out, "DZIG", 4);
    out[4] = DZ_FORMAT_VERSION_MAJOR;
    out[5] = DZ_FORMAT_VERSION_MINOR;
    out[6] = dtype;
    out[7] = ndim;
    out[8] = options->delta_axis;
    out[9] = (uint8_t)sections->map_kind;
    out[10] = 0; /* set when the mode is chosen */
    out[11] = options->checksum != 0;
    write_le(out + 12, block_rows, 4);
    write_le(out + 16, columns, 4);
    write_le(out + 20, haar_axes, 4);
    for (unsigned d = 0; d < ndim; d++) {
        write_le(out + FIXED_HEADER_SIZE + 8u * d, shape[d], 8);
    }

    const uint8_t *rows_in = values;
    size_t step = (size_t)inner * planes; /* from one row to the next, in bytes */
    size_t directory = 0;
    size_t offset = 0;
    tile_transform with = {mode, &plan, sections->prediction};
    for (uint64_t t = 0; t < tiles; t++) {
        size_t rows = (size_t)min_u64(block_rows, chunk_rows - t * block_rows);
        const uint8_t *x = rows_in + (size_t)(t * block_rows) * step;
        if (outer > 1) {
            load_tile(x, (size_t)outer, (size_t)chunk_rows, (size_t)inner, rows, planes, tile_values);
            x = tile_values;
        }
        /* What mode 2 encodes, which differs from x for uint16 values without a value map. */
        const uint8_t *predicted_x = x;
        if (sections->codes != NULL) {
            predicted_x = (const uint8_t *)sections->codes + (size_t)(t * block_rows) * step;
        }
        coded_tile coded;
        if (t == 0 && arena_count > 1) {
            const size_t plane_size = rows * (size_t)columns;
            const int splits = split_trial || use_rule;
            tile_trial best = {.use_rule = use_rule, .arenas = {arena, arena + (size_t)arena_size}};
            if (mode != DZ_MODE_PREDICT) {
                /* Modes 0 and 1 with s = 0, and then the split for the shorter one. */
                const int last = mode == DZ_MODE_HAAR || trial ? DZ_MODE_HAAR : DZ_MODE_DIFFERENCE;
                for (int tried = trial ? DZ_MODE_DIFFERENCE : mode; tried <= last; tried++) {
                    with.mode = tried;
                    status = encode_tile(context, x, rows, (size_t)columns, planes, &with, 0, plane_buffers, row,
                                         best.arenas[1], slot_size, &coded);
                    if (status != DZ_OK) {
                        return status;
                    }
                    if (tried == (trial ? DZ_MODE_DIFFERENCE : mode) || coded.total < best.kept.total) {
                        keep_tile(&best, &coded, tried);
                    }
                }
                if (splits) {
                    if (with.mode != best.mode) {
                        with.mode = best.mode;
                        transform_tile(x, rows, (size_t)columns, planes, &with, plane_buffers, row);
                    }
                    status = try_split(context, plane_buffers, plane_size, planes, split_trial, slot_size, &best);
                    if (status != DZ_OK) {
                        return status;
                    }
                }
            }
            if (mode == DZ_MODE_PREDICT || predict_trial) {
                /* Mode 2 with s = 0 and then with the split, in the two arenas that do not hold the best of the other modes. */
                tile_trial predicted = {.use_rule = use_rule, .arenas = {best.arenas[0], best.arenas[1]}};
                if (predict_trial) {
                    predicted.arenas[0] = arena + 2 * (size_t)arena_size;
                }
                with.mode = DZ_MODE_PREDICT;
                status = encode_tile(context, predicted_x, rows, (size_t)columns, planes, &with, 0, plane_buffers, row,
                                     predicted.arenas[1], slot_size, &coded);
                if (status == DZ_OK) {
                    keep_tile(&predicted, &coded, DZ_MODE_PREDICT);
                    if (splits) {
                        status = try_split(context, plane_buffers, plane_size, planes, split_trial, slot_size, &predicted);
                    }
                }
                if (status != DZ_OK) {
                    return status;
                }
                const double share = (double)sections->predictor_length * (double)rows / (double)chunk_rows;
                const double gain = sections->shared_weights ? SHARED_PREDICTOR_GAIN : PREDICTOR_GAIN;
                if (!predict_trial || (double)predicted.kept.total + share <= (1 - gain) * (double)best.kept.total) {
                    best = predicted;
                }
            }
            coded = best.kept;
            mode = best.mode;
            with.mode = mode;
            use_rule = best.use_rule;
        } else {
            status = encode_tile(context, mode == DZ_MODE_PREDICT ? predicted_x : x, rows, (size_t)columns, planes,
                                 &with, use_rule, plane_buffers, row, arena, slot_size, &coded);
            if (status != DZ_OK) {
                return status;
            }
        }
        if (t == 0) {
            /* The mode is chosen, and with it, whether the chunk has a predictor section. */
            size_t predictor_size = mode == DZ_MODE_PREDICT ? 8 + sections->predictor_length : 0;
            if (predictor_size > chunk_capacity - (size_t)directory_end64) {
                return DZ_ERROR_OUTPUT_TOO_SMALL;
            }
            directory = header_size;
            if (map_size != 0) {
                directory = write_section(out, directory, sections->map_frame, sections->map_length);
            }
            if (predictor_size != 0) {
                out[10] = 1;
                directory = write_section(out, directory, sections->predictor_frame, sections->predictor_length);
            }
            offset = directory + (size_t)directory_size;
        }
        if (coded.total > chunk_capacity - offset) {
            return DZ_ERROR_OUTPUT_TOO_SMALL;
        }
        uint8_t *entry = out + directory + (size_t)t * entry_size;
        entry[0] = (uint8_t)((unsigned)mode + 4 * coded.split);
        memcpy(out + offset, coded.low, coded.low_length);
        offset += coded.low_length;
        for (unsigned k = 0; k < planes; k++) {
            entry[1 + 5 * k] = coded.coding[k];
            write_le(entry + 2 + 5 * k, coded.length[k], 4);
            memcpy(out + offset, coded.data[k], coded.length[k]);
            offset += coded.length[k];
        }
        if (options->checksum != 0) {
            const size_t row_bytes = (size_t)columns * planes;
            const uint8_t *tile = x;
            if (sections->codes != NULL) {
                tile = (const uint8_t *)sections->rows + (size_t)(t * block_rows) * row_bytes;
            }
            tile_hash hash;
            start_hash(&hash, out, header_size);
            hash_bytes(&hash, tile, rows * row_bytes);
            write_le(entry + entry_size - 4, finish_hash(&hash), 4);
        }
    }
    *chunk_size = offset;
    return DZ_OK;
}

/* The level of zstd for the sections, which are short. */
#define SECTION_ZSTD_LEVEL 3

/* Compresses the content of a section into a frame that the caller frees. */
static int compress_section(dz_context *context, const uint8_t *content, size_t size, uint8_t **frame,
                            size_t *length) {
    const size_t capacity = ZSTD_compressBound(size);
    *frame = malloc(capacity);
    if (*frame == NULL) {
        return DZ_ERROR_ALLOCATION;
    }
    ZSTD_CCtx_reset(context->cctx, ZSTD_reset_session_and_parameters);
    ZSTD_CCtx_setParameter(context->cctx, ZSTD_c_compressionLevel, SECTION_ZSTD_LEVEL);
    ZSTD_CCtx_setParameter(context->cctx, ZSTD_c_checksumFlag, 0);
    *length = ZSTD_compress2(context->cctx, *frame, capacity, content, size);
    return ZSTD_isError(*length) ? DZ_ERROR_ZSTD_COMPRESS : DZ_OK;
}

/*
 * A value map is used in a chunk without a predictor if it makes the chunk at
 * least this much shorter, because undoing ranks takes about a third of the
 * decode time.
 */
#define MAP_ALONE_SAVING 0.1
/* A map that is expected to save less than this is not tried in such a chunk, if the chunk has enough rows for a sample. */
#define MAP_ALONE_EXPECTED_LEAST 0.08
#define MAP_SAMPLED_LEAST_ROWS (2 * MAP_SAMPLE_ROWS)
/* With a predictor, which a writer turns on for short chunks, ranks are used if the chunk without them is longer by this much. */
#define RANKS_GAIN 0.015
/* Ranks that are expected to save less than this are not tried, in chunks of at least RANKS_LONG_CHUNK rows. */
#define RANKS_EXPECTED_LEAST 0.003
#define RANKS_LONG_CHUNK 12000
/* Ranks are not tried if a chunk has fewer values than this for each entry of their tables, which would take more space than they save. */
#define RANKS_VALUES_PER_ENTRY 2
/*
 * In a long chunk, this many rows are encoded with and without ranks. They are
 * taken from RANKS_TRIED_PARTS places, because slow changes of the values bring
 * one stretch of rows onto codes that are not typical of the chunk.
 */
#define RANKS_TRIED_ROWS 4096
#define RANKS_TRIED_PARTS 4

/*
 * The weights of a predictor: a set for each column, and the shared signals if
 * they pay, a set for each column without signals, one set for all columns, or
 * the first or the third, whichever makes the chunk shorter.
 */
enum weight_choice { WEIGHTS_WITH_SIGNALS, WEIGHTS_OF_COLUMNS, WEIGHTS_SHARED, WEIGHTS_ANY };

static int encode_values(dz_context *context, const void *values, uint8_t dtype, uint8_t ndim, const uint64_t *shape,
                         const dz_encode_options *options, enum weight_choice weights, void *chunk, size_t chunk_capacity,
                         size_t *chunk_size);

/*
 * Whether the value map whose codes ranges holds shortens the chunk enough, by
 * encoding a sample of its rows with and without it, with no signals in the
 * predictor, which take most of the time of the fit. weights is
 * WEIGHTS_SHARED if the chunk has one set of weights. map_length is the length
 * of the frame of the section of the map. Returns 0 or 1, or a negative
 * status code.
 */
static int map_shortens(const int16_t *x, size_t rows, size_t columns, const column_ranges *ranges, size_t map_length,
                         const dz_encode_options *options, enum weight_choice weights) {
    const size_t tried = rows < RANKS_LONG_CHUNK ? rows : RANKS_TRIED_ROWS;
    const size_t parts = tried < rows ? RANKS_TRIED_PARTS : 1;
    const size_t part = tried / parts;
    const uint64_t shape[2] = {tried, columns};
    const enum weight_choice tried_weights = weights == WEIGHTS_SHARED ? WEIGHTS_SHARED : WEIGHTS_OF_COLUMNS;
    dz_encode_options plain = *options;
    plain.block_rows = 0;
    plain.delta_axis = 0;
    plain.haar_axes = DZ_HAAR_AXES_DEFAULT;
    plain.value_map = DZ_VALUE_MAP_NONE;
    plain.checksum = 0;
    const size_t bound = dz_encoded_size_bound(DZ_INT16, 2, shape, 0, 0);
    int16_t *sample = malloc(tried * columns * sizeof(int16_t));
    int16_t *codes = malloc(tried * columns * sizeof(int16_t));
    uint8_t *out = malloc(bound);
    dz_context *context = dz_context_create();
    size_t with = 0;
    size_t without = 0;
    int status = sample == NULL || codes == NULL || out == NULL || context == NULL ? DZ_ERROR_ALLOCATION : DZ_OK;
    if (status == DZ_OK) {
        for (size_t p = 0; p < parts; p++) {
            /* The middle rows of each of parts equal divisions of the chunk. */
            const size_t first = p * (rows / parts) + (rows / parts - part) / 2;
            memcpy(sample + p * part * columns, x + first * columns, part * columns * sizeof(int16_t));
        }
        apply_codes(ranges, sample, tried, columns, codes);
        status = encode_values(context, codes, DZ_INT16, 2, shape, &plain, tried_weights, out, bound, &with);
    }
    if (status == DZ_OK) {
        status = encode_values(context, sample, DZ_INT16, 2, shape, &plain, tried_weights, out, bound, &without);
    }
    dz_context_free(context);
    free(sample);
    free(codes);
    free(out);
    if (status != DZ_OK) {
        return status;
    }
    const double scale = (double)rows / (double)tried;
    const double mapped = (double)with * scale + (double)map_length;
    if (options->predictor == DZ_PREDICTOR_OFF) {
        return mapped <= (1 - MAP_ALONE_SAVING) * (double)without * scale;
    }
    /* Ranks can be what makes shared weights pay, so in a chunk that has them, both together need the gain of shared weights. */
    const double gain = weights == WEIGHTS_SHARED ? SHARED_PREDICTOR_GAIN : RANKS_GAIN;
    return (double)without * scale >= (1 + gain) * mapped;
}

/*
 * Chooses the value map of a chunk of int16 rows as section 8 recommends, and
 * sets map_kind, map_frame and map_length of sections, and codes, of
 * rows x columns values, if there is one.
 */
static int choose_map(dz_context *context, const int16_t *x, size_t rows, size_t columns,
                      const dz_encode_options *options, enum weight_choice weights, int16_t *codes,
                      chunk_sections *sections) {
    const int alone = options->predictor == DZ_PREDICTOR_OFF;
    const double expected_least = alone ? MAP_ALONE_EXPECTED_LEAST : RANKS_EXPECTED_LEAST;
    if (alone && rows >= MAP_SAMPLED_LEAST_ROWS) {
        const double saving = sampled_saving(x, rows, columns);
        if (saving < expected_least) {
            return saving < 0 ? DZ_ERROR_ALLOCATION : DZ_OK;
        }
    }
    column_ranges ranges;
    int status = find_ranges(x, rows, columns, &ranges);
    if (status != DZ_OK || ranges.total > MAX_MAP_RANGE) {
        free_ranges(&ranges);
        return status;
    }
    column_step *steps = malloc(columns * sizeof(*steps));
    const size_t step_size = 12 * columns + 8 + 9 * most_exceptions(rows, columns);
    const size_t ranks_size = 2 * (columns + (size_t)ranges.distinct);
    uint8_t *content = malloc(step_size > ranks_size ? step_size : ranks_size);
    int found = steps == NULL || content == NULL ? DZ_ERROR_ALLOCATION : find_steps(&ranges, columns, steps);
    size_t size = 0;
    if (found == 1) {
        apply_codes(&ranges, x, rows, columns, codes);
        write_steps(steps, columns, content);
        found = write_exceptions(x, codes, rows, columns, content, &size);
    }
    int kind = found == 1 ? DZ_VALUE_MAP_STEP : DZ_VALUE_MAP_NONE;
    if (found == 1) {
        found = compress_section(context, content, size, &sections->map_frame, &sections->map_length);
        if (found == DZ_OK && alone) {
            found = map_shortens(x, rows, columns, &ranges, sections->map_length, options, weights);
            kind = found == 1 ? DZ_VALUE_MAP_STEP : DZ_VALUE_MAP_NONE;
        }
    } else if (found == 0) {
        const int few = ranges.distinct <= rows * columns / RANKS_VALUES_PER_ENTRY;
        if (few && (rows < RANKS_LONG_CHUNK || expected_saving(x, rows, columns, &ranges) >= expected_least)) {
            write_ranks(&ranges, columns, content);
            found = compress_section(context, content, ranks_size, &sections->map_frame, &sections->map_length);
            if (found == DZ_OK) {
                found = map_shortens(x, rows, columns, &ranges, sections->map_length, options, weights);
            }
            if (found == 1) {
                kind = DZ_VALUE_MAP_RANKS;
                apply_codes(&ranges, x, rows, columns, codes);
            }
        }
    }
    sections->map_kind = kind;
    free(content);
    free(steps);
    free_ranges(&ranges);
    return found < 0 ? found : DZ_OK;
}

/*
 * Chunks of fewer rows than LEAST_COLUMN_FIT_ROWS have one set of weights for
 * all columns, because weights for each column take more space than they save.
 * Those of at least LEAST_LONG_ROWS have weights for each column. Between
 * them, both are tried on up to SHARED_TRIED_COLUMNS columns.
 */
#define LEAST_COLUMN_FIT_ROWS 512
#define LEAST_LONG_ROWS 4096
#define SHARED_TRIED_COLUMNS 128

/*
 * Whether one set of weights for all columns makes a chunk shorter than weights
 * for each column, which is tried on its middle columns. Returns 0 or 1, or a
 * negative status code.
 */
static int shares_weights(const int16_t *x, size_t rows, size_t columns, const dz_encode_options *options) {
    if (options->slot_period != 0 || rows >= LEAST_LONG_ROWS || columns < 2 * SHARED_PERIOD) {
        return 0;
    }
    if (rows < LEAST_COLUMN_FIT_ROWS) {
        return 1;
    }
    const size_t tried = columns < SHARED_TRIED_COLUMNS ? columns : SHARED_TRIED_COLUMNS;
    const uint64_t shape[2] = {rows, tried};
    dz_encode_options plain = dz_default_options();
    plain.zstd_level = options->zstd_level;
    plain.value_map = DZ_VALUE_MAP_NONE;
    plain.predictor = DZ_PREDICTOR_ON;
    const size_t bound = dz_encoded_size_bound(DZ_INT16, 2, shape, 0, 0);
    int16_t *middle = malloc(rows * tried * sizeof(int16_t));
    uint8_t *out = malloc(bound);
    dz_context *context = dz_context_create();
    size_t size[2] = {0, 0};
    int status = middle == NULL || out == NULL || context == NULL ? DZ_ERROR_ALLOCATION : DZ_OK;
    if (status == DZ_OK) {
        for (size_t r = 0; r < rows; r++) {
            memcpy(middle + r * tried, x + r * columns + (columns - tried) / 2, tried * sizeof(int16_t));
        }
    }
    for (int shared = 0; shared <= 1 && status == DZ_OK; shared++) {
        const enum weight_choice weights = shared ? WEIGHTS_SHARED : WEIGHTS_OF_COLUMNS;
        status = encode_values(context, middle, DZ_INT16, 2, shape, &plain, weights, out, bound, &size[shared]);
    }
    dz_context_free(context);
    free(middle);
    free(out);
    return status != DZ_OK ? status : size[1] < size[0];
}

/* Fits the predictor of a chunk of int16 rows, and sets its frame in sections, and *plan. */
static int choose_predictor(dz_context *context, const int16_t *x, size_t rows, size_t columns,
                            const dz_encode_options *options, enum weight_choice weights, chunk_sections *sections,
                            predict_plan *plan) {
    uint8_t *content = NULL;
    size_t size = 0;
    int status = DZ_OK;
    if (weights == WEIGHTS_SHARED) {
        status = fit_shared(x, rows, columns, &content, &size);
    }
    sections->shared_weights = content != NULL;
    if (status == DZ_OK && content == NULL) {
        const slot_order order = {options->slot_period, options->slot_width, options->slot_first};
        status = fit_predictor(x, rows, columns, order, weights == WEIGHTS_WITH_SIGNALS, &content, &size);
    }
    if (status == DZ_OK && content != NULL) {
        predictor fields;
        status = parse_predictor(content, size, columns, &fields);
        if (status == DZ_OK) {
            status = make_plan(context, &fields, columns, plan);
        }
        if (status == DZ_OK) {
            status = compress_section(context, content, size, &sections->predictor_frame, &sections->predictor_length);
        }
        sections->prediction = plan;
    }
    free(content);
    return status;
}

/* Whether the options of the value map and the predictor are valid. */
static int valid_section_options(const dz_encode_options *options) {
    if ((options->value_map != DZ_VALUE_MAP_NONE && options->value_map != DZ_VALUE_MAP_AUTO) ||
        (options->predictor != DZ_PREDICTOR_OFF && options->predictor != DZ_PREDICTOR_ON &&
         options->predictor != DZ_PREDICTOR_TRIAL)) {
        return 0;
    }
    const unsigned period = options->slot_period;
    const unsigned width = options->slot_width;
    return period == 0 || (period <= MAX_SLOT_PERIOD && width != 0 && period % width == 0 &&
                           (options->slot_first < period || options->slot_first == DZ_SLOT_FIRST_FIND));
}

/*
 * Whether the encoder compares mode 2 with modes 0 and 1 for a chunk of this
 * many columns, whose rows are x. For few columns, this depends on the length
 * of the chunk's middle rows in modes 0 and 1. Returns 0 or 1, or a
 * negative status code.
 */
static int tries_predictor(const int16_t *x, size_t rows, size_t columns, const dz_encode_options *options) {
    if (columns < LEAST_PREDICTED_COLUMNS || columns >= LEAST_SHORT_PREDICTED_COLUMNS) {
        return columns >= LEAST_SHORT_PREDICTED_COLUMNS;
    }
    const size_t tried = rows < NARROW_TRIED_ROWS ? rows : NARROW_TRIED_ROWS;
    const uint64_t shape[2] = {tried, columns};
    dz_encode_options plain = dz_default_options();
    plain.zstd_level = options->zstd_level;
    plain.value_map = DZ_VALUE_MAP_NONE;
    plain.predictor = DZ_PREDICTOR_OFF;
    const chunk_sections none = {0};
    const size_t bound = dz_encoded_size_bound(DZ_INT16, 2, shape, 0, 0);
    uint8_t *out = malloc(bound);
    dz_context *context = dz_context_create();
    size_t size = 0;
    int status = out == NULL || context == NULL ? DZ_ERROR_ALLOCATION : DZ_OK;
    if (status == DZ_OK) {
        status = encode_chunk(context, x + (rows - tried) / 2 * columns, DZ_INT16, 2, shape, &plain, &none, out, bound, &size);
    }
    dz_context_free(context);
    free(out);
    return status != DZ_OK ? status : 32 * (uint64_t)size >= NARROW_BITS * (uint64_t)(tried * columns);
}

/* dz_encode, with a choice of the weights of its predictor. */
static int encode_values(dz_context *context, const void *values, uint8_t dtype, uint8_t ndim, const uint64_t *shape,
                         const dz_encode_options *options, enum weight_choice weights, void *chunk, size_t chunk_capacity,
                         size_t *chunk_size) {
    const dz_encode_options defaults = dz_default_options();
    if (options == NULL) {
        options = &defaults;
    }
    if (context == NULL || values == NULL || chunk == NULL || chunk_size == NULL || !valid_section_options(options)) {
        return DZ_ERROR_ARGUMENT;
    }
    uint64_t rows, columns;
    int status = check_shape(dtype, ndim, shape, options->delta_axis, &rows, &columns);
    if (status != DZ_OK) {
        return status;
    }
    const int is_unsigned = dtype == DZ_UINT16;
    const int has_sections = dtype == DZ_INT16 || is_unsigned;
    if (has_sections && options->predictor != DZ_PREDICTOR_OFF && options->slot_period > columns) {
        return DZ_ERROR_ARGUMENT;
    }
    const chunk_sections none = {0};
    if (!has_sections || (uintptr_t)values % 2 != 0 || rows < MIN_FIT_ROWS || columns > MAX_FIT_COLUMNS ||
        (options->value_map == DZ_VALUE_MAP_NONE && options->predictor == DZ_PREDICTOR_OFF)) {
        return encode_chunk(context, values, dtype, ndim, shape, options, &none, chunk, chunk_capacity, chunk_size);
    }
    /* The rows of the chunk, if they are not consecutive in values, then as signed values, and then their codes. */
    uint64_t outer, inner;
    row_layout(ndim, shape, options->delta_axis, &outer, &inner);
    const size_t elements = (size_t)(rows * columns);
    chunk_sections sections = {0};
    predict_plan plan;
    int16_t *loaded = NULL;
    const int16_t *x = values;
    if (outer > 1) {
        loaded = malloc(elements * sizeof(int16_t));
        if (loaded == NULL) {
            return DZ_ERROR_ALLOCATION;
        }
        load_tile(values, (size_t)outer, (size_t)rows, (size_t)inner, (size_t)rows, 2, loaded);
        x = loaded;
    }
    sections.rows = x;
    int16_t *signed_rows = NULL;
    if (is_unsigned) {
        signed_rows = malloc(elements * sizeof(int16_t));
        if (signed_rows == NULL) {
            free(loaded);
            return DZ_ERROR_ALLOCATION;
        }
        invert_bits((const uint16_t *)(const void *)x, (uint16_t *)(void *)signed_rows, elements, HIGHEST_BIT);
        x = signed_rows;
    }
    if (weights == WEIGHTS_ANY) {
        /* The choice is made for the values, and holds for their codes, in which the same columns are alike. */
        int shared = 0;
        if (options->predictor == DZ_PREDICTOR_ON ||
            (options->predictor == DZ_PREDICTOR_TRIAL && columns >= LEAST_PREDICTED_COLUMNS)) {
            shared = shares_weights(x, (size_t)rows, (size_t)columns, options);
        }
        status = shared < 0 ? shared : DZ_OK;
        weights = shared == 1 ? WEIGHTS_SHARED : WEIGHTS_WITH_SIGNALS;
    }
    int16_t *codes = NULL;
    if (status == DZ_OK && options->value_map == DZ_VALUE_MAP_AUTO) {
        codes = malloc(elements * sizeof(int16_t));
        status = codes == NULL ? DZ_ERROR_ALLOCATION
                               : choose_map(context, x, (size_t)rows, (size_t)columns, options, weights, codes, &sections);
    }
    if (status == DZ_OK) {
        x = sections.map_kind != DZ_VALUE_MAP_NONE ? codes : x;
        sections.codes = x;
        int fits = options->predictor == DZ_PREDICTOR_ON;
        if (options->predictor == DZ_PREDICTOR_TRIAL) {
            fits = tries_predictor(x, (size_t)rows, (size_t)columns, options);
            status = fits < 0 ? fits : DZ_OK;
        }
        if (status == DZ_OK && fits) {
            status = choose_predictor(context, x, (size_t)rows, (size_t)columns, options, weights, &sections, &plan);
        }
    }
    if (status == DZ_OK) {
        status = encode_chunk(context, values, dtype, ndim, shape, options, &sections, chunk, chunk_capacity, chunk_size);
        /* The sections can make a chunk of noise longer than dz_encoded_size_bound, which holds for a chunk without them. */
        const size_t bound = dz_encoded_size_bound(dtype, ndim, shape, options->delta_axis, options->block_rows);
        if (status == DZ_ERROR_OUTPUT_TOO_SMALL || (status == DZ_OK && bound != 0 && *chunk_size > bound)) {
            status = encode_chunk(context, values, dtype, ndim, shape, options, &none, chunk, chunk_capacity, chunk_size);
        }
    }
    free(loaded);
    free(signed_rows);
    free(codes);
    free(sections.map_frame);
    free(sections.predictor_frame);
    return status;
}

int dz_encode(dz_context *context, const void *values, uint8_t dtype, uint8_t ndim, const uint64_t *shape,
              const dz_encode_options *options, void *chunk, size_t chunk_capacity, size_t *chunk_size) {
    return encode_values(context, values, dtype, ndim, shape, options, WEIGHTS_ANY, chunk, chunk_capacity, chunk_size);
}
