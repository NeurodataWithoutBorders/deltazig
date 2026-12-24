/* The deltazig library: encoding and decoding of chunks of SPEC.md version 0.1. */

#include "deltazig.h"

#include <stdlib.h>
#include <string.h>

#include <zstd.h>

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
 * ndim is at least 1 if kind is HAAR_ALONG_AXES.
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

static void active_region(const haar_plan *plan, int level, size_t *active) {
    for (unsigned d = 0; d < plan->ndim; d++) {
        active[d] = active_length(plan, level, d);
    }
}

static size_t region_offset(const haar_plan *plan, const size_t *index) {
    size_t offset = 0;
    for (unsigned d = 0; d < plan->ndim; d++) {
        offset += index[d] * plan->stride[d];
    }
    return offset;
}

/*
 * Moves index to the next position of the active region along the axes other
 * than axis and the last one, or returns 0 after the last position.
 */
static int next_line(const haar_plan *plan, const size_t *active, unsigned axis, size_t *index) {
    for (unsigned d = plan->ndim - 1; d-- > 0;) {
        if (d == axis) {
            continue;
        }
        if (++index[d] < active[d]) {
            return 1;
        }
        index[d] = 0;
    }
    return 0;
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

struct dz_context {
    ZSTD_DCtx *dctx;
    ZSTD_CCtx *cctx;
    uint8_t *work;
    size_t work_size;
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
    free(context->work);
    free(context);
}

const char *dz_status_string(int status) {
    switch (status) {
    case DZ_OK: return "success";
    case DZ_ERROR_CHUNK_TOO_SHORT: return "the chunk is shorter than 24 bytes";
    case DZ_ERROR_MAGIC_OR_VERSION: return "the magic does not match, or the version is not supported";
    case DZ_ERROR_HEADER_FIELD: return "dtype, ndim, delta_axis, the reserved field, haar_axes or block_rows is invalid";
    case DZ_ERROR_HEADER_TOO_SHORT: return "the chunk is shorter than the header";
    case DZ_ERROR_SHAPE: return "a dimension is 0, or the number of elements or the decoded size exceeds 2^64 - 1";
    case DZ_ERROR_TILES: return "group_columns differs from C, or a tile has more than 2^27 elements";
    case DZ_ERROR_DIRECTORY: return "the header and the directory exceed 2^64 - 1 bytes, or the chunk is shorter than them";
    case DZ_ERROR_UNKNOWN_MODE_OR_CODING: return "a mode or a plane coding is not known, or a reserved bit of a transform byte is set";
    case DZ_ERROR_PLANE_LENGTH: return "a stored or zero plane has the wrong length";
    case DZ_ERROR_PAYLOAD_LENGTH: return "the sum of the lengths of the low bits and the planes differs from the length of the payload";
    case DZ_ERROR_ZSTD_PLANE: return "a zstd plane is not valid";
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
    info->block_rows = read_u32(chunk + 12);
    info->group_columns = read_u32(chunk + 16);
    info->haar_axes = read_u32(chunk + 20);
    if (!valid_dtype(info->dtype) || info->ndim == 0 || info->ndim > DZ_MAX_NDIM ||
        !valid_axes(info->ndim, info->delta_axis, info->haar_axes) || chunk[9] != 0 || chunk[10] != 0 ||
        chunk[11] != 0 || info->block_rows == 0) {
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

/* Section 7, conditions 7 to 10: the directory. Sets *directory_end to the start of the payload. */
static int check_directory(const uint8_t *chunk, size_t size, const dz_info *info, size_t header_size,
                           size_t *directory_end) {
    unsigned planes = dtype_bytes(info->dtype);
    uint64_t entry_size = 1u + 5u * planes;
    uint64_t directory_size, end;
    if (mul_u64(info->tiles, entry_size, &directory_size) ||
        add_u64(header_size, directory_size, &end) || size < end) {
        return DZ_ERROR_DIRECTORY;
    }
    /* end <= size, so every offset below fits in size_t. */
    const uint8_t *directory = chunk + header_size;
    for (uint64_t t = 0; t < info->tiles; t++) {
        const uint8_t *entry = directory + t * entry_size;
        if (transform_mode(entry[0]) > 1 || (entry[0] >> 5) != 0) {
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
    *directory_end = (size_t)end;
    return DZ_OK;
}

int dz_inspect(const void *chunk, size_t chunk_size, dz_info *info) {
    dz_info local;
    size_t header_size, directory_end;
    if (chunk == NULL && chunk_size != 0) {
        return DZ_ERROR_ARGUMENT;
    }
    if (info == NULL) {
        info = &local;
    }
    int status = check_header(chunk, chunk_size, info, &header_size);
    if (status == DZ_OK) {
        status = check_directory(chunk, chunk_size, info, header_size, &directory_end);
    }
    return status;
}

/* Section 6.3: checks the conditions on a zstd plane and decodes it into out. */
static int decode_zstd_plane(dz_context *context, const uint8_t *data, size_t length, size_t plane_size,
                             uint8_t *out) {
    if (length < 5 || read_u32(data) != ZSTD_FRAME_MAGIC) {
        return DZ_ERROR_ZSTD_PLANE;
    }
    uint8_t descriptor = data[4];
    unsigned content_size_flag = descriptor >> 6;
    unsigned single_segment = (descriptor >> 5) & 1u;
    unsigned reserved_bit = (descriptor >> 3) & 1u;
    unsigned dictionary_id_flag = descriptor & 3u;
    if (reserved_bit) {
        return DZ_ERROR_ZSTD_PLANE;
    }
    size_t position = 5;
    uint64_t window_size = 0;
    if (!single_segment) {
        if (position >= length) {
            return DZ_ERROR_ZSTD_PLANE;
        }
        uint8_t window_descriptor = data[position++];
        uint64_t window_base = UINT64_C(1) << (10 + (window_descriptor >> 3));
        window_size = window_base + (window_base / 8) * (window_descriptor & 7u);
    }
    static const size_t dictionary_id_sizes[4] = {0, 1, 2, 4};
    size_t dictionary_id_size = dictionary_id_sizes[dictionary_id_flag];
    if (length - position < dictionary_id_size) {
        return DZ_ERROR_ZSTD_PLANE;
    }
    if (read_le(data + position, dictionary_id_size) != 0) {
        return DZ_ERROR_ZSTD_PLANE;
    }
    position += dictionary_id_size;
    static const size_t content_size_sizes[4] = {0, 2, 4, 8};
    size_t content_size_size = content_size_sizes[content_size_flag];
    if (content_size_flag == 0 && single_segment) {
        content_size_size = 1;
    }
    if (content_size_size == 0 || length - position < content_size_size) {
        return DZ_ERROR_ZSTD_PLANE;
    }
    uint64_t content_size = read_le(data + position, content_size_size);
    if (content_size_size == 2) {
        content_size += 256;
    }
    if (content_size != plane_size) {
        return DZ_ERROR_ZSTD_PLANE;
    }
    if (single_segment) {
        window_size = content_size;
    }
    if (window_size > MAX_ZSTD_WINDOW) {
        return DZ_ERROR_ZSTD_PLANE;
    }
    size_t frame_size = ZSTD_findFrameCompressedSize(data, length);
    if (ZSTD_isError(frame_size) || frame_size != length) {
        return DZ_ERROR_ZSTD_PLANE;
    }
    size_t decoded = ZSTD_decompressDCtx(context->dctx, out, plane_size, data, length);
    if (ZSTD_isError(decoded) || decoded != plane_size) {
        return DZ_ERROR_ZSTD_PLANE;
    }
    return DZ_OK;
}

static uint64_t align_up(uint64_t n) {
    return (n + PART_OFFSET_MULTIPLE - 1) / PART_OFFSET_MULTIPLE * PART_OFFSET_MULTIPLE;
}

static int reserve(dz_context *context, size_t size) {
    if (size <= context->work_size) {
        return DZ_OK;
    }
    uint8_t *work = malloc(size);
    if (work == NULL) {
        return DZ_ERROR_ALLOCATION;
    }
    free(context->work);
    context->work = work;
    context->work_size = size;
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

static int decode_rows(dz_context *context, const uint8_t *chunk, size_t chunk_size, uint64_t first_row,
                       uint64_t row_count, int whole_chunk, uint8_t *values, size_t values_capacity,
                       dz_info *info) {
    size_t header_size, directory_end;
    int status = check_header(chunk, chunk_size, info, &header_size);
    if (status != DZ_OK) {
        return status;
    }
    status = check_directory(chunk, chunk_size, info, header_size, &directory_end);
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
    uint64_t plane_buffer = align_up(tile_elements);
    uint64_t row_work = align_up((2 * info->columns + 4) * planes);
    uint64_t acc_size = align_up(2 * row_bytes);
    uint64_t rows_size = outer > 1 ? align_up(tile_elements * planes) : 0;
    uint64_t work_size = planes * plane_buffer + row_work + acc_size + rows_size;
    if (work_size > SIZE_MAX) {
        return DZ_ERROR_SIZE_LIMIT;
    }
    status = reserve(context, (size_t)work_size);
    if (status != DZ_OK) {
        return status;
    }
    uint8_t *work = context->work;
    void *row = work + (size_t)(planes * plane_buffer);
    void *acc = work + (size_t)(planes * plane_buffer + row_work);
    void *tile_values = work + (size_t)(planes * plane_buffer + row_work + acc_size);

    uint64_t entry_size = 1u + 5u * planes;
    const uint8_t *directory = chunk + header_size;
    uint64_t end_row = first_row + row_count;
    uint64_t first_tile = first_row / info->block_rows;
    uint64_t last_tile = (end_row - 1) / info->block_rows;
    size_t offset = directory_end;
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
            uint8_t *buffer = work + (size_t)(k * plane_buffer);
            buffers[k] = buffer;
            if (coding == CODING_STORED && split == 0) {
                plane_data[k] = chunk + offset;
            } else if (coding == CODING_STORED) {
                memcpy(buffer, chunk + offset, plane_size);
                plane_data[k] = buffer;
            } else if (coding == CODING_ZERO) {
                memset(buffer, 0, plane_size);
                plane_data[k] = buffer;
            } else {
                status = decode_zstd_plane(context, chunk + offset, length, plane_size, buffer);
                if (status != DZ_OK) {
                    return status;
                }
                plane_data[k] = buffer;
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
        void *out = outer > 1 ? tile_values : destination;
        size_t columns = (size_t)info->columns;
        switch (planes) {
        case 1: decode_tile_8(plane_data, columns, tile_plan, first, last, out, row, acc); break;
        case 2: decode_tile_16(plane_data, columns, tile_plan, first, last, out, row, acc); break;
        case 4: decode_tile_32(plane_data, columns, tile_plan, first, last, out, row, acc); break;
        default: decode_tile_64(plane_data, columns, tile_plan, first, last, out, row, acc); break;
        }
        if (outer > 1) {
            store_tile(tile_values, (size_t)outer, (size_t)row_count, (size_t)inner, last - first, planes, destination);
        }
    }
    return DZ_OK;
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

dz_encode_options dz_default_options(void) {
    dz_encode_options options = {0, DZ_MODE_TRIAL, 1, 0, DZ_SPLIT_TRIAL, 0, DZ_HAAR_AXES_DEFAULT};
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
    if (mul_u64(tiles, 1u + 5u * dtype_bytes(dtype), &directory) ||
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

/* Section 5, steps 1 to 3: transforms one tile into the plane buffers, as the byte planes of z. */
static void transform_tile(const uint8_t *x, size_t rows, size_t columns, unsigned planes, const haar_plan *plan,
                           uint8_t *const *plane_buffers, void *row) {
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
 * Transforms and codes one tile in mode 1 if plan is given, or in mode 0 if it
 * is NULL, with s = 0, or with the
 * split of section 8's rule if use_rule is set. A tile that the split makes
 * longer than its values is encoded with s = 0 (section 8).
 */
static int encode_tile(dz_context *context, const uint8_t *x, size_t rows, size_t columns, unsigned planes,
                       const haar_plan *plan, int use_rule, uint8_t *const *plane_buffers, void *row, uint8_t *arena,
                       size_t slot_size, coded_tile *coded) {
    size_t plane_size = rows * columns;
    transform_tile(x, rows, columns, planes, plan, plane_buffers, row);
    unsigned split = use_rule ? recommended_split(plane_buffers, planes, plane_size) : 0;
    int status = code_tile(context, plane_buffers, plane_size, planes, split, arena, slot_size, coded);
    if (status == DZ_OK && split != 0 && coded->total > (uint64_t)plane_size * planes) {
        transform_tile(x, rows, columns, planes, plan, plane_buffers, row);
        status = code_tile(context, plane_buffers, plane_size, planes, 0, arena, slot_size, coded);
    }
    return status;
}

int dz_encode(dz_context *context, const void *values, uint8_t dtype, uint8_t ndim, const uint64_t *shape,
              const dz_encode_options *options, void *chunk, size_t chunk_capacity, size_t *chunk_size) {
    dz_encode_options defaults = dz_default_options();
    uint64_t chunk_rows, columns;
    if (options == NULL) {
        options = &defaults;
    }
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
    haar_plan plan = plan_haar(ndim, shape, options->delta_axis, haar_axes);
    /*
     * If every Haar axis has one element, or there is none, the Haar transform
     * changes no value, so both modes give tiles of the same length, and the
     * trial chooses mode 0 without encoding the first tile twice.
     */
    int mode = options->mode == DZ_MODE_TRIAL && plan.kind == HAAR_IDENTITY ? 0 : options->mode;
    int trial = mode == DZ_MODE_TRIAL;
    unsigned planes = dtype_bytes(dtype);
    /* With one byte plane, the rule gives s = 0, so the trial of the split would compare a tile with itself. */
    int use_rule = options->split == DZ_SPLIT_RULE;
    int split_trial = options->split == DZ_SPLIT_TRIAL && planes > 1;
    uint64_t tiles = (chunk_rows - 1) / block_rows + 1;
    size_t header_size = FIXED_HEADER_SIZE + 8u * ndim;
    size_t entry_size = 1u + 5u * planes;
    /* With one-byte elements, one column and B = 1, the directory is larger than the values. */
    uint64_t directory_size, directory_end64;
    if (mul_u64(tiles, entry_size, &directory_size) || add_u64(header_size, directory_size, &directory_end64) ||
        directory_end64 > SIZE_MAX) {
        return DZ_ERROR_SIZE_LIMIT;
    }
    size_t directory_end = (size_t)directory_end64;
    if (chunk_capacity < directory_end) {
        return DZ_ERROR_OUTPUT_TOO_SMALL;
    }

    /*
     * Workspace: a buffer for each plane, the rows of encode_tile, the values of
     * a tile if its rows are not consecutive in the chunk, and an arena of the
     * coded planes and the low bits of a tile, twice for the trials of
     * the first tile, which keep the shorter tile so far in one arena and code
     * the next candidate in the other. A tile and a row hold at most 2^27
     * elements, so each size is less than 2^36 bytes, but the total can exceed
     * SIZE_MAX where size_t has 32 bits.
     */
    size_t tile_elements = (size_t)(max_rows * columns);
    uint64_t plane_buffer = align_up(tile_elements);
    uint64_t row_buffer = align_up((3 * columns + 4) * planes);
    uint64_t rows_buffer = outer > 1 ? align_up((uint64_t)tile_elements * planes) : 0;
    uint64_t slot_bytes = align_up(ZSTD_compressBound(tile_elements));
    uint64_t arena_size = (planes + 1) * slot_bytes;
    unsigned arena_count = trial || split_trial ? 2u : 1u;
    uint64_t work_size = planes * plane_buffer + row_buffer + rows_buffer + arena_count * arena_size;
    if (work_size > SIZE_MAX) {
        return DZ_ERROR_SIZE_LIMIT;
    }
    size_t slot_size = (size_t)slot_bytes;
    status = reserve(context, (size_t)work_size);
    if (status != DZ_OK) {
        return status;
    }
    uint8_t *work = context->work;
    uint8_t *plane_buffers[8];
    for (unsigned k = 0; k < planes; k++) {
        plane_buffers[k] = work + (size_t)(k * plane_buffer);
    }
    void *row = work + (size_t)(planes * plane_buffer);
    uint8_t *tile_values = work + (size_t)(planes * plane_buffer + row_buffer);
    uint8_t *arenas[2] = {tile_values + (size_t)rows_buffer,
                          arena_count == 2 ? tile_values + (size_t)(rows_buffer + arena_size) : NULL};

    ZSTD_CCtx_reset(context->cctx, ZSTD_reset_session_and_parameters);
    if (ZSTD_isError(ZSTD_CCtx_setParameter(context->cctx, ZSTD_c_compressionLevel, options->zstd_level)) ||
        ZSTD_isError(ZSTD_CCtx_setParameter(context->cctx, ZSTD_c_checksumFlag, options->zstd_checksum != 0)) ||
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
    write_le(out + 8, options->delta_axis, 4); /* and the reserved field, of 3 bytes */
    write_le(out + 12, block_rows, 4);
    write_le(out + 16, columns, 4);
    write_le(out + 20, haar_axes, 4);
    for (unsigned d = 0; d < ndim; d++) {
        write_le(out + FIXED_HEADER_SIZE + 8u * d, shape[d], 8);
    }

    const uint8_t *rows_in = values;
    size_t step = (size_t)inner * planes; /* from one row to the next, in bytes */
    size_t offset = directory_end;
    for (uint64_t t = 0; t < tiles; t++) {
        size_t rows = (size_t)min_u64(block_rows, chunk_rows - t * block_rows);
        const uint8_t *x = rows_in + (size_t)(t * block_rows) * step;
        if (outer > 1) {
            load_tile(x, (size_t)outer, (size_t)chunk_rows, (size_t)inner, rows, planes, tile_values);
            x = tile_values;
        }
        coded_tile coded;
        if (t == 0 && arena_count == 2) {
            /* The trials of section 8: arenas[kept] holds the tile that is kept so far. */
            int kept = 0;
            status = encode_tile(context, x, rows, (size_t)columns, planes, mode == DZ_MODE_HAAR ? &plan : NULL, 0, plane_buffers,
                                 row, arenas[0], slot_size, &coded);
            if (status == DZ_OK && trial) {
                coded_tile haar;
                status = encode_tile(context, x, rows, (size_t)columns, planes, &plan, 0, plane_buffers, row,
                                     arenas[1], slot_size, &haar);
                mode = status == DZ_OK && haar.total < coded.total ? 1 : 0;
                if (mode == 1) {
                    coded = haar;
                    kept = 1;
                }
            }
            if (status == DZ_OK && (split_trial || use_rule)) {
                /*
                 * The tile is coded again with the rule's split, unless the
                 * rule gives s = 0. The rule's tile is the kept tile if the
                 * rule gives s = 0, or if the split makes the tile longer than
                 * its values. With the trial of the split, the rule is used
                 * for the chunk only if its tile is not longer than the kept
                 * tile. With DZ_SPLIT_RULE, it is used for every tile.
                 */
                size_t plane_size = rows * (size_t)columns;
                /*
                 * code_tile with s = 0 leaves the planes unchanged, so they
                 * hold the last mode that was coded: mode 1 after the trial of
                 * the mode, and the fixed mode otherwise.
                 */
                if (trial && mode == 0) {
                    transform_tile(x, rows, (size_t)columns, planes, NULL, plane_buffers, row);
                }
                unsigned split = recommended_split(plane_buffers, planes, plane_size);
                use_rule = 1;
                if (split != 0) {
                    coded_tile with_rule;
                    status = code_tile(context, plane_buffers, plane_size, planes, split, arenas[1 - kept],
                                       slot_size, &with_rule);
                    if (status == DZ_OK && with_rule.total <= (uint64_t)plane_size * planes) {
                        use_rule = !split_trial || with_rule.total <= coded.total;
                        if (use_rule) {
                            coded = with_rule;
                        }
                    }
                }
            }
            if (status != DZ_OK) {
                return status;
            }
        } else {
            status = encode_tile(context, x, rows, (size_t)columns, planes, mode == DZ_MODE_HAAR ? &plan : NULL, use_rule,
                                 plane_buffers, row, arenas[0], slot_size, &coded);
            if (status != DZ_OK) {
                return status;
            }
        }
        if (coded.total > chunk_capacity - offset) {
            return DZ_ERROR_OUTPUT_TOO_SMALL;
        }
        uint8_t *entry = out + header_size + (size_t)t * entry_size;
        entry[0] = (uint8_t)((unsigned)mode + 4 * coded.split);
        memcpy(out + offset, coded.low, coded.low_length);
        offset += coded.low_length;
        for (unsigned k = 0; k < planes; k++) {
            entry[1 + 5 * k] = coded.coding[k];
            write_le(entry + 2 + 5 * k, coded.length[k], 4);
            memcpy(out + offset, coded.data[k], coded.length[k]);
            offset += coded.length[k];
        }
    }
    *chunk_size = offset;
    return DZ_OK;
}
