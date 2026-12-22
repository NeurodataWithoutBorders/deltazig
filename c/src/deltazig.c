/* The deltazig library: encoding and decoding of chunks of SPEC.md version 0.1. */

#include "deltazig.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <zstd.h>

#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "deltazig is built for little-endian processors only"
#endif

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
/* The step and offset of a column on a grid are fixed-point numbers with this many fraction bits (section 5.2). */
#define GRID_FRACTION_BITS 20
#define GRID_ONE (INT64_C(1) << GRID_FRACTION_BITS)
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
    case DZ_ERROR_HEADER_FIELD: return "dtype, flags, the reserved field, ndim or block_rows is invalid";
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

/* The number of planes of each tile: the planes of the values, then, in a chunk on a grid, those of the corrections. */
static unsigned coded_planes(const dz_info *info) {
    return dtype_bytes(info->dtype) * ((info->flags & DZ_FLAG_GRID) ? 2u : 1u);
}

/*
 * Section 5.2: the value of code c on the grid of step S and offset F, which
 * is floor((S c + F + 2^19) / 2^20). With |c| <= 2^15 and S, F < 2^32, the sum
 * lies between -2^47 and 2^48, and 2^52 is added before the shift, so that
 * only a nonnegative number is shifted.
 */
static inline int64_t grid_value(uint32_t step, uint32_t offset, int64_t c) {
    int64_t t = (int64_t)step * c + (int64_t)offset + GRID_ONE / 2;
    return (int64_t)((uint64_t)(t + (INT64_C(1) << 52)) >> GRID_FRACTION_BITS) - (INT64_C(1) << 32);
}

/* A 16-bit value read as signed, without a conversion whose result the implementation defines. */
static inline int64_t signed_16(uint16_t v) {
    return (int64_t)v - ((v & 0x8000u) ? 65536 : 0);
}

/*
 * Section 5.2: replaces the codes of rows first to last - 1 of a tile, which
 * are written to out from row first, by their values: the value of each code
 * on its column's grid plus the correction, modulo 2^16. low and high are the
 * two planes of the tile's zigzagged corrections.
 */
static void apply_grid(uint16_t *out, const uint8_t *low, const uint8_t *high, size_t first, size_t last,
                       size_t columns, const uint32_t *steps, const uint32_t *offsets) {
    for (size_t r = first; r < last; r++) {
        uint16_t *restrict values = out + (r - first) * columns;
        const uint8_t *restrict lo = low + r * columns;
        const uint8_t *restrict hi = high + r * columns;
        for (size_t j = 0; j < columns; j++) {
            uint16_t z = (uint16_t)(lo[j] | (unsigned)hi[j] << 8);
            uint16_t e = (uint16_t)((z >> 1) ^ (uint16_t)(0u - (z & 1u)));
            uint64_t value = (uint64_t)grid_value(steps[j], offsets[j], signed_16(values[j])) + e;
            values[j] = (uint16_t)value;
        }
    }
}

/* The number of rows of tile t (section 4). With G = C, tile t is row block t. */
static uint64_t tile_rows(const dz_info *info, uint64_t t) {
    return min_u64(info->block_rows, info->shape[0] - t * info->block_rows);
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
    info->flags = read_u32(chunk + 8);
    info->block_rows = read_u32(chunk + 12);
    info->group_columns = read_u32(chunk + 16);
    uint32_t reserved = read_u32(chunk + 20);
    int flags_valid = info->flags == 0 || (info->flags == DZ_FLAG_GRID && info->dtype == DZ_INT16);
    if (!valid_dtype(info->dtype) || !flags_valid || reserved != 0 || info->ndim == 0 ||
        info->ndim > DZ_MAX_NDIM || info->block_rows == 0) {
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
    /* The product of the shape fits, so the product of its last dimensions fits too. */
    info->columns = elements / info->shape[0];
    if (info->group_columns != info->columns) {
        return DZ_ERROR_TILES;
    }
    /* columns = G < 2^32 and min(n0, B) < 2^32, so the product fits. */
    if (min_u64(info->shape[0], info->block_rows) * info->columns > MAX_TILE_ELEMENTS) {
        return DZ_ERROR_TILES;
    }
    info->tiles = (info->shape[0] - 1) / info->block_rows + 1;
    if (info->flags & DZ_FLAG_GRID) {
        /* The step and offset of each column follow the shape. C <= 2^27, so they take at most 2^30 bytes. */
        *header_size += (size_t)(8u * info->columns);
    }
    return DZ_OK;
}

/* Section 7, conditions 7 to 10: the directory. Sets *directory_end to the start of the payload. */
static int check_directory(const uint8_t *chunk, size_t size, const dz_info *info, size_t header_size,
                           size_t *directory_end) {
    unsigned planes = coded_planes(info);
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
        row_count = info->shape[0];
    }
    unsigned planes = dtype_bytes(info->dtype);
    if (first_row > info->shape[0] || row_count > info->shape[0] - first_row ||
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
     * Workspace: a buffer for each plane, the rows of decode_tile, and two rows
     * of acc. A tile and a row hold at most 2^27 elements, so each size is less
     * than 2^34 bytes, but the total can exceed SIZE_MAX where size_t has 32 bits.
     */
    unsigned all_planes = coded_planes(info);
    int grid = (info->flags & DZ_FLAG_GRID) != 0;
    uint64_t tile_elements = min_u64(info->shape[0], info->block_rows) * info->columns;
    uint64_t plane_buffer = align_up(tile_elements);
    uint64_t row_work = align_up((2 * info->columns + 4) * planes);
    uint64_t acc_size = align_up(2 * row_bytes);
    uint64_t grid_size = grid ? align_up(8 * info->columns) : 0;
    uint64_t work_size = all_planes * plane_buffer + row_work + acc_size + grid_size;
    if (work_size > SIZE_MAX) {
        return DZ_ERROR_SIZE_LIMIT;
    }
    status = reserve(context, (size_t)work_size);
    if (status != DZ_OK) {
        return status;
    }
    uint8_t *work = context->work;
    void *row = work + (size_t)(all_planes * plane_buffer);
    void *acc = work + (size_t)(all_planes * plane_buffer + row_work);
    uint32_t *steps = (uint32_t *)(work + (size_t)(all_planes * plane_buffer + row_work + acc_size));
    uint32_t *offsets = steps + (size_t)info->columns;
    if (grid) {
        const uint8_t *parameters = chunk + FIXED_HEADER_SIZE + 8u * info->ndim;
        for (size_t j = 0; j < (size_t)info->columns; j++) {
            steps[j] = read_u32(parameters + 8 * j);
            offsets[j] = read_u32(parameters + 8 * j + 4);
        }
    }

    uint64_t entry_size = 1u + 5u * all_planes;
    const uint8_t *directory = chunk + header_size;
    uint64_t end_row = first_row + row_count;
    uint64_t first_tile = first_row / info->block_rows;
    uint64_t last_tile = (end_row - 1) / info->block_rows;
    size_t offset = directory_end;
    /* check_directory has checked that the low bits and the planes of every tile end within the chunk. */
    for (uint64_t t = 0; t < first_tile; t++) {
        const uint8_t *entry = directory + t * entry_size;
        offset += (size_t)low_bits_length(tile_rows(info, t) * info->columns, transform_split(entry[0]));
        for (unsigned k = 0; k < all_planes; k++) {
            offset += read_u32(entry + 2 + 5 * k);
        }
    }
    for (uint64_t t = first_tile; t <= last_tile; t++) {
        const uint8_t *entry = directory + t * entry_size;
        int mode = transform_mode(entry[0]);
        unsigned split = transform_split(entry[0]);
        uint64_t tile_start = t * info->block_rows;
        uint64_t rows = tile_rows(info, t);
        size_t plane_size = (size_t)(rows * info->columns);
        /* The low bits of the split, then the planes of the values or codes, then those of any corrections. */
        const uint8_t *low = chunk + offset;
        offset += (size_t)low_bits_length(plane_size, split);
        const uint8_t *plane_data[16];
        uint8_t *buffers[16];
        for (unsigned k = 0; k < all_planes; k++) {
            uint8_t coding = entry[1 + 5 * k];
            uint32_t length = read_u32(entry + 2 + 5 * k);
            uint8_t *buffer = work + (size_t)(k * plane_buffer);
            buffers[k] = buffer;
            /* merge_planes rewrites the planes of the values in place, so a stored one is copied if split is set. */
            if (coding == CODING_STORED && (split == 0 || k >= planes)) {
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
        uint8_t *out = values + (size_t)((tile_start + first - first_row) * row_bytes);
        size_t columns = (size_t)info->columns;
        switch (planes) {
        case 1: decode_tile_8(plane_data, columns, mode, first, last, (uint8_t *)out, row, acc); break;
        case 2: decode_tile_16(plane_data, columns, mode, first, last, (uint16_t *)out, row, acc); break;
        case 4: decode_tile_32(plane_data, columns, mode, first, last, (uint32_t *)out, row, acc); break;
        default: decode_tile_64(plane_data, columns, mode, first, last, (uint64_t *)out, row, acc); break;
        }
        if (grid) {
            apply_grid((uint16_t *)out, plane_data[2], plane_data[3], first, last, columns, steps, offsets);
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
    dz_encode_options options = {0, DZ_MODE_TRIAL, 1, 0, DZ_SPLIT_TRIAL, DZ_GRID_NONE};
    return options;
}

/* Checks the type and shape of a chunk to encode, and sets the number of columns. */
static int check_shape(uint8_t dtype, uint8_t ndim, const uint64_t *shape, uint64_t *columns) {
    if (!valid_dtype(dtype) || ndim == 0 || ndim > DZ_MAX_NDIM || shape == NULL) {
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
    *columns = elements / shape[0];
    if (*columns > MAX_TILE_ELEMENTS) {
        return DZ_ERROR_ARGUMENT;
    }
    if (size > SIZE_MAX) {
        return DZ_ERROR_SIZE_LIMIT;
    }
    return DZ_OK;
}

uint32_t dz_recommended_block_rows(uint8_t dtype, uint8_t ndim, const uint64_t *shape) {
    uint64_t columns;
    if (check_shape(dtype, ndim, shape, &columns) != DZ_OK) {
        return 0;
    }
    uint64_t row_bytes = columns * dtype_bytes(dtype);
    uint64_t by_cache = min_u64(2000, 1536000 / row_bytes);
    uint64_t by_tile_bytes = (65536 + row_bytes - 1) / row_bytes;
    uint64_t rows = by_cache > by_tile_bytes ? by_cache : by_tile_bytes;
    rows = rows > 64 ? rows : 64;
    rows = min_u64(rows, MAX_TILE_ELEMENTS / columns);
    rows = min_u64(rows, shape[0]);
    /* Tiles of nearly equal length, as many as tiles of the longest length would need. */
    uint64_t tiles = (shape[0] - 1) / rows + 1;
    return (uint32_t)((shape[0] - 1) / tiles + 1);
}

/* The largest size of an encoded chunk, in which the planes of the corrections are counted if grid is nonzero. */
static size_t size_bound(uint8_t dtype, uint8_t ndim, const uint64_t *shape, uint32_t block_rows, int grid) {
    uint64_t columns;
    if (check_shape(dtype, ndim, shape, &columns) != DZ_OK) {
        return 0;
    }
    if (block_rows == 0) {
        block_rows = dz_recommended_block_rows(dtype, ndim, shape);
    }
    if (min_u64(shape[0], block_rows) * columns > MAX_TILE_ELEMENTS) {
        return 0;
    }
    unsigned copies = grid && dtype == DZ_INT16 ? 2u : 1u;
    uint64_t tiles = (shape[0] - 1) / block_rows + 1;
    uint64_t directory, data;
    uint64_t header = FIXED_HEADER_SIZE + 8u * ndim + (copies == 2 ? 8u * columns : 0u);
    uint64_t total;
    if (mul_u64(tiles, 1u + 5u * copies * dtype_bytes(dtype), &directory) ||
        mul_u64(shape[0] * columns * dtype_bytes(dtype), copies, &data) ||
        add_u64(header, directory, &total) || add_u64(total, data, &total) || total > SIZE_MAX) {
        return 0;
    }
    return (size_t)total;
}

size_t dz_encoded_size_bound(uint8_t dtype, uint8_t ndim, const uint64_t *shape, uint32_t block_rows) {
    return size_bound(dtype, ndim, shape, block_rows, 0);
}

size_t dz_encoded_size_bound_grid(uint8_t dtype, uint8_t ndim, const uint64_t *shape, uint32_t block_rows) {
    return size_bound(dtype, ndim, shape, block_rows, 1);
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

/*
 * Whether the size bytes at p are all 0. Blocks of 256 bytes are read as
 * 8-byte words, which compilers vectorize, and the search stops at the first
 * block that holds a byte other than 0.
 */
static int all_zero(const uint8_t *p, size_t size) {
    size_t i = 0;
    for (; i + 256 <= size; i += 256) {
        uint64_t any = 0;
        for (size_t k = 0; k < 256; k += 8) {
            uint64_t word;
            memcpy(&word, p + i + k, 8);
            any |= word;
        }
        if (any != 0) {
            return 0;
        }
    }
    for (; i < size; i++) {
        if (p[i] != 0) {
            return 0;
        }
    }
    return 1;
}

/* Section 5, steps 1 to 3: transforms one tile into the plane buffers, as the byte planes of z. */
static void transform_tile(const uint8_t *x, size_t rows, size_t columns, unsigned planes, int mode,
                           uint8_t *const *plane_buffers, void *row) {
    switch (planes) {
    case 1: encode_tile_8(x, rows, columns, mode, plane_buffers, row); break;
    case 2: encode_tile_16((const uint16_t *)x, rows, columns, mode, plane_buffers, row); break;
    case 4: encode_tile_32((const uint32_t *)x, rows, columns, mode, plane_buffers, row); break;
    default: encode_tile_64((const uint64_t *)x, rows, columns, mode, plane_buffers, row); break;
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
        if (all_zero(plane, plane_size)) {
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
 * Fitting a grid to each column of int16 values (section 5.2). The fit reads at
 * most GRID_FIT_ROWS rows, evenly spaced through the chunk. A column is put on
 * a grid if a step of at least 2 and less than GRID_MAX_GAP puts at least half
 * of those values on it, and otherwise gets step 2^20 and offset 0, which give
 * each value as its own code.
 */
#define GRID_FIT_ROWS 2048u
#define GRID_MAX_GAP 256u
#define GRID_STEP_PASSES 8
#define GRID_STEP_DIVISORS 4
#define GRID_SEARCH_STEPS 8

typedef struct grid_point {
    int64_t low; /* the least offset, in units of 2^-20, whose grid holds the value at its code */
    uint32_t count;
} grid_point;

typedef struct grid_work {
    uint32_t *counts; /* 65536 counts, indexed by the value plus 2^15, all 0 between calls of fit_column */
    uint64_t *seen;   /* 1024 words, with bit v set if counts[v] is not 0, all 0 between calls of fit_column */
    int32_t *values;  /* the distinct values of a column, in increasing order */
    uint32_t *weights;
    int32_t *codes;   /* the code of each distinct value */
    uint8_t *fitted;  /* whether each distinct value is used to refine the step */
    grid_point *points;
    grid_point *scratch; /* the other buffer of the radix sort of points */
    uint32_t *upper;     /* the indices of the vertices of the upper hull of the fitted points */
    uint32_t *lower;     /* and of the lower hull */
    size_t upper_size, lower_size;
} grid_work;

/* The index of the lowest set bit of a nonzero word, from the de Bruijn sequence 0x03f79d71b4cb0a89. */
static unsigned lowest_bit(uint64_t bits) {
    static const uint8_t index[64] = {
        0,  1,  48, 2,  57, 49, 28, 3,  61, 58, 50, 42, 38, 29, 17, 4,  62, 55, 59, 36, 53, 51,
        43, 22, 45, 39, 33, 30, 24, 18, 12, 5,  63, 47, 56, 27, 60, 41, 37, 16, 54, 35, 52, 21,
        44, 32, 23, 11, 46, 26, 40, 15, 34, 20, 31, 10, 25, 14, 19, 9,  13, 8,  7,  6};
    return index[((bits & (~bits + 1)) * UINT64_C(0x03f79d71b4cb0a89)) >> 58];
}

/* The z component of (b - a) x (c - a), for points (code, value 2^20). */
static int64_t cross(const grid_work *w, uint32_t a, uint32_t b, uint32_t c) {
    int64_t ax = w->codes[a], ay = (int64_t)w->values[a] * GRID_ONE;
    int64_t bx = w->codes[b] - ax, by = (int64_t)w->values[b] * GRID_ONE - ay;
    int64_t cx = w->codes[c] - ax, cy = (int64_t)w->values[c] * GRID_ONE - ay;
    return bx * cy - by * cx;
}

/*
 * The upper and lower convex hulls of the fitted points (c, u 2^20), by
 * Andrew's monotone chain, because the points are in order of their codes.
 * For any S, u 2^20 - S c is greatest at a vertex of the upper hull and least
 * at a vertex of the lower hull.
 */
static void fitted_hulls(grid_work *w, size_t m) {
    w->upper_size = 0;
    w->lower_size = 0;
    for (size_t i = 0; i < m; i++) {
        if (!w->fitted[i]) {
            continue;
        }
        uint32_t p = (uint32_t)i;
        while (w->upper_size >= 2 && cross(w, w->upper[w->upper_size - 2], w->upper[w->upper_size - 1], p) >= 0) {
            w->upper_size--;
        }
        w->upper[w->upper_size++] = p;
        while (w->lower_size >= 2 && cross(w, w->lower[w->lower_size - 2], w->lower[w->lower_size - 1], p) <= 0) {
            w->lower_size--;
        }
        w->lower[w->lower_size++] = p;
    }
}

/*
 * Whether some offset puts every fitted value u, at its code c, on the grid
 * of step S: true if the spread of u 2^20 - S c over the fitted values is less
 * than 2^20. The spread is a convex function of S, so the steps for which this
 * holds form an interval.
 */
static int fits(const grid_work *w, int64_t S) {
    int64_t low = INT64_MAX, high = INT64_MIN;
    for (size_t k = 0; k < w->upper_size; k++) {
        uint32_t i = w->upper[k];
        int64_t a = (int64_t)w->values[i] * GRID_ONE - S * w->codes[i];
        high = a > high ? a : high;
    }
    for (size_t k = 0; k < w->lower_size; k++) {
        uint32_t i = w->lower[k];
        int64_t a = (int64_t)w->values[i] * GRID_ONE - S * w->codes[i];
        low = a < low ? a : low;
    }
    return high - low < GRID_ONE;
}

/*
 * The end of the interval of steps that fit, searched from S, for which fits
 * holds, towards S + direction * range.
 */
static int64_t interval_end(const grid_work *w, int64_t S, int64_t direction, int64_t range) {
    int64_t inside = 0, outside = range; /* distances from S */
    if (fits(w, S + direction * range)) {
        return S + direction * range;
    }
    while (outside - inside > 1) {
        int64_t middle = inside + (outside - inside) / 2;
        if (fits(w, S + direction * middle)) {
            inside = middle;
        } else {
            outside = middle;
        }
    }
    return S + direction * inside;
}

static int compare_points(const void *p, const void *q) {
    int64_t a = ((const grid_point *)p)->low;
    int64_t b = ((const grid_point *)q)->low;
    return (a > b) - (a < b);
}

static double round_half_up(double x) {
    return floor(x + 0.5);
}

/*
 * Sorts the first m points by low, with a radix sort of the differences from
 * the least low, in passes of 8 bits, as many as the greatest difference
 * needs. The differences are less than about 2^28, because each value lies
 * within about half a step of its code, so there are at most 4 passes. Wider
 * differences are sorted with qsort.
 */
static void sort_points(const grid_work *w, size_t m) {
    int64_t least = INT64_MAX, most = INT64_MIN;
    for (size_t i = 0; i < m; i++) {
        least = w->points[i].low < least ? w->points[i].low : least;
        most = w->points[i].low > most ? w->points[i].low : most;
    }
    uint64_t range = (uint64_t)(most - least);
    if (m < 2 || range >> 40 != 0) {
        qsort(w->points, m, sizeof(grid_point), compare_points);
        return;
    }
    grid_point *from = w->points, *to = w->scratch;
    for (unsigned shift = 0; shift == 0 || range >> shift != 0; shift += 8) {
        size_t starts[256] = {0};
        for (size_t i = 0; i < m; i++) {
            starts[((uint64_t)(from[i].low - least) >> shift) & 255]++;
        }
        size_t sum = 0;
        for (size_t d = 0; d < 256; d++) {
            size_t count = starts[d];
            starts[d] = sum;
            sum += count;
        }
        for (size_t i = 0; i < m; i++) {
            to[starts[((uint64_t)(from[i].low - least) >> shift) & 255]++] = from[i];
        }
        grid_point *swap = from;
        from = to;
        to = swap;
    }
    if (from != w->points) {
        memcpy(w->points, from, m * sizeof(grid_point));
    }
}

/*
 * The value u is on the grid of step S and offset F at code c if
 * u 2^20 - 2^19 <= S c + F < u 2^20 + 2^19. With each distinct value at its
 * code in w->codes, the offset that puts the most values on the grid is the
 * low end of the last of the windows of width 2^20 that hold the most of those
 * intervals' low ends. Returns the number of values on the grid with that
 * offset, and sets *offset to it.
 */
static uint64_t best_offset(const grid_work *w, size_t m, int64_t S, int64_t *offset) {
    for (size_t i = 0; i < m; i++) {
        w->points[i].low = (int64_t)w->values[i] * GRID_ONE - GRID_ONE / 2 - S * w->codes[i];
        w->points[i].count = w->weights[i];
    }
    sort_points(w, m);
    uint64_t held = 0, best = 0;
    size_t start = 0;
    *offset = 0;
    for (size_t i = 0; i < m; i++) {
        held += w->points[i].count;
        while (w->points[start].low <= w->points[i].low - GRID_ONE) {
            held -= w->points[start].count;
            start++;
        }
        if (held > best) {
            best = held;
            *offset = w->points[i].low;
        }
    }
    return best;
}

/*
 * Fits the grid of column j of x, an array of int16 values with the given
 * number of columns, from rows 0, row_step, 2 row_step, ..., of which rows are
 * read. The step is first estimated from the gaps between the column's
 * neighboring distinct values, then by a least-squares fit of the values to
 * their codes, over a range of codes that is doubled at each pass. The step in
 * fixed point is then searched near it for the one that puts the most values
 * on the grid, and refined from the spread of the values on that grid. The offset is the one that, with that
 * step, puts the most values on the grid. Returns 1 and sets the step and the
 * offset if the column is on a grid.
 */
static int fit_column(const uint16_t *x, size_t rows, size_t row_step, size_t columns, size_t j,
                      grid_work *w, uint32_t *step_out, uint32_t *offset_out) {
    unsigned lowest = 65535, highest = 0;
    for (size_t r = 0; r < rows; r++) {
        unsigned v = (uint16_t)(x[r * row_step * columns + j] ^ 0x8000u);
        w->counts[v]++;
        w->seen[v >> 6] |= UINT64_C(1) << (v & 63);
        lowest = v < lowest ? v : lowest;
        highest = v > highest ? v : highest;
    }
    size_t m = 0, center = 0;
    uint64_t total = 0;
    for (unsigned word = lowest >> 6; word <= highest >> 6; word++) {
        uint64_t bits = w->seen[word];
        w->seen[word] = 0;
        for (; bits != 0; bits &= bits - 1) {
            unsigned v = word * 64 + lowest_bit(bits);
            w->values[m] = (int32_t)v - 32768;
            w->weights[m] = w->counts[v];
            total += w->counts[v];
            w->counts[v] = 0;
            m++;
        }
    }
    /* The median value, which lies among many others. */
    for (uint64_t below = 0; center < m && 2 * (below + w->weights[center]) < total; center++) {
        below += w->weights[center];
    }
    if (m < 3) {
        return 0;
    }

    /* The most common gap, each gap weighted by the smaller count of its two values. */
    uint64_t gaps[GRID_MAX_GAP] = {0};
    for (size_t i = 1; i < m; i++) {
        uint32_t gap = (uint32_t)(w->values[i] - w->values[i - 1]);
        if (gap < GRID_MAX_GAP) {
            gaps[gap] += w->weights[i] < w->weights[i - 1] ? w->weights[i] : w->weights[i - 1];
        }
    }
    unsigned common = 1;
    for (unsigned g = 2; g < GRID_MAX_GAP; g++) {
        if (gaps[g] > gaps[common]) {
            common = g;
        }
    }
    if (common < 2) {
        return 0;
    }
    /* The gaps of one code are the floor and the ceiling of the step, within 1 of the most common gap. */
    double sum = 0, weight = 0;
    for (unsigned g = common - 1; g <= common + 1 && g < GRID_MAX_GAP; g++) {
        sum += (double)g * (double)gaps[g];
        weight += (double)gaps[g];
    }
    double step = sum / weight;
    /*
     * In a column whose values occupy few of the grid's points, the most
     * common gap can be a multiple of the step. The estimate is therefore the
     * largest of the gap, its half, its third and its quarter for which at
     * least 90% of the gaps' weight lies within 1 of a multiple of it, or the
     * gap if none of them is.
     */
    uint64_t gap_weight = 0;
    for (unsigned g = 1; g < GRID_MAX_GAP; g++) {
        gap_weight += gaps[g];
    }
    for (unsigned k = 1; k <= GRID_STEP_DIVISORS && step / k >= 2; k++) {
        double candidate = step / k;
        uint64_t explained = 0;
        for (unsigned g = 1; g < GRID_MAX_GAP; g++) {
            if (fabs(g - candidate * round_half_up(g / candidate)) <= 1) {
                explained += gaps[g];
            }
        }
        if (10 * explained >= 9 * gap_weight) {
            step = candidate;
            break;
        }
    }

    /*
     * Code 0 is the median value. The fit widens from it, so that each pass
     * assigns codes with a step that fits the codes nearer to it. The first
     * pass fits at least 16 distinct values, or all of them. A value is fitted
     * if it lies within a quarter of the step of the grid, because near code 0
     * the values of a step such as 12.02 are also on the grid of step 12, and
     * only the farther values, whose distance from the grid of step 12 can be
     * well above 0.5, tell the two apart.
     */
    const int32_t middle = w->values[center];
    double origin = middle;
    double reach = fmax(origin - w->values[0], w->values[m - 1] - origin);
    double half_width = 8 * step;
    /* The values within half_width of the median are values[first] to values[last - 1]. */
    size_t first = center, last = center + 1;
    for (;;) {
        while (first > 0 && middle - w->values[first - 1] <= half_width) {
            first--;
        }
        while (last < m && w->values[last] - middle <= half_width) {
            last++;
        }
        if (last - first >= 16 || half_width > reach) {
            break;
        }
        half_width *= 2;
    }
    int final_passes = 0;
    for (int pass = 0; pass < 64 && final_passes < 2; pass++) {
        while (first > 0 && middle - w->values[first - 1] <= half_width) {
            first--;
        }
        while (last < m && w->values[last] - middle <= half_width) {
            last++;
        }
        double sw = 0, sc = 0, su = 0, scc = 0, scu = 0;
        for (size_t i = first; i < last; i++) {
            double u = w->values[i];
            double c = round_half_up((u - origin) / step);
            if (pass > 0 && fabs(u - step * c - origin) > step / 4) {
                continue;
            }
            double n = w->weights[i];
            sw += n;
            sc += n * c;
            su += n * u;
            scc += n * c * c;
            scu += n * c * u;
        }
        double determinant = sw * scc - sc * sc;
        if (determinant > 0) {
            step = (sw * scu - sc * su) / determinant;
            origin = (su - step * sc) / sw;
        }
        if (!(step >= 2 && step < GRID_MAX_GAP)) {
            return 0;
        }
        if (half_width > reach + step) {
            final_passes++;
        } else {
            half_width *= 2;
        }
    }

    /* Each value keeps the code of the least-squares fit. */
    for (size_t i = 0; i < m; i++) {
        w->codes[i] = (int32_t)round_half_up((w->values[i] - origin) / step);
    }
    int64_t S0 = (int64_t)round_half_up(step * (double)GRID_ONE);
    int64_t F = 0;
    uint64_t best = best_offset(w, m, S0, &F);
    /*
     * If a column's values lie on grids of slightly different steps or of
     * offsets that differ by a value that is not a multiple of the step, such
     * as the values of either sign when values were truncated toward zero,
     * the least-squares step of all of them lies between those grids' steps
     * and puts few of them on its grid. The step S0 is therefore the one
     * within S0 / 2048 of the least-squares step that puts the most values on
     * the grid, and the nearest to it among equals. The steps searched are
     * spaced so that u 2^20 - S c changes by at most a quarter of 2^20 between
     * them over the range of the codes, or more widely if that would take
     * more than GRID_SEARCH_STEPS on each side. The search runs only while
     * less than 99% of the values are on the grid, because each step searched
     * costs a sort of the distinct values, and the remaining 1% leaves little
     * to gain.
     */
    int64_t span = (int64_t)w->codes[m - 1] - w->codes[0];
    int64_t range = S0 / 2048;
    int64_t spacing = span > 0 ? GRID_ONE / (4 * span) : range;
    if (spacing < 1) {
        spacing = 1;
    }
    if (range / spacing > GRID_SEARCH_STEPS) {
        spacing = range / GRID_SEARCH_STEPS;
    }
    int64_t S_best = S0;
    for (int64_t d = spacing; 100 * best < 99 * total && d <= range; d += spacing) {
        for (int64_t sign = -1; sign <= 1; sign += 2) {
            int64_t F1 = 0;
            uint64_t held = best_offset(w, m, S0 + sign * d, &F1);
            if (held > best) {
                best = held;
                F = F1;
                S_best = S0 + sign * d;
            }
        }
    }
    S0 = S_best;

    /*
     * The values that the best offset puts on the grid of the current step
     * are fitted, and the step is the middle of the interval of steps within
     * S0 / 256 of S0 for which some offset puts every fitted value on the
     * grid. The middle is the step farthest from putting a fitted value off
     * the grid, so it can also put on the grid values at the farthest codes,
     * which the spacing of the search can leave off, and values at codes
     * beyond those of the rows that the fit reads. This repeats until the
     * step stays, at most GRID_STEP_PASSES times.
     */
    int64_t S = S0;
    for (int pass = 0; pass < GRID_STEP_PASSES; pass++) {
        for (size_t i = 0; i < m; i++) {
            int64_t low = (int64_t)w->values[i] * GRID_ONE - GRID_ONE / 2 - S * w->codes[i];
            w->fitted[i] = low <= F && low > F - GRID_ONE;
        }
        fitted_hulls(w, m);
        int64_t low_end = interval_end(w, S, -1, S0 / 256 - (S0 - S));
        int64_t high_end = interval_end(w, S, 1, S0 / 256 + (S0 - S));
        int64_t next = low_end + (high_end - low_end) / 2;
        if (next == S) {
            break;
        }
        S = next;
        best = best_offset(w, m, S, &F);
    }
    if (2 * best < total) {
        return 0;
    }
    /* An offset that differs by a multiple of S gives codes that differ by a constant, so F is taken modulo S. */
    int64_t quotient = F / S - (F % S < 0 ? 1 : 0);
    *step_out = (uint32_t)S;
    *offset_out = (uint32_t)(F - quotient * S);
    return 1;
}

/* The zigzag of a 16-bit correction, written to the planes low and high at index j. */
static inline void write_correction(uint16_t e, uint8_t *low, uint8_t *high, size_t j) {
    uint16_t z = (uint16_t)((uint16_t)(e << 1) ^ (uint16_t)(0u - (unsigned)(e >> 15)));
    low[j] = (uint8_t)z;
    high[j] = (uint8_t)(z >> 8);
}

/*
 * Maps the int16 values of a tile, x of rows x columns, to their codes on each
 * column's grid, and writes the zigzagged corrections to the planes low and
 * high. factors holds four arrays of columns doubles: 2^20 / S, F / S, S and
 * F + 2^19 of each column.
 *
 * A first loop, which compilers vectorize, takes the code nearest to
 * (v 2^20 - F) / S and computes its value in doubles, which is exact because
 * S c + F + 2^19 is an integer of less than 2^53 and the division by 2^20 is
 * exact. Where that value differs from v, a second loop tries the neighboring
 * code towards v in integers.
 */
static void grid_codes(const uint16_t *x, size_t rows, size_t columns, const uint32_t *steps,
                       const uint32_t *offsets, const double *factors, uint16_t *codes, uint8_t *low,
                       uint8_t *high) {
    const double *scale = factors, *shift = factors + columns;
    const double *step = factors + 2 * columns, *base = factors + 3 * columns;
    for (size_t r = 0; r < rows; r++) {
        const uint16_t *restrict in = x + r * columns;
        uint16_t *restrict out = codes + r * columns;
        uint8_t *restrict lo = low + r * columns;
        uint8_t *restrict hi = high + r * columns;
        for (size_t j = 0; j < columns; j++) {
            double v = (double)signed_16(in[j]);
            double c = floor(v * scale[j] - shift[j] + 0.5);
            c = fmin(fmax(c, -32768.0), 32767.0);
            double value = floor((step[j] * c + base[j]) * (1.0 / (double)GRID_ONE));
            out[j] = (uint16_t)(int32_t)c;
            write_correction((uint16_t)(int32_t)(v - value), lo, hi, j);
        }
        for (size_t j = 0; j < columns; j++) {
            if (j % 8 == 0 && j + 8 <= columns) {
                uint64_t a, b;
                memcpy(&a, lo + j, 8);
                memcpy(&b, hi + j, 8);
                if ((a | b) == 0) {
                    j += 7;
                    continue;
                }
            }
            if ((lo[j] | hi[j]) == 0) {
                continue;
            }
            int64_t v = signed_16(in[j]);
            int64_t c = signed_16(out[j]);
            int64_t other = grid_value(steps[j], offsets[j], c) < v ? c + 1 : c - 1;
            if (other >= -32768 && other <= 32767 && grid_value(steps[j], offsets[j], other) == v) {
                out[j] = (uint16_t)(uint64_t)other;
                write_correction(0, lo, hi, j);
            }
        }
    }
}

/*
 * Transforms and codes one tile in the given mode, with s = 0, or with the
 * split of section 8's rule if use_rule is set. A tile that the split makes
 * longer than its values is encoded with s = 0 (section 8).
 */
static int encode_tile(dz_context *context, const uint8_t *x, size_t rows, size_t columns, unsigned planes,
                       int mode, int use_rule, uint8_t *const *plane_buffers, void *row, uint8_t *arena,
                       size_t slot_size, coded_tile *coded) {
    size_t plane_size = rows * columns;
    transform_tile(x, rows, columns, planes, mode, plane_buffers, row);
    unsigned split = use_rule ? recommended_split(plane_buffers, planes, plane_size) : 0;
    int status = code_tile(context, plane_buffers, plane_size, planes, split, arena, slot_size, coded);
    if (status == DZ_OK && split != 0 && coded->total > (uint64_t)plane_size * planes) {
        transform_tile(x, rows, columns, planes, mode, plane_buffers, row);
        status = code_tile(context, plane_buffers, plane_size, planes, 0, arena, slot_size, coded);
    }
    return status;
}

/*
 * Encodes the first tile of a chunk with the trials of section 8, and sets
 * *kept to the index of the arena that holds the kept tile. With trial set,
 * the tile is coded in modes 0 and 1, and *mode is set to the mode of the
 * shorter. With split_trial or *use_rule set, the tile is then coded with the
 * split's rule, and *use_rule is set to whether the rule is used for the
 * chunk. Without either trial, the tile is coded once into arenas[0].
 */
static int encode_first_tile(dz_context *context, const uint8_t *x, size_t rows, size_t columns, unsigned planes,
                             int trial, int split_trial, int *mode, int *use_rule, uint8_t *const *plane_buffers,
                             void *row, uint8_t *const *arenas, size_t slot_size, coded_tile *coded, int *kept) {
    *kept = 0;
    if (!trial && !split_trial) {
        return encode_tile(context, x, rows, columns, planes, *mode, *use_rule, plane_buffers, row, arenas[0],
                           slot_size, coded);
    }
    /* arenas[*kept] holds the tile that is kept so far. */
    int status = encode_tile(context, x, rows, columns, planes, trial ? 0 : *mode, 0, plane_buffers, row, arenas[0],
                             slot_size, coded);
    if (status == DZ_OK && trial) {
        coded_tile haar;
        status = encode_tile(context, x, rows, columns, planes, 1, 0, plane_buffers, row, arenas[1], slot_size,
                             &haar);
        *mode = status == DZ_OK && haar.total < coded->total ? 1 : 0;
        if (*mode == 1) {
            *coded = haar;
            *kept = 1;
        }
    }
    if (status == DZ_OK && (split_trial || *use_rule)) {
        /*
         * The tile is coded again with the rule's split, unless the rule gives
         * s = 0. The rule's tile is the kept tile if the rule gives s = 0, or
         * if the split makes the tile longer than its values. With the trial
         * of the split, the rule is used for the chunk only if its tile is not
         * longer than the kept tile. With DZ_SPLIT_RULE, it is used for every
         * tile.
         */
        size_t plane_size = rows * columns;
        /*
         * code_tile with s = 0 leaves the planes unchanged, so they hold the
         * last mode that was coded: mode 1 after the trial of the mode, and
         * the fixed mode otherwise.
         */
        if (trial && *mode == 0) {
            transform_tile(x, rows, columns, planes, *mode, plane_buffers, row);
        }
        unsigned split = recommended_split(plane_buffers, planes, plane_size);
        *use_rule = 1;
        if (split != 0) {
            coded_tile with_rule;
            status = code_tile(context, plane_buffers, plane_size, planes, split, arenas[1 - *kept], slot_size,
                               &with_rule);
            if (status == DZ_OK && with_rule.total <= (uint64_t)plane_size * planes) {
                *use_rule = !split_trial || with_rule.total <= coded->total;
                if (*use_rule) {
                    *coded = with_rule;
                    *kept = 1 - *kept;
                }
            }
        }
    }
    return status;
}

int dz_encode(dz_context *context, const void *values, uint8_t dtype, uint8_t ndim, const uint64_t *shape,
              const dz_encode_options *options, void *chunk, size_t chunk_capacity, size_t *chunk_size) {
    dz_encode_options defaults = dz_default_options();
    uint64_t columns;
    if (options == NULL) {
        options = &defaults;
    }
    if (context == NULL || values == NULL || chunk == NULL || chunk_size == NULL ||
        (options->mode != DZ_MODE_TRIAL && options->mode != 0 && options->mode != 1) ||
        (options->split != DZ_SPLIT_TRIAL && options->split != DZ_SPLIT_NONE && options->split != DZ_SPLIT_RULE) ||
        (options->grid != DZ_GRID_NONE && options->grid != DZ_GRID_TRIAL && options->grid != DZ_GRID_ALWAYS)) {
        return DZ_ERROR_ARGUMENT;
    }
    int status = check_shape(dtype, ndim, shape, &columns);
    if (status != DZ_OK) {
        return status;
    }
    if ((uintptr_t)values % dtype_bytes(dtype) != 0) {
        return DZ_ERROR_ARGUMENT;
    }
    uint32_t block_rows = options->block_rows ? options->block_rows : dz_recommended_block_rows(dtype, ndim, shape);
    uint64_t max_rows = min_u64(shape[0], block_rows);
    if (max_rows * columns > MAX_TILE_ELEMENTS) {
        return DZ_ERROR_ARGUMENT;
    }
    /*
     * A row of one value is not changed by the Haar transform, so with one
     * column both modes give tiles of the same length, and the trial chooses
     * mode 0 without encoding the first tile twice.
     */
    int mode = options->mode == DZ_MODE_TRIAL && columns == 1 ? 0 : options->mode;
    int trial = mode == DZ_MODE_TRIAL;
    unsigned planes = dtype_bytes(dtype);
    /* With one byte plane, the rule gives s = 0, so the trial of the split would compare a tile with itself. */
    int use_rule = options->split == DZ_SPLIT_RULE;
    int split_trial = options->split == DZ_SPLIT_TRIAL && planes > 1;
    int grid = options->grid != DZ_GRID_NONE && dtype == DZ_INT16;
    int grid_trial = grid && options->grid == DZ_GRID_TRIAL;
    uint64_t tiles = (shape[0] - 1) / block_rows + 1;

    /*
     * Workspace: a buffer for each plane, the rows of encode_tile, and an arena
     * of the coded planes and the low bits of a tile, twice for the trials of
     * the first tile, which keep the shorter tile so far in one arena and code
     * the next candidate in the other. A tile and a row hold at most 2^27
     * elements, so each size is less than 2^36 bytes, but the total can exceed
     * SIZE_MAX where size_t has 32 bits. With the grid, the workspace also
     * holds the planes of the corrections and their arena, the codes of a
     * tile, and the work of fit_column and grid_codes.
     */
    unsigned arena_count = trial || split_trial || grid_trial ? 2u : 1u;
    size_t tile_elements = (size_t)(max_rows * columns);
    uint64_t plane_buffer = align_up(tile_elements);
    uint64_t row_buffer = align_up((3 * columns + 4) * planes);
    uint64_t slot_bytes = align_up(ZSTD_compressBound(tile_elements));
    uint64_t arena_size = (planes + 1) * slot_bytes;
    uint64_t base_size = (grid ? 2u : 1u) * planes * plane_buffer + row_buffer + arena_count * arena_size;
    uint64_t codes_size = align_up(2 * tile_elements);
    uint64_t parameters_size = align_up(40 * columns); /* steps, offsets, and the four factors of grid_codes */
    uint64_t fit_size = align_up(65536 * 4) * 6 + align_up(65536) + align_up(8192) +
                        2 * align_up(65536 * sizeof(grid_point));
    uint64_t work_size = base_size + (grid ? arena_size + codes_size + parameters_size + fit_size : 0);
    if (work_size > SIZE_MAX) {
        return DZ_ERROR_SIZE_LIMIT;
    }
    size_t slot_size = (size_t)slot_bytes;
    status = reserve(context, (size_t)work_size);
    if (status != DZ_OK) {
        return status;
    }
    uint8_t *work = context->work;
    uint8_t *plane_buffers[16];
    for (unsigned k = 0; k < (grid ? 2u : 1u) * planes; k++) {
        plane_buffers[k] = work + (size_t)(k * plane_buffer);
    }
    void *row = work + (size_t)((grid ? 2u : 1u) * planes * plane_buffer);
    uint8_t *arenas[2] = {NULL, NULL};
    for (unsigned k = 0; k < arena_count; k++) {
        arenas[k] = (uint8_t *)row + (size_t)(row_buffer + k * arena_size);
    }
    uint8_t *correction_arena = NULL;
    uint16_t *codes = NULL;
    uint32_t *steps = NULL, *offsets = NULL;
    double *factors = NULL;
    if (grid) {
        correction_arena = work + (size_t)base_size;
        codes = (uint16_t *)(correction_arena + (size_t)arena_size);
        steps = (uint32_t *)((uint8_t *)codes + (size_t)codes_size);
        offsets = steps + (size_t)columns;
        factors = (double *)(offsets + (size_t)columns);
        uint8_t *fit = (uint8_t *)steps + (size_t)parameters_size;
        /* Six arrays of 65536 4-byte elements, the flags, the bits of the values seen, and the two arrays of points. */
        size_t part = (size_t)align_up(65536 * 4);
        size_t point_part = (size_t)align_up(65536 * sizeof(grid_point));
        grid_work gw;
        gw.counts = (uint32_t *)fit;
        gw.values = (int32_t *)(fit + part);
        gw.weights = (uint32_t *)(fit + 2 * part);
        gw.codes = (int32_t *)(fit + 3 * part);
        gw.upper = (uint32_t *)(fit + 4 * part);
        gw.lower = (uint32_t *)(fit + 5 * part);
        gw.fitted = fit + 6 * part;
        gw.seen = (uint64_t *)(fit + 6 * part + (size_t)align_up(65536));
        gw.points = (grid_point *)((uint8_t *)gw.seen + (size_t)align_up(8192));
        gw.scratch = (grid_point *)((uint8_t *)gw.points + point_part);
        gw.upper_size = 0;
        gw.lower_size = 0;
        memset(gw.counts, 0, 65536 * 4);
        memset(gw.seen, 0, 8192);
        size_t fit_rows = (size_t)min_u64(shape[0], GRID_FIT_ROWS);
        size_t row_step = (size_t)(shape[0] / fit_rows);
        int any = 0;
        for (size_t j = 0; j < (size_t)columns; j++) {
            steps[j] = (uint32_t)GRID_ONE;
            offsets[j] = 0;
            any |= fit_column((const uint16_t *)values, fit_rows, row_step, (size_t)columns, j, &gw, &steps[j],
                              &offsets[j]);
            factors[j] = (double)GRID_ONE / (double)steps[j];
            factors[columns + j] = (double)offsets[j] / (double)steps[j];
            factors[2 * columns + j] = (double)steps[j];
            factors[3 * columns + j] = (double)offsets[j] + (double)(GRID_ONE / 2);
        }
        grid = any;
    }

    ZSTD_CCtx_reset(context->cctx, ZSTD_reset_session_and_parameters);
    if (ZSTD_isError(ZSTD_CCtx_setParameter(context->cctx, ZSTD_c_compressionLevel, options->zstd_level)) ||
        ZSTD_isError(ZSTD_CCtx_setParameter(context->cctx, ZSTD_c_checksumFlag, options->zstd_checksum != 0)) ||
        ZSTD_isError(ZSTD_CCtx_setParameter(context->cctx, ZSTD_c_contentSizeFlag, 1)) ||
        ZSTD_isError(ZSTD_CCtx_setParameter(context->cctx, ZSTD_c_dictIDFlag, 0))) {
        return DZ_ERROR_ARGUMENT;
    }

    /*
     * The first tile is encoded before the header is written, because its
     * trials choose the mode, the use of the split's rule and, with
     * DZ_GRID_TRIAL, whether the chunk uses the grid. With the grid, the
     * trials of the mode and the split are made on the tile of codes, whose
     * corrections are coded once, with s = 0. The trial of the grid then
     * encodes the tile of values in the mode and with the choice of the split
     * made for the codes, into the arena that the kept tile does not use. The
     * grid is kept if its estimate of the chunk's length is the shorter: the
     * length of the first tile, with the corrections and the longer entry,
     * times the number of tiles, plus the parameters.
     */
    size_t first_rows = (size_t)min_u64(block_rows, shape[0]);
    const uint8_t *first_x = values;
    coded_tile first, first_corrections;
    first_corrections.total = 0;
    int kept = 0;
    if (grid) {
        grid_codes((const uint16_t *)values, first_rows, (size_t)columns, steps, offsets, factors, codes,
                   plane_buffers[planes], plane_buffers[planes + 1]);
        status = code_tile(context, plane_buffers + planes, first_rows * (size_t)columns, planes, 0,
                           correction_arena, slot_size, &first_corrections);
        first_x = (const uint8_t *)codes;
    }
    if (status == DZ_OK) {
        status = encode_first_tile(context, first_x, first_rows, (size_t)columns, planes, trial, split_trial,
                                   &mode, &use_rule, plane_buffers, row, arenas, slot_size, &first, &kept);
    }
    if (status == DZ_OK && grid && grid_trial) {
        coded_tile plain;
        status = encode_tile(context, values, first_rows, (size_t)columns, planes, mode, use_rule, plane_buffers,
                             row, arenas[1 - kept], slot_size, &plain);
        double with_grid = (double)(first.total + first_corrections.total + 5u * planes) * (double)tiles +
                           8.0 * (double)columns;
        if (status == DZ_OK && !(with_grid < (double)plain.total * (double)tiles)) {
            grid = 0;
            first = plain;
            first_corrections.total = 0;
        }
    }
    if (status != DZ_OK) {
        return status;
    }

    size_t header_size = FIXED_HEADER_SIZE + 8u * ndim + (grid ? (size_t)(8u * columns) : 0u);
    size_t entry_size = 1u + 5u * planes * (grid ? 2u : 1u);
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

    uint8_t *out = chunk;
    memcpy(out, "DZIG", 4);
    out[4] = DZ_FORMAT_VERSION_MAJOR;
    out[5] = DZ_FORMAT_VERSION_MINOR;
    out[6] = dtype;
    out[7] = ndim;
    write_le(out + 8, grid ? DZ_FLAG_GRID : 0, 4);
    write_le(out + 12, block_rows, 4);
    write_le(out + 16, columns, 4);
    write_le(out + 20, 0, 4);
    for (unsigned d = 0; d < ndim; d++) {
        write_le(out + FIXED_HEADER_SIZE + 8u * d, shape[d], 8);
    }
    if (grid) {
        uint8_t *parameters = out + FIXED_HEADER_SIZE + 8u * ndim;
        for (size_t j = 0; j < (size_t)columns; j++) {
            write_le(parameters + 8 * j, steps[j], 4);
            write_le(parameters + 8 * j + 4, offsets[j], 4);
        }
    }

    const uint8_t *rows_in = values;
    size_t row_bytes = (size_t)columns * planes;
    size_t offset = directory_end;
    for (uint64_t t = 0; t < tiles; t++) {
        size_t rows = (size_t)min_u64(block_rows, shape[0] - t * block_rows);
        const uint8_t *x = rows_in + (size_t)(t * block_rows) * row_bytes;
        coded_tile coded = first, corrections = first_corrections;
        if (t > 0 && grid) {
            grid_codes((const uint16_t *)x, rows, (size_t)columns, steps, offsets, factors, codes,
                       plane_buffers[planes], plane_buffers[planes + 1]);
            status = code_tile(context, plane_buffers + planes, rows * (size_t)columns, planes, 0, correction_arena,
                               slot_size, &corrections);
            if (status != DZ_OK) {
                return status;
            }
            x = (const uint8_t *)codes;
        }
        if (t > 0) {
            status = encode_tile(context, x, rows, (size_t)columns, planes, mode, use_rule, plane_buffers, row,
                                 arenas[0], slot_size, &coded);
            if (status != DZ_OK) {
                return status;
            }
        }
        if (coded.total > chunk_capacity - offset || corrections.total > chunk_capacity - offset - coded.total) {
            return DZ_ERROR_OUTPUT_TOO_SMALL;
        }
        uint8_t *entry = out + header_size + (size_t)t * entry_size;
        entry[0] = (uint8_t)((unsigned)mode + 4 * coded.split);
        memcpy(out + offset, coded.low, coded.low_length);
        offset += coded.low_length;
        for (unsigned k = 0; k < (grid ? 2u : 1u) * planes; k++) {
            const coded_tile *source = k < planes ? &coded : &corrections;
            unsigned p = k % planes;
            entry[1 + 5 * k] = source->coding[p];
            write_le(entry + 2 + 5 * k, source->length[p], 4);
            memcpy(out + offset, source->data[p], source->length[p]);
            offset += source->length[p];
        }
    }
    *chunk_size = offset;
    return DZ_OK;
}
