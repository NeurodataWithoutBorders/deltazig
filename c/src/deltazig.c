/* The deltazig library: encoding and decoding of chunks of SPEC.md version 0.1, with column groups. */

#include "deltazig.h"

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
    case DZ_ERROR_TILES: return "group_columns is 0 or greater than C, or a tile has more than 2^27 elements";
    case DZ_ERROR_DIRECTORY: return "the header and the directory exceed 2^64 - 1 bytes, or the chunk is shorter than them";
    case DZ_ERROR_UNKNOWN_MODE_OR_CODING: return "a mode or a plane coding is not known";
    case DZ_ERROR_PLANE_LENGTH: return "a stored or zero plane has the wrong length";
    case DZ_ERROR_PAYLOAD_LENGTH: return "the sum of the plane lengths differs from the length of the payload";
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

/* Q, the number of column groups (section 4). */
static uint64_t column_groups(const dz_info *info) {
    return (info->columns - 1) / info->group_columns + 1;
}

/* The number of rows of row block b. */
static uint64_t block_rows_of(const dz_info *info, uint64_t b) {
    return min_u64(info->block_rows, info->shape[0] - b * info->block_rows);
}

/* The number of columns of column group g. */
static uint64_t group_columns_of(const dz_info *info, uint64_t g) {
    return min_u64(info->group_columns, info->columns - g * info->group_columns);
}

/* R x Ct of tile t, which covers row block t / Q and column group t mod Q. */
static uint64_t tile_elements(const dz_info *info, uint64_t t) {
    uint64_t q = column_groups(info);
    return block_rows_of(info, t / q) * group_columns_of(info, t % q);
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
    uint32_t flags = read_u32(chunk + 8);
    info->block_rows = read_u32(chunk + 12);
    info->group_columns = read_u32(chunk + 16);
    uint32_t reserved = read_u32(chunk + 20);
    if (!valid_dtype(info->dtype) || flags != 0 || reserved != 0 || info->ndim == 0 ||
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
    if (info->group_columns == 0 || info->group_columns > info->columns) {
        return DZ_ERROR_TILES;
    }
    /* G < 2^32 and min(n0, B) < 2^32, so the product fits. */
    if (min_u64(info->shape[0], info->block_rows) * info->group_columns > MAX_TILE_ELEMENTS) {
        return DZ_ERROR_TILES;
    }
    /* At most n0 row blocks and C column groups, whose product fits. */
    info->tiles = ((info->shape[0] - 1) / info->block_rows + 1) * column_groups(info);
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
        if (entry[0] > 1) {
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
        uint64_t plane_size = tile_elements(info, t);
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

static int decode_region(dz_context *context, const uint8_t *chunk, size_t chunk_size, uint64_t first_row,
                         uint64_t row_count, uint64_t first_column, uint64_t column_count, int all_rows,
                         int all_columns, uint8_t *values, size_t values_capacity, dz_info *info) {
    size_t header_size, directory_end;
    int status = check_header(chunk, chunk_size, info, &header_size);
    if (status != DZ_OK) {
        return status;
    }
    status = check_directory(chunk, chunk_size, info, header_size, &directory_end);
    if (status != DZ_OK) {
        return status;
    }
    if (all_rows) {
        row_count = info->shape[0];
    }
    if (all_columns) {
        column_count = info->columns;
    }
    unsigned planes = dtype_bytes(info->dtype);
    if (first_row > info->shape[0] || row_count > info->shape[0] - first_row ||
        first_column > info->columns || column_count > info->columns - first_column ||
        (uintptr_t)values % planes != 0) {
        return DZ_ERROR_ARGUMENT;
    }
    uint64_t row_bytes = column_count * planes; /* at most the decoded size */
    uint64_t output_size;
    if (mul_u64(row_count, row_bytes, &output_size) || output_size > values_capacity) {
        return DZ_ERROR_OUTPUT_TOO_SMALL;
    }
    if (row_count == 0 || column_count == 0) {
        return DZ_OK;
    }

    /*
     * Workspace: a buffer for each plane, the rows of decode_tile, and two rows
     * of acc. A tile and a row hold at most 2^27 elements, so each size is less
     * than 2^34 bytes, but the total can exceed SIZE_MAX where size_t has 32 bits.
     */
    uint64_t group = info->group_columns;
    uint64_t tile_elements = min_u64(info->shape[0], info->block_rows) * group;
    uint64_t plane_buffer = align_up(tile_elements);
    uint64_t row_work = align_up((2 * group + 4) * planes);
    uint64_t acc_size = align_up(2 * group * planes);
    uint64_t work_size = planes * plane_buffer + row_work + acc_size;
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

    uint64_t entry_size = 1u + 5u * planes;
    const uint8_t *directory = chunk + header_size;
    uint64_t q = column_groups(info);
    uint64_t end_row = first_row + row_count;
    uint64_t end_column = first_column + column_count;
    uint64_t first_block = first_row / info->block_rows;
    uint64_t last_block = (end_row - 1) / info->block_rows;
    uint64_t first_group = first_column / group;
    uint64_t last_group = (end_column - 1) / group;
    size_t offset = directory_end;
    for (uint64_t t = 0; t <= last_block * q + last_group; t++) {
        const uint8_t *entry = directory + t * entry_size;
        uint64_t b = t / q;
        uint64_t g = t % q;
        if (b < first_block || g < first_group || g > last_group) {
            for (unsigned k = 0; k < planes; k++) {
                offset += read_u32(entry + 2 + 5 * k);
            }
            continue;
        }
        int mode = entry[0];
        uint64_t tile_start = b * info->block_rows;
        uint64_t rows = block_rows_of(info, b);
        uint64_t column_start = g * group;
        uint64_t columns = group_columns_of(info, g);
        size_t plane_size = (size_t)(rows * columns);
        const uint8_t *plane_data[8];
        for (unsigned k = 0; k < planes; k++) {
            uint8_t coding = entry[1 + 5 * k];
            uint32_t length = read_u32(entry + 2 + 5 * k);
            uint8_t *buffer = work + (size_t)(k * plane_buffer);
            if (coding == CODING_STORED) {
                plane_data[k] = chunk + offset;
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
        /* first, last, column_first and column_last are at most the tile's rows or columns, at most 2^27. */
        size_t first = (size_t)(first_row > tile_start ? first_row - tile_start : 0);
        size_t last = (size_t)min_u64(rows, end_row - tile_start);
        size_t column_first = (size_t)(first_column > column_start ? first_column - column_start : 0);
        size_t column_last = (size_t)min_u64(columns, end_column - column_start);
        size_t out_row = (size_t)(tile_start + first - first_row);
        size_t out_column = (size_t)(column_start + column_first - first_column);
        uint8_t *out = values + (out_row * (size_t)column_count + out_column) * planes;
        size_t stride = (size_t)column_count;
        size_t n = (size_t)columns;
        switch (planes) {
        case 1:
            decode_tile_8(plane_data, n, mode, first, last, column_first, column_last, (uint8_t *)out, stride, row,
                          acc);
            break;
        case 2:
            decode_tile_16(plane_data, n, mode, first, last, column_first, column_last, (uint16_t *)out, stride,
                           row, acc);
            break;
        case 4:
            decode_tile_32(plane_data, n, mode, first, last, column_first, column_last, (uint32_t *)out, stride,
                           row, acc);
            break;
        default:
            decode_tile_64(plane_data, n, mode, first, last, column_first, column_last, (uint64_t *)out, stride,
                           row, acc);
            break;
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
    return decode_region(context, chunk, chunk_size, 0, 0, 0, 0, 1, 1, values, values_capacity, info ? info : &local);
}

int dz_decode_rows(dz_context *context, const void *chunk, size_t chunk_size, uint64_t first_row,
                   uint64_t row_count, void *values, size_t values_capacity, dz_info *info) {
    dz_info local;
    if (context == NULL || (chunk == NULL && chunk_size != 0) || (values == NULL && values_capacity != 0)) {
        return DZ_ERROR_ARGUMENT;
    }
    return decode_region(context, chunk, chunk_size, first_row, row_count, 0, 0, 0, 1, values, values_capacity,
                         info ? info : &local);
}

int dz_decode_region(dz_context *context, const void *chunk, size_t chunk_size, uint64_t first_row,
                     uint64_t row_count, uint64_t first_column, uint64_t column_count, void *values,
                     size_t values_capacity, dz_info *info) {
    dz_info local;
    if (context == NULL || (chunk == NULL && chunk_size != 0) || (values == NULL && values_capacity != 0)) {
        return DZ_ERROR_ARGUMENT;
    }
    return decode_region(context, chunk, chunk_size, first_row, row_count, first_column, column_count, 0, 0,
                         values, values_capacity, info ? info : &local);
}

/* Encoding. */

dz_encode_options dz_default_options(void) {
    dz_encode_options options = {0, DZ_MODE_TRIAL, 1, 0, 0};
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

/* B as section 8 recommends for tiles of tile_columns columns. */
static uint32_t recommended_rows(uint8_t dtype, uint64_t n0, uint64_t columns) {
    uint64_t row_bytes = columns * dtype_bytes(dtype);
    uint64_t by_cache = min_u64(2000, 1536000 / row_bytes);
    uint64_t by_tile_bytes = (65536 + row_bytes - 1) / row_bytes;
    uint64_t rows = by_cache > by_tile_bytes ? by_cache : by_tile_bytes;
    rows = rows > 64 ? rows : 64;
    rows = min_u64(rows, MAX_TILE_ELEMENTS / columns);
    rows = min_u64(rows, n0);
    /* Tiles of nearly equal length, as many as tiles of the longest length would need. */
    uint64_t tiles = (n0 - 1) / rows + 1;
    return (uint32_t)((n0 - 1) / tiles + 1);
}

uint32_t dz_recommended_block_rows(uint8_t dtype, uint8_t ndim, const uint64_t *shape) {
    return dz_recommended_block_rows_groups(dtype, ndim, shape, 0);
}

uint32_t dz_recommended_block_rows_groups(uint8_t dtype, uint8_t ndim, const uint64_t *shape,
                                          uint32_t group_columns) {
    uint64_t columns;
    if (check_shape(dtype, ndim, shape, &columns) != DZ_OK || group_columns > columns) {
        return 0;
    }
    return recommended_rows(dtype, shape[0], group_columns ? group_columns : columns);
}

size_t dz_encoded_size_bound(uint8_t dtype, uint8_t ndim, const uint64_t *shape, uint32_t block_rows) {
    return dz_encoded_size_bound_groups(dtype, ndim, shape, block_rows, 0);
}

size_t dz_encoded_size_bound_groups(uint8_t dtype, uint8_t ndim, const uint64_t *shape, uint32_t block_rows,
                                    uint32_t group_columns) {
    uint64_t columns;
    if (check_shape(dtype, ndim, shape, &columns) != DZ_OK || group_columns > columns) {
        return 0;
    }
    uint64_t group = group_columns ? group_columns : columns;
    if (block_rows == 0) {
        block_rows = recommended_rows(dtype, shape[0], group);
    }
    if (min_u64(shape[0], block_rows) * group > MAX_TILE_ELEMENTS) {
        return 0;
    }
    /* At most n0 row blocks and C column groups, whose product fits, by check_shape. */
    uint64_t tiles = ((shape[0] - 1) / block_rows + 1) * ((columns - 1) / group + 1);
    uint64_t directory;
    uint64_t data = shape[0] * columns * dtype_bytes(dtype); /* fits, by check_shape */
    uint64_t total;
    if (mul_u64(tiles, 1u + 5u * dtype_bytes(dtype), &directory) ||
        add_u64(FIXED_HEADER_SIZE + 8u * ndim, directory, &total) || add_u64(total, data, &total) ||
        total > SIZE_MAX) {
        return 0;
    }
    return (size_t)total;
}

/* The coding and the data of each plane of one encoded tile. */
typedef struct coded_tile {
    uint8_t coding[8];
    size_t length[8];
    const uint8_t *data[8];
    uint64_t total;
} coded_tile;

/*
 * Transforms one tile into the plane buffers, and codes each plane as section 8
 * recommends into the slots of arena, each of slot_size bytes.
 */
static int encode_tile(dz_context *context, const uint8_t *x, size_t rows, size_t columns, size_t stride,
                       unsigned planes, int mode, uint8_t *const *plane_buffers, void *row, uint8_t *arena,
                       size_t slot_size, coded_tile *coded) {
    switch (planes) {
    case 1: encode_tile_8(x, rows, columns, stride, mode, plane_buffers, row); break;
    case 2: encode_tile_16((const uint16_t *)x, rows, columns, stride, mode, plane_buffers, row); break;
    case 4: encode_tile_32((const uint32_t *)x, rows, columns, stride, mode, plane_buffers, row); break;
    default: encode_tile_64((const uint64_t *)x, rows, columns, stride, mode, plane_buffers, row); break;
    }
    size_t plane_size = rows * columns;
    coded->total = 0;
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

int dz_encode(dz_context *context, const void *values, uint8_t dtype, uint8_t ndim, const uint64_t *shape,
              const dz_encode_options *options, void *chunk, size_t chunk_capacity, size_t *chunk_size) {
    dz_encode_options defaults = dz_default_options();
    uint64_t columns;
    if (options == NULL) {
        options = &defaults;
    }
    if (context == NULL || values == NULL || chunk == NULL || chunk_size == NULL ||
        (options->mode != DZ_MODE_TRIAL && options->mode != 0 && options->mode != 1)) {
        return DZ_ERROR_ARGUMENT;
    }
    int status = check_shape(dtype, ndim, shape, &columns);
    if (status != DZ_OK) {
        return status;
    }
    if (options->group_columns > columns) {
        return DZ_ERROR_ARGUMENT;
    }
    if ((uintptr_t)values % dtype_bytes(dtype) != 0) {
        return DZ_ERROR_ARGUMENT;
    }
    uint64_t group = options->group_columns ? options->group_columns : columns;
    uint64_t groups = (columns - 1) / group + 1;
    uint32_t block_rows = options->block_rows ? options->block_rows : recommended_rows(dtype, shape[0], group);
    uint64_t max_rows = min_u64(shape[0], block_rows);
    if (max_rows * group > MAX_TILE_ELEMENTS) {
        return DZ_ERROR_ARGUMENT;
    }
    /*
     * A row of one value is not changed by the Haar transform, so with tiles of
     * one column (G = 1 or C = 1) both modes give tiles of the same length, and
     * the trial chooses mode 0 without encoding the first tile twice.
     */
    int mode = options->mode == DZ_MODE_TRIAL && group == 1 ? 0 : options->mode;
    int trial = mode == DZ_MODE_TRIAL;
    unsigned planes = dtype_bytes(dtype);
    uint64_t tiles = ((shape[0] - 1) / block_rows + 1) * groups;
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
     * Workspace: a buffer for each plane, the rows of encode_tile, and an arena
     * of coded planes for each mode that is tried. A tile and a row hold at most
     * 2^27 elements, so each size is less than 2^35 bytes, but the total can
     * exceed SIZE_MAX where size_t has 32 bits.
     */
    size_t tile_elements = (size_t)(max_rows * group);
    uint64_t plane_buffer = align_up(tile_elements);
    uint64_t row_buffer = align_up((3 * group + 4) * planes);
    uint64_t slot_bytes = align_up(ZSTD_compressBound(tile_elements));
    uint64_t arena_size = planes * slot_bytes;
    uint64_t work_size = planes * plane_buffer + row_buffer + (trial ? 2u : 1u) * arena_size;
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
    uint8_t *arenas[2] = {work + (size_t)(planes * plane_buffer + row_buffer),
                          trial ? work + (size_t)(planes * plane_buffer + row_buffer + arena_size) : NULL};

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
    write_le(out + 8, 0, 4);
    write_le(out + 12, block_rows, 4);
    write_le(out + 16, group, 4);
    write_le(out + 20, 0, 4);
    for (unsigned d = 0; d < ndim; d++) {
        write_le(out + FIXED_HEADER_SIZE + 8u * d, shape[d], 8);
    }

    const uint8_t *rows_in = values;
    size_t row_bytes = (size_t)columns * planes;
    size_t offset = directory_end;
    for (uint64_t t = 0; t < tiles; t++) {
        uint64_t b = t / groups;
        uint64_t g = t % groups;
        size_t rows = (size_t)min_u64(block_rows, shape[0] - b * block_rows);
        size_t tile_columns = (size_t)min_u64(group, columns - g * group);
        const uint8_t *x = rows_in + (size_t)(b * block_rows) * row_bytes + (size_t)(g * group) * planes;
        coded_tile coded;
        if (t == 0 && trial) {
            coded_tile haar;
            status = encode_tile(context, x, rows, tile_columns, (size_t)columns, planes, 0, plane_buffers, row,
                                 arenas[0], slot_size, &coded);
            if (status == DZ_OK) {
                status = encode_tile(context, x, rows, tile_columns, (size_t)columns, planes, 1, plane_buffers,
                                     row, arenas[1], slot_size, &haar);
            }
            if (status != DZ_OK) {
                return status;
            }
            mode = haar.total < coded.total ? 1 : 0;
            if (mode == 1) {
                coded = haar;
            }
        } else {
            status = encode_tile(context, x, rows, tile_columns, (size_t)columns, planes, mode, plane_buffers,
                                 row, arenas[0], slot_size, &coded);
            if (status != DZ_OK) {
                return status;
            }
        }
        if (coded.total > chunk_capacity - offset) {
            return DZ_ERROR_OUTPUT_TOO_SMALL;
        }
        uint8_t *entry = out + header_size + (size_t)t * entry_size;
        entry[0] = (uint8_t)mode;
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
