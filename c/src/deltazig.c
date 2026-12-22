/* The deltazig library: encoding and decoding of chunks of SPEC.md version 0.1. */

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
/* A column's table of distinct int16 values has at most this many entries (section 5.2). */
#define MAX_TABLE_ENTRIES UINT64_C(65536)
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

/* The number of planes of each tile. */
static unsigned coded_planes(const dz_info *info) {
    return dtype_bytes(info->dtype);
}

/*
 * Section 5.2: replaces the codes of rows first to last - 1 of a tile, which
 * are written to out from row first, by their values. Column j's table has
 * counts[j] entries, which start at entries + starts[j], and code c is the
 * entry at index min((c + floor(counts[j] / 2)) mod 2^16, counts[j] - 1).
 */
static void apply_ranks(uint16_t *out, size_t rows, size_t columns, const uint16_t *entries, const uint64_t *starts,
                        const uint32_t *counts) {
    for (size_t r = 0; r < rows; r++) {
        uint16_t *restrict values = out + r * columns;
        for (size_t j = 0; j < columns; j++) {
            uint32_t index = (uint32_t)(uint16_t)(values[j] + (counts[j] >> 1));
            index = index < counts[j] ? index : counts[j] - 1;
            values[j] = entries[starts[j] + index];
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
    int ranks = info->flags == DZ_FLAG_RANKS;
    int flags_valid = info->flags == 0 || (ranks && info->dtype == DZ_INT16);
    if (!valid_dtype(info->dtype) || !flags_valid || reserved != 0 || info->ndim == 0 ||
        info->ndim > DZ_MAX_NDIM || info->block_rows == 0) {
        return DZ_ERROR_HEADER_FIELD;
    }
    /* With the ranks flag, the number of entries and the length of the frame of the tables follow the shape. */
    *header_size = FIXED_HEADER_SIZE + 8u * info->ndim + (ranks ? 16u : 0u);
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
    if (ranks) {
        /* Condition 7: the tables have at most 65536 entries for each column, and their frame lies in the chunk. */
        const uint8_t *sizes = chunk + FIXED_HEADER_SIZE + 8u * info->ndim;
        info->table_entries = read_le(sizes, 8);
        uint64_t frame_length = read_le(sizes + 8, 8);
        if (info->table_entries > MAX_TABLE_ENTRIES * info->columns || frame_length > size - *header_size) {
            return DZ_ERROR_DIRECTORY;
        }
        *header_size += (size_t)frame_length;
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

/*
 * Section 5.2: decodes the tables of a chunk with the ranks flag, from the
 * frame of length bytes at frame, into the workspace at table, of
 * 2 C + 2 entries bytes, and checks that the counts sum to entries. Sets
 * starts and counts, of C elements each, and *values to the first entry, and
 * replaces each entry of the frame, a difference from the previous entry of
 * its column modulo 2^16, by its value.
 */
static int decode_tables(dz_context *context, const uint8_t *frame, size_t length, size_t columns, uint64_t entries,
                         uint8_t *table, uint64_t *starts, uint32_t *counts, uint16_t **values) {
    int status = decode_zstd_plane(context, frame, length, (size_t)(2 * columns + 2 * entries), table);
    if (status != DZ_OK) {
        return status;
    }
    uint64_t total = 0;
    for (size_t j = 0; j < columns; j++) {
        counts[j] = (uint32_t)read_le(table + 2 * j, 2) + 1u;
        starts[j] = total;
        total += counts[j];
    }
    if (total != entries) {
        return DZ_ERROR_ZSTD_PLANE;
    }
    uint16_t *e = (uint16_t *)(table + 2 * columns);
    for (size_t j = 0; j < columns; j++) {
        uint16_t value = 0;
        for (uint64_t i = starts[j]; i < starts[j] + counts[j]; i++) {
            value = (uint16_t)(value + read_le(table + 2 * columns + 2 * i, 2));
            e[i] = value;
        }
    }
    *values = e;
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
    int ranks = (info->flags & DZ_FLAG_RANKS) != 0;
    uint64_t tile_elements = min_u64(info->shape[0], info->block_rows) * info->columns;
    uint64_t plane_buffer = align_up(tile_elements);
    uint64_t row_work = align_up((2 * info->columns + 4) * planes);
    uint64_t acc_size = align_up(2 * row_bytes);
    /* With the ranks, the decoded tables, and the start and the number of entries of each column's table. */
    uint64_t table_size = ranks ? align_up(2 * info->columns + 2 * info->table_entries) : 0;
    uint64_t index_size = ranks ? align_up(12 * info->columns) : 0;
    uint64_t work_size = all_planes * plane_buffer + row_work + acc_size + table_size + index_size;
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
    uint8_t *table = work + (size_t)(all_planes * plane_buffer + row_work + acc_size);
    uint64_t *starts = (uint64_t *)(table + (size_t)table_size);
    uint32_t *counts = (uint32_t *)(starts + (size_t)info->columns);
    uint16_t *entries = NULL;
    if (ranks) {
        size_t frame_start = FIXED_HEADER_SIZE + 8u * info->ndim + 16u;
        status = decode_tables(context, chunk + frame_start, header_size - frame_start, (size_t)info->columns,
                               info->table_entries, table, starts, counts, &entries);
        if (status != DZ_OK) {
            return status;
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
        const uint8_t *low = chunk + offset;
        offset += (size_t)low_bits_length(plane_size, split);
        const uint8_t *plane_data[8];
        uint8_t *buffers[8];
        for (unsigned k = 0; k < all_planes; k++) {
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
        uint8_t *out = values + (size_t)((tile_start + first - first_row) * row_bytes);
        size_t columns = (size_t)info->columns;
        switch (planes) {
        case 1: decode_tile_8(plane_data, columns, mode, first, last, (uint8_t *)out, row, acc); break;
        case 2: decode_tile_16(plane_data, columns, mode, first, last, (uint16_t *)out, row, acc); break;
        case 4: decode_tile_32(plane_data, columns, mode, first, last, (uint32_t *)out, row, acc); break;
        default: decode_tile_64(plane_data, columns, mode, first, last, (uint64_t *)out, row, acc); break;
        }
        if (ranks) {
            apply_ranks((uint16_t *)out, last - first, columns, entries, starts, counts);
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
    dz_encode_options options = {0, DZ_MODE_TRIAL, 1, 0, DZ_SPLIT_TRIAL, DZ_RANKS_NONE};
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

/* The largest size of an encoded chunk, in which the tables of section 5.2 are counted if ranks is nonzero. */
static size_t size_bound(uint8_t dtype, uint8_t ndim, const uint64_t *shape, uint32_t block_rows, int ranks) {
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
    uint64_t tiles = (shape[0] - 1) / block_rows + 1;
    uint64_t directory;
    uint64_t header = FIXED_HEADER_SIZE + 8u * ndim;
    if (ranks && dtype == DZ_INT16 && columns <= DZ_RANKS_MAX_COLUMNS) {
        /* The tables have at most min(n0, 65536) entries for each column. */
        uint64_t table = 2 * columns + 2 * columns * min_u64(shape[0], MAX_TABLE_ENTRIES);
        if (table > SIZE_MAX) {
            return 0;
        }
        header += 16u + ZSTD_compressBound((size_t)table);
    }
    uint64_t total;
    if (mul_u64(tiles, 1u + 5u * dtype_bytes(dtype), &directory) || add_u64(header, directory, &total) ||
        add_u64(total, shape[0] * columns * dtype_bytes(dtype), &total) || total > SIZE_MAX) {
        return 0;
    }
    return (size_t)total;
}

size_t dz_encoded_size_bound(uint8_t dtype, uint8_t ndim, const uint64_t *shape, uint32_t block_rows) {
    return size_bound(dtype, ndim, shape, block_rows, 0);
}

size_t dz_encoded_size_bound_ranks(uint8_t dtype, uint8_t ndim, const uint64_t *shape, uint32_t block_rows) {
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
 * The ranks of section 5.2. Each column's distinct values are marked in a
 * bitmap, in which bit b stands for the value b - 2^15, so the bits are in
 * the order of the values. With the number of bits set in the words before
 * each word, the rank of a value is that number plus the bits set below it in
 * its word. Each column's bitmap holds only the words from that of its least
 * value to that of its greatest, so that the bitmaps of a recording whose
 * values span a few thousand stay in the processor's cache.
 */
#define RANK_WORDS 1024u
#define TABLE_STAGING_SIZE 65536u

typedef struct rank_word {
    uint64_t bits;
    uint32_t before; /* the number of bits set in the column's words before this one */
    uint32_t unused;
} rank_word;

/*
 * The bitmaps of the columns, one after another. The word of bit b of column j
 * is words[starts[j] + (b >> 6)], computed modulo 2^64, and the column's words
 * are first_word[j] to first_word[j] + word_count[j] - 1 of its bitmap.
 */
typedef struct rank_columns {
    rank_word *words;
    uint64_t *starts;
    uint32_t *first_word;
    uint32_t *word_count;
    uint32_t *counts; /* the number of distinct values of each column */
} rank_columns;

static inline uint32_t popcount_64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_popcountll(x);
#else
    x = x - ((x >> 1) & UINT64_C(0x5555555555555555));
    x = (x & UINT64_C(0x3333333333333333)) + ((x >> 2) & UINT64_C(0x3333333333333333));
    x = (x + (x >> 4)) & UINT64_C(0x0f0f0f0f0f0f0f0f);
    return (uint32_t)((x * UINT64_C(0x0101010101010101)) >> 56);
#endif
}

/*
 * Finds the least and greatest value of each column of x, of rows x columns
 * int16 values, lays out the columns' bitmaps, marks the values, and sets the
 * number of bits set before each word and the number of distinct values of
 * each column. The words hold at most RANK_WORDS for each column.
 */
static void mark_values(const uint16_t *x, size_t rows, size_t columns, rank_columns *rc) {
    uint32_t *least = rc->first_word, *greatest = rc->word_count;
    for (size_t j = 0; j < columns; j++) {
        least[j] = 65535;
        greatest[j] = 0;
    }
    for (size_t r = 0; r < rows; r++) {
        const uint16_t *restrict in = x + r * columns;
        for (size_t j = 0; j < columns; j++) {
            uint32_t b = (uint32_t)(in[j] ^ 0x8000u);
            least[j] = b < least[j] ? b : least[j];
            greatest[j] = b > greatest[j] ? b : greatest[j];
        }
    }
    uint64_t total = 0;
    for (size_t j = 0; j < columns; j++) {
        uint32_t first = least[j] >> 6, last = greatest[j] >> 6;
        rc->first_word[j] = first;
        rc->word_count[j] = last - first + 1;
        rc->starts[j] = total - first;
        total += rc->word_count[j];
    }
    memset(rc->words, 0, (size_t)total * sizeof(rank_word));
    for (size_t r = 0; r < rows; r++) {
        const uint16_t *restrict in = x + r * columns;
        for (size_t j = 0; j < columns; j++) {
            uint32_t b = (uint32_t)(in[j] ^ 0x8000u);
            rc->words[rc->starts[j] + (b >> 6)].bits |= UINT64_C(1) << (b & 63);
        }
    }
    for (size_t j = 0; j < columns; j++) {
        rank_word *w = rc->words + (size_t)(rc->starts[j] + rc->first_word[j]);
        uint32_t count = 0;
        for (uint32_t k = 0; k < rc->word_count[j]; k++) {
            w[k].before = count;
            count += popcount_64(w[k].bits);
        }
        rc->counts[j] = count;
    }
}

/* Writes the code of each value of x, of rows x columns int16 values, to codes: its rank minus half the count. */
static void rank_codes(const uint16_t *x, size_t rows, size_t columns, const rank_columns *rc, uint16_t *codes) {
    for (size_t r = 0; r < rows; r++) {
        const uint16_t *restrict in = x + r * columns;
        uint16_t *restrict out = codes + r * columns;
        for (size_t j = 0; j < columns; j++) {
            uint32_t b = (uint32_t)(in[j] ^ 0x8000u);
            const rank_word *w = rc->words + (size_t)(rc->starts[j] + (b >> 6));
            uint64_t below = w->bits & ((UINT64_C(1) << (b & 63)) - 1);
            out[j] = (uint16_t)(w->before + popcount_64(below) - (rc->counts[j] >> 1));
        }
    }
}

/*
 * The content of the frame of the tables is written to staging, of
 * TABLE_STAGING_SIZE bytes, which is passed to libzstd when it is full and at
 * the end, so that the content is never held whole.
 */
typedef struct table_writer {
    ZSTD_CCtx *cctx;
    ZSTD_outBuffer output;
    uint8_t *staging;
    size_t filled;
} table_writer;

/*
 * Passes the staged bytes to libzstd, and with ZSTD_e_end, ends the frame.
 * Returns DZ_ERROR_OUTPUT_TOO_SMALL if the frame does not fit in the output.
 */
static int flush_tables(table_writer *t, ZSTD_EndDirective directive) {
    ZSTD_inBuffer input = {t->staging, t->filled, 0};
    for (;;) {
        size_t remaining = ZSTD_compressStream2(t->cctx, &t->output, &input, directive);
        if (ZSTD_isError(remaining)) {
            return DZ_ERROR_OUTPUT_TOO_SMALL;
        }
        int done = directive == ZSTD_e_end ? remaining == 0 : input.pos == input.size;
        if (done) {
            break;
        }
        if (t->output.pos == t->output.size) {
            return DZ_ERROR_OUTPUT_TOO_SMALL;
        }
    }
    t->filled = 0;
    return DZ_OK;
}

static int put_u16(table_writer *t, uint16_t v) {
    write_le(t->staging + t->filled, v, 2);
    t->filled += 2;
    return t->filled == TABLE_STAGING_SIZE ? flush_tables(t, ZSTD_e_continue) : DZ_OK;
}

/*
 * Writes the tables of section 5.2 as one zstd frame to out, of capacity
 * bytes, and sets *length to its length: the count minus 1 of each column,
 * then each column's distinct values in increasing order, the first as it is
 * and each other as its difference from the previous one.
 */
static int write_tables(dz_context *context, const rank_columns *rc, size_t columns, uint64_t entries,
                        uint8_t *staging, uint8_t *out, size_t capacity, size_t *length) {
    table_writer t = {context->cctx, {out, capacity, 0}, staging, 0};
    ZSTD_CCtx_reset(t.cctx, ZSTD_reset_session_only);
    if (ZSTD_isError(ZSTD_CCtx_setPledgedSrcSize(t.cctx, 2 * columns + 2 * entries))) {
        return DZ_ERROR_ZSTD_COMPRESS;
    }
    int status = DZ_OK;
    for (size_t j = 0; j < columns && status == DZ_OK; j++) {
        status = put_u16(&t, (uint16_t)(rc->counts[j] - 1u));
    }
    for (size_t j = 0; j < columns && status == DZ_OK; j++) {
        uint16_t previous = 0;
        const rank_word *words = rc->words + (size_t)(rc->starts[j] + rc->first_word[j]);
        for (uint32_t w = 0; w < rc->word_count[j] && status == DZ_OK; w++) {
            for (uint64_t word = words[w].bits; word != 0 && status == DZ_OK; word &= word - 1) {
                /* The index of the lowest bit set is the number of bits below it. */
                unsigned b = (unsigned)((rc->first_word[j] + w) * 64u + popcount_64((word & (~word + 1)) - 1));
                uint16_t value = (uint16_t)(b ^ 0x8000u);
                status = put_u16(&t, (uint16_t)(value - previous));
                previous = value;
            }
        }
    }
    if (status == DZ_OK) {
        status = flush_tables(&t, ZSTD_e_end);
    }
    *length = t.output.pos;
    return status;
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
        (options->ranks != DZ_RANKS_NONE && options->ranks != DZ_RANKS_TRIAL && options->ranks != DZ_RANKS_ALWAYS)) {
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
    int ranks = options->ranks != DZ_RANKS_NONE && dtype == DZ_INT16 && columns <= DZ_RANKS_MAX_COLUMNS;
    int ranks_trial = ranks && options->ranks == DZ_RANKS_TRIAL;
    uint64_t tiles = (shape[0] - 1) / block_rows + 1;

    /*
     * Workspace: a buffer for each plane, the rows of encode_tile, and an arena
     * of the coded planes and the low bits of a tile, twice for the trials of
     * the first tile, which keep the shorter tile so far in one arena and code
     * the next candidate in the other. A tile and a row hold at most 2^27
     * elements, so each size is less than 2^36 bytes, but the total can exceed
     * SIZE_MAX where size_t has 32 bits. With the ranks, the workspace also
     * holds the codes of a tile, the words of the bitmaps (at most RANK_WORDS
     * for each column), the layout and the count of each column, and the
     * staging buffer of write_tables.
     */
    unsigned arena_count = trial || split_trial || ranks_trial ? 2u : 1u;
    size_t tile_elements = (size_t)(max_rows * columns);
    uint64_t plane_buffer = align_up(tile_elements);
    uint64_t row_buffer = align_up((3 * columns + 4) * planes);
    uint64_t slot_bytes = align_up(ZSTD_compressBound(tile_elements));
    uint64_t arena_size = (planes + 1) * slot_bytes;
    uint64_t base_size = planes * plane_buffer + row_buffer + arena_count * arena_size;
    uint64_t codes_size = align_up(2 * tile_elements);
    uint64_t words_size = align_up(columns * RANK_WORDS * sizeof(rank_word));
    uint64_t starts_size = align_up(columns * 8);
    uint64_t column_size = align_up(columns * 4);
    uint64_t ranks_size = codes_size + words_size + starts_size + 3 * column_size + TABLE_STAGING_SIZE;
    uint64_t work_size = base_size + (ranks ? ranks_size : 0);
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
    uint8_t *arenas[2] = {NULL, NULL};
    for (unsigned k = 0; k < arena_count; k++) {
        arenas[k] = (uint8_t *)row + (size_t)(row_buffer + k * arena_size);
    }
    uint16_t *codes = NULL;
    rank_columns rc = {NULL, NULL, NULL, NULL, NULL};
    uint8_t *staging = NULL;
    uint64_t entries = 0;
    if (ranks) {
        uint8_t *p = work + (size_t)base_size;
        codes = (uint16_t *)p;
        p += (size_t)codes_size;
        rc.words = (rank_word *)p;
        p += (size_t)words_size;
        rc.starts = (uint64_t *)p;
        p += (size_t)starts_size;
        rc.first_word = (uint32_t *)p;
        p += (size_t)column_size;
        rc.word_count = (uint32_t *)p;
        p += (size_t)column_size;
        rc.counts = (uint32_t *)p;
        staging = p + (size_t)column_size;
        mark_values((const uint16_t *)values, (size_t)shape[0], (size_t)columns, &rc);
        for (size_t j = 0; j < (size_t)columns; j++) {
            entries += rc.counts[j];
        }
    }

    ZSTD_CCtx_reset(context->cctx, ZSTD_reset_session_and_parameters);
    if (ZSTD_isError(ZSTD_CCtx_setParameter(context->cctx, ZSTD_c_compressionLevel, options->zstd_level)) ||
        ZSTD_isError(ZSTD_CCtx_setParameter(context->cctx, ZSTD_c_checksumFlag, options->zstd_checksum != 0)) ||
        ZSTD_isError(ZSTD_CCtx_setParameter(context->cctx, ZSTD_c_contentSizeFlag, 1)) ||
        ZSTD_isError(ZSTD_CCtx_setParameter(context->cctx, ZSTD_c_dictIDFlag, 0))) {
        return DZ_ERROR_ARGUMENT;
    }

    /*
     * The tables are written to the chunk after the shape, where the header
     * of a chunk with the ranks ends. If they do not fit in the chunk's
     * capacity, the chunk is encoded without the ranks.
     */
    size_t tables_start = FIXED_HEADER_SIZE + 8u * ndim + 16u;
    size_t tables_length = 0;
    if (ranks) {
        if (chunk_capacity < tables_start) {
            ranks = 0;
        } else {
            status = write_tables(context, &rc, (size_t)columns, entries, staging,
                                  (uint8_t *)chunk + tables_start, chunk_capacity - tables_start, &tables_length);
            if (status == DZ_ERROR_OUTPUT_TOO_SMALL) {
                ranks = 0;
            } else if (status != DZ_OK) {
                return status;
            }
        }
    }

    /*
     * The first tile is encoded before the directory is written, because its
     * trials choose the mode, the use of the split's rule and, with
     * DZ_RANKS_TRIAL, whether the chunk uses the ranks. With the ranks, the
     * trials of the mode and the split are made on the tile of codes. The
     * trial of the ranks then encodes the tile of values in the mode and with
     * the choice of the split made for the codes, into the arena that the kept
     * tile does not use. The ranks are kept if their estimate of the chunk's
     * length is the shorter: the length of the first tile times the number of
     * tiles, plus the tables.
     */
    size_t first_rows = (size_t)min_u64(block_rows, shape[0]);
    const uint8_t *first_x = values;
    coded_tile first;
    int kept = 0;
    if (ranks) {
        rank_codes((const uint16_t *)values, first_rows, (size_t)columns, &rc, codes);
        first_x = (const uint8_t *)codes;
    }
    status = encode_first_tile(context, first_x, first_rows, (size_t)columns, planes, trial, split_trial, &mode,
                               &use_rule, plane_buffers, row, arenas, slot_size, &first, &kept);
    if (status == DZ_OK && ranks && ranks_trial) {
        coded_tile plain;
        status = encode_tile(context, values, first_rows, (size_t)columns, planes, mode, use_rule, plane_buffers,
                             row, arenas[1 - kept], slot_size, &plain);
        double with_ranks = (double)first.total * (double)tiles + 16.0 + (double)tables_length;
        if (status == DZ_OK && !(with_ranks < (double)plain.total * (double)tiles)) {
            ranks = 0;
            first = plain;
        }
    }
    if (status != DZ_OK) {
        return status;
    }

    size_t header_size = ranks ? tables_start + tables_length : FIXED_HEADER_SIZE + 8u * ndim;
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

    uint8_t *out = chunk;
    memcpy(out, "DZIG", 4);
    out[4] = DZ_FORMAT_VERSION_MAJOR;
    out[5] = DZ_FORMAT_VERSION_MINOR;
    out[6] = dtype;
    out[7] = ndim;
    write_le(out + 8, ranks ? DZ_FLAG_RANKS : 0, 4);
    write_le(out + 12, block_rows, 4);
    write_le(out + 16, columns, 4);
    write_le(out + 20, 0, 4);
    for (unsigned d = 0; d < ndim; d++) {
        write_le(out + FIXED_HEADER_SIZE + 8u * d, shape[d], 8);
    }
    if (ranks) {
        write_le(out + FIXED_HEADER_SIZE + 8u * ndim, entries, 8);
        write_le(out + FIXED_HEADER_SIZE + 8u * ndim + 8u, tables_length, 8);
    }

    const uint8_t *rows_in = values;
    size_t row_bytes = (size_t)columns * planes;
    size_t offset = directory_end;
    for (uint64_t t = 0; t < tiles; t++) {
        size_t rows = (size_t)min_u64(block_rows, shape[0] - t * block_rows);
        const uint8_t *x = rows_in + (size_t)(t * block_rows) * row_bytes;
        coded_tile coded = first;
        if (t > 0) {
            if (ranks) {
                rank_codes((const uint16_t *)x, rows, (size_t)columns, &rc, codes);
                x = (const uint8_t *)codes;
            }
            status = encode_tile(context, x, rows, (size_t)columns, planes, mode, use_rule, plane_buffers, row,
                                 arenas[0], slot_size, &coded);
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
