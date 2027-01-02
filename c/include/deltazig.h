/*
 * deltazig: a chunk format for lossless compression of multichannel integer
 * time series. This library encodes and decodes chunks of format version 0.1,
 * as defined in SPEC.md.
 *
 * Values are read and written in little-endian byte order, in C order. A buffer
 * of values must start at a multiple of the element size in bytes, and a call
 * with any other buffer returns DZ_ERROR_ARGUMENT. The library has no
 * global state. A context holds reusable buffers, and one context is used by
 * one thread at a time.
 */
#ifndef DELTAZIG_H
#define DELTAZIG_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DZ_FORMAT_VERSION_MAJOR 0
#define DZ_FORMAT_VERSION_MINOR 1
#define DZ_MAX_NDIM 32

/* Element types: the dtype byte of SPEC.md section 6.1. */
#define DZ_UINT8 0x00
#define DZ_UINT16 0x01
#define DZ_UINT32 0x02
#define DZ_UINT64 0x03
#define DZ_INT8 0x10
#define DZ_INT16 0x11
#define DZ_INT32 0x12
#define DZ_INT64 0x13

/* Modes of SPEC.md section 5, and the trial of section 8. */
#define DZ_MODE_DIFFERENCE 0
#define DZ_MODE_HAAR 1
#define DZ_MODE_PREDICT 2
#define DZ_MODE_TRIAL (-1)

/* Value maps of SPEC.md sections 5.2 and 5.3. */
#define DZ_VALUE_MAP_NONE 0
#define DZ_VALUE_MAP_RANKS 1
#define DZ_VALUE_MAP_STEP 2

/* The encoder's choices of a value map and of the predictor of section 5.4. */
#define DZ_VALUE_MAP_AUTO (-1)
#define DZ_PREDICTOR_OFF 0
#define DZ_PREDICTOR_ON 1
#define DZ_PREDICTOR_TRIAL (-1)
#define DZ_SLOT_FIRST_FIND 65535

/* Uses of the split of SPEC.md section 5, step 4: none, the rule of section 8 for every tile, or its trial. */
#define DZ_SPLIT_NONE 0
#define DZ_SPLIT_RULE 1
#define DZ_SPLIT_TRIAL (-1)

/* The value of delta_axis for a chunk with no difference axis (SPEC.md section 2). */
#define DZ_NO_DELTA_AXIS 255

/* The value of dz_encode_options.haar_axes for every axis but the difference axis. */
#define DZ_HAAR_AXES_DEFAULT 0

/*
 * Status codes. The codes -1 to -13 are the conditions of SPEC.md section 7,
 * in order: a chunk that must be rejected gives the code of the first
 * condition that holds for it.
 */
typedef enum dz_status {
    DZ_OK = 0,
    DZ_ERROR_CHUNK_TOO_SHORT = -1,
    DZ_ERROR_MAGIC_OR_VERSION = -2,
    DZ_ERROR_HEADER_FIELD = -3,
    DZ_ERROR_HEADER_TOO_SHORT = -4,
    DZ_ERROR_SHAPE = -5,
    DZ_ERROR_TILES = -6,
    DZ_ERROR_DIRECTORY = -7,
    DZ_ERROR_UNKNOWN_MODE_OR_CODING = -8,
    DZ_ERROR_PLANE_LENGTH = -9,
    DZ_ERROR_PAYLOAD_LENGTH = -10,
    DZ_ERROR_SECTION = -11,
    DZ_ERROR_ZSTD_PLANE = -12,
    DZ_ERROR_CHECKSUM = -13,
    DZ_ERROR_OUTPUT_TOO_SMALL = -100,
    DZ_ERROR_ALLOCATION = -101,
    DZ_ERROR_ARGUMENT = -102,
    DZ_ERROR_SIZE_LIMIT = -103,
    DZ_ERROR_ZSTD_COMPRESS = -104
} dz_status;

/* A short description of a status code, as a static string. */
const char *dz_status_string(int status);

/* The parameters of an encoded chunk, read from its header and directory. */
typedef struct dz_info {
    uint8_t dtype;
    uint8_t ndim;
    uint8_t delta_axis;  /* the difference axis, or DZ_NO_DELTA_AXIS */
    uint8_t value_map;   /* DZ_VALUE_MAP_NONE, DZ_VALUE_MAP_RANKS or DZ_VALUE_MAP_STEP */
    uint8_t predictor;   /* 1 if the chunk has a predictor, and 0 otherwise */
    uint8_t checksum;    /* 1 if the directory has a checksum for each tile, and 0 otherwise */
    uint32_t haar_axes;  /* the axes of the Haar transform: bit i is axis i */
    uint32_t block_rows;
    uint32_t group_columns;
    uint64_t shape[DZ_MAX_NDIM];
    uint64_t rows;         /* N, the number of rows: the length of delta_axis, or 1 with DZ_NO_DELTA_AXIS */
    uint64_t columns;      /* C, the number of elements of a row */
    uint64_t tiles;        /* T, the number of tiles */
    uint64_t decoded_size; /* the size of the decoded chunk in bytes */
} dz_info;

typedef struct dz_context dz_context;

/* Returns NULL if memory cannot be allocated. */
dz_context *dz_context_create(void);
void dz_context_free(dz_context *context);

/*
 * Checks the conditions of SPEC.md section 7 on the header and the directory
 * (conditions 1 to 10), without decoding any zstd frame, and fills info. The
 * content of the sections (condition 11) is checked when the chunk is decoded.
 * A binding calls it to compare the type and shape with its container's
 * before it decodes the chunk.
 *
 * In this function and the decoders, every field of info is set once the
 * header meets conditions 1 to 6, whatever status is returned afterwards (for
 * example DZ_ERROR_OUTPUT_TOO_SMALL, after which decoded_size gives the size
 * needed). If the header fails one of those conditions, info may be partly set
 * or not set at all.
 */
int dz_inspect(const void *chunk, size_t chunk_size, dz_info *info);

/*
 * Decodes a chunk into values, of decoded_size bytes. Returns DZ_OK or a
 * status code. Nothing is written to values before the header and the
 * directory have been checked. If another check fails, values may hold wrong
 * values. info may be NULL. chunk and values must not
 * overlap.
 */
int dz_decode(dz_context *context, const void *chunk, size_t chunk_size,
              void *values, size_t values_capacity, dz_info *info);

/*
 * Decodes rows first_row to first_row + row_count - 1 of a chunk into values,
 * of row_count * columns elements. Row r holds the elements with index r along
 * the difference axis, and the values are written in C order, as an array of the
 * chunk's shape with row_count elements along that axis. Only the tiles that
 * hold those rows are decoded, and only their zstd frames and those of the
 * sections are checked (SPEC.md section 7). If the chunk has checksums, the
 * whole of each of these tiles is decoded and its checksum is verified. chunk
 * and values must not overlap.
 *
 * Here and in dz_decode, the workspace holds the planes of a whole tile,
 * whatever row_count is, about four rows of values for the inverse transform
 * and the sums of differences, and the values of a tile if the difference axis
 * is not the first of more than one element, or if the chunk has checksums and
 * the rows are not those of whole tiles. For a chunk with sections, it also
 * holds their contents, which take at most the decoded size of the chunk or
 * 64 KiB, whichever is more, except that ranks take up to 2 bytes more for each
 * column, and the tables that they give, which take a few times as much. The
 * context keeps the workspace until dz_context_free. A chunk of less than 100 bytes can declare a tile and a row
 * of 2^27 elements of 8 bytes, for which the workspace takes 5 to 6 GiB, so a
 * binding that decodes untrusted chunks checks the shape with dz_inspect first
 * (SPEC.md section 9).
 */
int dz_decode_rows(dz_context *context, const void *chunk, size_t chunk_size,
                   uint64_t first_row, uint64_t row_count,
                   void *values, size_t values_capacity, dz_info *info);

/*
 * The encoder's choices (SPEC.md section 8). Options set to zero give mode
 * DZ_MODE_DIFFERENCE, no split, no value map, no predictor and libzstd's
 * default level, so a caller starts from dz_default_options() for the
 * recommended choices.
 */
typedef struct dz_encode_options {
    uint32_t block_rows; /* B, or 0 for the value of SPEC.md section 8 */
    int mode;            /* DZ_MODE_DIFFERENCE, DZ_MODE_HAAR or DZ_MODE_TRIAL */
    int zstd_level;      /* passed to libzstd; 0 is libzstd's default level */
    int checksum;        /* nonzero to write the checksum of the values of each tile (SPEC.md section 6.2) */
    int split;           /* DZ_SPLIT_NONE, DZ_SPLIT_RULE or DZ_SPLIT_TRIAL */
    uint8_t delta_axis;  /* the difference axis, or DZ_NO_DELTA_AXIS */
    uint32_t haar_axes;  /* bit i is axis i, or DZ_HAAR_AXES_DEFAULT for every axis but delta_axis.
                            For no Haar axis, set mode to DZ_MODE_DIFFERENCE. */
    /*
     * The value map and the predictor, for chunks of int16 or uint16 values
     * of at least 64 rows and at most 4096 columns, at an address that is a
     * multiple of 2. Other chunks are encoded without them. The encoder then
     * allocates up to two copies of the chunk, or three for uint16, and most of
     * its time goes to their choice.
     */
    int value_map; /* DZ_VALUE_MAP_NONE, or DZ_VALUE_MAP_AUTO for the choice of section 8, which uses a map for a smaller
                      gain if predictor is not DZ_PREDICTOR_OFF */
    int predictor; /* DZ_PREDICTOR_OFF, DZ_PREDICTOR_ON for mode 2 in every tile, whatever mode is, or
                      DZ_PREDICTOR_TRIAL to compare mode 2 with mode on the first tile, in a chunk of at least 64 columns,
                      or of 96 if its values are short (SPEC.md, section 8) */
    uint16_t slot_period; /* S of section 5.4, or 0 to compare the orders of section 8. If it is above the number of
                             columns of a chunk of 16-bit values, and predictor is not DZ_PREDICTOR_OFF, dz_encode returns
                             DZ_ERROR_ARGUMENT */
    uint16_t slot_width;  /* W, if slot_period is not 0 */
    uint16_t slot_first;  /* F, or DZ_SLOT_FIRST_FIND to compare its multiples of 8 */
} dz_encode_options;

/*
 * Options as SPEC.md section 8 recommends: B by its rule, the trials of the
 * mode and the split, the choice of the value map, no predictor, zstd level 1,
 * no checksum, and differences along axis 0. Set predictor to
 * DZ_PREDICTOR_TRIAL for smaller chunks that take longer to encode and decode.
 */
dz_encode_options dz_default_options(void);

/*
 * B as SPEC.md section 8 recommends, or 0 if the arguments are not valid (for
 * example, a row of more than 2^27 elements) or the chunk size does not fit in
 * size_t.
 */
uint32_t dz_recommended_block_rows(uint8_t dtype, uint8_t ndim, const uint64_t *shape, uint8_t delta_axis);

/*
 * The largest size of an encoded chunk, or 0 if the arguments are not valid
 * (including a block_rows whose tiles would hold more than 2^27 elements) or
 * the size does not fit in size_t. block_rows 0 means the value of section 8.
 */
size_t dz_encoded_size_bound(uint8_t dtype, uint8_t ndim, const uint64_t *shape, uint8_t delta_axis,
                             uint32_t block_rows);

/*
 * Encodes the values of a chunk of the given type and shape. The encoded
 * chunk is written to chunk, and its size to *chunk_size. A chunk_capacity of
 * dz_encoded_size_bound() is always enough. values and chunk must not overlap,
 * because the header is written before the values are read. options may be
 * NULL for the defaults. Returns DZ_ERROR_ARGUMENT for a type, shape or axes
 * that no chunk can have (SPEC.md section 7, conditions 3, 5 and 6), and
 * DZ_ERROR_SIZE_LIMIT for a chunk whose sizes do not fit in size_t.
 */
int dz_encode(dz_context *context, const void *values, uint8_t dtype, uint8_t ndim,
              const uint64_t *shape, const dz_encode_options *options,
              void *chunk, size_t chunk_capacity, size_t *chunk_size);

#ifdef __cplusplus
}
#endif

#endif
