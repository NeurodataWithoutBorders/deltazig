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
#define DZ_MODE_TRIAL (-1)

/* Uses of the split of SPEC.md section 5, step 4: none, the rule of section 8 for every tile, or its trial. */
#define DZ_SPLIT_NONE 0
#define DZ_SPLIT_RULE 1
#define DZ_SPLIT_TRIAL (-1)

/* The value of delta_axis for a chunk with no difference axis (SPEC.md section 2). */
#define DZ_NO_DELTA_AXIS 255

/* The value of dz_encode_options.haar_axes for every axis but the difference axis. */
#define DZ_HAAR_AXES_DEFAULT 0

/*
 * Status codes. The codes -1 to -11 are the conditions of SPEC.md section 7,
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
    DZ_ERROR_ZSTD_PLANE = -11,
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
 * (conditions 1 to 10), without decoding any zstd frame, and fills info.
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
 * directory have been checked. info may be NULL. chunk and values must not
 * overlap.
 */
int dz_decode(dz_context *context, const void *chunk, size_t chunk_size,
              void *values, size_t values_capacity, dz_info *info);

/*
 * Decodes rows first_row to first_row + row_count - 1 of a chunk into values,
 * of row_count * columns elements. Row r holds the elements with index r along
 * the difference axis, and the values are written in C order, as an array of the
 * chunk's shape with row_count elements along that axis. Only the tiles that
 * hold those rows are decoded, and only their zstd frames are checked (SPEC.md
 * section 7). chunk and values must not overlap.
 *
 * Here and in dz_decode, the workspace holds the planes of a whole tile,
 * whatever row_count is, about four rows of values for the inverse transform
 * and the sums of differences, and the values of a tile if the difference axis
 * is not the first of more than one element. The context keeps it until
 * dz_context_free. A chunk of less than 100 bytes can declare a tile and a row
 * of 2^27 elements of 8 bytes, for which the workspace takes 5 to 6 GiB, so a
 * binding that decodes untrusted chunks checks the shape with dz_inspect first
 * (SPEC.md section 9).
 */
int dz_decode_rows(dz_context *context, const void *chunk, size_t chunk_size,
                   uint64_t first_row, uint64_t row_count,
                   void *values, size_t values_capacity, dz_info *info);

/*
 * The encoder's choices (SPEC.md section 8). Options set to zero give mode
 * DZ_MODE_DIFFERENCE, no split and libzstd's default level, so a caller
 * starts from dz_default_options() for the recommended choices.
 */
typedef struct dz_encode_options {
    uint32_t block_rows; /* B, or 0 for the value of SPEC.md section 8 */
    int mode;            /* DZ_MODE_DIFFERENCE, DZ_MODE_HAAR or DZ_MODE_TRIAL */
    int zstd_level;      /* passed to libzstd; 0 is libzstd's default level */
    int zstd_checksum;   /* nonzero to write the content checksum of each frame */
    int split;           /* DZ_SPLIT_NONE, DZ_SPLIT_RULE or DZ_SPLIT_TRIAL */
    uint8_t delta_axis;  /* the difference axis, or DZ_NO_DELTA_AXIS */
    uint32_t haar_axes;  /* bit i is axis i, or DZ_HAAR_AXES_DEFAULT for every axis but delta_axis.
                            For no Haar axis, set mode to DZ_MODE_DIFFERENCE. */
} dz_encode_options;

/* Options as SPEC.md section 8 recommends: B by its rule, the trials of the mode and the split, zstd level 1, no checksum, and differences along axis 0. */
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
