/*
 * Runs the test files of conformance/ through the C library, with no Python,
 * so that they are also checked in builds that the Python tests cannot load,
 * such as a 32-bit build (CC="gcc -m32") or WebAssembly.
 *
 *     run_conformance CONFORMANCE_DIRECTORY
 *
 * Each valid file is decoded whole and in a range of rows, and compared with
 * its array (a .npy file, or the rule of manifest.json). Each invalid file
 * must be rejected with the status of its condition (SPEC.md section 7). The
 * program prints each failure and exits with 1 if there is any.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "deltazig.h"

/* A value of manifest.json: an object, an array, a string or a number. */
typedef struct json {
    enum { JSON_OBJECT, JSON_ARRAY, JSON_STRING, JSON_NUMBER, JSON_LITERAL } type;
    char *string;      /* the text of a string */
    uint64_t number;   /* a number, which in manifest.json is a non-negative integer */
    size_t count;      /* the members of an object or the items of an array */
    char **keys;       /* the keys of an object's members */
    struct json **items;
} json;

typedef struct parser {
    const char *text;
    size_t at;
    size_t size;
} parser;

static void json_free(json *value) {
    if (value == NULL) {
        return;
    }
    for (size_t i = 0; i < value->count; i++) {
        json_free(value->items[i]);
        if (value->keys != NULL) {
            free(value->keys[i]);
        }
    }
    free(value->items);
    free(value->keys);
    free(value->string);
    free(value);
}

static void skip_space(parser *p) {
    while (p->at < p->size && strchr(" \t\r\n", p->text[p->at]) != NULL) {
        p->at++;
    }
}

/* Parses a string, starting at its opening quote. Escapes other than \uXXXX are kept as the escaped byte. */
static char *parse_string(parser *p) {
    if (p->at >= p->size || p->text[p->at] != '"') {
        return NULL;
    }
    p->at++;
    char *out = malloc(p->size - p->at + 1);
    if (out == NULL) {
        return NULL;
    }
    size_t n = 0;
    while (p->at < p->size && p->text[p->at] != '"') {
        char c = p->text[p->at++];
        if (c == '\\') {
            if (p->at >= p->size) {
                break;
            }
            c = p->text[p->at++];
            if (c == 'u') {
                p->at += 4; /* manifest.json is ASCII, so the code point is not needed */
                c = '?';
            } else if (c == 'n') {
                c = '\n';
            } else if (c == 't') {
                c = '\t';
            }
        }
        out[n++] = c;
    }
    if (p->at >= p->size) {
        free(out);
        return NULL;
    }
    p->at++;
    out[n] = '\0';
    return out;
}

static json *parse_value(parser *p, int depth);

/* Parses the members of an object or the items of an array, after its opening bracket. */
static int parse_members(parser *p, json *value, char close, int depth) {
    skip_space(p);
    if (p->at < p->size && p->text[p->at] == close) {
        p->at++;
        return 0;
    }
    for (;;) {
        char *key = NULL;
        if (value->type == JSON_OBJECT) {
            skip_space(p);
            key = parse_string(p);
            skip_space(p);
            if (key == NULL || p->at >= p->size || p->text[p->at] != ':') {
                free(key);
                return -1;
            }
            p->at++;
        }
        json *item = parse_value(p, depth + 1);
        json **items = realloc(value->items, (value->count + 1) * sizeof *items);
        char **keys = value->type == JSON_OBJECT ? realloc(value->keys, (value->count + 1) * sizeof *keys) : NULL;
        if (item == NULL || items == NULL || (value->type == JSON_OBJECT && keys == NULL)) {
            json_free(item);
            free(key);
            if (items != NULL) {
                value->items = items;
            }
            if (keys != NULL) {
                value->keys = keys;
            }
            return -1;
        }
        value->items = items;
        value->items[value->count] = item;
        if (value->type == JSON_OBJECT) {
            value->keys = keys;
            value->keys[value->count] = key;
        }
        value->count++;
        skip_space(p);
        if (p->at < p->size && p->text[p->at] == ',') {
            p->at++;
            continue;
        }
        if (p->at < p->size && p->text[p->at] == close) {
            p->at++;
            return 0;
        }
        return -1;
    }
}

static json *parse_value(parser *p, int depth) {
    skip_space(p);
    if (p->at >= p->size || depth > 32) {
        return NULL;
    }
    json *value = calloc(1, sizeof *value);
    if (value == NULL) {
        return NULL;
    }
    char c = p->text[p->at];
    int status = 0;
    if (c == '{' || c == '[') {
        p->at++;
        value->type = c == '{' ? JSON_OBJECT : JSON_ARRAY;
        status = parse_members(p, value, c == '{' ? '}' : ']', depth);
    } else if (c == '"') {
        value->type = JSON_STRING;
        value->string = parse_string(p);
        status = value->string == NULL ? -1 : 0;
    } else if (c >= '0' && c <= '9') {
        value->type = JSON_NUMBER;
        while (p->at < p->size && p->text[p->at] >= '0' && p->text[p->at] <= '9') {
            value->number = value->number * 10 + (uint64_t)(p->text[p->at++] - '0');
        }
    } else {
        value->type = JSON_LITERAL; /* true, false or null, which this program does not read */
        while (p->at < p->size && p->text[p->at] >= 'a' && p->text[p->at] <= 'z') {
            p->at++;
        }
    }
    if (status != 0) {
        json_free(value);
        return NULL;
    }
    return value;
}

static const json *member(const json *object, const char *key) {
    if (object == NULL || object->type != JSON_OBJECT) {
        return NULL;
    }
    for (size_t i = 0; i < object->count; i++) {
        if (strcmp(object->keys[i], key) == 0) {
            return object->items[i];
        }
    }
    return NULL;
}

static const char *string_member(const json *object, const char *key) {
    const json *value = member(object, key);
    return value != NULL && value->type == JSON_STRING ? value->string : NULL;
}

/* Reads a whole file. Returns NULL if it cannot be read. */
static uint8_t *read_file(const char *directory, const char *name, size_t *size) {
    char path[4096];
    if (snprintf(path, sizeof path, "%s/%s", directory, name) >= (int)sizeof path) {
        return NULL;
    }
    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        return NULL;
    }
    uint8_t *data = NULL;
    if (fseek(file, 0, SEEK_END) == 0) {
        long length = ftell(file);
        if (length >= 0 && fseek(file, 0, SEEK_SET) == 0) {
            data = malloc((size_t)length + 1);
            if (data != NULL && fread(data, 1, (size_t)length, file) != (size_t)length) {
                free(data);
                data = NULL;
            }
            *size = (size_t)length;
        }
    }
    fclose(file);
    return data;
}

/* The element type of a .npy descr such as '<i2' or '|u1', or -1 if it is not one of section 6.1. */
static int dtype_of_descr(const char *descr) {
    if ((descr[0] != '<' && descr[0] != '|') || (descr[1] != 'i' && descr[1] != 'u') || descr[3] != '\'') {
        return -1;
    }
    int signed_bit = descr[1] == 'i' ? 0x10 : 0;
    switch (descr[2]) {
    case '1': return signed_bit | DZ_UINT8;
    case '2': return signed_bit | DZ_UINT16;
    case '4': return signed_bit | DZ_UINT32;
    case '8': return signed_bit | DZ_UINT64;
    default: return -1;
    }
}

/*
 * The array of a .npy file of format 1, 2 or 3, which numpy.save writes: its
 * element type, its shape and its data, in C order and little-endian.
 */
typedef struct array {
    int dtype;
    unsigned ndim;
    uint64_t shape[DZ_MAX_NDIM];
    const uint8_t *data;
    size_t size;
} array;

static int parse_npy(const uint8_t *file, size_t file_size, array *out) {
    if (file_size < 10 || memcmp(file, "\x93NUMPY", 6) != 0) {
        return -1;
    }
    size_t header_length, start;
    if (file[6] == 1) {
        header_length = (size_t)file[8] | (size_t)file[9] << 8;
        start = 10;
    } else {
        if (file_size < 12) {
            return -1;
        }
        header_length = (size_t)file[8] | (size_t)file[9] << 8 | (size_t)file[10] << 16 | (size_t)file[11] << 24;
        start = 12;
    }
    if (header_length > file_size - start) {
        return -1;
    }
    char header[4096];
    if (header_length >= sizeof header) {
        return -1;
    }
    memcpy(header, file + start, header_length);
    header[header_length] = '\0';
    const char *descr = strstr(header, "'descr': '");
    const char *order = strstr(header, "'fortran_order': False");
    const char *shape = strstr(header, "'shape': (");
    if (descr == NULL || order == NULL || shape == NULL) {
        return -1;
    }
    out->dtype = dtype_of_descr(descr + strlen("'descr': '"));
    if (out->dtype < 0) {
        return -1;
    }
    out->ndim = 0;
    const char *s = shape + strlen("'shape': (");
    while (*s != ')') {
        if (*s < '0' || *s > '9' || out->ndim == DZ_MAX_NDIM) {
            return -1;
        }
        uint64_t d = 0;
        while (*s >= '0' && *s <= '9') {
            d = d * 10 + (uint64_t)(*s++ - '0');
        }
        out->shape[out->ndim++] = d;
        while (*s == ',' || *s == ' ') {
            s++;
        }
    }
    out->data = file + start + header_length;
    out->size = file_size - start - header_length;
    return 0;
}

static int failures = 0;

static void fail(const char *name, const char *message, long long value) {
    printf("FAIL %s: %s (%lld)\n", name, message, value);
    failures++;
}

static void check_valid(dz_context *context, const char *directory, const json *entry) {
    const char *name = string_member(entry, "name");
    const char *chunk_name = string_member(entry, "chunk");
    const json *array_entry = member(entry, "array");
    if (name == NULL || chunk_name == NULL || array_entry == NULL) {
        fail("manifest", "a valid entry lacks a name, a chunk or an array", 0);
        return;
    }
    size_t chunk_size;
    uint8_t *chunk = read_file(directory, chunk_name, &chunk_size);
    if (chunk == NULL) {
        fail(name, "the chunk cannot be read", 0);
        return;
    }
    dz_info info;
    int status = dz_inspect(chunk, chunk_size, &info);
    if (status != DZ_OK) {
        fail(name, "dz_inspect rejected the chunk", status);
        free(chunk);
        return;
    }
    if (info.decoded_size > SIZE_MAX) {
        fail(name, "the decoded size does not fit in size_t", 0);
        free(chunk);
        return;
    }
    size_t decoded_size = (size_t)info.decoded_size;

    /* The expected values, from the .npy file or from the rule. */
    array expected;
    uint8_t *npy = NULL;
    uint8_t *generated = NULL;
    if (array_entry->type == JSON_STRING) {
        size_t npy_size;
        npy = read_file(directory, array_entry->string, &npy_size);
        if (npy == NULL || parse_npy(npy, npy_size, &expected) != 0) {
            fail(name, "the .npy file cannot be read", 0);
            free(npy);
            free(chunk);
            return;
        }
    } else {
        const char *rule = string_member(array_entry, "rule");
        const char *dtype = string_member(array_entry, "dtype");
        const json *shape = member(array_entry, "shape");
        if (rule == NULL || strcmp(rule, "index_mod_251") != 0 || dtype == NULL || strcmp(dtype, "uint8") != 0 ||
            shape == NULL || shape->type != JSON_ARRAY || shape->count == 0 || shape->count > DZ_MAX_NDIM) {
            fail(name, "the array's rule is not known", 0);
            free(chunk);
            return;
        }
        expected.dtype = DZ_UINT8;
        expected.ndim = (unsigned)shape->count;
        for (size_t d = 0; d < shape->count; d++) {
            expected.shape[d] = shape->items[d]->number;
        }
        generated = malloc(decoded_size);
        if (generated == NULL) {
            fail(name, "the rule's array cannot be allocated", 0);
            free(chunk);
            return;
        }
        for (size_t k = 0; k < decoded_size; k++) {
            generated[k] = (uint8_t)(k % 251);
        }
        expected.data = generated;
        expected.size = decoded_size;
    }

    if (expected.dtype != info.dtype || expected.ndim != info.ndim ||
        memcmp(expected.shape, info.shape, expected.ndim * sizeof(uint64_t)) != 0 || expected.size != decoded_size) {
        fail(name, "the header's type or shape differs from the array's", 0);
    } else {
        uint8_t *values = malloc(decoded_size);
        if (values == NULL) {
            fail(name, "the values cannot be allocated", 0);
        } else {
            status = dz_decode(context, chunk, chunk_size, values, decoded_size, NULL);
            if (status != DZ_OK) {
                fail(name, "dz_decode rejected the chunk", status);
            } else if (memcmp(values, expected.data, decoded_size) != 0) {
                fail(name, "dz_decode gave other values than the array's", 0);
            }
            /* The middle half of the rows, which starts and ends within a tile unless the tiles are short. */
            uint64_t first = info.rows / 4;
            uint64_t count = info.rows - info.rows / 2;
            /* Each index along the axes before the difference axis has a run of the rows' values. */
            size_t runs = 1;
            for (unsigned d = 0; info.delta_axis != DZ_NO_DELTA_AXIS && d < info.delta_axis; d++) {
                runs *= (size_t)info.shape[d];
            }
            size_t run_row = decoded_size / (size_t)info.rows / runs;
            size_t run_bytes = (size_t)count * run_row;
            int differs = 0;
            memset(values, 0xA5, decoded_size);
            status = dz_decode_rows(context, chunk, chunk_size, first, count, values, decoded_size, NULL);
            for (size_t o = 0; status == DZ_OK && o < runs; o++) {
                const uint8_t *run = expected.data + (o * (size_t)info.rows + (size_t)first) * run_row;
                differs |= memcmp(values + o * run_bytes, run, run_bytes) != 0;
            }
            if (status != DZ_OK) {
                fail(name, "dz_decode_rows rejected the chunk", status);
            } else if (differs) {
                fail(name, "dz_decode_rows gave other values than the array's", (long long)first);
            }
            free(values);
        }
    }
    free(generated);
    free(npy);
    free(chunk);
}

static void check_invalid(dz_context *context, const char *directory, const json *entry) {
    const char *name = string_member(entry, "name");
    const char *chunk_name = string_member(entry, "chunk");
    const json *condition = member(entry, "condition");
    if (name == NULL || chunk_name == NULL || condition == NULL || condition->type != JSON_NUMBER) {
        fail("manifest", "an invalid entry lacks a name, a chunk or a condition", 0);
        return;
    }
    size_t chunk_size;
    uint8_t *chunk = read_file(directory, chunk_name, &chunk_size);
    if (chunk == NULL) {
        fail(name, "the chunk cannot be read", 0);
        return;
    }
    int expected = -(int)condition->number;
    dz_info info;
    int status = dz_inspect(chunk, chunk_size, &info);
    if (status == DZ_OK) {
        /* Condition 11 is found when the zstd frames are decoded. */
        if (info.decoded_size > SIZE_MAX) {
            fail(name, "the decoded size does not fit in size_t", 0);
            free(chunk);
            return;
        }
        size_t decoded_size = (size_t)info.decoded_size;
        uint8_t *values = malloc(decoded_size > 0 ? decoded_size : 1);
        if (values == NULL) {
            fail(name, "the values cannot be allocated", 0);
            free(chunk);
            return;
        }
        status = dz_decode(context, chunk, chunk_size, values, decoded_size, NULL);
        free(values);
    }
    if (status != expected) {
        fail(name, "the chunk was not rejected with the status of its condition", status);
    }
    free(chunk);
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s CONFORMANCE_DIRECTORY\n", argv[0]);
        return 2;
    }
    size_t size;
    uint8_t *text = read_file(argv[1], "manifest.json", &size);
    if (text == NULL) {
        fprintf(stderr, "cannot read %s/manifest.json\n", argv[1]);
        return 2;
    }
    parser p = {(const char *)text, 0, size};
    json *manifest = parse_value(&p, 0);
    const json *valid = member(manifest, "valid");
    const json *invalid = member(manifest, "invalid");
    if (valid == NULL || invalid == NULL || valid->type != JSON_ARRAY || invalid->type != JSON_ARRAY) {
        fprintf(stderr, "cannot parse %s/manifest.json\n", argv[1]);
        json_free(manifest);
        free(text);
        return 2;
    }
    dz_context *context = dz_context_create();
    if (context == NULL) {
        fprintf(stderr, "cannot create a context\n");
        return 2;
    }
    for (size_t i = 0; i < valid->count; i++) {
        check_valid(context, argv[1], valid->items[i]);
    }
    for (size_t i = 0; i < invalid->count; i++) {
        check_invalid(context, argv[1], invalid->items[i]);
    }
    printf("run_conformance: %zu valid and %zu invalid files, %d failures, size_t of %zu bits\n", valid->count,
           invalid->count, failures, sizeof(size_t) * 8);
    dz_context_free(context);
    json_free(manifest);
    free(text);
    return failures == 0 ? 0 : 1;
}
