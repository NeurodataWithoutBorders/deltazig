/*
 * A driver for a fuzz target without libFuzzer: it reads the inputs named on
 * the command line and passes each to the fuzz target, then passes random
 * mutations of them (bit flips, random bytes, cuts and insertions). It is
 * linked with decode_fuzzer.c as mutate, whose inputs are encoded chunks, and
 * with encode_fuzzer.c as mutate_encode, whose inputs are laid out as
 * encode_fuzzer.c describes.
 *
 *     mutate ITERATIONS SEED FILE...
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);

static uint64_t state;

static uint64_t next_random(void) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}

static uint8_t *read_file(const char *path, size_t *size) {
    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        return NULL;
    }
    fseek(file, 0, SEEK_END);
    long length = ftell(file);
    fseek(file, 0, SEEK_SET);
    uint8_t *data = malloc((size_t)length + 1);
    if (data != NULL && fread(data, 1, (size_t)length, file) != (size_t)length) {
        free(data);
        data = NULL;
    }
    fclose(file);
    *size = (size_t)length;
    return data;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s ITERATIONS SEED FILE...\n", argv[0]);
        return 2;
    }
    long iterations = strtol(argv[1], NULL, 10);
    state = strtoull(argv[2], NULL, 10) | 1;
    int count = argc - 3;
    uint8_t **seeds = calloc((size_t)count, sizeof(*seeds));
    size_t *sizes = calloc((size_t)count, sizeof(*sizes));
    for (int i = 0; i < count; i++) {
        seeds[i] = read_file(argv[3 + i], &sizes[i]);
        if (seeds[i] == NULL) {
            fprintf(stderr, "cannot read %s\n", argv[3 + i]);
            return 2;
        }
        LLVMFuzzerTestOneInput(seeds[i], sizes[i]);
    }
    for (long n = 0; n < iterations; n++) {
        int i = (int)(next_random() % (uint64_t)count);
        size_t size = sizes[i];
        uint8_t *data = malloc(size + 8);
        memcpy(data, seeds[i], size);
        int edits = 1 + (int)(next_random() % 4);
        for (int e = 0; e < edits && size > 0; e++) {
            size_t position = (size_t)(next_random() % size);
            switch (next_random() % 5) {
            case 0: data[position] ^= (uint8_t)(1u << (next_random() % 8)); break;
            case 1: data[position] = (uint8_t)next_random(); break;
            case 2: position = (size_t)(next_random() % (size < 128 ? size : 128)); data[position] = (uint8_t)next_random(); break;
            case 3: size = position; break;
            default:
                if (size + 1 <= sizes[i] + 8) {
                    memmove(data + position + 1, data + position, size - position);
                    data[position] = (uint8_t)next_random();
                    size++;
                }
                break;
            }
        }
        /* A copy of exactly size bytes, so that AddressSanitizer catches any read past the end. */
        uint8_t *exact = malloc(size ? size : 1);
        memcpy(exact, data, size);
        LLVMFuzzerTestOneInput(exact, size);
        free(exact);
        free(data);
    }
    printf("%ld mutated inputs from %d files\n", iterations, count);
    for (int i = 0; i < count; i++) {
        free(seeds[i]);
    }
    free(seeds);
    free(sizes);
    return 0;
}
