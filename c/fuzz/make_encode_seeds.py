"""Writes the seed inputs of encode_fuzzer.c to fuzz/encode_seeds/.

For each of the eight element types, three inputs are written: raw values, and running sums of steps shifted left by
0 and by 5 bits. The options byte, the number of columns and B differ between the inputs, so that together they cover
the trials and fixed choices of the mode and the split, with and without the checksum, one and several columns, tiles
of B = 7 rows, and, for every other element type, column groups of 5 of 16 columns and 13 of 64. The input layout is
described in encode_fuzzer.c.

Usage: python fuzz/make_encode_seeds.py
"""
import pathlib
import random

OUT = pathlib.Path(__file__).resolve().parent / "encode_seeds"
VARIANTS = [(0, 0), (1, 0), (1, 5)]  # (running sum, shift)
COLUMNS = [1, 16, 64]
BLOCK_ROWS = [0, 7, 0]
GROUP_COLUMNS = [0, 5, 13]  # 0 for one column group of all columns


def main():
    rng = random.Random(20261221)
    OUT.mkdir(exist_ok=True)
    n = 0
    for dtype in range(8):
        for v, (running_sum, shift) in enumerate(VARIANTS):
            group_columns = GROUP_COLUMNS[v] if dtype % 2 else 0
            options = n % 18 + 18 * group_columns
            head = bytes([dtype | running_sum << 3 | shift << 4, options, COLUMNS[v] - 1, BLOCK_ROWS[v]])
            body = bytes(rng.randrange(256) for _ in range(2048))
            (OUT / f"seed_{n:02d}.bin").write_bytes(head + body)
            n += 1


if __name__ == "__main__":
    main()
