"""Writes the seed inputs of encode_fuzzer.c to fuzz/encode_seeds/.

For each of the eight element types, three inputs are written: raw values, and running sums of steps shifted left by
0 and by 5 bits. The options byte, the number of columns, B and the axes differ between the inputs, so that together they
cover the trials and fixed choices of the mode and the split, with and without the checksum, one and several columns,
tiles of B = 7 rows, each difference axis and none, and each set of Haar axes. The input layout is described in encode_fuzzer.c.

Usage: python fuzz/make_encode_seeds.py
"""
import pathlib
import random

OUT = pathlib.Path(__file__).resolve().parent / "encode_seeds"
VARIANTS = [(0, 0), (1, 0), (1, 5)]  # (running sum, shift)
COLUMNS = [1, 16, 64]
BLOCK_ROWS = [0, 7, 0]


def main():
    rng = random.Random(20261221)
    OUT.mkdir(exist_ok=True)
    n = 0
    for dtype in range(8):
        for v, (running_sum, shift) in enumerate(VARIANTS):
            axes = n % 4 | (n // 3) % 8 << 2 | (n * 5) % 8 << 5
            head = bytes([dtype | running_sum << 3 | shift << 4, n % 18, COLUMNS[v] - 1, BLOCK_ROWS[v], axes])
            body = bytes(rng.randrange(256) for _ in range(2048))
            (OUT / f"seed_{n:02d}.bin").write_bytes(head + body)
            n += 1


if __name__ == "__main__":
    main()
