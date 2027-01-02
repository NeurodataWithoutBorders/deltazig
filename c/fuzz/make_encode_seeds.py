"""Writes the seed inputs of encode_fuzzer.c to fuzz/encode_seeds/.

For each of the eight element types, three inputs are written: raw values, and running sums of steps shifted left by
0 and by 5 bits. The options byte, the number of columns, B and the axes differ between the inputs, so that together they
cover the trials and fixed choices of the mode and the split, with and without the checksum, one and several columns,
tiles of B = 7 rows, each difference axis and none, and each set of Haar axes. Five longer inputs are running sums of
int16 steps with the predictor on or tried, with and without a value map. In a sixth, of 280 rows of 32 columns, each step
is one that the 4 columns of a slot share, plus noise, so that the predictor has shared signals. In the last two, of 100 rows of 40 columns of int16 and uint16, the predictor has one set of
weights for all columns, and one value in 50 marks a missing one. The input layout is described in encode_fuzzer.c.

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
    for shift, options, columns in [(0, 54, 8), (3, 54, 8), (4, 90, 8), (0, 90, 24), (2, 162, 9)]:
        head = bytes([5 | 1 << 3 | shift << 4, options, columns - 1, 0, 0])
        body = bytes(max(-128, min(127, round(rng.gauss(0, 12)))) & 255 for _ in range(3200))
        (OUT / f"seed_{n:02d}.bin").write_bytes(head + body)
        n += 1
    body = bytearray()
    for _ in range(280):
        shared = [rng.gauss(0, 12) for _ in range(8)]
        body += bytes(max(-128, min(127, round(shared[(j + 3) % 8] + rng.gauss(0, 3)))) & 255 for j in range(32))
    (OUT / f"seed_{n:02d}.bin").write_bytes(bytes([5 | 1 << 3, 144, 31, 0, 0]) + body)
    n += 1
    for dtype in [5, 1]:
        body = bytearray()
        for i in range(100 * 40):
            value = -9999 if rng.randrange(50) == 0 else i // 40 * 30 - i % 40 * 20 + round(rng.gauss(0, 4))
            body += (value & 65535).to_bytes(2, "little")
        (OUT / f"seed_{n:02d}.bin").write_bytes(bytes([dtype, 36, 39, 0, 0]) + body)
        n += 1


if __name__ == "__main__":
    main()
