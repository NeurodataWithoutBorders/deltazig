"""Measure the choices of delta_axis and haar_axes on excerpts of imaging and geospatial data.

Usage: python measure_axes.py DIRECTORY

The excerpts are downloaded to DIRECTORY on the first run (about 340 MB in memory, from the DANDI Archive and from
NOAA) and kept there as .npy files. Each excerpt is encoded as one chunk by the C library, on one thread, with the B
and the zstd level of SPEC.md section 8 and the trial of the split. The script prints the compression ratio of each
choice, the speeds of a chunk stored with time last, and the ratios of the first tile with other orders of the steps of
the Haar transform, which are computed with NumPy. It needs NumPy, h5py, remfile, requests, zstandard and pytest
(for the reference encoder and the ctypes declarations of the C tests), and the C library built in c/build/ (or named
by DELTAZIG_LIBRARY).
"""

import concurrent.futures
import ctypes
import io
import os
import pathlib
import re
import sys
import time

import h5py
import numpy as np
import remfile
import requests

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "reference"), str(ROOT / "c" / "tests")]

import deltazig_reference as ref  # noqa: E402
import test_c_library as library  # noqa: E402  (the ctypes declarations)

DANDI = "https://api.dandiarchive.org/api/assets/{}/download/"
OISST = "https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr/202406/oisst-avhrr-v02r01.202406{:02d}.nc"
GOES = "https://noaa-goes16.s3.amazonaws.com/"
GOES_PREFIX = "ABI-L2-CMIPC/2024/170/18/OR_ABI-L2-CMIPC-M6C13"

# name: (asset, object in /acquisition, selection), assets of the draft versions on December 24, 2026.
MOVIES = {
    "two-photon, DANDI:000871": ("89256db6-8926-451f-b51f-8a7ae7c3c1f8", "raw_suite2p_motion_corrected", np.s_[1000:1064]),
    "two-photon, DANDI:000219": ("084e0e12-b106-4878-ac6c-145bafc5ebd3", "motion_corrected_ci_movie", np.s_[1000:1500]),
    "two-photon, DANDI:000402": ("9f5b1624-ea1c-4eb4-9f45-e4a39398ff2b", "TwoPhotonSeries1", np.s_[0:500, 0:140, 0:140]),
    "C. elegans, DANDI:001075": ("5ff685b7-26bf-4b96-a12a-9dd1da82975b", "PumpProbeImagingGreen", np.s_[1900:1957]),
    "zebrafish plane, DANDI:000350": ("8fc5cb83-a88f-4455-992e-308c27360cd2", "GliaOnePhotonSeries", np.s_[100:108, :, :, 15]),
    "C. elegans volumes, DANDI:000541": ("bd4debcc-4734-4824-affa-15a914fa4d4b", "CalciumImageSeries", np.s_[100:132]),
}


def movie(asset, name, selection):
    with h5py.File(remfile.File(DANDI.format(asset)), "r") as file:
        return file["acquisition"][name]["data"][selection]


def grids(urls, name, index):
    def one(url):
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        with h5py.File(io.BytesIO(response.content), "r") as file:
            return file[name][index]

    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        return np.stack(list(pool.map(one, urls))).astype("<i2")


def sea_surface_temperature():
    return grids([OISST.format(day) for day in range(1, 31)], "sst", np.s_[0, 0])


def goes_infrared():
    listing = requests.get(GOES, params={"list-type": 2, "prefix": GOES_PREFIX}, timeout=60).text
    return grids([GOES + key for key in sorted(re.findall("<Key>([^<]+)</Key>", listing))], "CMI", np.s_[...])


EXCERPTS = {name: (lambda arguments=arguments: movie(*arguments)) for name, arguments in MOVIES.items()}
EXCERPTS["sea surface temperature, OISST"] = sea_surface_temperature
EXCERPTS["infrared, GOES-16 band 13"] = goes_infrared


def excerpt_path(directory, name):
    return directory / (re.sub("[^A-Za-z0-9]+", "_", name) + ".npy")


def load(directory, name):
    path = excerpt_path(directory, name)
    if not path.exists():
        np.save(path, np.ascontiguousarray(EXCERPTS[name]()))
    return np.load(path)


def encode(context, array, options):
    code = ref.code_from_dtype(array.dtype)
    shape = (ctypes.c_uint64 * array.ndim)(*array.shape)
    bound = library.LIBRARY.dz_encoded_size_bound(code, array.ndim, shape, options.delta_axis, options.block_rows)
    out = np.empty(bound, dtype=np.uint8)
    size = ctypes.c_size_t()
    status = library.LIBRARY.dz_encode(
        context, array.ctypes.data, code, array.ndim, shape, ctypes.byref(options), out.ctypes.data_as(ctypes.c_void_p), bound, ctypes.byref(size)
    )
    assert status == 0, status
    return out[: size.value]


def options(mode, delta_axis=0, haar_axes=None):
    return library.EncodeOptions(0, mode, 1, 0, -1, *library.axes_options(delta_axis, haar_axes))


def fastest(function, repeats=5):
    """The shortest time of a few calls, after one that is not timed, in seconds."""
    result = function()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)
    return min(times), result


def ratios(context, array):
    space = tuple(range(1, array.ndim))
    flat = array.reshape(len(array), -1)
    choices = {
        "mode 0": (array, options(0)),
        "one-axis Haar": (flat, options(1)),
        "Haar along the last axis": (array, options(1, 0, (array.ndim - 1,))),
        "Haar": (array, options(1)),
        "no delta, mode 0": (array, options(0, None)),
        "no delta, Haar after axis 0": (array, options(1, None, space)),
        "no delta, Haar": (array, options(1, None)),
    }
    return {name: array.nbytes / len(encode(context, *arguments)) for name, arguments in choices.items()}


def speeds(context, array, choice):
    """GB/s of encoding and decoding, checking that the decoded values are the array's."""
    encode_time, chunk = fastest(lambda: encode(context, array, choice))
    chunk = chunk.tobytes()
    out = np.empty_like(array)
    decode_time, status = fastest(
        lambda: library.LIBRARY.dz_decode(context, chunk, len(chunk), out.ctypes.data, out.nbytes, None)
    )
    assert status == 0 and np.array_equal(out, array)
    return array.nbytes / encode_time / 1e9, array.nbytes / decode_time / 1e9


def steps_by_level(shape, levels=None):
    """The steps of SPEC.md section 5.1 along every axis, or those of its first levels only."""
    steps = ref.haar_steps(shape, range(len(shape)))
    regions = sorted({region for _, region in steps}, reverse=True)
    return [step for step in steps if levels is None or step[1] in regions[:levels]]


def steps_by_axis(shape):
    """Every level of an axis, on every line of the row, before the first level of the next axis."""
    return [
        (axis, shape[:axis] + (n,) + shape[axis + 1 :])
        for axis in range(len(shape))
        for n in (region[0] for _, region in ref.haar_steps(shape[axis : axis + 1], (0,)))
    ]


def tile_ratio(difference, steps):
    """The ratio of a tile of differences in time after the given steps, with the shorter of the rule's split and none."""
    y = difference.copy()
    for axis, region in steps:
        lines = ref.lines_of_region(y, axis, region)
        n = region[axis]
        moved = lines[..., :n].copy()
        m = n // 2
        h = moved[..., 1 : 2 * m : 2] - moved[..., 0 : 2 * m : 2]
        lines[..., :m] = moved[..., 0 : 2 * m : 2] + ref.shift_right_signed(h, 1)
        if n % 2:
            lines[..., m] = moved[..., n - 1]
        lines[..., n - m : n] = h
    z = ref.zigzag(y.reshape(len(y), -1))
    splits = {0, ref.split_rule(z)}
    return y.nbytes / min(len(ref.encode_split_tile(z, 1, s, ref.recommended_plane_coding)[1]) for s in splits)


def order_ratios(path):
    array = np.load(path)
    tile = array[: ref.recommended_block_rows(array.shape, array.itemsize)].view(ref.unsigned_of_width(array.itemsize))
    difference = tile.copy()
    difference[1:] = tile[1:] - tile[:-1]
    shape = tile.shape[1:]
    return [tile_ratio(difference, steps) for steps in (steps_by_level(shape), steps_by_level(shape, 1), steps_by_axis(shape))]


def main():
    directory = pathlib.Path(sys.argv[1])
    directory.mkdir(parents=True, exist_ok=True)
    context = library.LIBRARY.dz_context_create()
    print("| Excerpt | Shape | mode 0 | mode 1, one axis | mode 1, last axis | mode 1, each axis | no delta, mode 0 | no delta, mode 1, axes after 0 | no delta, mode 1, every axis |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name in EXCERPTS:
        array = load(directory, name)
        shape = " × ".join(map(str, array.shape))
        print(f"| {name} | {shape} | " + " | ".join(f"{r:.3f}" for r in ratios(context, array).values()) + " |", flush=True)

    print("\n| Chunk | Encoding, GB/s | Decoding, GB/s |\n|---|---|---|")
    first = load(directory, "sea surface temperature, OISST")
    last = np.ascontiguousarray(np.moveaxis(first, 0, -1))
    for mode in (0, 1):
        for array, axis, order in ((first, 0, "time first"), (last, 2, "time last")):
            speed = speeds(context, array, options(mode, axis))
            print(f"| sea surface temperature, {order}, mode {mode} | {speed[0]:.2f} | {speed[1]:.2f} |", flush=True)
        speed = speeds(context, first.reshape(len(first), -1), options(mode))
        print(f"| sea surface temperature, time first, one axis, mode {mode} | {speed[0]:.2f} | {speed[1]:.2f} |", flush=True)
    library.LIBRARY.dz_context_free(context)

    print("\n| First tile, mode 1 | level by level (the format) | one level | axis by axis |\n|---|---|---|---|")
    with concurrent.futures.ProcessPoolExecutor(8) as pool:
        for name, values in zip(EXCERPTS, pool.map(order_ratios, [excerpt_path(directory, name) for name in EXCERPTS])):
            print(f"| {name} | " + " | ".join(f"{r:.3f}" for r in values) + " |")


if __name__ == "__main__":
    main()
