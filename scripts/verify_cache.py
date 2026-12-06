"""
Integrity check of a 4-frame sample cache (deepnado-cache --frames 4), one worker per split/year.

    python scripts/verify_cache.py -d /opt/tornet_data -c /opt/tornet_cache -j 8

For every split/year it checks: COMPLETE and PREV_COMPLETE present and no leftover .partial files;
the last-frame files older than the earlier-frame files (not rewritten); row counts, filename order,
shapes and dtypes against meta.npz; per-frame labels/times consistent with the last-frame metadata
and exactly 300 s apart; every row of radar_prev.npy read (no unwritten all-zero/NaN frames, no
inf, mask values 0/1); and a random sample of rows compared exactly with the .nc files (float16 is
lossless for TorNet values). It also counts repeated scans and per-frame label patterns. Exits 1 if
anything is wrong.
"""

import argparse
import collections
import os
import sys
from multiprocessing import Pool

import numpy as np

from deepnado.data.cache import VARIABLES
from deepnado.data.dataset import TornadoDataset

CHUNK = 128


def _check_files(y, tag, bad):
    """Markers, leftovers, and the last-frame files not rewritten. False if unusable."""
    files = os.listdir(y)
    missing = [m for m in ["COMPLETE", "PREV_COMPLETE"] if m not in files]
    for m in missing:
        bad(f"{tag}: {m} missing")
    if any("partial" in f for f in files):
        bad(f"{tag}: leftover partial files {[f for f in files if 'partial' in f]}")
    if missing:
        return False
    prev_built = os.path.getmtime(os.path.join(y, "PREV_COMPLETE"))
    for f in ["radar.npy", "mask.npy", "meta.npz", "COMPLETE"]:
        if os.path.getmtime(os.path.join(y, f)) > prev_built:
            bad(f"{tag}: last-frame file {f} was modified after the earlier frames were built")
    return True


def _check_layout(y, tag, bad, meta, mp, radar, rp, mk):
    n = len(meta["filenames"])
    marker = open(os.path.join(y, "PREV_COMPLETE")).read()
    if marker.split() != [str(n), "4"]:
        bad(f"{tag}: PREV_COMPLETE says {marker!r}, expected '{n} 4'")
    if list(mp["filenames"]) != list(meta["filenames"]):
        bad(f"{tag}: filename order differs from meta.npz")
    if list(meta["variables"]) != VARIABLES:
        bad(f"{tag}: variable order {list(meta['variables'])}")
    exp_r = (n, 3, len(VARIABLES)) + radar.shape[2:]
    if rp.shape != exp_r or rp.dtype != np.float16:
        bad(f"{tag}: radar_prev {rp.shape} {rp.dtype}, expected {exp_r} float16")
    if mk.shape != (n, 3) + radar.shape[2:] or mk.dtype != np.uint8:
        bad(f"{tag}: mask_prev {mk.shape} {mk.dtype}")


def _check_frame_meta(tag, bad, meta, mp, patterns):
    fl, ft = mp["frame_labels"], mp["frame_times"]
    n = len(fl)
    last_label = meta["label"].reshape(n, -1)[:, -1]
    if (fl[:, -1] != last_label).any():
        bad(f"{tag}: {(fl[:, -1] != last_label).sum()} last-frame labels differ from meta label")
    last_time = meta["time"].reshape(n, -1)[:, -1]
    if (ft[:, -1] != last_time).any():
        bad(f"{tag}: {(ft[:, -1] != last_time).sum()} last-frame times differ from meta time")
    dt = np.diff(ft, axis=1)
    if (dt != 300).any():
        bad(f"{tag}: {(dt != 300).any(axis=1).sum()} samples without 300 s frame spacing")
    if not np.isin(fl, [0, 1]).all():
        bad(f"{tag}: frame_labels outside 0/1")
    for row in fl:
        patterns["".join(map(str, row))] += 1


def _scan_rows(tag, bad, radar, rp, mk, totals):
    """Read every row: unwritten frames, inf, mask values, and repeated scans."""
    zero_rows = inf_rows = 0
    for s in range(0, rp.shape[0], CHUNK):
        a = np.asarray(rp[s : s + CHUNK])  # [c, 3, vars, tilt, az, rng]
        flat = a.reshape(a.shape[0], 3, -1)
        zero_rows += int(((flat == 0) | np.isnan(flat)).all(axis=2).any(axis=1).sum())
        inf_rows += int(np.isinf(flat).any(axis=(1, 2)).sum())
        if np.asarray(mk[s : s + CHUNK]).max(initial=0) > 1:
            bad(f"{tag}: mask_prev values > 1 near row {s}")
        # repeated scan: DBZ and VEL identical between consecutive frames (incl. frame 4)
        last = np.asarray(radar[s : s + CHUNK, :2])[:, None]  # [c, 1, 2, tilt, az, rng]
        dv = np.concatenate([a[:, :, :2], last], axis=1).reshape(a.shape[0], 4, -1)
        x, z = dv[:, :-1], dv[:, 1:]
        same = ((x == z) | (np.isnan(x) & np.isnan(z))).all(axis=2)  # [c, 3]
        totals["repeat_samples"] += int(same.any(axis=1).sum())
        for k in range(3):
            totals[f"repeat_pair_{k + 1}{k + 2}"] += int(same[:, k].sum())
    if zero_rows:
        bad(f"{tag}: {zero_rows} samples with an all-zero/NaN earlier frame (unwritten?)")
    if inf_rows:
        bad(f"{tag}: {inf_rows} samples with inf values")


def _spot_check(tag, bad, data_root, rows, meta, mp, radar, rp, mk, totals):
    """Compare rows exactly with the .nc files (float16 is lossless for TorNet values)."""
    reader = TornadoDataset([])
    for i in rows:
        rel = str(meta["filenames"][i])
        d = reader._read_file(os.path.join(data_root, rel), n_frames=4, tilt_last=False)
        for vi, v in enumerate(VARIABLES):
            if not np.array_equal(d[v][:3].astype(np.float16), rp[i, :, vi], equal_nan=True):
                bad(f"{tag}: {rel} {v} frames 1-3 differ from .nc")
            if not np.array_equal(d[v][3].astype(np.float16), radar[i, vi], equal_nan=True):
                bad(f"{tag}: {rel} {v} frame 4 differs from .nc")
        if not np.array_equal(d["range_folded_mask"][:3].astype(np.uint8), mk[i]):
            bad(f"{tag}: {rel} mask frames 1-3 differ from .nc")
        labels_ok = np.array_equal(d["label"], mp["frame_labels"][i])
        if not (labels_ok and np.array_equal(d["time"], mp["frame_times"][i])):
            bad(f"{tag}: {rel} labels/times differ from .nc")
        totals["spot_checked"] += 1


def check(job):
    cache_dir, data_root, split, year, spot_per_year = job
    tag = f"{split}/{year}"
    problems, patterns, totals = [], collections.Counter(), collections.Counter()
    bad = problems.append
    y = os.path.join(cache_dir, split, str(year))
    if not _check_files(y, tag, bad):
        return tag, problems, patterns, totals

    meta = dict(np.load(os.path.join(y, "meta.npz")))
    mp = dict(np.load(os.path.join(y, "meta_prev.npz")))
    radar = np.load(os.path.join(y, "radar.npy"), mmap_mode="r")
    rp = np.load(os.path.join(y, "radar_prev.npy"), mmap_mode="r")
    mk = np.load(os.path.join(y, "mask_prev.npy"), mmap_mode="r")
    n = len(meta["filenames"])
    totals["samples"] += n

    _check_layout(y, tag, bad, meta, mp, radar, rp, mk)
    _check_frame_meta(tag, bad, meta, mp, patterns)
    _scan_rows(tag, bad, radar, rp, mk, totals)
    rng = np.random.default_rng(year * 10 + (split == "test"))
    rows = rng.choice(n, min(spot_per_year, n), replace=False)
    _spot_check(tag, bad, data_root, rows, meta, mp, radar, rp, mk, totals)
    return tag, problems, patterns, totals


def main():
    parser = argparse.ArgumentParser(description="Check a 4-frame TorNet sample cache.")
    parser.add_argument("-d", "--dataroot", required=True, help="TorNet data root (.nc files)")
    parser.add_argument("-c", "--cache-dir", required=True, help="Cache built with --frames 4")
    parser.add_argument("--split", choices=["train", "test"], nargs="+", default=["train", "test"])
    parser.add_argument("--years", type=int, nargs="+", default=list(range(2013, 2023)))
    parser.add_argument("--spot", type=int, default=25, help="Rows per split/year compared to .nc")
    parser.add_argument("-j", "--workers", type=int, default=8)
    args = parser.parse_args()

    jobs = [
        (args.cache_dir, args.dataroot, s, y, args.spot) for s in args.split for y in args.years
    ]
    problems, patterns, totals = [], collections.Counter(), collections.Counter()
    with Pool(args.workers) as pool:
        for tag, p, pat, tot in pool.imap_unordered(check, jobs):
            problems += p
            patterns.update(pat)
            totals.update(tot)
            print(
                f"{tag}: n={tot['samples']} repeats={tot['repeat_samples']} problems={len(p)}",
                flush=True,
            )
            for m in p:
                print("PROBLEM:", m, flush=True)
    print("TOTALS", dict(totals))
    print("PATTERNS", dict(patterns.most_common()))
    print("PROBLEMS", len(problems))
    for m in problems:
        print(" -", m)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
