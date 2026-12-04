"""
Uncompressed, memory-mapped cache of TorNet samples.

TorNet .nc files are zlib-compressed, and decompressing them costs ~35-50 ms of CPU per sample.
On a 4-core CPU feeding 6 GPUs that caps training at ~190 samples/s. This module converts the
last frame of each sample (all that training uses, n_frames=1) into plain arrays once, so
loading a sample becomes a ~0.75 MB memory-mapped read.

Layout, one directory per split/year (e.g. <cache_dir>/train/2020/):
    radar.npy   [N, n_vars, tilt, az, rng]  float16 (NaN preserved), vars in ALL_VARIABLES order
    mask.npy    [N, tilt, az, rng]          uint8 range-folded mask
    meta.npz    per-sample metadata (label, ef_number, ...) plus the relative filenames
    COMPLETE    marker written last; a directory without it is ignored

Build with:  deepnado-cache -d /path/to/tornet_data -o /path/to/cache --split train --years 2020
Then set "cache_dir" in the training JSON.
"""

import argparse
import logging
import os
import shutil
from multiprocessing import Pool
from typing import Callable, Dict, List

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from deepnado.common import constants
from deepnado.data.dataset import TornadoDataset

logger = logging.getLogger(__name__)

RADAR_DTYPE = np.float16
META_KEYS = [
    "label",
    "category",
    "event_id",
    "ef_number",
    "az_lower",
    "az_upper",
    "rng_lower",
    "rng_upper",
    "time",
    "tornado_start_time",
    "tornado_end_time",
]
VARIABLES = list(constants.ALL_VARIABLES)
N_FRAMES = 4  # frames per TorNet sample; the cache keeps the last in radar.npy, the rest in *_prev
PARTIAL = ".partial"


def _year_dir(cache_dir: str, split: str, year: int) -> str:
    return os.path.join(cache_dir, split, str(year))


def _catalog_split_years(data_root: str) -> Dict[str, tuple]:
    """
    Relative filename -> (split, start_time year), from catalog.csv.

    Cache directories are keyed by the catalog's start_time year, the same year query_catalog
    and build_year select on. That is not always the year in the file's path: a sample that
    starts on Dec 31 and ends on Jan 1 sits in the next year's folder.
    """
    catalog = pd.read_csv(
        os.path.join(data_root, "catalog.csv"), usecols=["type", "start_time", "filename"]
    )
    years = pd.to_datetime(catalog.start_time).dt.year
    return {
        os.path.normpath(f): (t, int(y)) for f, t, y in zip(catalog.filename, catalog.type, years)
    }


# --- building ---------------------------------------------------------------------------------

_worker_state = {}


def _init_worker(tmp_dir: str, data_root: str):
    _worker_state["radar"] = np.load(os.path.join(tmp_dir, "radar.npy"), mmap_mode="r+")
    _worker_state["mask"] = np.load(os.path.join(tmp_dir, "mask.npy"), mmap_mode="r+")
    _worker_state["data_root"] = data_root
    _worker_state["reader"] = TornadoDataset([])


def _convert_one(args):
    i, rel = args
    d = _worker_state["reader"]._read_file(
        os.path.join(_worker_state["data_root"], rel), n_frames=1, tilt_last=False
    )
    radar = _worker_state["radar"]
    for vi, v in enumerate(VARIABLES):
        radar[i, vi] = d[v][0].astype(RADAR_DTYPE)
    _worker_state["mask"][i] = d["range_folded_mask"][0].astype(np.uint8)
    return i, {k: d[k] for k in META_KEYS}


def _init_prev_worker(out_dir: str, data_root: str):
    _worker_state["radar_prev"] = np.load(
        os.path.join(out_dir, "radar_prev.npy" + PARTIAL), mmap_mode="r+"
    )
    _worker_state["mask_prev"] = np.load(
        os.path.join(out_dir, "mask_prev.npy" + PARTIAL), mmap_mode="r+"
    )
    _worker_state["data_root"] = data_root
    _worker_state["reader"] = TornadoDataset([])


def _convert_prev_one(args):
    """Write frames 1..N_FRAMES-1 of one sample; return its per-frame labels and times."""
    i, rel = args
    d = _worker_state["reader"]._read_file(
        os.path.join(_worker_state["data_root"], rel), n_frames=N_FRAMES, tilt_last=False
    )
    if d[VARIABLES[0]].shape[0] != N_FRAMES:
        raise ValueError(f"{rel} has {d[VARIABLES[0]].shape[0]} frames, expected {N_FRAMES}")
    radar = _worker_state["radar_prev"]
    for vi, v in enumerate(VARIABLES):
        radar[i, :, vi] = d[v][:-1].astype(RADAR_DTYPE)
    _worker_state["mask_prev"][i] = d["range_folded_mask"][:-1].astype(np.uint8)
    return i, d["label"].astype(np.uint8), d["time"].astype(np.int64)


def build_prev_year(data_root: str, cache_dir: str, split: str, year: int, workers: int = 8) -> str:
    """
    Add the earlier frames (1..N_FRAMES-1) to an existing, complete last-frame cache year
    directory, without touching its files. Writes, in the same row order as radar.npy:
        radar_prev.npy  [N, N_FRAMES-1, n_vars, tilt, az, rng] float16
        mask_prev.npy   [N, N_FRAMES-1, tilt, az, rng]         uint8
        meta_prev.npz   frame_labels [N, N_FRAMES] and frame_times [N, N_FRAMES] (all frames),
                        plus the filenames (checked against meta.npz)
        PREV_COMPLETE   marker written last; skipped if already present
    """
    out_dir = _year_dir(cache_dir, split, year)
    if os.path.exists(os.path.join(out_dir, "PREV_COMPLETE")):
        logger.info(f"{out_dir} earlier frames already complete, skipping")
        return out_dir
    if not os.path.exists(os.path.join(out_dir, "COMPLETE")):
        raise FileNotFoundError(
            f"No complete last-frame cache at {out_dir}. Build it first: deepnado-cache -d "
            f"{data_root} -o {cache_dir} --split {split} --years {year}"
        )
    with np.load(os.path.join(out_dir, "meta.npz")) as z:
        files = [str(f) for f in z["filenames"]]
        n_vars = len(z["variables"])
    radar_shape = np.load(os.path.join(out_dir, "radar.npy"), mmap_mode="r").shape
    img_shape = radar_shape[2:]  # (tilt, az, rng)
    n_prev = N_FRAMES - 1

    for name, dtype, shape in [
        ("radar_prev.npy", RADAR_DTYPE, (len(files), n_prev, n_vars) + img_shape),
        ("mask_prev.npy", np.uint8, (len(files), n_prev) + img_shape),
    ]:
        np.lib.format.open_memmap(
            os.path.join(out_dir, name + PARTIAL), mode="w+", dtype=dtype, shape=shape
        ).flush()

    labels = np.zeros((len(files), N_FRAMES), dtype=np.uint8)
    times = np.zeros((len(files), N_FRAMES), dtype=np.int64)
    with Pool(workers, initializer=_init_prev_worker, initargs=(out_dir, data_root)) as pool:
        for n, (i, lab, t) in enumerate(
            pool.imap_unordered(_convert_prev_one, enumerate(files), chunksize=16), start=1
        ):
            labels[i], times[i] = lab, t
            if n % 2000 == 0 or n == len(files):
                logger.info(f"{split}/{year} earlier frames: {n}/{len(files)}")

    np.savez(
        os.path.join(out_dir, "meta_prev.npz" + PARTIAL),
        filenames=np.array(files),
        frame_labels=labels,
        frame_times=times,
    )
    for name in ["radar_prev.npy", "mask_prev.npy", "meta_prev.npz"]:
        src = os.path.join(out_dir, name + PARTIAL)
        if name.endswith(".npz"):
            src += ".npz"  # np.savez appends .npz to a name that doesn't end in it
        os.replace(src, os.path.join(out_dir, name))
    with open(os.path.join(out_dir, "PREV_COMPLETE"), "w") as f:
        f.write(f"{len(files)} {N_FRAMES}\n")
    return out_dir


def build_year(data_root: str, cache_dir: str, split: str, year: int, workers: int = 8) -> str:
    """Convert every <split> sample from <year> in the catalog. Skips if already complete."""
    out_dir = _year_dir(cache_dir, split, year)
    if os.path.exists(os.path.join(out_dir, "COMPLETE")):
        logger.info(f"{out_dir} already complete, skipping")
        return out_dir

    catalog = pd.read_csv(os.path.join(data_root, "catalog.csv"), parse_dates=["start_time"])
    catalog = catalog[(catalog["type"] == split) & (catalog.start_time.dt.year == year)]
    files = sorted(catalog.filename)
    if not files:
        raise ValueError(f"No {split} samples for {year} in {data_root}/catalog.csv")

    probe = TornadoDataset([])._read_file(
        os.path.join(data_root, files[0]), n_frames=1, tilt_last=False
    )
    img_shape = probe[VARIABLES[0]].shape[1:]  # (tilt, az, rng)

    tmp_dir = out_dir + ".partial"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir)
    np.lib.format.open_memmap(
        os.path.join(tmp_dir, "radar.npy"),
        mode="w+",
        dtype=RADAR_DTYPE,
        shape=(len(files), len(VARIABLES)) + img_shape,
    ).flush()
    np.lib.format.open_memmap(
        os.path.join(tmp_dir, "mask.npy"),
        mode="w+",
        dtype=np.uint8,
        shape=(len(files),) + img_shape,
    ).flush()

    meta = {k: [None] * len(files) for k in META_KEYS}
    with Pool(workers, initializer=_init_worker, initargs=(tmp_dir, data_root)) as pool:
        for n, (i, m) in enumerate(
            pool.imap_unordered(_convert_one, enumerate(files), chunksize=16), start=1
        ):
            for k in META_KEYS:
                meta[k][i] = m[k]
            if n % 2000 == 0 or n == len(files):
                logger.info(f"{split}/{year}: {n}/{len(files)}")

    np.savez(
        os.path.join(tmp_dir, "meta.npz"),
        filenames=np.array(files),
        variables=np.array(VARIABLES),
        **{k: np.stack(v) for k, v in meta.items()},
    )
    with open(os.path.join(tmp_dir, "COMPLETE"), "w") as f:
        f.write(f"{len(files)}\n")
    shutil.rmtree(out_dir, ignore_errors=True)
    os.rename(tmp_dir, out_dir)
    return out_dir


# --- reading ----------------------------------------------------------------------------------


class CachedTornadoDataset(Dataset):
    """
    Drop-in replacement for TornadoDataset that reads from a cache built by build_year. Returns
    the same dict (same keys, dtypes and shapes, float32 radar values) so the loader transforms
    and the model are unchanged. n_frames > 1 also reads the earlier frames written by
    build_prev_year (deepnado-cache --frames 4): radar and mask become [n_frames, ...], and label
    and time hold every frame's value, as TornadoDataset(n_frames=...) returns them.
    """

    def __init__(
        self,
        file_list: List[str],
        cache_dir: str,
        data_root: str,
        variables: List[str] = constants.ALL_VARIABLES,
        tilt_last: bool = True,
        transform: Callable = None,
        n_frames: int = 1,
    ):
        if not 1 <= n_frames <= N_FRAMES:
            raise ValueError(f"n_frames must be in [1, {N_FRAMES}], got {n_frames}")
        self.n_frames = n_frames
        self.cache_dir = cache_dir
        self.variables = list(variables)
        self.tilt_last = tilt_last
        self.transform = transform
        self._meta = {}  # year dir -> metadata dict
        self._arrays = {}  # year dir -> (radar, mask[, radar_prev, mask_prev]) memmaps, lazily
        self._frames = {}  # year dir -> {"frame_labels", "frame_times"} (n_frames > 1 only)
        index = {}  # year dir -> {relative filename: row}
        split_years = _catalog_split_years(data_root)

        self.items = []
        for path in file_list:
            rel = os.path.relpath(path, data_root)
            # Fall back to the path's folders for files missing from the catalog.
            split, year = split_years.get(os.path.normpath(rel), rel.split(os.sep)[:2])
            ydir = _year_dir(cache_dir, split, int(year))
            if ydir not in index:
                if not os.path.exists(os.path.join(ydir, "COMPLETE")):
                    raise FileNotFoundError(
                        f"No complete cache for {split}/{year} in {cache_dir}. Build it with: "
                        f"deepnado-cache -d {data_root} -o {cache_dir} --split {split} --years {year}"
                    )
                with np.load(os.path.join(ydir, "meta.npz")) as z:
                    meta = {k: z[k] for k in z.files}
                if n_frames > 1:
                    self._frames[ydir] = _load_prev_meta(ydir, meta, data_root, cache_dir)
                cached_vars = list(meta["variables"])
                self._var_idx = [cached_vars.index(v) for v in self.variables]
                self._meta[ydir] = meta
                index[ydir] = {f: i for i, f in enumerate(meta["filenames"])}
            if rel not in index[ydir]:
                raise KeyError(f"{rel} is not in the cache at {ydir}; rebuild it.")
            self.items.append((ydir, index[ydir][rel]))

    def __len__(self):
        return len(self.items)

    def _open(self, ydir):
        if ydir not in self._arrays:
            names = ["radar.npy", "mask.npy"]
            if self.n_frames > 1:
                names += ["radar_prev.npy", "mask_prev.npy"]
            self._arrays[ydir] = tuple(np.load(os.path.join(ydir, n), mmap_mode="r") for n in names)
        return self._arrays[ydir]

    def __getstate__(self):  # don't pickle open memmaps into DataLoader workers
        state = self.__dict__.copy()
        state["_arrays"] = {}
        return state

    def __getitem__(self, index: int) -> Dict[str, np.ndarray]:
        ydir, i = self.items[index]
        arrays = self._open(ydir)
        radar = np.asarray(arrays[0][i])[None]  # [1, n_vars, tilt, az, rng]
        mask = np.asarray(arrays[1][i])[None]  # [1, tilt, az, rng]
        if self.n_frames > 1:
            # Earlier frames, oldest first; slicing the row reads only the frames needed.
            prev = slice(N_FRAMES - self.n_frames, None)
            radar = np.concatenate([np.asarray(arrays[2][i, prev]), radar])
            mask = np.concatenate([np.asarray(arrays[3][i, prev]), mask])
        radar = radar.astype(np.float32)  # [time, n_vars, tilt, az, rng]
        data = {v: radar[:, vi] for v, vi in zip(self.variables, self._var_idx)}
        data["range_folded_mask"] = mask.astype(np.float32)
        meta = self._meta[ydir]
        for k in META_KEYS:
            data[k] = meta[k][i].copy()
        if self.n_frames > 1:
            frames = self._frames[ydir]
            data["label"] = frames["frame_labels"][i, -self.n_frames :].astype(data["label"].dtype)
            data["time"] = frames["frame_times"][i, -self.n_frames :].astype(data["time"].dtype)
        if self.tilt_last:  # [time, tilt, az, rng] -> [time, az, rng, tilt]
            for v in self.variables + ["range_folded_mask"]:
                data[v] = np.transpose(data[v], (0, 2, 3, 1))
        if self.transform:
            data = self.transform(data)
        return data


def _load_prev_meta(ydir: str, meta: Dict, data_root: str, cache_dir: str) -> Dict:
    """Per-frame labels and times of a year's earlier-frame cache, checked against meta.npz."""
    if not os.path.exists(os.path.join(ydir, "PREV_COMPLETE")):
        split, year = ydir.split(os.sep)[-2:]
        raise FileNotFoundError(
            f"No earlier frames cached for {split}/{year} in {cache_dir}. Build them with: "
            f"deepnado-cache -d {data_root} -o {cache_dir} --split {split} --years {year} "
            f"--frames {N_FRAMES}"
        )
    with np.load(os.path.join(ydir, "meta_prev.npz")) as z:
        prev = {k: z[k] for k in z.files}
    if list(prev["filenames"]) != list(meta["filenames"]):
        raise ValueError(f"meta_prev.npz rows don't match meta.npz in {ydir}; rebuild it.")
    return {"frame_labels": prev["frame_labels"], "frame_times": prev["frame_times"]}


# --- CLI --------------------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="Build an uncompressed TorNet sample cache.")
    parser.add_argument(
        "-d", "--dataroot", required=True, help="TorNet data root (has catalog.csv)"
    )
    parser.add_argument("-o", "--cache-dir", required=True, help="Output cache directory")
    parser.add_argument("--split", choices=["train", "test"], nargs="+", default=["train", "test"])
    parser.add_argument("--years", type=int, nargs="+", default=list(range(2013, 2023)))
    parser.add_argument("-j", "--workers", type=int, default=os.cpu_count())
    parser.add_argument(
        "--frames",
        type=int,
        choices=[1, N_FRAMES],
        default=1,
        help=f"1: last frame only (default). {N_FRAMES}: also add the earlier frames "
        "(radar_prev.npy etc.) beside it, building the last frame first if missing.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for split in args.split:
        for year in args.years:
            build_year(args.dataroot, args.cache_dir, split, year, workers=args.workers)
            if args.frames == N_FRAMES:
                build_prev_year(args.dataroot, args.cache_dir, split, year, workers=args.workers)


if __name__ == "__main__":
    main()
