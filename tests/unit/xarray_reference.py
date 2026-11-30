"""The original xarray-based TornadoDataset._read_file, kept as a reference to check that the
faster netCDF4 reader produces identical output."""

from datetime import datetime

import numpy as np
import xarray as xr

from deepnado.common import constants


def read_file_xarray(f, variables=constants.ALL_VARIABLES, n_frames=1, tilt_last=True):
    data = {}
    with xr.open_dataset(f) as ds:
        for v in variables:
            data[v] = ds[v].values[-n_frames:, :, :, :]
        data["range_folded_mask"] = (
            ds["range_folded_mask"].values[-n_frames:, :, :, :].astype(np.float32)
        )
        data["label"] = ds["frame_labels"].values[-n_frames:]
        data["category"] = np.array(
            [{"TOR": 0, "NUL": 1, "WRN": 2}[ds.attrs["category"]]], dtype=np.int64
        )
        data["event_id"] = np.array([int(ds.attrs["event_id"])], dtype=np.int64)
        data["ef_number"] = np.array([int(ds.attrs["ef_number"])], dtype=np.int64)
        data["az_lower"] = np.array(ds["azimuth_limits"].values[0:1])
        data["az_upper"] = np.array(ds["azimuth_limits"].values[1:])
        data["rng_lower"] = np.array(ds["range_limits"].values[0:1])
        data["rng_upper"] = np.array(ds["range_limits"].values[1:])
        data["time"] = (ds.time.values[-n_frames:].astype(np.int64) / 1e9).astype(np.int64)
        if ds.attrs["ef_number"] >= 0 and ("tornado_start_time" in ds.attrs):
            fmt = "%Y-%m-%d %H:%M:%S"
            epoch = datetime(1970, 1, 1)
            start_time = int(
                (datetime.strptime(ds.attrs["tornado_start_time"], fmt) - epoch).total_seconds()
            )
            end_time = int(
                (datetime.strptime(ds.attrs["tornado_end_time"], fmt) - epoch).total_seconds()
            )
        else:
            start_time = end_time = 0
        data["tornado_start_time"] = np.array([start_time]).astype(np.int64)
        data["tornado_end_time"] = np.array([end_time]).astype(np.int64)
    data["label"][-1] = data["ef_number"][0] >= 0
    if not tilt_last:
        for v in variables + ["range_folded_mask"]:
            data[v] = np.transpose(data[v], (0, 3, 1, 2))
    return data


def assert_same(a, b):
    assert a.keys() == b.keys()
    for k in a:
        assert a[k].dtype == b[k].dtype, (k, a[k].dtype, b[k].dtype)
        assert a[k].shape == b[k].shape, (k, a[k].shape, b[k].shape)
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)  # NaNs compare equal here
