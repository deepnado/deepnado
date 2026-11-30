import os

import numpy as np
import pandas as pd
import pytest

from deepnado.data.cache import CachedTornadoDataset, build_year
from deepnado.data.dataset import TornadoDataset
from deepnado.data.loader import TornadoDataLoader

RESOURCE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resources")
RADAR_VARS = ["DBZ", "VEL", "KDP", "RHOHV", "ZDR", "WIDTH"]


def _files():
    cat = pd.read_csv(os.path.join(RESOURCE_DIR, "catalog.csv"))
    return [os.path.join(RESOURCE_DIR, f) for f in cat.filename]


@pytest.fixture(scope="module")
def cache_dir(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("cache"))
    build_year(RESOURCE_DIR, out, "test", 2020, workers=2)
    return out


@pytest.mark.parametrize("tilt_last", [True, False])
def test_cached_samples_match_netcdf(cache_dir, tilt_last):
    files = _files()
    reader = TornadoDataset(files, tilt_last=tilt_last)
    cached = CachedTornadoDataset(files, cache_dir, RESOURCE_DIR, tilt_last=tilt_last)
    assert len(cached) == len(files)
    for i in range(len(files)):
        a, b = reader[i], cached[i]
        assert a.keys() == b.keys()
        for k in a:
            assert a[k].dtype == b[k].dtype, k
            assert a[k].shape == b[k].shape, k
            if k in RADAR_VARS:
                # float16 storage: NaNs in the same places, values within fp16 precision
                np.testing.assert_array_equal(np.isnan(a[k]), np.isnan(b[k]), err_msg=k)
                np.testing.assert_allclose(a[k], b[k], rtol=1e-3, atol=1e-3, equal_nan=True)
            else:
                np.testing.assert_array_equal(a[k], b[k], err_msg=k)


def test_loader_uses_cache(cache_dir):
    loader = TornadoDataLoader().get_dataloader(
        RESOURCE_DIR,
        "test",
        years=[2020],
        batch_size=4,
        workers=0,
        tilt_last=False,
        cache_dir=cache_dir,
    )
    assert isinstance(loader.dataset, CachedTornadoDataset)
    x, y = next(iter(loader))
    assert x["DBZ"].shape == (4, 2, 120, 240)
    assert x["coordinates"].shape == (4, 2, 120, 240)


def test_missing_cache_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="deepnado-cache"):
        CachedTornadoDataset(_files(), str(tmp_path), RESOURCE_DIR)


def test_sample_crossing_new_year_is_read_from_its_start_time_year(tmp_path):
    """A sample starting Dec 31 sits in the next year's folder but is selected, and cached, by
    its catalog start_time year. The reader must look it up under that year too."""
    import shutil

    root = tmp_path / "data"
    shutil.copytree(os.path.join(RESOURCE_DIR, "test"), root / "test")
    cat = pd.read_csv(os.path.join(RESOURCE_DIR, "catalog.csv"))
    cat.loc[0, "start_time"] = "2019-12-31 23:50:00"  # file stays in test/2020/
    cat.to_csv(root / "catalog.csv", index=False)
    cache = str(tmp_path / "cache")
    build_year(str(root), cache, "test", 2019, workers=1)
    build_year(str(root), cache, "test", 2020, workers=1)

    for years, n in (([2019], 1), ([2020], 3), ([2019, 2020], 4)):
        loader = TornadoDataLoader().get_dataloader(
            str(root), "test", years=years, batch_size=1, workers=0, cache_dir=cache
        )
        assert len(loader.dataset) == n
        assert len(list(loader)) == n
