import os
import zlib

import pandas as pd

SUBSETS = ("all", "fit", "holdout")


def in_holdout(episode_id, holdout_fraction: float) -> bool:
    """
    True if a storm episode belongs to the held-out validation subset.

    Decided per episode_id (not per sample) because samples from one episode are minutes apart
    and nearly identical, so splitting them would leak training data into validation. A stable
    hash makes the assignment the same no matter which years or files are queried.
    """
    bucket = zlib.crc32(str(int(episode_id)).encode()) % 10_000
    return bucket < round(holdout_fraction * 10_000)


@staticmethod
def query_catalog(
    data_root: str,
    data_type: str,
    years: list[int],
    random_state: int,
    catalog: pd.DataFrame = None,
    holdout_fraction: float = 0.0,
    subset: str = "all",
) -> list[str]:
    """Obtain file names that match criteria.
    If catalog is not provided, this loads and parses the
    default catalog.

    Inputs:
    data_root: location of data
    data_type: train or test
    years: list of years between 2013 - 2022 to draw data from
    random_state: random seed for shuffling files
    catalog:  Preloaded catalog, optional
    holdout_fraction: fraction of storm episodes set aside as a held-out subset (see in_holdout)
    subset: "all" (default), "fit" (everything outside the holdout) or "holdout"
    """
    assert subset in SUBSETS, f"subset must be one of {SUBSETS}"
    if catalog is None:
        catalog_path = os.path.join(data_root, "catalog.csv")
        if not os.path.exists(catalog_path):
            raise RuntimeError("Unable to find catalog.csv at " + data_root)
        catalog = pd.read_csv(catalog_path, parse_dates=["start_time", "end_time"])

    catalog = catalog[catalog["type"] == data_type]
    catalog = catalog[catalog.start_time.dt.year.isin(years)]
    if subset != "all":
        held = catalog.episode_id.map(lambda e: in_holdout(e, holdout_fraction))
        catalog = catalog[held if subset == "holdout" else ~held]
    catalog = catalog.sample(frac=1, random_state=random_state)  # shuffle file list

    file_list = [os.path.join(data_root, f) for f in catalog.filename]

    return file_list
