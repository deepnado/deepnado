import numpy as np

from torch import from_numpy
from torch.utils.data import DataLoader
from torchvision import transforms
from typing import Dict

from deepnado.common import constants
from deepnado.data import preprocess
from deepnado.data.cache import CachedTornadoDataset
from deepnado.data.dataset import TornadoDataset
from deepnado.data.utils import query_catalog


def numpy_to_torch(d: Dict[str, np.ndarray]):
    for key, val in d.items():
        d[key] = from_numpy(np.array(val))
    return d


def remove_time_dim(data):
    return preprocess.remove_time_dim(data)


def keep_frames(data):
    return preprocess.keep_frames(data)


def add_coordinates(data, include_az, tilt_last):
    return preprocess.add_coordinates(data, include_az=include_az, tilt_last=tilt_last)


def split_x_y(data):
    return preprocess.split_x_y(data)


def compute_sample_weight_transform(xy, weights):
    return preprocess.compute_sample_weight(*xy, **weights)


def select_keys_transform(xy, select_keys):
    x_selected = preprocess.select_keys(xy[0], keys=select_keys)
    return (x_selected,) + xy[1:]


# Wrapper functions for arguments requiring closures
class TransformAddCoordinates:
    def __init__(self, include_az, tilt_last):
        self.include_az = include_az
        self.tilt_last = tilt_last

    def __call__(self, data):
        return add_coordinates(data, self.include_az, self.tilt_last)


class TransformAzimuthShift:
    def __init__(self, max_shift, tilt_last):
        self.max_shift = max_shift
        self.tilt_last = tilt_last

    def __call__(self, data):
        return preprocess.random_azimuth_shift(data, self.max_shift, tilt_last=self.tilt_last)


class TransformSampleWeight:
    def __init__(self, weights):
        self.weights = weights

    def __call__(self, xy):
        return compute_sample_weight_transform(xy, self.weights)


class TransformSelectKeys:
    def __init__(self, select_keys):
        self.select_keys = select_keys

    def __call__(self, xy):
        return select_keys_transform(xy, self.select_keys)


class TornadoDataLoader:

    def __init__(self) -> None:
        pass

    def select_keys(self, d, select_keys):
        return preprocess.select_keys(d[0], keys=select_keys), +d[1:]

    def get_dataloader(
        self,
        data_root: str,
        data_type: str = "train",  # or 'test'
        years: list = list(range(2013, 2023)),
        batch_size: int = 128,
        weights: Dict = None,
        include_az: bool = False,
        random_state: int = 1234,
        select_keys: list = None,
        tilt_last: bool = True,
        workers: int = 8,
        cache_dir: str = None,
        holdout_fraction: float = 0.0,
        subset: str = "all",
        shuffle: bool = False,
        az_shift: int = 0,
        n_frames: int = 1,
    ):
        """
        Initializes torch.utils.data.DataLoader for training CNN Tornet baseline.

        data_root - location of TorNet
        data_Type - 'train' or 'test'
        years     - list of years btwn 2013 - 2022 to draw data from
        batch_size - batch size
        weights - optional sample weights, see note below
        include_az - if True, coordinates also contains az field
        random_state - random seed for shuffling files
        workers - number of workers to use for loading batches
        cache_dir - optional cache built by deepnado-cache; read instead of the .nc files
        holdout_fraction, subset - split off a held-out set of whole storm episodes:
                    subset="fit" excludes them, "holdout" returns only them, "all" ignores the split
        shuffle - reshuffle the samples every epoch (use for training only). Under DDP, Lightning
                    swaps in a DistributedSampler that keeps this setting.
        az_shift - training augmentation: shift each sample by a random number of azimuth bins
                    in [-az_shift, az_shift] (0 turns it off)
        n_frames - number of frames per sample, ending with the latest (1-4). 1 drops the time
                    axis (the baseline); more keep it, so radar and mask are
                    [batch, time, tilt, az, rng] (tilt first) while the label, coordinates and
                    metadata stay per sample. The azimuth shift moves every frame alike.
        select_keys - Only generate a subset of keys from each tornet sample
        tilt_last - If True (default), order of dimensions is left as [batch,azimuth,range,tilt]
                    If False, order is permuted to [batch,tilt,azimuth,range]

        weights is optional, if provided must be a dict of the form
        weights={'wN':wN,'w0':w0,'w1':w1,'w2':w2,'wW':wW}
        where wN,w0,w1,w2,wW are numeric weights assigned to random,
        ef0, ef1, ef2+ and warnings samples, respectively.

        After loading TorNet samples, this does the following preprocessing:
        - Optionally permutes order of dimensions to not have tilt last
        - Takes only last time frame (n_frames=1), or keeps the frames' time axis
        - adds 'coordinates' variable used by CoordConv layers. If include_az is True, this
        includes r, r^{-1} (and az if include_az is True)
        - Splits sample into inputs,label
        - If weights is provided, returns inputs,label,sample_weights
        """

        file_list = query_catalog(
            data_root,
            data_type,
            years,
            random_state,
            holdout_fraction=holdout_fraction,
            subset=subset,
        )
        if not file_list:
            raise ValueError(
                f"No {data_type} samples for years={years} subset={subset} in {data_root}"
            )

        transform_list = [
            numpy_to_torch,
            remove_time_dim if n_frames == 1 else keep_frames,
            TransformAddCoordinates(include_az=include_az, tilt_last=tilt_last),
        ]
        if az_shift > 0:
            transform_list.append(TransformAzimuthShift(az_shift, tilt_last))
        transform_list.append(split_x_y)

        if weights:
            transform_list.append(TransformSampleWeight(weights))

        if select_keys is not None:
            transform_list.append(TransformSelectKeys(select_keys))

        # Dataset, with preprocessing
        transform = transforms.Compose(transform_list)

        if cache_dir:
            # Uncompressed memory-mapped cache (see deepnado.data.cache); same samples, no zlib.
            dataset = CachedTornadoDataset(
                file_list,
                cache_dir,
                data_root,
                variables=constants.ALL_VARIABLES,
                tilt_last=tilt_last,
                transform=transform,
                n_frames=n_frames,
            )
        else:
            dataset = TornadoDataset(
                file_list,
                variables=constants.ALL_VARIABLES,
                n_frames=n_frames,
                tilt_last=tilt_last,
                transform=transform,
            )

        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=workers,
            persistent_workers=workers > 0,  # don't re-spawn workers every epoch
            pin_memory=True,
        )

        return loader
