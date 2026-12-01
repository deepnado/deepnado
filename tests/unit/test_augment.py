import torch

from deepnado.common.constants import ALL_VARIABLES
from deepnado.data import preprocess
from deepnado.data.loader import TornadoDataLoader
from tests.unit.test_trainer import RESOURCE_DIR


def _sample(tilt_last):
    shape = (6, 4, 2) if tilt_last else (2, 6, 4)  # az=6, rng=4, tilt=2
    d = {v: torch.arange(48, dtype=torch.float32).reshape(shape) for v in ALL_VARIABLES}
    d["range_folded_mask"] = torch.ones(shape)
    d["coordinates"] = torch.rand(shape)
    return d


def test_azimuth_shift_moves_all_variables_together(monkeypatch):
    monkeypatch.setattr(torch, "randint", lambda *a, **k: torch.tensor([2]))
    for tilt_last, axis in ((False, 1), (True, 0)):
        d = _sample(tilt_last)
        original = {k: v.clone() for k, v in d.items()}
        out = preprocess.random_azimuth_shift(d, 3, tilt_last=tilt_last)
        for v in ALL_VARIABLES:
            x = out[v]
            # shifted by +2 bins: the first 2 azimuths are new (NaN), the rest are the old 0..3
            assert torch.isnan(x.narrow(axis, 0, 2)).all()
            assert torch.equal(x.narrow(axis, 2, 4), original[v].narrow(axis, 0, 4))
        mask = out["range_folded_mask"]
        assert (mask.narrow(axis, 0, 2) == 0).all() and (mask.narrow(axis, 2, 4) == 1).all()
        assert torch.equal(out["coordinates"], original["coordinates"])  # r, 1/r don't move


def test_azimuth_shift_negative_and_zero(monkeypatch):
    monkeypatch.setattr(torch, "randint", lambda *a, **k: torch.tensor([-1]))
    d = _sample(False)
    original = d["DBZ"].clone()
    out = preprocess.random_azimuth_shift(d, 3, tilt_last=False)["DBZ"]
    assert torch.isnan(out[:, -1]).all() and torch.equal(out[:, :-1], original[:, 1:])
    monkeypatch.setattr(torch, "randint", lambda *a, **k: torch.tensor([0]))
    d = _sample(False)
    assert torch.equal(preprocess.random_azimuth_shift(d, 3, tilt_last=False)["DBZ"], original)


def test_loader_applies_shift_only_when_asked():
    kw = dict(years=[2020], batch_size=4, workers=0, tilt_last=False)
    plain = next(iter(TornadoDataLoader().get_dataloader(RESOURCE_DIR, "test", **kw)))[0]
    torch.manual_seed(0)
    shifted = next(
        iter(TornadoDataLoader().get_dataloader(RESOURCE_DIR, "test", az_shift=20, **kw))
    )[0]
    assert shifted["DBZ"].shape == plain["DBZ"].shape
    assert not torch.equal(torch.nan_to_num(shifted["DBZ"]), torch.nan_to_num(plain["DBZ"]))
    assert torch.equal(shifted["coordinates"], plain["coordinates"])
