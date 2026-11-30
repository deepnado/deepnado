import os

import torch

from deepnado.data.loader import TornadoDataLoader
from deepnado.models.baseline import TornadoLikelihood, maxpool2d_same

RESOURCE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resources")


def test_maxpool2d_same_downsamples():
    x = torch.zeros(1, 1, 15, 30)
    assert maxpool2d_same(x, kernel_size=2, stride=2).shape[2:] == (8, 15)
    x = torch.zeros(1, 1, 120, 240)
    assert maxpool2d_same(x, kernel_size=2, stride=2).shape[2:] == (60, 120)


def test_model_uses_spatial_layout_and_downsamples():
    x, _ = next(
        iter(
            TornadoDataLoader().get_dataloader(
                RESOURCE_DIR, "test", years=[2020], batch_size=4, workers=0, tilt_last=False
            )
        )
    )
    assert x["DBZ"].shape == (4, 2, 120, 240)  # [batch, tilt, az, rng]

    model = TornadoLikelihood().eval()
    sizes = []
    for blk in (model.blk1, model.blk2, model.blk3, model.blk4):
        blk.register_forward_hook(lambda m, i, o: sizes.append(tuple(o[0].shape[2:])))
    with torch.no_grad():
        out = model(x)

    assert sizes == [(60, 120), (30, 60), (15, 30), (8, 15)]
    assert out.shape == (4, 1, 8, 15)
    # Different radar samples must not collapse to the same output.
    assert not torch.allclose(out[0], out[1])
