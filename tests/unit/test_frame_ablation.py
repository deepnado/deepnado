import importlib.util
import os
import sys

import numpy as np
import torch

_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "scripts")
sys.path.insert(0, _DIR)  # frame_ablation imports compare_tornet from its own folder
_spec = importlib.util.spec_from_file_location(
    "frame_ablation", os.path.join(_DIR, "frame_ablation.py")
)
frame_ablation = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(frame_ablation)


def _batch(b=3, t=4):
    # Frame k of sample i holds the value 10 * i + k, so the tests can see where frames went.
    x = torch.arange(b)[:, None] * 10 + torch.arange(t)[None, :]
    x = x[:, :, None, None, None].float().expand(b, t, 2, 3, 5).contiguous()
    return {"DBZ": x, "range_folded_mask": x.clone(), "coordinates": torch.zeros(b, 2, 3, 5)}


def test_static_and_reversed_keep_the_latest_frame_last():
    x = _batch()
    static = frame_ablation.static_history(x)["DBZ"][:, :, 0, 0, 0]
    rev = frame_ablation.reversed_history(x)["DBZ"][:, :, 0, 0, 0]
    assert static[1].tolist() == [13, 13, 13, 13]
    assert rev[1].tolist() == [12, 11, 10, 13]
    assert torch.equal(frame_ablation.reversed_history(x)["coordinates"], x["coordinates"])


def test_other_history_takes_the_donors_earlier_frames():
    x = _batch()
    donor = _batch()["DBZ"].flip(0)  # sample i's donor is sample 2 - i
    x["donor_DBZ"] = donor
    x["donor_range_folded_mask"] = donor.clone()
    out = frame_ablation.other_history(x)
    assert not any(k.startswith("donor_") for k in out)
    assert out["DBZ"][0, :, 0, 0, 0].tolist() == [20, 21, 22, 3]


def test_donors_share_category_but_not_episode():
    rng = np.random.default_rng(1)
    category = rng.integers(0, 3, 400)
    episode = rng.integers(0, 40, 400)
    donors = frame_ablation.pick_donors(category, episode)
    assert (category[donors] == category).all()
    assert (episode[donors] != episode).all()
    assert len(np.unique(donors)) == len(donors)  # a permutation: every sample donates once
    assert (donors == frame_ablation.pick_donors(category, episode)).all()  # deterministic


def test_other_history_reads_the_given_donor_and_drops_all_donor_keys():
    x = _batch()
    x["donor_DBZ"] = _batch()["DBZ"].flip(0)
    x["donor_range_folded_mask"] = x["donor_DBZ"].clone()
    x["samecat_DBZ"] = _batch()["DBZ"] + 100
    x["samecat_range_folded_mask"] = x["samecat_DBZ"].clone()
    out = frame_ablation.other_history(x, frame_ablation.SAME_PREFIX)
    assert not any(k.startswith(frame_ablation.DONOR_PREFIXES) for k in out)
    assert out["DBZ"][0, :, 0, 0, 0].tolist() == [100, 101, 102, 3]


def test_donors_ignore_category_when_given_one():
    rng = np.random.default_rng(2)
    category = rng.integers(0, 3, 400)
    episode = rng.integers(0, 40, 400)
    donors = frame_ablation.pick_donors(np.zeros(400, int), episode)
    assert (episode[donors] != episode).all()
    assert (category[donors] != category).any()  # categories mix
