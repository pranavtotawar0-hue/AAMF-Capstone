import numpy as np
import torch

from aamf.detectors import Calibrator, bit_depth, fuse, median_2x2
from aamf.drift import benjamini_hochberg


def make_cal():
    rng = np.random.default_rng(0)
    a = {"x": rng.normal(size=2000), "y": rng.normal(size=2000)}
    b = {"x": rng.normal(size=2000), "y": rng.normal(size=2000)}
    return Calibrator(a, b), rng


def test_cdf_monotone_and_bounded():
    cal, _ = make_cal()
    s = np.linspace(-5, 5, 50)
    c = cal.cdf("x", s)
    assert np.all(np.diff(c) >= 0) and c[0] == 0 and c[-1] == 1


def test_threshold_hits_target_fpr_on_fresh_clean_data():
    cal, rng = make_cal()
    for rule in ("max", "mean", "fisher"):
        thr = cal.threshold(["x", "y"], rule, 0.05)
        fresh = {"x": rng.normal(size=20000), "y": rng.normal(size=20000)}
        fpr = (fuse(fresh, rule, cal) >= thr).mean()
        assert 0.03 < fpr < 0.07, (rule, fpr)


def test_max_rule_preserves_single_strong_signal():
    cal, _ = make_cal()
    s = {"x": np.array([10.0]), "y": np.array([0.0])}
    assert fuse(s, "max", cal)[0] >= cal.threshold(["x", "y"], "max", 0.01)
    assert fuse(s, "mean", cal)[0] < cal.threshold(["x", "y"], "mean", 0.05)  # mean dilutes it


def test_squeezers_keep_range_and_shape():
    x = torch.rand(2, 3, 32, 32)
    for f in (bit_depth, median_2x2):
        y = f(x)
        assert y.shape == x.shape and y.min() >= 0 and y.max() <= 1
    assert len(torch.unique(bit_depth(x))) <= 32


def test_benjamini_hochberg():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    assert benjamini_hochberg(p, 0.05).sum() == 2
    assert benjamini_hochberg(np.ones(5), 0.05).sum() == 0
