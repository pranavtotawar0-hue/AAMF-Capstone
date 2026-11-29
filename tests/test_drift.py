import numpy as np

from aamf.drift import DriftMonitor, DriftReference, evaluate_window


def ref_and_null(seed=0):
    rng = np.random.default_rng(seed)
    feat = rng.normal(size=(3000, 6))
    pred = rng.integers(0, 10, 3000)
    r = DriftReference.fit(feat, pred)
    r.calibrate_psi(rng.normal(size=(3000, 6)), rng.integers(0, 10, 3000), [64, 128])
    return r, rng


def test_clean_windows_rarely_flag():
    r, rng = ref_and_null()
    flags = [evaluate_window(r, rng.normal(size=(128, 6)), rng.integers(0, 10, 128)).flagged for _ in range(100)]
    assert np.mean(flags) <= 0.06


def test_shift_is_flagged():
    r, rng = ref_and_null()
    res = evaluate_window(r, rng.normal(0.5, 1, size=(128, 6)), rng.integers(0, 10, 128))
    assert res.flagged and res.ks_rejections > 0


def test_class_prior_shift_flagged_by_chi2():
    r, rng = ref_and_null()
    pred = np.r_[np.zeros(96, int), rng.integers(0, 10, 32)]
    res = evaluate_window(r, rng.normal(size=(128, 6)), pred)
    assert res.chi2_p < 1e-6 and res.flagged


def test_monitor_needs_consecutive_windows():
    r, rng = ref_and_null()
    m = DriftMonitor(r, window_size=64, consecutive=2)
    for _ in range(64):
        m.push(rng.normal(1.0, 1, 6), 0)
    assert m.state == "WARN"
    for _ in range(64):
        m.push(rng.normal(1.0, 1, 6), 0)
    assert m.state == "SUSTAINED"
    for _ in range(64):
        m.push(rng.normal(size=6), int(rng.integers(0, 10)))
    assert m.state == "STABLE"


def test_psi_null_shrinks_with_window():
    r, _ = ref_and_null()
    assert r.psi_threshold(128, 0.99) < r.psi_threshold(64, 0.99)


def test_vectorised_ks_matches_scipy():
    from scipy.stats import ks_2samp
    from aamf.drift import ks_asymp_pvalues
    rng = np.random.default_rng(3)
    ref = rng.normal(size=(500, 4))
    win = rng.normal(0.2, 1.1, size=(40, 4))
    mine = ks_asymp_pvalues(np.sort(ref, 0), win)
    want = [ks_2samp(ref[:, j], win[:, j], method="asymp").pvalue for j in range(4)]
    assert np.allclose(mine, want, rtol=1e-6, atol=1e-9)
