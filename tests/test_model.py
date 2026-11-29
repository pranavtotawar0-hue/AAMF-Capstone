import pytest
import torch

from aamf.config import CKPT_PATH
from aamf.model import ModelLoadError, load_checkpoint


def test_primary_loads_with_expected_shape():
    m, ck = load_checkpoint(CKPT_PATH, expected_arch="resnet20")
    lg, e = m.forward_features(torch.zeros(2, 3, 32, 32))
    assert lg.shape == (2, 10) and e.shape == (2, 64)
    assert sum(p.numel() for p in m.parameters()) == 272474


def test_single_pass_matches_two_pass():
    m, _ = load_checkpoint(CKPT_PATH)
    x = torch.randn(3, 3, 32, 32)
    with torch.no_grad():
        lg, e = m.forward_features(x)
        assert torch.allclose(lg, m(x), atol=1e-5) and torch.allclose(e, m.embed(x), atol=1e-6)


def test_missing_and_corrupt_checkpoints(tmp_path):
    with pytest.raises(ModelLoadError):
        load_checkpoint(tmp_path / "nope.pt")
    bad = tmp_path / "bad.pt"
    bad.write_bytes(b"not a checkpoint")
    with pytest.raises(ModelLoadError):
        load_checkpoint(bad)


def test_missing_fallback_means_abstain(tmp_path):
    from aamf.control import ModelControl
    c = ModelControl(fallback_path=tmp_path / "none.pt")
    assert c.fallback is None and c.fallback_predict(torch.rand(1, 3, 32, 32)) is None
