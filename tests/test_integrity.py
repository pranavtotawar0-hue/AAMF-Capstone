"""Guards against the integrity problems found in the mid-semester code."""
import ast
import inspect
from pathlib import Path

import torch

import aamf

PKG = Path(aamf.__file__).parent


def _imports(path):
    tree = ast.parse(Path(path).read_text())
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module:
            mods.add(n.module)
        elif isinstance(n, ast.Import):
            mods.update(a.name for a in n.names)
    return mods


def test_calibration_and_decision_code_never_imports_attacks():
    for f in ["detectors.py", "drift.py", "policy.py", "pipeline.py", "control.py"]:
        assert "aamf.attacks" not in _imports(PKG / f), f
    build = Path(__file__).resolve().parents[1] / "scripts" / "build_reference.py"
    assert "aamf.attacks" not in _imports(build)


def test_no_oracle_override_in_runtime():
    src = (PKG / "runtime.py").read_text()
    code = src.split('"""', 2)[2]  # skip the module docstring that documents the removed bug
    assert "0.84" not in code and "clean_cls" not in code


def test_fgsm_is_single_step_and_pgd_is_bounded():
    from aamf import attacks

    calls = {"n": 0}
    lin = torch.nn.Linear(3 * 32 * 32, 10)

    class M(torch.nn.Module):
        def forward(self, x):
            calls["n"] += 1
            return lin(x.flatten(1))
    m = M()
    x = torch.rand(4, 3, 32, 32)
    y = torch.zeros(4, dtype=torch.long)
    a = attacks.fgsm(m, x, y, 8 / 255)
    assert calls["n"] == 1
    assert torch.allclose((a - x).abs().max(), torch.tensor(8 / 255), atol=1e-6) or (a - x).abs().max() <= 8 / 255 + 1e-6
    calls["n"] = 0
    p = attacks.pgd(m, x, y, 4 / 255, steps=7)
    assert calls["n"] == 7
    assert (p - x).abs().max() <= 4 / 255 + 1e-6 and p.min() >= 0 and p.max() <= 1


def test_splits_disjoint():
    from conftest import cifar_available
    if cifar_available():
        from aamf.data import assert_disjoint
        assert_disjoint()


def test_pipeline_uses_single_primary_forward(pipe_factory):
    from conftest import sample_pix
    p = pipe_factory(indicators=["maha", "knn", "margin"])  # no extra-pass indicators
    calls = {"n": 0}
    orig = p.control.primary.forward_features

    def counted(x):
        calls["n"] += 1
        return orig(x)
    p.control.primary.forward_features = counted
    try:
        p.process(sample_pix(), "x", persist=False)
    finally:
        p.control.primary.forward_features = orig
    assert calls["n"] == 1
