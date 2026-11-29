"""Integration: input -> inference -> indicators -> fusion -> policy -> response -> persistence."""
import pytest
import torch

from conftest import sample_pix
from aamf import attacks
from aamf.db import SqliteSink, init_db, list_alerts, list_predictions, summary


@pytest.fixture
def pipe(pipe_factory):
    init_db()
    return pipe_factory(sink=SqliteSink())


def test_clean_sample_served(pipe):
    r = pipe.process(sample_pix("cat_1.png"), "cat_1.png")
    assert r["primary_class"] == "cat" and r["served_by"] == "primary"
    assert r["severity"] in ("NORMAL", "LOW")
    rows = list_predictions()
    assert len(rows) == 1 and rows[0]["pred_id"] == r["pred_id"] and rows[0]["fused_score"] == r["fused_score"]


def test_pgd_withheld_and_fallback_served(pipe):
    pix = sample_pix("dog_1.png")
    adv = attacks.pgd(pipe.control.primary, pix, torch.tensor([5]), 8 / 255, steps=10,
                      generator=torch.Generator().manual_seed(0))
    r = pipe.process(adv, "dog_1 pgd")
    assert r["primary_class"] != "dog"            # attack succeeded
    assert r["severity"] == "HIGH" and r["action"] == "WITHHOLD_FALLBACK" and r["quarantined"]
    assert r["served_by"] in ("fallback", "abstain")
    if r["served_by"] == "fallback":
        assert r["class_name"] == r["fallback_class"]
    al = list_alerts()
    assert len(al) == 1 and al[0]["pred_id"] == r["pred_id"] and al[0]["severity"] == "HIGH"
    s = summary()
    assert s["severity_counts"]["HIGH"] == 1 and s["open_alerts"] == 1


def test_one_alert_per_medium_or_high(pipe):
    for n in ["cat_1.png", "ship_2.png", "frog_1.png"]:
        pipe.process(sample_pix(n), n)
    preds = list_predictions()
    flagged = [p for p in preds if p["severity"] in ("MEDIUM", "HIGH")]
    assert len(list_alerts()) == len(flagged)


def test_model_never_mutated(pipe):
    pix = sample_pix("cat_1.png")
    for _ in range(3):
        pipe.process(pix, "x")
    assert pipe.control.verify_primary_unchanged()


def test_detector_failure_degrades_not_crash(pipe, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("detector down")
    monkeypatch.setattr(pipe, "_indicators", boom)
    r = pipe.process(sample_pix("cat_1.png"), "x")
    assert r["degraded"] and r["served_by"] == "primary" and "degraded" in r["reason"]


@pytest.mark.parametrize("bad", [torch.rand(1, 3, 16, 16), torch.full((1, 3, 32, 32), 2.0),
                                 torch.full((1, 3, 32, 32), float("nan"))])
def test_invalid_input_rejected(pipe, bad):
    with pytest.raises(ValueError):
        pipe.process(bad, "bad")


def test_flagged_inputs_excluded_from_drift_window(pipe):
    pix = sample_pix("dog_1.png")
    adv = attacks.pgd(pipe.control.primary, pix, torch.tensor([5]), 16 / 255, steps=10)
    before = pipe.drift.fill()
    r = pipe.process(adv, "adv")
    assert r["severity"] == "HIGH" and pipe.drift.fill() == before


def test_sustained_drift_queues_retrain_request(pipe_factory):
    from aamf.db import list_retrain_requests, list_system_events
    from aamf.preprocess import colour_shift
    from conftest import cifar_available
    if not cifar_available():
        pytest.skip("CIFAR-10 not available")
    from aamf.data import get_split, pixels
    init_db()
    p = pipe_factory(sink=SqliteSink(), window_size=32, drift_consecutive=2)
    x, _ = get_split("eval")
    pix = colour_shift(pixels(x[:96]), 0.9)
    for i in range(96):
        p.process(pix[i:i + 1], f"d{i}")
    kinds = [e["kind"] for e in list_system_events()]
    assert "DRIFT_SUSTAINED" in kinds
    assert ("RETRAIN_REQUESTED" in kinds) != ("RETRAIN_BLOCKED" in kinds)
    if "RETRAIN_REQUESTED" in kinds:
        assert list_retrain_requests()[0]["status"] == "PENDING_APPROVAL"
