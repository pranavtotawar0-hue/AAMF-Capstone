import pytest

from aamf.config import load_config


def test_defaults_valid():
    c = load_config()
    assert c.target_fpr == 0.05 and c.retrain_requires_approval


@pytest.mark.parametrize("bad", [dict(target_fpr=0.9), dict(fusion_rule="vote"), dict(indicators=["nope"]),
                                 dict(window_size=2), dict(retrain_requires_approval=False),
                                 dict(high_fpr=0.2), dict(psi_warn=0.3, psi_crit=0.2)])
def test_invalid_rejected(bad):
    with pytest.raises(ValueError):
        load_config(**bad)


def test_unknown_key_rejected():
    with pytest.raises(ValueError):
        load_config(not_a_key=1)


def test_config_id_changes():
    assert load_config().config_id != load_config(window_size=64).config_id
