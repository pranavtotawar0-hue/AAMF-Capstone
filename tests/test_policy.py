from aamf.policy import PolicyEngine, Thresholds

TH = Thresholds(low=0.9, medium=0.98, high=0.995)


def eng(**kw):
    return PolicyEngine(TH, **kw)


def test_ladder():
    e = eng()
    assert e.decide(0.5, 0.99, "STABLE").severity == "NORMAL"
    assert e.decide(0.95, 0.99, "STABLE").severity == "LOW"
    assert e.decide(0.5, 0.3, "STABLE").category == "LOW_CONF"
    assert e.decide(0.5, 0.99, "WARN").category == "DRIFT"
    d = e.decide(0.985, 0.99, "STABLE")
    assert d.severity == "MEDIUM" and d.action == "SERVE_FLAGGED" and d.alert
    d = e.decide(0.999, 0.99, "STABLE")
    assert d.severity == "HIGH" and d.action == "WITHHOLD_FALLBACK"


def test_medium_escalates_under_sustained_drift():
    assert eng().decide(0.985, 0.99, "SUSTAINED").severity == "HIGH"


def test_cluster_escalates():
    e = eng(high_cluster_count=3, cluster_window=10)
    sev = [e.decide(0.985, 0.99, "STABLE").severity for _ in range(3)]
    assert sev == ["MEDIUM", "MEDIUM", "HIGH"]


def test_retrain_requested_only_for_clean_drift():
    e = eng()
    for _ in range(50):
        e.decide(0.5, 0.99, "STABLE")
    kinds = [x.kind for x in e.on_drift_state("SUSTAINED")]
    assert kinds == ["DRIFT_SUSTAINED", "RETRAIN_REQUESTED"]
    assert e.on_drift_state("SUSTAINED") == []  # once per episode
    assert [x.kind for x in e.on_drift_state("STABLE")] == ["DRIFT_CLEARED"]


def test_retrain_blocked_when_attack_rate_high():
    e = eng()
    for _ in range(50):
        e.decide(0.99, 0.99, "STABLE")
    kinds = [x.kind for x in e.on_drift_state("SUSTAINED")]
    assert "RETRAIN_BLOCKED" in kinds and "RETRAIN_REQUESTED" not in kinds
