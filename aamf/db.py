import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from aamf import config as _config
from aamf.config import DEFAULT_THRESHOLDS, MODEL_VERSION


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


@contextmanager
def connect():
    db_path = _config.DB_PATH  # read at call time so tests can point it elsewhere
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path), timeout=30)
    con.row_factory = sqlite3.Row
    try:
        yield con
        con.commit()
    finally:
        con.close()


def init_db() -> None:
    with connect() as con:
        con.executescript(
            """
            CREATE TABLE IF NOT EXISTS model_version (
                version_id TEXT PRIMARY KEY,
                semver TEXT,
                checkpoint_path TEXT,
                val_accuracy REAL,
                status TEXT,
                created_at TEXT
            );
            CREATE TABLE IF NOT EXISTS threshold_config (
                config_id TEXT PRIMARY KEY,
                psi_warn REAL,
                psi_crit REAL,
                adv_th REAL,
                min_conf REAL,
                window_size INTEGER,
                unacked_escalate_min INTEGER,
                updated_at TEXT
            );
            CREATE TABLE IF NOT EXISTS prediction (
                pred_id TEXT PRIMARY KEY,
                version_id TEXT,
                image_name TEXT,
                class_id INTEGER,
                class_name TEXT,
                confidence REAL,
                entropy REAL,
                latency_ms REAL,
                decision TEXT,
                severity TEXT,
                psi REAL,
                ks_p REAL,
                adv_score REAL,
                maha_raw REAL,
                squeeze_delta REAL,
                reason TEXT,
                quarantined INTEGER,
                created_at TEXT
            );
            CREATE TABLE IF NOT EXISTS monitoring_event (
                event_id TEXT PRIMARY KEY,
                pred_id TEXT,
                event_type TEXT,
                score REAL,
                severity TEXT,
                details_json TEXT,
                created_at TEXT
            );
            CREATE TABLE IF NOT EXISTS alert (
                alert_id TEXT PRIMARY KEY,
                event_id TEXT,
                pred_id TEXT,
                status TEXT,
                note TEXT,
                created_at TEXT,
                ack_at TEXT,
                resolved_at TEXT
            );
            """
        )
        _migrate(con)
        cur = con.execute("SELECT COUNT(*) AS n FROM threshold_config")
        if cur.fetchone()["n"] == 0:
            con.execute(
                """INSERT INTO threshold_config
                   (config_id, psi_warn, psi_crit, adv_th, min_conf, window_size,
                    unacked_escalate_min, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    "default",
                    DEFAULT_THRESHOLDS["psi_warn"],
                    DEFAULT_THRESHOLDS["psi_crit"],
                    DEFAULT_THRESHOLDS["adv_th"],
                    DEFAULT_THRESHOLDS["min_conf"],
                    DEFAULT_THRESHOLDS["window_size"],
                    DEFAULT_THRESHOLDS["unacked_escalate_min"],
                    utcnow(),
                ),
            )
        cur = con.execute("SELECT COUNT(*) AS n FROM model_version")
        if cur.fetchone()["n"] == 0:
            con.execute(
                """INSERT INTO model_version
                   (version_id, semver, checkpoint_path, val_accuracy, status, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (MODEL_VERSION, "1.0.0", "models/cifar10_cnn.pt", 0.9212, "LIVE", utcnow()),
            )


def get_thresholds() -> Dict[str, Any]:
    with connect() as con:
        row = con.execute(
            "SELECT * FROM threshold_config ORDER BY updated_at DESC LIMIT 1"
        ).fetchone()
    return dict(row)


def update_thresholds(payload: Dict[str, Any]) -> Dict[str, Any]:
    current = get_thresholds()
    current.update({k: payload[k] for k in payload if k in current and k != "config_id"})
    current["updated_at"] = utcnow()
    with connect() as con:
        con.execute(
            """UPDATE threshold_config SET
               psi_warn=?, psi_crit=?, adv_th=?, min_conf=?, window_size=?,
               unacked_escalate_min=?, updated_at=?
               WHERE config_id=?""",
            (
                current["psi_warn"],
                current["psi_crit"],
                current["adv_th"],
                current["min_conf"],
                current["window_size"],
                current["unacked_escalate_min"],
                current["updated_at"],
                current["config_id"],
            ),
        )
    return get_thresholds()


def set_model_accuracy(acc: float) -> None:
    with connect() as con:
        con.execute(
            "UPDATE model_version SET val_accuracy=? WHERE status='LIVE'",
            (float(acc),),
        )


def insert_prediction(row: Dict[str, Any]) -> str:
    pred_id = row.get("pred_id") or str(uuid.uuid4())[:12]
    row = {**row, "pred_id": pred_id, "created_at": row.get("created_at") or utcnow()}
    with connect() as con:
        con.execute(
            """INSERT INTO prediction (
                pred_id, version_id, image_name, class_id, class_name, confidence,
                entropy, latency_ms, decision, severity, psi, ks_p, adv_score,
                maha_raw, squeeze_delta, reason, quarantined, created_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                pred_id,
                row.get("version_id", "v0.9"),
                row.get("image_name", ""),
                row.get("class_id"),
                row.get("class_name"),
                row.get("confidence"),
                row.get("entropy"),
                row.get("latency_ms"),
                row.get("decision"),
                row.get("severity"),
                row.get("psi"),
                row.get("ks_p"),
                row.get("adv_score"),
                row.get("maha_raw"),
                row.get("squeeze_delta"),
                row.get("reason"),
                int(bool(row.get("quarantined"))),
                row["created_at"],
            ),
        )
    return pred_id


def insert_event_and_alert(pred_id: str, decision: str, severity: str, score: float, details: Dict) -> Optional[str]:
    if decision == "NORMAL":
        return None
    event_id = str(uuid.uuid4())[:8]
    alert_id = f"A-{event_id.upper()}"
    now = utcnow()
    with connect() as con:
        con.execute(
            """INSERT INTO monitoring_event
               (event_id, pred_id, event_type, score, severity, details_json, created_at)
               VALUES (?,?,?,?,?,?,?)""",
            (event_id, pred_id, decision, score, severity, json.dumps(details), now),
        )
        con.execute(
            """INSERT INTO alert
               (alert_id, event_id, pred_id, status, note, created_at, ack_at, resolved_at)
               VALUES (?,?,?,?,?,?,?,?)""",
            (alert_id, event_id, pred_id, "NEW", "", now, None, None),
        )
    return alert_id


def list_predictions(limit: int = 200) -> List[Dict]:
    with connect() as con:
        rows = con.execute(
            "SELECT * FROM prediction ORDER BY created_at DESC, rowid DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def list_alerts(limit: int = 100) -> List[Dict]:
    with connect() as con:
        rows = con.execute(
            """SELECT a.*, e.severity, e.score AS fused_score, e.details_json, p.decision, p.class_name,
                      p.primary_class, p.served_by, p.fallback_class, p.confidence, p.psi, p.adv_score, p.reason,
                      p.image_name, p.indicators_json
               FROM alert a LEFT JOIN prediction p ON p.pred_id = a.pred_id
               LEFT JOIN monitoring_event e ON e.event_id = a.event_id
               ORDER BY a.created_at DESC, a.rowid DESC LIMIT ?""",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def update_alert(alert_id: str, action: str, note: str = "") -> Optional[Dict]:
    now = utcnow()
    with connect() as con:
        row = con.execute("SELECT * FROM alert WHERE alert_id=?", (alert_id,)).fetchone()
        if not row:
            return None
        if action == "ack":
            con.execute(
                "UPDATE alert SET status='ACKNOWLEDGED', ack_at=?, note=? WHERE alert_id=?",
                (now, note, alert_id),
            )
        elif action == "resolve":
            con.execute(
                "UPDATE alert SET status='RESOLVED', resolved_at=?, note=? WHERE alert_id=?",
                (now, note, alert_id),
            )
        elif action == "escalate":
            con.execute(
                "UPDATE alert SET status='ESCALATED', note=? WHERE alert_id=?",
                (note or "Flagged for controlled retrain", alert_id),
            )
        row = con.execute("SELECT * FROM alert WHERE alert_id=?", (alert_id,)).fetchone()
    return dict(row)


def summary(window: int = 200) -> Dict[str, Any]:
    """Dashboard KPIs computed only from what is in the store (no hard-coded figures)."""
    with connect() as con:
        preds = [dict(p) for p in con.execute(
            "SELECT * FROM prediction ORDER BY created_at DESC, rowid DESC LIMIT ?", (window,)).fetchall()]
        alerts = con.execute(
            "SELECT a.status, e.severity FROM alert a JOIN monitoring_event e ON e.event_id=a.event_id").fetchall()
        live = con.execute("SELECT * FROM model_version WHERE status='LIVE'").fetchone()
        total = con.execute("SELECT COUNT(*) FROM prediction").fetchone()[0]
        last_win = con.execute("SELECT * FROM drift_window ORDER BY created_at DESC, rowid DESC LIMIT 1").fetchone()
        pending = con.execute("SELECT COUNT(*) FROM retrain_request WHERE status='PENDING_APPROVAL'").fetchone()[0]
    n = len(preds) or 1
    mix: Dict[str, int] = {}
    sev = {"NORMAL": 0, "LOW": 0, "MEDIUM": 0, "HIGH": 0}
    for p in preds:
        mix[p["decision"]] = mix.get(p["decision"], 0) + 1
        if p.get("severity") in sev:
            sev[p["severity"]] += 1
    open_alerts = [dict(a) for a in alerts if dict(a)["status"] not in ("RESOLVED",)]
    chron = list(reversed(preds))
    return {
        "n": len(preds),
        "total_predictions": total,
        "mean_confidence": float(np_mean([p.get("primary_confidence", p["confidence"]) for p in preds])),
        "severity_counts": sev,
        "suspicious_rate": (sev["MEDIUM"] + sev["HIGH"]) / n,
        "adv_rate": sev["HIGH"] / n,
        "fallback_served": sum(1 for p in preds if p.get("served_by") == "fallback"),
        "abstained": sum(1 for p in preds if p.get("served_by") == "abstain"),
        "mean_latency_ms": float(np_mean([p.get("latency_ms") for p in preds])),
        "mix": mix,
        "open_alerts": len(open_alerts),
        "alert_breakdown": _alert_break(alerts),
        "drift_state": preds[0].get("drift_state") if preds else "STABLE",
        "last_drift_window": dict(last_win) if last_win else None,
        "latest_psi": dict(last_win)["psi_mean"] if last_win else None,
        "mean_psi": None,
        "pending_retrain_requests": pending,
        "model": dict(live) if live else {},
        "series_confidence": [p.get("primary_confidence", p["confidence"]) for p in chron][-100:],
        "series_fused": [p.get("fused_score") for p in chron][-100:],
        "series_severity": [p.get("severity") for p in chron][-100:],
        "series_psi": [p.get("psi") for p in chron][-100:],
        "series_time": [p["created_at"][-8:] for p in chron][-100:],
    }


def np_mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else 0.0


def _alert_break(rows) -> Dict[str, int]:
    out = {"NEW": 0, "ACKNOWLEDGED": 0, "ESCALATED": 0, "RESOLVED": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0}
    for r in rows:
        d = dict(r)
        out[d.get("status", "")] = out.get(d.get("status", ""), 0) + 1
        if d.get("severity") in ("MEDIUM", "HIGH", "CRITICAL"):
            out[d["severity"]] = out.get(d["severity"], 0) + 1
    return out


# ---------------------------------------------------------------------------
# Final-evaluation schema extension (additive migration; old rows are kept).
# ---------------------------------------------------------------------------
_NEW_PREDICTION_COLUMNS = {
    "config_id": "TEXT", "source": "TEXT", "primary_class": "TEXT", "primary_confidence": "REAL",
    "served_by": "TEXT", "fallback_class": "TEXT", "fallback_confidence": "REAL",
    "fused_score": "REAL", "action": "TEXT", "drift_state": "TEXT", "degraded": "INTEGER",
    "indicators_json": "TEXT", "latency_ms_total": "REAL", "inference_ms": "REAL",
}


def _migrate(con) -> None:
    cols = {r[1] for r in con.execute("PRAGMA table_info(prediction)")}
    for c, t in _NEW_PREDICTION_COLUMNS.items():
        if c not in cols:
            con.execute(f"ALTER TABLE prediction ADD COLUMN {c} {t}")
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS system_event (
            event_id TEXT PRIMARY KEY, kind TEXT, severity TEXT, details_json TEXT,
            config_id TEXT, created_at TEXT
        );
        CREATE TABLE IF NOT EXISTS retrain_request (
            request_id TEXT PRIMARY KEY, status TEXT, reason TEXT, details_json TEXT,
            created_at TEXT, decided_at TEXT, decided_by TEXT, note TEXT
        );
        CREATE TABLE IF NOT EXISTS drift_window (
            window_id TEXT PRIMARY KEY, n INTEGER, psi_mean REAL, psi_threshold REAL,
            ks_rejections INTEGER, ks_min_p REAL, chi2_p REAL, flagged INTEGER, state TEXT,
            reasons TEXT, config_id TEXT, created_at TEXT
        );
        CREATE TABLE IF NOT EXISTS config_event (
            event_id TEXT PRIMARY KEY, config_id TEXT, payload_json TEXT, created_at TEXT
        );
        CREATE INDEX IF NOT EXISTS ix_pred_created ON prediction(created_at);
        CREATE INDEX IF NOT EXISTS ix_alert_created ON alert(created_at);
        """
    )


def _sev_to_alert(sev: str) -> bool:
    return sev in ("MEDIUM", "HIGH")


class SqliteSink:
    """EventSink used by the live pipeline: append-only writes (NFR-SE1)."""

    def record_prediction(self, rec: Dict[str, Any]) -> str:
        pred_id = str(uuid.uuid4())[:12]
        now = utcnow()
        with connect() as con:
            con.execute(
                """INSERT INTO prediction (pred_id, version_id, image_name, class_id, class_name, confidence,
                   entropy, latency_ms, decision, severity, psi, ks_p, adv_score, maha_raw, squeeze_delta,
                   reason, quarantined, created_at, config_id, source, primary_class, primary_confidence,
                   served_by, fallback_class, fallback_confidence, fused_score, action, drift_state, degraded,
                   indicators_json, latency_ms_total, inference_ms)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (pred_id, rec["version_id"], rec["image_name"], rec["class_id"], rec["class_name"],
                 rec["confidence"], rec["entropy"], rec["latency_ms"], rec["decision"], rec["severity"],
                 None, None, rec["fused_score"], rec["indicators_raw"].get("maha"),
                 rec["indicators_raw"].get("squeeze"), rec["reason"], int(rec["quarantined"]), now,
                 rec["config_id"], rec["source"], rec["primary_class"], rec["primary_confidence"],
                 rec["served_by"], rec["fallback_class"], rec["fallback_confidence"], rec["fused_score"],
                 rec["action"], rec["drift_state"], int(rec["degraded"]),
                 json.dumps({"raw": rec["indicators_raw"], "norm": rec["indicators_norm"],
                             "thresholds": rec["thresholds"]}),
                 rec["latency_ms"], rec["inference_ms"]),
            )
            if _sev_to_alert(rec["severity"]):
                event_id = str(uuid.uuid4())[:8]
                con.execute(
                    """INSERT INTO monitoring_event (event_id, pred_id, event_type, score, severity, details_json,
                       created_at) VALUES (?,?,?,?,?,?,?)""",
                    (event_id, pred_id, rec["decision"], rec["fused_score"], rec["severity"],
                     json.dumps({"reason": rec["reason"], "action": rec["action"],
                                 "indicators": rec["indicators_norm"], "thresholds": rec["thresholds"],
                                 "served_by": rec["served_by"]}), now),
                )
                con.execute(
                    """INSERT INTO alert (alert_id, event_id, pred_id, status, note, created_at, ack_at, resolved_at)
                       VALUES (?,?,?,?,?,?,?,?)""",
                    (f"A-{event_id.upper()}", event_id, pred_id, "NEW", "", now, None, None),
                )
        return pred_id

    def record_system_event(self, ev, config_id: str) -> None:
        now = utcnow()
        eid = str(uuid.uuid4())[:8]
        with connect() as con:
            con.execute("INSERT INTO system_event VALUES (?,?,?,?,?,?)",
                        (eid, ev.kind, ev.severity, json.dumps(ev.details, default=str), config_id, now))
            if ev.kind == "RETRAIN_REQUESTED":
                con.execute("INSERT INTO retrain_request VALUES (?,?,?,?,?,?,?,?)",
                            (f"R-{eid.upper()}", "PENDING_APPROVAL", ev.details.get("reason", ""),
                             json.dumps(ev.details, default=str), now, None, None, ""))

    def record_drift_window(self, rec: Dict[str, Any], config_id: str) -> None:
        with connect() as con:
            con.execute("INSERT INTO drift_window VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                        (str(uuid.uuid4())[:8], rec["n"], rec["psi_mean"], rec["psi_threshold"],
                         rec["ks_rejections"], rec["ks_min_p"], rec["chi2_p"], int(rec["flagged"]),
                         rec["state"], "; ".join(rec["reasons"]), config_id, utcnow()))


def record_config_change(config_id: str, payload: Dict[str, Any]) -> None:
    with connect() as con:
        con.execute("INSERT INTO config_event VALUES (?,?,?,?)",
                    (str(uuid.uuid4())[:8], config_id, json.dumps(payload, default=str), utcnow()))


def list_retrain_requests(limit: int = 50) -> List[Dict]:
    with connect() as con:
        rows = con.execute("SELECT * FROM retrain_request ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]


def decide_retrain_request(request_id: str, approve: bool, who: str = "operator", note: str = "") -> Optional[Dict]:
    """Record a human decision. Approval is recorded only: no code path starts training (NFR-S4)."""
    with connect() as con:
        row = con.execute("SELECT * FROM retrain_request WHERE request_id=?", (request_id,)).fetchone()
        if not row:
            return None
        con.execute("UPDATE retrain_request SET status=?, decided_at=?, decided_by=?, note=? WHERE request_id=?",
                    ("APPROVED_RECORDED" if approve else "REJECTED", utcnow(), who, note, request_id))
        row = con.execute("SELECT * FROM retrain_request WHERE request_id=?", (request_id,)).fetchone()
    return dict(row)


def list_system_events(limit: int = 100) -> List[Dict]:
    with connect() as con:
        rows = con.execute("SELECT * FROM system_event ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]


def list_drift_windows(limit: int = 200) -> List[Dict]:
    with connect() as con:
        rows = con.execute("SELECT * FROM drift_window ORDER BY created_at DESC, rowid DESC LIMIT ?",
                           (limit,)).fetchall()
    return [dict(r) for r in rows][::-1]


def reset_runtime_tables() -> None:
    """Clear live traffic tables (used by the demo reset button and tests)."""
    with connect() as con:
        for t in ("prediction", "monitoring_event", "alert", "system_event", "retrain_request", "drift_window"):
            con.execute(f"DELETE FROM {t}")
