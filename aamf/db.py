import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from aamf.config import DB_PATH, DEFAULT_THRESHOLDS


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


@contextmanager
def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(DB_PATH), timeout=30)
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
                ("v0.9", "0.9.0", "models/cifar10_cnn.pt", 0.0, "LIVE", utcnow()),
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
            "SELECT * FROM prediction ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def list_alerts(limit: int = 100) -> List[Dict]:
    with connect() as con:
        rows = con.execute(
            """SELECT a.*, p.decision, p.class_name, p.confidence, p.psi, p.adv_score, p.reason
               FROM alert a LEFT JOIN prediction p ON p.pred_id = a.pred_id
               ORDER BY a.created_at DESC LIMIT ?""",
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
    with connect() as con:
        preds = con.execute(
            "SELECT * FROM prediction ORDER BY created_at DESC LIMIT ?", (window,)
        ).fetchall()
        alerts = con.execute("SELECT status, severity FROM alert a JOIN monitoring_event e ON e.event_id=a.event_id").fetchall()
        live = con.execute("SELECT * FROM model_version WHERE status='LIVE'").fetchone()
    preds = [dict(p) for p in preds]
    n = len(preds) or 1
    mix = {"NORMAL": 0, "LOW_CONF": 0, "DRIFT": 0, "ADVERSARIAL": 0}
    for p in preds:
        mix[p["decision"]] = mix.get(p["decision"], 0) + 1
    open_alerts = [dict(a) for a in alerts if dict(a)["status"] not in ("RESOLVED",)]
    latest_psi = preds[0]["psi"] if preds else 0.0
    return {
        "n": len(preds),
        "mean_confidence": float(np_mean([p["confidence"] for p in preds])),
        "mean_psi": float(np_mean([p["psi"] for p in preds])),
        "latest_psi": latest_psi,
        "adv_rate": mix.get("ADVERSARIAL", 0) / n,
        "mix": mix,
        "open_alerts": len(open_alerts),
        "alert_breakdown": _alert_break(alerts),
        "model": dict(live) if live else {},
        "series_confidence": [p["confidence"] for p in reversed(preds)][-60:],
        "series_psi": [p["psi"] for p in reversed(preds)][-60:],
        "series_time": [p["created_at"][-8:] for p in reversed(preds)][-60:],
    }


def np_mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else 0.0


def _alert_break(rows) -> Dict[str, int]:
    out = {"NEW": 0, "ACKNOWLEDGED": 0, "ESCALATED": 0, "RESOLVED": 0, "HIGH": 0, "CRITICAL": 0}
    for r in rows:
        d = dict(r)
        out[d.get("status", "")] = out.get(d.get("status", ""), 0) + 1
        if d.get("severity") in ("HIGH", "CRITICAL"):
            out[d["severity"]] = out.get(d["severity"], 0) + 1
    return out
