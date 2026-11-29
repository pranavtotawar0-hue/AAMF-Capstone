import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional

from aamf.config import SAMPLE_DIR

WEB = ROOT / "web"
from aamf.db import (
    decide_retrain_request,
    get_thresholds,
    init_db,
    list_alerts,
    list_drift_windows,
    list_retrain_requests,
    list_system_events,
    record_config_change,
    reset_runtime_tables,
    list_predictions,
    summary,
    update_alert,
    update_thresholds,
)
from aamf.runtime import (
    ATTACKS,
    DRIFTS,
    analyze_bytes,
    compare_bytes,
    load_runtime,
    pipeline,
    probe_accuracy,
    simulate_attack,
    simulate_drift,
    simulate_fgsm,
    stream,
)
from aamf.model import ModelLoadError
from aamf.pipeline import ArtifactsMissing

MAX_UPLOAD = 5 * 1024 * 1024


@asynccontextmanager
async def lifespan(_app):
    init_db()
    load_runtime()
    yield


app = FastAPI(title="AAMF API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8501", "http://localhost:8501", "http://127.0.0.1:8000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


async def _read(file: UploadFile) -> bytes:
    data = await file.read()
    if not data:
        raise HTTPException(400, "empty file")
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "file too large (5 MB max)")
    return data


def _safe(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except (ModelLoadError, ArtifactsMissing) as e:
        raise HTTPException(503, str(e))


@app.get("/health")
def health():
    return {"ok": True, "service": "AAMF"}


@app.api_route("/", methods=["GET", "HEAD"])
def site():
    return FileResponse(
        WEB / "index.html",
        media_type="text/html; charset=utf-8",
        headers={"Cache-Control": "no-store, max-age=0"},
    )


@app.get("/samples/{name}")
def sample_file(name: str):
    path = SAMPLE_DIR / name
    if not path.exists() or path.suffix.lower() != ".png":
        raise HTTPException(404, "sample not found")
    return FileResponse(path, media_type="image/png")


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await _read(file)
    return _safe(analyze_bytes, data, image_name=file.filename or "upload")


def _check_attack(attack: str, eps: float):
    if attack not in ATTACKS:
        raise HTTPException(400, f"attack must be one of {ATTACKS}")
    if not 0 <= eps <= 32 / 255:
        raise HTTPException(400, "eps must be in [0, 32/255]")


@app.post("/simulate/fgsm")
async def sim_fgsm(file: UploadFile = File(...), eps: float = 8 / 255):
    _check_attack("fgsm", eps)
    data = await _read(file)
    return _safe(simulate_fgsm, data, image_name=file.filename or "upload", eps=eps)


@app.post("/simulate/attack")
async def sim_attack(file: UploadFile = File(...), attack: str = "pgd", eps: float = 8 / 255):
    _check_attack(attack, eps)
    data = await _read(file)
    return _safe(simulate_attack, data, attack, eps, file.filename or "upload")


@app.post("/simulate/drift")
async def sim_drift(file: UploadFile = File(...), strength: float = 0.7, kind: str = "colour", severity: int = 3):
    if kind not in DRIFTS or not 1 <= severity <= 5 or not 0 <= strength <= 2:
        raise HTTPException(400, f"kind in {DRIFTS}, severity 1-5, strength 0-2")
    data = await _read(file)
    return _safe(simulate_drift, data, image_name=file.filename or "upload", strength=strength, kind=kind,
                 severity=severity)


def _sample_path(name: str):
    path = (SAMPLE_DIR / name).resolve()
    if path.parent != SAMPLE_DIR.resolve() or path.suffix.lower() != ".png" or not path.exists():
        raise HTTPException(404, f"sample {name} not found")
    return path


@app.post("/predict/sample/{name}")
def predict_sample(name: str, mode: str = "clean", eps: float = 8 / 255):
    data = _sample_path(name).read_bytes()
    if mode in ATTACKS:
        _check_attack(mode, eps)
        return _safe(simulate_attack, data, mode, eps, name)
    if mode == "drift":
        return _safe(simulate_drift, data, image_name=name)
    return _safe(analyze_bytes, data, image_name=name)


@app.get("/samples")
def samples():
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    return {"files": sorted(p.name for p in SAMPLE_DIR.glob("*.png"))}


@app.post("/compare/sample/{name}")
def compare_sample(name: str, attack: str = "pgd", eps: float = 8 / 255):
    _check_attack(attack, eps)
    return _safe(compare_bytes, _sample_path(name).read_bytes(), name=name, attack=attack, eps=eps)


@app.get("/probe")
def probe():
    return probe_accuracy()


@app.post("/demo")
def demo(name: str = "automobile_1.png"):
    path = SAMPLE_DIR / name
    if not path.exists():
        path = next(SAMPLE_DIR.glob("*.png"), None)
        if path is None:
            raise HTTPException(404, "no samples")
        name = path.name
    return compare_bytes(path.read_bytes(), name=name)


@app.get("/metrics/summary")
def metrics(window: int = 200):
    return summary(window=window)


@app.get("/predictions")
def predictions(limit: int = 200):
    return {"items": list_predictions(limit=limit)}


@app.get("/alerts")
def alerts(limit: int = 100):
    return {"items": list_alerts(limit=limit)}


class AlertAction(BaseModel):
    note: Optional[str] = ""


@app.post("/alerts/{alert_id}/ack")
def ack(alert_id: str, body: AlertAction = AlertAction()):
    row = update_alert(alert_id, "ack", body.note or "")
    if not row:
        raise HTTPException(404, "alert not found")
    return row


@app.post("/alerts/{alert_id}/resolve")
def resolve(alert_id: str, body: AlertAction = AlertAction()):
    row = update_alert(alert_id, "resolve", body.note or "resolved")
    if not row:
        raise HTTPException(404, "alert not found")
    return row


@app.post("/alerts/{alert_id}/escalate")
def escalate(alert_id: str, body: AlertAction = AlertAction()):
    row = update_alert(alert_id, "escalate", body.note or "Flagged for controlled retrain")
    if not row:
        raise HTTPException(404, "alert not found")
    return row


@app.get("/config")
def cfg_get():
    """Legacy threshold row plus the live, calibrated monitor configuration."""
    p = pipeline()
    return {**get_thresholds(), "live": {**p.cfg.to_dict(), "config_id": p.cfg.config_id,
                                         "thresholds": p.th.__dict__}}


class ThresholdIn(BaseModel):
    psi_warn: Optional[float] = None
    psi_crit: Optional[float] = None
    adv_th: Optional[float] = None
    min_conf: Optional[float] = None
    window_size: Optional[int] = None
    unacked_escalate_min: Optional[int] = None


@app.put("/config")
def cfg_put(body: ThresholdIn):
    payload = {k: v for k, v in body.model_dump().items() if v is not None}
    payload.pop("adv_th", None)  # detector thresholds come from clean calibration, not operators
    row = update_thresholds(payload)
    live = {}
    if "window_size" in payload:
        live["window_size"] = int(payload["window_size"])
    for k in ("psi_warn", "psi_crit", "min_conf"):
        if k in payload:
            live[k] = float(payload[k])
    if live:
        try:
            p = load_runtime(**live)
        except ValueError as e:
            raise HTTPException(400, str(e))
        record_config_change(p.cfg.config_id, {"event": "operator_update", **payload})
    return row


@app.get("/models")
def models():
    s = summary(50)
    return {"live": s.get("model"), "items": [s.get("model")], "control": pipeline().control.info(),
            "primary_unchanged": pipeline().control.verify_primary_unchanged()}


@app.get("/events")
def events(limit: int = 100):
    return {"items": list_system_events(limit)}


@app.get("/drift/windows")
def drift_windows(limit: int = 200):
    p = pipeline()
    return {"items": list_drift_windows(limit), "state": p.drift.state, "fill": p.drift.fill(),
            "window_size": p.drift.w}


@app.get("/retrain")
def retrain_list():
    return {"items": list_retrain_requests(), "note": "approval is recorded only; no code path starts training"}


class RetrainDecision(BaseModel):
    approve: bool
    note: Optional[str] = ""


@app.post("/retrain/{request_id}")
def retrain_decide(request_id: str, body: RetrainDecision):
    row = decide_retrain_request(request_id, body.approve, "operator", body.note or "")
    if not row:
        raise HTTPException(404, "request not found")
    return row


class StreamIn(BaseModel):
    kind: str = "clean"
    n: int = 64
    attack: str = "pgd"
    eps: float = 8 / 255
    drift_kind: str = "colour"
    severity: int = 3
    strength: float = 0.7
    adv_fraction: float = 0.1
    seed: int = 0


@app.post("/simulate/stream")
def sim_stream(body: StreamIn):
    _check_attack(body.attack, body.eps)
    if body.drift_kind not in DRIFTS:
        raise HTTPException(400, f"drift_kind must be one of {DRIFTS}")
    return _safe(stream, **body.model_dump())


@app.post("/reset")
def reset():
    """Clear live traffic tables and restart the monitor state (demo helper)."""
    reset_runtime_tables()
    load_runtime()
    return {"ok": True}


app.mount("/assets", StaticFiles(directory=str(WEB / "assets")), name="assets")
