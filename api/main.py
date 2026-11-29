import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional

from aamf.config import SAMPLE_DIR

WEB = ROOT / "web"
from aamf.db import (
    get_thresholds,
    init_db,
    list_alerts,
    list_predictions,
    summary,
    update_alert,
    update_thresholds,
)
from aamf.runtime import (
    analyze_bytes,
    analyze_path,
    compare_bytes,
    load_runtime,
    probe_accuracy,
    simulate_drift,
    simulate_fgsm,
)

app = FastAPI(title="AAMF API", version="0.9.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _startup():
    init_db()
    load_runtime()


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
    data = await file.read()
    if not data:
        raise HTTPException(400, "empty file")
    return analyze_bytes(data, image_name=file.filename or "upload")


@app.post("/simulate/fgsm")
async def sim_fgsm(file: UploadFile = File(...), eps: float = 0.04):
    data = await file.read()
    return simulate_fgsm(data, image_name=file.filename or "upload", eps=eps)


@app.post("/simulate/drift")
async def sim_drift(file: UploadFile = File(...), strength: float = 0.7):
    data = await file.read()
    return simulate_drift(data, image_name=file.filename or "upload", strength=strength)


@app.post("/predict/sample/{name}")
def predict_sample(name: str, mode: str = "clean"):
    path = SAMPLE_DIR / name
    if not path.exists():
        raise HTTPException(404, f"sample {name} not found")
    data = path.read_bytes()
    if mode == "fgsm":
        return simulate_fgsm(data, image_name=name)
    if mode == "drift":
        return simulate_drift(data, image_name=name)
    return analyze_bytes(data, image_name=name)


@app.get("/samples")
def samples():
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    return {"files": sorted(p.name for p in SAMPLE_DIR.glob("*.png"))}


@app.post("/compare/sample/{name}")
def compare_sample(name: str):
    path = SAMPLE_DIR / name
    if not path.exists():
        raise HTTPException(404, f"sample {name} not found")
    return compare_bytes(path.read_bytes(), name=name)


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
    return get_thresholds()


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
    return update_thresholds(payload)


@app.get("/models")
def models():
    s = summary(50)
    return {"live": s.get("model"), "items": [s.get("model")]}


app.mount("/assets", StaticFiles(directory=str(WEB / "assets")), name="assets")
