#!/usr/bin/env python3
"""AAMF operator console (Streamlit).  Reads only from the FastAPI service and
the stored result files — no figure on any page is written into this code.

Run:  streamlit run dashboard/app.py   (with the API on 127.0.0.1:8000)
"""
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import requests  # noqa: E402
import streamlit as st  # noqa: E402
from PIL import Image  # noqa: E402

from aamf.config import API_INTERNAL, FINAL_RESULTS_DIR, SAMPLE_DIR  # noqa: E402

API = API_INTERNAL
st.set_page_config(page_title="AAMF Monitor", page_icon="🛡️", layout="wide")
SEV_COLOR = {"NORMAL": "#196F3D", "LOW": "#b9770e", "MEDIUM": "#ca6f1e", "HIGH": "#922b21"}

st.markdown(
    """
    <style>
      .stApp { background: #f4f6f7; }
      .aamf-hero { background: #1B4F72; color: #fff; padding: 12px 20px; border-radius: 0 0 10px 10px;
                   margin: -1rem -1rem 1rem -1rem; }
      .aamf-hero h1 { font-size: 1.35rem; margin: 0; letter-spacing: .04em; }
      .aamf-hero p { margin: 2px 0 0 0; opacity: .85; font-size: .85rem; }
      div[data-testid="stMetric"] { background: #fff; border: 1px solid #d6dbdf; border-radius: 10px; padding: 8px 12px; }
      .sev { padding: 3px 10px; border-radius: 8px; color: #fff; font-weight: 600; }
    </style>
    <div class="aamf-hero"><h1>AAMF — Adversarial-Aware Monitoring Framework</h1>
    <p>CPG 340 · TIET · CIFAR-10 ResNet-20 · detection thresholds calibrated on clean data only</p></div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading model, detectors and calibration…")
def _inprocess_client():
    """AAMF_API=inprocess: run the same FastAPI app inside this process (single-container hosting)."""
    from fastapi.testclient import TestClient

    from api.main import app

    client = TestClient(app)
    client.__enter__()  # runs the API lifespan: init DB, load models and calibration
    return client


def _http():
    return _inprocess_client() if API == "inprocess" else requests


def _url(path):
    return path if API == "inprocess" else f"{API}{path}"


def api_get(path, **params):
    r = _http().get(_url(path), params=params, timeout=60)
    r.raise_for_status()
    return r.json()


def api_post(path, timeout=300, **kw):
    r = _http().post(_url(path), timeout=timeout, **kw)
    if r.status_code >= 400:
        raise RuntimeError(f"{r.status_code}: {r.text[:300]}")
    return r.json()


def api_put(path, json):
    r = _http().put(_url(path), json=json, timeout=60)
    r.raise_for_status()
    return r.json()


def sev_badge(sev):
    return f'<span class="sev" style="background:{SEV_COLOR.get(sev, "#555")}">{sev}</span>'


NAV = ["Overview", "Live Inference", "Simulation Console", "Drift", "Alerts & Response", "Experiments", "Settings"]
page = st.sidebar.radio("Navigate", NAV)
try:
    api_get("/health")
    cfg = api_get("/config")["live"]
    st.sidebar.success("API connected")
    st.sidebar.caption(f"config `{cfg['config_id']}` · indicators {', '.join(cfg['indicators'])} · "
                       f"fusion {cfg['fusion_rule']} · window {cfg['window_size']}")
except Exception as e:
    st.sidebar.error(f"API offline: {e}")
    st.info("Start the API first (`python -m uvicorn api.main:app --port 8000`) or run with AAMF_API=inprocess.")
    st.stop()
confirm_reset = st.sidebar.checkbox("Enable reset")
if st.sidebar.button("Reset live data", disabled=not confirm_reset):
    api_post("/reset")
    st.sidebar.info("Live tables cleared.")


# ----------------------------------------------------------------- overview
def page_overview():
    s = api_get("/metrics/summary", window=500)
    sc = s["severity_counts"]
    c = st.columns(3)
    c[0].metric("Inferences (window / total)", f"{s['n']} / {s['total_predictions']}")
    c[1].metric("Clean-looking (NORMAL+LOW)", sc["NORMAL"] + sc["LOW"])
    c[2].metric("Suspicious (MEDIUM+HIGH)", sc["MEDIUM"] + sc["HIGH"], f"{100 * s['suspicious_rate']:.1f}% of window",
                delta_color="off")
    c = st.columns(3)
    c[0].metric("Withheld → fallback / abstain", f"{s['fallback_served']} / {s['abstained']}")
    c[1].metric("Drift state", s["drift_state"] or "—")
    c[2].metric("Open alerts · pending retrain", f"{s['open_alerts']} · {s['pending_retrain_requests']}")
    st.caption(f"Mean end-to-end latency {s['mean_latency_ms']:.1f} ms · expected clean flag rate ≈ "
               f"{100 * cfg['target_fpr']:.0f}% (calibrated operating point)")
    left, right = st.columns((1.6, 1))
    with left:
        st.subheader("Fused anomaly score per inference")
        if s["series_fused"]:
            th = cfg["thresholds"]
            df = pd.DataFrame({"fused score": s["series_fused"], "MEDIUM threshold": th["medium"],
                               "HIGH threshold": th["high"]})
            st.line_chart(df, height=260, color=["#257de0", "#f47230", "#00b894"])
        else:
            st.info("No traffic yet — use Live Inference or the Simulation Console.")
    with right:
        st.subheader("Severity mix")
        sev_df = pd.DataFrame({"severity": list(sc), "count": list(sc.values())})
        st.bar_chart(sev_df, x="severity", y="count", sort=False, height=260)
    st.subheader("Recent predictions")
    preds = api_get("/predictions", limit=25)["items"]
    if preds:
        df = pd.DataFrame(preds)
        keep = ["created_at", "image_name", "source", "primary_class", "served_by", "class_name", "severity",
                "decision", "fused_score", "drift_state", "latency_ms"]
        st.dataframe(df[[k for k in keep if k in df.columns]], width="stretch", hide_index=True)


# ----------------------------------------------------------------- inference
def _indicator_chart(r):
    norm = {k: v for k, v in (r.get("indicators_norm") or {}).items() if v is not None}
    if norm:
        st.write("**Why: indicators, as percentile of clean traffic** (1.0 = beyond every clean calibration sample)")
        st.bar_chart(pd.Series(norm, name="clean percentile"), height=180)
    th = r.get("thresholds") or {}
    st.caption(f"fused score {r.get('fused_score', 0):.3f} · thresholds LOW {th.get('low', 0):.2f} / "
               f"MEDIUM {th.get('medium', 0):.2f} / HIGH {th.get('high', 0):.2f}")


def show_result(r, title=None):
    if title:
        st.markdown(f"#### {title}")
    st.markdown(sev_badge(r["severity"]) + f"&nbsp; **{r['decision']}** · action `{r['action']}`",
                unsafe_allow_html=True)
    a, b = st.columns(2)
    a.metric("Primary model says", r.get("primary_class") or "—", f"conf {r.get('primary_confidence', 0):.2f}",
             delta_color="off")
    served = r.get("class_name") or "abstained"
    b.metric("Served to client", served, r.get("served_by"), delta_color="off")
    st.caption(r.get("reason", "").split("; ")[0])
    if r.get("simulator"):
        st.caption(f"Simulator (ground truth, not visible to the monitor): {r['simulator']}")
    _indicator_chart(r)


def page_inference():
    samples = api_get("/samples")["files"]
    l, r = st.columns((1, 1.4))
    with l:
        up = st.file_uploader("Upload an image (PNG/JPG, resized to 32×32)", type=["png", "jpg", "jpeg"])
        sample = st.selectbox("…or a CIFAR-10 test sample", samples, index=samples.index("dog_1.png") if "dog_1.png" in samples else 0)
        mode = st.radio("Input", ["clean", "fgsm", "pgd", "deepfool", "drift"], horizontal=True)
        eps = st.select_slider("Attack budget ε (/255)", [1, 2, 4, 8, 16], value=8)
        compare = st.checkbox("Compare clean / attack / drift side by side")
        go = st.button("Run through the monitor", type="primary", width="stretch")
        data, name = (up.getvalue(), up.name) if up else ((SAMPLE_DIR / sample).read_bytes(), sample)
        st.image(Image.open(io.BytesIO(data)).resize((160, 160), Image.NEAREST), caption=name)
    with r:
        if not go:
            st.info("Pick an input and press run. Every request is logged and can raise alerts.")
            return
        try:
            if compare and not up:
                res = api_post(f"/compare/sample/{name}", params={"attack": mode if mode in ("fgsm", "pgd", "deepfool") else "pgd",
                                                                   "eps": eps / 255})
                cols = st.columns(3)
                for col, key in zip(cols, ["clean", "attack", "drift"]):
                    with col:
                        st.image(res[key]["image"], width=128)
                        show_result(res[key], key)
                return
            files = {"file": (name, data, "image/png")}
            if mode == "clean":
                res = api_post("/predict", files=files)
            elif mode == "drift":
                res = api_post("/simulate/drift", files=files)
            else:
                res = api_post("/simulate/attack", files=files, params={"attack": mode, "eps": eps / 255})
            show_result(res)
            st.write("**Class probabilities (primary)**")
            st.bar_chart(pd.Series(res["probs"]), height=180)
        except Exception as e:
            st.error(str(e))


# ----------------------------------------------------------------- simulation
def page_sim():
    st.subheader("Simulation console — push labelled traffic through the live monitor")
    c = st.columns(4)
    kind = c[0].selectbox("Traffic", ["clean", "attack", "drift", "mixed"])
    n = c[1].number_input("Samples", 16, 1000, 256, 16)
    attack = c[2].selectbox("Attack", ["pgd", "fgsm", "deepfool"])
    eps = c[3].select_slider("ε (/255)", [2, 4, 8, 16], value=8)
    c2 = st.columns(4)
    dkind = c2[0].selectbox("Drift type", ["colour", "brightness", "contrast", "gaussian_blur", "gaussian_noise", "jpeg",
                                           "pixelate", "shot_noise"])
    sev = c2[1].slider("Corruption severity", 1, 5, 3)
    strength = c2[2].slider("Colour-shift strength", 0.1, 1.2, 0.7, 0.1)
    frac = c2[3].slider("Attack fraction (mixed)", 0.0, 0.5, 0.1, 0.05)
    if st.button("Run stream", type="primary"):
        with st.spinner("streaming…"):
            try:
                res = api_post("/simulate/stream", json=dict(kind=kind, n=int(n), attack=attack, eps=eps / 255,
                                                              drift_kind=dkind, severity=sev, strength=strength,
                                                              adv_fraction=frac))
            except Exception as e:
                st.error(str(e))
                return
        m = st.columns(3)
        m[0].metric("Adversarial inputs", res["n_adversarial"])
        m[1].metric("…flagged MEDIUM/HIGH", res["adv_flagged"])
        m[2].metric("Non-adversarial flagged", res["non_adv_flagged"])
        m = st.columns(3)
        m[0].metric("Served accuracy", f"{100 * res['served_accuracy']:.1f}%")
        m[1].metric("Drift state", res["drift_state"])
        m[2].metric("System events", ", ".join(res["system_events"]) or "none")
        st.json(res, expanded=False)


# ----------------------------------------------------------------- drift
def page_drift():
    d = api_get("/drift/windows", limit=300)
    st.subheader(f"Window-level drift · state **{d['state']}** · current window {d['fill']}/{d['window_size']}")
    st.caption("Each completed window is tested against a clean held-out reference: KS per feature with "
               "Benjamini–Hochberg, chi-square on predicted classes, and PSI against its clean-window "
               "99th percentile for this window size. Suspicious inputs are excluded from drift windows.")
    if not d["items"]:
        st.info("No completed windows yet. Run a drift stream in the Simulation Console.")
        return
    df = pd.DataFrame(d["items"])
    df["window"] = range(len(df))
    st.line_chart(df.set_index("window")[["psi_mean", "psi_threshold"]], height=240)
    st.bar_chart(df.set_index("window")[["ks_rejections"]], height=160)
    st.dataframe(df[["window", "created_at", "n", "psi_mean", "psi_threshold", "ks_rejections", "chi2_p", "flagged",
                     "state", "reasons"]], width="stretch", hide_index=True)


# ----------------------------------------------------------------- alerts
def page_alerts():
    t1, t2, t3 = st.tabs(["Alerts", "Retraining requests", "System events"])
    with t1:
        items = api_get("/alerts", limit=300)["items"]
        if not items:
            st.info("No alerts.")
        else:
            df = pd.DataFrame(items)
            show = ["alert_id", "created_at", "severity", "decision", "status", "image_name", "primary_class",
                    "served_by", "class_name", "fused_score", "reason"]
            st.dataframe(df[[c for c in show if c in df.columns]], width="stretch", hide_index=True)
            chosen = st.selectbox("Open incident", df["alert_id"].tolist())
            row = df[df.alert_id == chosen].iloc[0].to_dict()
            st.markdown(sev_badge(row.get("severity")) + f" &nbsp; {row.get('status')} · {row.get('reason')}",
                        unsafe_allow_html=True)
            if row.get("indicators_json"):
                ind = json.loads(row["indicators_json"])
                st.bar_chart(pd.Series({k: v for k, v in ind["norm"].items() if v is not None}), height=160)
            note = st.text_input("Operator note")
            b = st.columns(3)
            for col, act in zip(b, ["ack", "resolve", "escalate"]):
                if col.button(act.capitalize(), width="stretch"):
                    api_post(f"/alerts/{chosen}/{act}", json={"note": note})
                    st.rerun()
    with t2:
        rr = api_get("/retrain")
        st.warning(rr["note"])
        if not rr["items"]:
            st.info("No retraining requests. They are queued only for sustained drift without an elevated attack rate.")
        for r in rr["items"]:
            st.write(f"**{r['request_id']}** · {r['status']} · {r['created_at']} — {r['reason']}")
            if r["status"] == "PENDING_APPROVAL":
                a, b = st.columns(2)
                if a.button("Approve (record only)", key="a" + r["request_id"]):
                    api_post(f"/retrain/{r['request_id']}", json={"approve": True})
                    st.rerun()
                if b.button("Reject", key="r" + r["request_id"]):
                    api_post(f"/retrain/{r['request_id']}", json={"approve": False})
                    st.rerun()
    with t3:
        ev = api_get("/events")["items"]
        st.dataframe(pd.DataFrame(ev), width="stretch", hide_index=True) if ev else st.info("No system events.")


# ----------------------------------------------------------------- experiments
def page_experiments():
    st.subheader("Experiment results (read from results/final/)")
    files = sorted(FINAL_RESULTS_DIR.glob("*.json"))
    if not files:
        st.info("Run `python experiments/run_all.py` to generate results.")
        return
    figs = sorted((FINAL_RESULTS_DIR / "figures").glob("*.png"))
    if figs:
        pick = st.selectbox("Figure", [f.name for f in figs])
        st.image(str(FINAL_RESULTS_DIR / "figures" / pick), width="stretch")
    tables = sorted(FINAL_RESULTS_DIR.glob("*.csv"))
    if tables:
        t = st.selectbox("Table", [f.name for f in tables])
        st.dataframe(pd.read_csv(FINAL_RESULTS_DIR / t), width="stretch", hide_index=True)
    f = st.selectbox("Raw result file", [p.name for p in files])
    st.json(json.loads((FINAL_RESULTS_DIR / f).read_text()), expanded=False)


# ----------------------------------------------------------------- settings
def page_settings():
    live = api_get("/config")["live"]
    st.subheader("Live monitor configuration")
    st.caption("Detection thresholds are outputs of clean-data calibration and cannot be edited here.")
    st.json({k: live[k] for k in ["config_id", "indicators", "fusion_rule", "target_fpr", "high_fpr", "low_fpr",
                                  "thresholds"]})
    c1, c2 = st.columns(2)
    ws = c1.select_slider("Drift window size", [16, 32, 64, 128, 256, 512], value=live["window_size"])
    mc = c2.slider("Min confidence (LOW annotation)", 0.1, 0.9, float(live["min_conf"]), 0.05)
    if st.button("Apply (logged as a configuration event)", type="primary"):
        api_put("/config", {"window_size": ws, "min_conf": mc})
        st.success("Applied. The monitor was reloaded with the new configuration.")
    m = api_get("/models")
    st.subheader("Models")
    st.json(m["control"])
    st.write("Primary weights unchanged since load:", "✅" if m["primary_unchanged"] else "❌")


{"Overview": page_overview, "Live Inference": page_inference, "Simulation Console": page_sim, "Drift": page_drift,
 "Alerts & Response": page_alerts, "Experiments": page_experiments, "Settings": page_settings}[page]()
