#!/usr/bin/env python3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import io
import requests
import streamlit as st
from PIL import Image

from aamf.config import API_INTERNAL, CIFAR_CLASSES, SAMPLE_DIR

API = API_INTERNAL
st.set_page_config(page_title="AAMF Monitor", page_icon="🛡️", layout="wide")

st.markdown(
    """
    <style>
      .stApp { background: #f4f6f7; }
      [data-testid="stHeader"] { background: #1B4F72; }
      .aamf-hero {
        background: #1B4F72; color: #fff; padding: 14px 22px;
        border-radius: 0 0 10px 10px; margin: -1rem -1rem 1rem -1rem;
      }
      .aamf-hero h1 { font-size: 1.45rem; margin: 0; letter-spacing: .04em; }
      .aamf-hero p { margin: 4px 0 0 0; opacity: .85; font-size: .9rem; }
      div[data-testid="stMetric"] {
        background: #fff; border: 1px solid #d6dbdf; border-radius: 10px;
        padding: 10px 12px;
      }
      .badge-ok { background:#d5f5e3; color:#196F3D; padding:4px 10px; border-radius:8px; }
      .badge-warn { background:#fdebd0; color:#b9770e; padding:4px 10px; border-radius:8px; }
      .badge-bad { background:#fadbd8; color:#922b21; padding:4px 10px; border-radius:8px; }
    </style>
    <div class="aamf-hero">
      <h1>AAMF &nbsp; Adversarial-Aware Monitoring Framework</h1>
      <p>CPG 340 &nbsp;|&nbsp; CIFAR-10 CNN &nbsp;|&nbsp; live model v0.9</p>
    </div>
    """,
    unsafe_allow_html=True,
)


def api_get(path, **params):
    r = requests.get(f"{API}{path}", params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def api_post(path, **kwargs):
    r = requests.post(f"{API}{path}", timeout=60, **kwargs)
    r.raise_for_status()
    return r.json()


def api_put(path, json):
    r = requests.put(f"{API}{path}", json=json, timeout=30)
    r.raise_for_status()
    return r.json()


def badge(decision: str) -> str:
    if decision in ("NORMAL", "RESOLVED"):
        cls = "badge-ok"
    elif decision in ("DRIFT", "LOW_CONF", "WARN", "NEW", "ACKNOWLEDGED"):
        cls = "badge-warn"
    else:
        cls = "badge-bad"
    return f'<span class="{cls}"><b>{decision}</b></span>'


NAV = ["Overview", "Live Inference", "Drift Analysis", "Alerts", "Settings"]
page = st.sidebar.radio("Navigate", NAV, index=0)
st.sidebar.caption("Operator console  ·  role: OP")
st.sidebar.markdown("Detectors: PSI / KS · Mahalanobis · squeeze · entropy")

try:
    health = api_get("/health")
    st.sidebar.success("API connected")
except Exception as e:
    st.sidebar.error(f"API offline: {e}")
    st.stop()


def page_overview():
    s = api_get("/metrics/summary", window=200)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Requests (window)", s["n"])
    c2.metric("Mean confidence", f"{s['mean_confidence']:.2f}")
    c3.metric("Latest PSI", f"{s['latest_psi']:.2f}")
    c4.metric("Adversarial rate", f"{100*s['adv_rate']:.1f}%")
    c5.metric("Open alerts", s["open_alerts"])

    left, right = st.columns((1.4, 1))
    with left:
        st.subheader("Confidence trend")
        if s["series_confidence"]:
            st.line_chart(
                {"confidence": s["series_confidence"], "psi": s["series_psi"]},
                height=280,
            )
        else:
            st.info("No traffic yet. Run Live Inference or seed the demo.")
    with right:
        st.subheader("Decision mix")
        mix = s.get("mix") or {}
        st.bar_chart(mix, height=280)

    st.subheader("Recent predictions")
    preds = api_get("/predictions", limit=15)["items"]
    if preds:
        import pandas as pd

        df = pd.DataFrame(preds)
        keep = [
            "pred_id",
            "created_at",
            "image_name",
            "class_name",
            "confidence",
            "decision",
            "severity",
            "psi",
            "adv_score",
        ]
        st.dataframe(df[[c for c in keep if c in df.columns]], use_container_width=True, hide_index=True)
    else:
        st.write("No predictions logged.")


def _file_bytes(uploaded, sample_name):
    if uploaded is not None:
        return uploaded.getvalue(), uploaded.name
    if sample_name:
        p = SAMPLE_DIR / sample_name
        return p.read_bytes(), sample_name
    return None, None


def page_inference():
    st.subheader("Submit image")
    samples = api_get("/samples").get("files") or []
    col_l, col_r = st.columns((1, 1.15))
    with col_l:
        uploaded = st.file_uploader("PNG / JPG  ·  auto-resized to 32×32", type=["png", "jpg", "jpeg"])
        sample = st.selectbox("Or pick a built-in CIFAR-10 sample", [""] + samples)
        mode = st.radio("Mode", ["clean", "fgsm", "drift"], horizontal=True)
        run = st.button("Run inference", type="primary", use_container_width=True)
        data, name = _file_bytes(uploaded, sample)
        if data:
            st.image(Image.open(io.BytesIO(data)).resize((192, 192)), caption="Input (display size)")
    with col_r:
        if run:
            if not data:
                st.warning("Upload an image or choose a sample.")
                return
            files = {"file": (name, data, "image/png")}
            if mode == "fgsm":
                result = api_post("/simulate/fgsm", files=files)
            elif mode == "drift":
                result = api_post("/simulate/drift", files=files)
            else:
                result = api_post("/predict", files=files)
            st.session_state["last_result"] = result
        result = st.session_state.get("last_result")
        if not result:
            recent = api_get("/predictions", limit=1).get("items") or []
            if recent:
                result = recent[0]
                # reconstruct a minimal probs placeholder if missing
                result.setdefault("probs", {})
                result.setdefault("status", result.get("decision"))
            else:
                st.info("Run a prediction to see class, confidence and detector scores.")
                return
        st.markdown(badge(result["decision"]) + f"&nbsp; {result.get('status','')}", unsafe_allow_html=True)
        if result.get("quarantined"):
            st.error("Sample quarantined. Class label withheld (UNRELIABLE).")
            st.write(f"Hidden class (audit only): `{result.get('hidden_class')}`")
        else:
            st.markdown(f"### {result.get('class_name')}")
            c1, c2, c3 = st.columns(3)
            c1.metric("Confidence", f"{(result.get('confidence') or 0):.2f}")
            c2.metric("Entropy", f"{result.get('entropy'):.2f}")
            c3.metric("Latency", f"{result.get('latency_ms'):.0f} ms")
        st.caption(result.get("reason", ""))
        st.write("**Class probabilities**")
        st.bar_chart(result.get("probs") or {})
        st.write("**Detector scores**")
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("PSI", f"{result.get('psi'):.3f}")
        d2.metric("KS p-value", f"{result.get('ks_p'):.3f}")
        d3.metric("Adv. score", f"{result.get('adv_score'):.3f}")
        d4.metric("Squeeze Δ", f"{result.get('squeeze_delta'):.3f}")
        if result.get("alert_id"):
            st.warning(f"Alert opened: {result['alert_id']}")


def page_drift():
    st.subheader("Drift analysis")
    s = api_get("/metrics/summary", window=200)
    cfg = api_get("/config")
    a, b, c = st.columns(3)
    a.metric("Latest PSI", f"{s['latest_psi']:.3f}")
    b.metric("Mean PSI (window)", f"{s['mean_psi']:.3f}")
    c.metric("Policy", f"warn {cfg['psi_warn']:.2f}  ·  crit {cfg['psi_crit']:.2f}")
    st.line_chart({"PSI": s["series_psi"]}, height=280)
    st.caption("Bands: PSI < 0.10 stable · 0.10–0.25 moderate (WARN) · ≥ 0.25 severe (HIGH).")
    if s["latest_psi"] >= cfg["psi_crit"]:
        st.error("Severe drift. Serving continues with a warning and the retrain flag should be raised.")
    elif s["latest_psi"] >= cfg["psi_warn"]:
        st.warning("Moderate drift. Predictions are served with a warning; retrain is not forced.")
    else:
        st.success("Distribution is inside the stable band relative to the CIFAR-10 baseline.")
    st.write("To demonstrate a shift, open **Live Inference**, pick a sample, choose mode **drift**, and run several times.")


def page_alerts():
    st.subheader("Alert centre")
    items = api_get("/alerts")["items"]
    if not items:
        st.info("No alerts yet.")
        return
    import pandas as pd

    df = pd.DataFrame(items)
    show = [c for c in ["alert_id", "created_at", "decision", "severity", "status", "reason", "psi", "adv_score"] if c in df.columns]
    st.dataframe(df[show], use_container_width=True, hide_index=True)
    ids = df["alert_id"].tolist()
    chosen = st.selectbox("Open incident", ids)
    row = df[df.alert_id == chosen].iloc[0].to_dict()
    st.markdown(f"### Incident {row['alert_id']}  " + badge(str(row.get("status"))), unsafe_allow_html=True)
    st.write(f"Type: **{row.get('decision')}**  ·  Severity: **{row.get('severity')}**")
    st.write(row.get("reason") or "")
    note = st.text_input("Operator note")
    b1, b2, b3 = st.columns(3)
    if b1.button("Acknowledge", use_container_width=True):
        api_post(f"/alerts/{chosen}/ack", json={"note": note})
        st.rerun()
    if b2.button("Resolve", use_container_width=True):
        api_post(f"/alerts/{chosen}/resolve", json={"note": note or "resolved"})
        st.rerun()
    if b3.button("Escalate / flag retrain", use_container_width=True):
        api_post(f"/alerts/{chosen}/escalate", json={"note": note or "Flagged for controlled retrain"})
        st.rerun()


def page_settings():
    st.subheader("Detection thresholds")
    cfg = api_get("/config")
    c1, c2 = st.columns(2)
    with c1:
        psi_warn = st.slider("PSI warn", 0.01, 0.40, float(cfg["psi_warn"]), 0.01)
        psi_crit = st.slider("PSI critical", 0.05, 0.80, float(cfg["psi_crit"]), 0.01)
        adv_th = st.slider("Adversarial score", 0.20, 0.95, float(cfg["adv_th"]), 0.01)
    with c2:
        min_conf = st.slider("Min confidence", 0.10, 0.90, float(cfg["min_conf"]), 0.01)
        window_size = st.slider("Window size (samples)", 16, 256, int(cfg["window_size"]), 8)
        esc = st.slider("Unacked escalate (min)", 5, 60, int(cfg["unacked_escalate_min"]), 1)
    if st.button("Save policy", type="primary"):
        api_put(
            "/config",
            {
                "psi_warn": psi_warn,
                "psi_crit": psi_crit,
                "adv_th": adv_th,
                "min_conf": min_conf,
                "window_size": window_size,
                "unacked_escalate_min": esc,
            },
        )
        st.success("Policy saved. New requests use the updated thresholds.")
    st.subheader("Model registry")
    live = api_get("/models").get("live") or {}
    st.json(live)
    st.caption("Roles: Admin deploys models · Operator ACK alerts and edits thresholds · Viewer is read-only.")


{"Overview": page_overview, "Live Inference": page_inference, "Drift Analysis": page_drift, "Alerts": page_alerts, "Settings": page_settings}[
    page
]()
