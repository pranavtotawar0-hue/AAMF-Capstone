#!/usr/bin/env python3
"""Drive the RUNNING dashboard in a real Chrome browser and record evidence.

Prerequisites: API on :8000 and Streamlit on :8501 (see README "Run").
    python qa/ui_walkthrough.py [--url http://localhost:8501] [--out docs/screenshots]

Steps: reset -> clean image -> PGD image (expect HIGH + fallback) -> side-by-side compare ->
clean stream -> drift stream (expect SUSTAINED + retrain request) -> mixed stream (expect attacks
withheld) -> Overview KPIs compared with /metrics/summary -> Drift page -> Alerts (approve the
retrain request) -> Settings -> Experiments.  Any Streamlit exception box or browser console error
fails the run.  Writes qa/ui_walkthrough_result.json.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import requests
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8501")
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    ap.add_argument("--out", default=str(ROOT / "docs" / "screenshots"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log, errors = [], []
    requests.post(f"{a.api}/reset", timeout=60).raise_for_status()

    with sync_playwright() as p:
        b = p.chromium.launch(channel="chrome", headless=True)
        pg = b.new_page(viewport={"width": 1500, "height": 1000})
        pg.on("console", lambda m: errors.append(f"console {m.type}: {m.text}") if m.type == "error" else None)

        def wait_idle(extra=0.5):
            pg.wait_for_timeout(300)
            pg.wait_for_function("() => !document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=600000)
            pg.wait_for_timeout(int(extra * 1000))

        def check_exceptions(step):
            n = pg.locator('[data-testid="stException"]').count()
            if n:
                errors.append(f"{step}: {pg.locator('[data-testid=stException]').first.inner_text()[:300]}")

        def shot(name, step):
            check_exceptions(step)
            pg.screenshot(path=str(out / f"{name}.png"), full_page=True)
            log.append({"step": step, "screenshot": f"{name}.png"})

        def nav(page_name):
            pg.locator('[data-testid="stSidebar"]').get_by_text(page_name, exact=True).click()
            wait_idle(1)

        def metric(label):
            m = pg.locator('[data-testid="stMetric"]').filter(has_text=label).first
            return m.locator('[data-testid="stMetricValue"]').inner_text()

        pg.goto(a.url)
        pg.wait_for_selector("text=API connected", timeout=120000)
        wait_idle(1)
        shot("01_overview_empty", "dashboard loads and connects to API")

        # --- single images
        nav("Live Inference")
        pg.get_by_role("button", name="Run through the monitor").click()
        wait_idle(1)
        clean = {"served": metric("Served to client"), "primary": metric("Primary model says")}
        shot("02_clean_dog", "clean dog_1.png")
        pg.get_by_text("pgd", exact=True).click()
        wait_idle()
        pg.get_by_role("button", name="Run through the monitor").click()
        wait_idle(1)
        body = pg.inner_text("body")
        pgd = {"served": metric("Served to client"), "primary": metric("Primary model says"),
               "severity_shown": re.findall(r"\b(NORMAL|LOW|MEDIUM|HIGH)\b", body)[:1]}
        shot("03_pgd_dog_withheld", "PGD eps=8 on dog_1.png")
        pg.get_by_text("Compare clean / attack / drift side by side").click()
        wait_idle()
        pg.get_by_role("button", name="Run through the monitor").click()
        wait_idle(2)
        shot("04_compare", "clean / attack / drift side by side")
        log.append({"clean": clean, "pgd": pgd})

        # --- streams through the simulation console
        def stream(kind, n):
            nav("Simulation Console")
            box = pg.locator('[data-testid="stSelectbox"]').first
            box.click()
            pg.get_by_role("option", name=kind, exact=True).click()
            wait_idle()
            num = pg.locator('[data-testid="stNumberInput"] input').first
            num.fill(str(n))
            num.press("Enter")
            wait_idle()
            pg.get_by_role("button", name="Run stream").click()
            wait_idle(2)
            res = {k: metric(k) for k in ["Adversarial inputs", "…flagged MEDIUM/HIGH", "Non-adversarial flagged",
                                          "Served accuracy", "Drift state"]}
            return res

        log.append({"stream_clean_256": stream("clean", 256)})
        shot("05_stream_clean", "clean stream 256")
        log.append({"stream_drift_384": stream("drift", 384)})
        shot("06_stream_drift", "colour-drift stream 384")
        log.append({"stream_mixed_256": stream("mixed", 256)})
        shot("07_stream_mixed", "drift + 10% PGD stream 256")

        # --- overview consistency vs API
        nav("Overview")
        wait_idle(1)
        api = requests.get(f"{a.api}/metrics/summary", params={"window": 500}, timeout=60).json()
        ui = {k: metric(k) for k in ["Inferences (window / total)", "Suspicious (MEDIUM+HIGH)",
                                     "Withheld → fallback / abstain", "Drift state", "Open alerts · pending retrain"]}
        sc = api["severity_counts"]
        consistent = (ui["Inferences (window / total)"] == f"{api['n']} / {api['total_predictions']}"
                      and ui["Suspicious (MEDIUM+HIGH)"] == str(sc["MEDIUM"] + sc["HIGH"])
                      and ui["Withheld → fallback / abstain"] == f"{api['fallback_served']} / {api['abstained']}"
                      and ui["Open alerts · pending retrain"] == f"{api['open_alerts']} · {api['pending_retrain_requests']}")
        log.append({"overview_ui": ui, "api_severity_counts": sc, "overview_consistent_with_api": consistent})
        if not consistent:
            errors.append(f"overview mismatch ui={ui} api={api['severity_counts']}")
        shot("08_overview_after_traffic", "overview after traffic")

        nav("Drift")
        shot("09_drift", "drift windows")
        nav("Alerts & Response")
        shot("10_alerts", "alerts")
        pg.get_by_role("tab", name="Retraining requests").click()
        wait_idle()
        approve = pg.get_by_role("button", name="Approve (record only)")
        if approve.count():
            approve.first.click()
            wait_idle(1)
        shot("11_retrain_queue", "retraining request approved (recorded only)")
        rr = requests.get(f"{a.api}/retrain", timeout=60).json()["items"]
        log.append({"retrain_requests": [(r["request_id"], r["status"]) for r in rr]})
        pg.get_by_role("tab", name="System events").click()
        wait_idle()
        shot("12_events", "system events")
        nav("Settings")
        shot("13_settings", "settings")
        nav("Experiments")
        shot("14_experiments", "experiments page")
        b.close()

    res = {"ok": not errors, "errors": errors, "log": log, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    (ROOT / "qa" / "ui_walkthrough_result.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
