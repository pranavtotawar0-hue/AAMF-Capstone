"""Single-container entrypoint for hosted demos (e.g. Streamlit Community Cloud).

Runs the real dashboard with the real FastAPI app *in-process* (AAMF_API=inprocess):
same endpoints, same ResNet-20, same calibrated detectors and policy — no separate
API server needed.  On first start it tries to fetch lossless CIFAR-10 (for the
stream simulator); if that fails the simulator falls back to the 20 bundled samples.
Nothing here contains precomputed results.
"""
import os
import runpy
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("AAMF_API", "inprocess")

import streamlit as st  # noqa: E402


@st.cache_resource(show_spinner="First start: fetching CIFAR-10 test data for the simulator (≈1 min)…")
def _dataset_ready() -> bool:
    if (ROOT / "data" / "cifar10" / "cifar-10-batches-bin" / "test_batch.bin").exists():
        return True
    rc = subprocess.call([sys.executable, str(ROOT / "scripts" / "fetch_cifar10.py")], cwd=ROOT)
    return rc == 0


_dataset_ready()
runpy.run_path(str(ROOT / "dashboard" / "app.py"), run_name="__main__")
