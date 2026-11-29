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


@st.cache_resource(show_spinner=False)
def _start_dataset_fetch():
    """Fetch CIFAR-10 in the background so the app is usable immediately.

    Until the download finishes (or if it fails) the stream simulator uses the
    20 bundled sample images; nothing else depends on the dataset.
    """
    import threading

    if (ROOT / "data" / "cifar10" / "cifar-10-batches-bin" / "test_batch.bin").exists():
        return None
    t = threading.Thread(target=subprocess.call, daemon=True,
                         args=([sys.executable, str(ROOT / "scripts" / "fetch_cifar10.py")],), kwargs={"cwd": ROOT})
    t.start()
    return t


_start_dataset_fetch()
runpy.run_path(str(ROOT / "dashboard" / "app.py"), run_name="__main__")
