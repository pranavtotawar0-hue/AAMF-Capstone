from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
SAMPLE_DIR = DATA_DIR / "samples"
QUARANTINE_DIR = DATA_DIR / "quarantine"
DB_PATH = DATA_DIR / "aamf.db"
CKPT_PATH = MODEL_DIR / "cifar10_cnn.pt"
BASELINE_PATH = MODEL_DIR / "baseline.npz"

CIFAR_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)

DEFAULT_THRESHOLDS = {
    "psi_warn": 0.10,
    "psi_crit": 0.25,
    "adv_th": 0.80,
    "min_conf": 0.50,
    "window_size": 16,
    "unacked_escalate_min": 15,
}

API_HOST = "0.0.0.0"
API_PORT = 8000
# Server-side only. Streamlit talks to FastAPI inside the sandbox.
API_INTERNAL = "http://127.0.0.1:8000"
