import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import aamf.config as C  # noqa: E402


@pytest.fixture(autouse=True)
def tmp_db(tmp_path, monkeypatch):
    """Every test gets its own SQLite file; the shipped data/aamf.db is never touched."""
    monkeypatch.setattr(C, "DB_PATH", tmp_path / "test.db")
    yield tmp_path / "test.db"


@pytest.fixture(scope="session")
def pipe_factory():
    from aamf.pipeline import Artifacts, MonitoringPipeline
    from aamf.control import ModelControl

    art = Artifacts.load()
    ctl = ModelControl()

    def make(sink=None, **cfg):
        return MonitoringPipeline(C.load_config(**cfg), control=ctl, artifacts=art, sink=sink)

    return make


def sample_pix(name="cat_1.png"):
    from aamf.preprocess import to_pixels

    return to_pixels((C.SAMPLE_DIR / name).read_bytes())


def cifar_available():
    return (C.CIFAR_DIR / "test_batch.bin").exists()
