#!/usr/bin/env python3
"""Fetch the lossless CIFAR-10 *binary* batches into data/cifar10/.

Order of attempts:
1. The official distribution (cs.toronto.edu, cifar-10-binary.tar.gz).
2. A GitHub mirror: the original binaries were committed in the first commit
   (c20b366) of github.com/quietlychris/cifar-ten.  This is the route used in
   the project's evaluation environment, where the official host is blocked.

Either way the files are checked against the MD5 sums below, and the shipped
ResNet-20 reproduces its published 92.12% test accuracy on them
(results/final/model_eval.json), which independently confirms they are the
original, uncompressed images (not a JPEG re-encoding).
"""
import hashlib
import socket
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aamf.config import CIFAR_DIR  # noqa: E402

MD5 = {
    "data_batch_1.bin": "5dd7e06a14cb22eb9f671a540d1b7c25",
    "data_batch_2.bin": "5ea93a67294ea407fff1d09f752e9692",
    "data_batch_3.bin": "942cd6a4bcdd0dd3c604fbe906cb4421",
    "data_batch_4.bin": "ae636b3ba5c66a11e91e8cb52e771fcb",
    "data_batch_5.bin": "53f37980c15c3d472c316c40844f3f0d",
    "test_batch.bin": "803d5f7f4d78ea53de84dbe85f74fb6d",
}
OFFICIAL = "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz"
MIRROR_REPO = "https://github.com/quietlychris/cifar-ten.git"
MIRROR_COMMIT = "c20b366"


def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify() -> bool:
    ok = True
    for name, digest in MD5.items():
        p = CIFAR_DIR / name
        if not p.exists() or md5(p) != digest:
            ok = False
            print("  missing or bad:", name)
    return ok


def try_official(tmp: Path) -> bool:
    try:
        print("trying", OFFICIAL)
        tgz = tmp / "c.tgz"
        urllib.request.urlretrieve(OFFICIAL, tgz)
        with tarfile.open(tgz) as t:
            t.extractall(tmp, filter="data")
        src = tmp / "cifar-10-batches-bin"
        CIFAR_DIR.mkdir(parents=True, exist_ok=True)
        for n in MD5:
            shutil.copy(src / n, CIFAR_DIR / n)
        return True
    except Exception as e:  # network blocked etc.
        print("  official download failed:", e)
        return False


def try_mirror(tmp: Path) -> bool:
    try:
        print("trying GitHub mirror", MIRROR_REPO, "@", MIRROR_COMMIT)
        repo = tmp / "ct"
        subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", MIRROR_REPO, str(repo)], check=True)
        subprocess.run(["git", "-C", str(repo), "checkout", MIRROR_COMMIT, "--", "data/cifar-10-batches-bin"], check=True)
        CIFAR_DIR.mkdir(parents=True, exist_ok=True)
        for n in MD5:
            shutil.copy(repo / "data" / "cifar-10-batches-bin" / n, CIFAR_DIR / n)
        return True
    except Exception as e:
        print("  mirror failed:", e)
        return False


def main() -> int:
    socket.setdefaulttimeout(60)  # never hang forever on a slow/blocked host
    if verify():
        print("CIFAR-10 binaries already present and verified:", CIFAR_DIR)
        return 0
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        if not (try_official(tmp) or try_mirror(tmp)):
            print("Could not fetch CIFAR-10. Place the six .bin files in", CIFAR_DIR)
            return 1
    if not verify():
        print("Checksum mismatch — refusing to use these files.")
        return 1
    print("CIFAR-10 ready and verified:", CIFAR_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
