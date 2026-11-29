# AAMF — Adversarial-Aware Monitoring Framework (CPG 340)

Website + API that monitors a **CIFAR-10 ResNet-20** (official test accuracy **92.12%**) for data drift and adversarial inputs.

## Run in VS Code (Windows / Mac / Linux)

### 1. Unzip
Unzip this folder anywhere, then open **that folder** in VS Code  
(`File → Open Folder…` → select `aamf`).

### 2. Python
Install **Python 3.10 or 3.11** from https://www.python.org/downloads/  
Tick **“Add Python to PATH”** on Windows.

In VS Code: `Ctrl+Shift+P` → **Python: Select Interpreter** → pick that Python.

### 3. Terminal in VS Code
`Terminal → New Terminal`, then:

```bash
python -m venv .venv
```

**Windows**
```bash
.venv\Scripts\activate
pip install -r requirements.txt
```

**Mac / Linux**
```bash
source .venv/bin/activate
pip install -r requirements.txt
```

`torch` is large (~200 MB). Wait until install finishes.

### 4. Start the website

Stay in the unzipped `aamf` folder (the one that contains `api`, `web`, `models`).

**Windows PowerShell**
```powershell
$env:PYTHONPATH = "$PWD"
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

**Mac / Linux**
```bash
export PYTHONPATH="$PWD"
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

If that says `No module named uvicorn`, you are not inside the venv. Activate it again (step 3).

### 5. Open
Browser: **http://127.0.0.1:8000**

- Overview — live KPIs and 19/20 probe accuracy  
- Infer — pick a tile → **Compare three ways**  
- Demo button — automobile clean / FGSM / drift  

Stop the server with `Ctrl+C`.

## Project layout

```
aamf/
  api/main.py          FastAPI + website
  web/index.html       UI
  aamf/                model, detectors, database
  models/cifar10_cnn.pt   trained ResNet-20 weights
  models/baseline.npz     drift / Mahalanobis baseline
  data/samples/        official CIFAR-10 test thumbnails
  requirements.txt
```

No extra dataset download is required to **run** the demo. Weights and samples are already in the zip.

## Optional: Docker

```bash
docker build -t aamf .
docker run --rm -p 8000:8000 aamf
```
