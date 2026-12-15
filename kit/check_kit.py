"""Check the kit after SETUP: files present and identical to the AI PC's, packages importable, device found."""
import hashlib
import importlib
import os
import sys

KIT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the repo
FILES = {  # SHA-256 of the AI PC's own files (20 Nov 2026)
    "models/box_y26_maxB.pt": "4e3fe5bd3872c1b4567f008330a4f31e75c4cc4eab0eb2777b82bdfa68fe5c4a",
    "aipc/det/weights/refiner.pt": "3d616c57ed15",
}
ok = True
print(f"Python {sys.version.split()[0]} (AI PC: 3.12.3)")
for rel, want in FILES.items():
    p = os.path.join(KIT, rel)
    if not os.path.isfile(p):
        print(f"MISSING  {rel}")
        ok = False
        continue
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    same = h.startswith(want)
    ok &= same
    print(f"{'OK      ' if same else 'DIFFERENT'} {rel}  sha256 {h[:12]}")
from importlib.metadata import PackageNotFoundError, version


def ver(*names):
    for n in names:
        try:
            return version(n)
        except PackageNotFoundError:
            pass
    return ""


AIPC = {"ultralytics": "8.4.163", "torch": "2.14.0", "cv2": "5.0.0", "numpy": "2.5.4", "onnxruntime": "1.23.2 (gpu)",
        "rapidocr": "3.9.2", "yaml": "6.0.3", "shapely": "2.1.2", "zxingcpp": "3.1.1"}
PKG = {"cv2": ("opencv-python",), "onnxruntime": ("onnxruntime-gpu", "onnxruntime"), "yaml": ("PyYAML",),
       "zxingcpp": ("zxing-cpp",)}
for m in AIPC:
    try:
        importlib.import_module(m)
        print(f"OK       {m} {ver(*PKG.get(m, (m,)))}  (AI PC: {AIPC[m]})")
    except Exception as e:  # noqa: BLE001
        print(f"MISSING  {m}: {type(e).__name__}: {e}")
        ok = False
# 9 Dec (desktop test): a path too long for Windows (WinError 206) left torch importable but its install record
# incomplete; pip cannot upgrade or remove it cleanly then. Checked here so it no longer hides behind KIT READY.
try:
    from importlib.metadata import distribution
    if distribution("torch").files is None:
        print("INCOMPLETE torch install: its RECORD file is missing, usually a folder path too long for Windows.")
        print("         Clone the repo to a short path such as C:\\mackay, delete kit\\venv and run 1_SETUP.bat again.")
        ok = False
    else:
        print("OK       torch install complete")
except Exception as e:  # noqa: BLE001
    print(f"MISSING  torch install record: {type(e).__name__}: {e}")
    ok = False
# 15 Dec (desktop test, RTX 5060 Ti): torch 2.14.0+cu130 next to torchvision 0.29.2+cpu, pulled from PyPI by
# ultralytics. KIT READY, then every run stopped at "Could not run 'torchvision::nms' ... 'CUDA' backend".
try:
    import torch
    import torchvision
    if torch.cuda.is_available():
        b = torch.tensor([[0.0, 0.0, 1.0, 1.0]], device="cuda")
        torchvision.ops.nms(b, torch.ones(1, device="cuda"), 0.5)
    print(f"OK       torchvision {torchvision.__version__}  (AI PC: 0.29.0, CUDA build on a GPU)")
except Exception as e:  # noqa: BLE001
    print(f"WRONG    torchvision {getattr(sys.modules.get('torchvision'), '__version__', '?')}: no CUDA NMS "
          f"({type(e).__name__}). Fix: venv\\Scripts\\pip install --force-reinstall --no-deps torchvision==0.29.0 "
          "--index-url https://download.pytorch.org/whl/cu130")
    ok = False
try:
    import onnxruntime
    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from run import usable_gpu
    gpu = usable_gpu()
    print("device   " + (f"NVIDIA GPU {gpu} (as on the AI PC)" if gpu else "CPU (same decisions as the AI PC, slower)"))
except Exception:  # noqa: BLE001
    gpu = None
try:  # 15 Dec: the OCR models from the repository (models/ocr), not a download: every run works offline
    from ocr_models import ensure
    for name in ensure():
        print(f"OK       copied models/ocr/{name} into the rapidocr package")
    sys.path.insert(0, KIT)
    from src.box_ocr import SizeTextReader
    SizeTextReader(backend="onnxruntime")
    print("OK       text reader models (PP-OCRv6 small) on this PC: the kit runs offline from now on")
except Exception as e:  # noqa: BLE001
    print(f"MISSING  text reader models: {type(e).__name__}: {e}")
    ok = False
# 15 Dec (desktop, RTX 5060 Ti): the OCR quietly ran on the CPU (no CUDA 12 DLLs, then one cuDNN DLL not loaded) while
# this check said KIT READY. With a GPU, load the OCR as the kit's OCR processes do and check where it really runs.
if gpu and ok:
    import subprocess
    r = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "ocr_gpu_check.py")],
                       capture_output=True, text=True, errors="replace")
    last = (r.stdout.strip().splitlines() or ["no output: " + r.stderr.strip()[-300:]])[-1]
    if r.returncode == 0:
        print(f"OK       OCR on the GPU ({last})")
    else:
        print(f"WRONG    OCR not on the GPU ({last})")
        if os.name == "nt":
            print('         Fix: venv\\Scripts\\pip install "onnxruntime-gpu[cuda,cudnn]==1.23.2", then run this check again.')
        else:
            print("         Fix: the CUDA 12 and cuDNN 9 runtime libraries (as on the AI PC, e.g. NVIDIA's apt packages "
                  "cuda-libraries-12-8 and libcudnn9-cuda-12), then run this check again.")
        print("         Until then the kit runs with the same decisions, only 2-3x slower per PICK.")
        ok = False
print("\nKIT READY - try 2_RUN_EXAMPLES.bat" if ok else "\nSOMETHING IS MISSING - see the lines above (model files: kit/README.md)")
sys.exit(0 if ok else 1)
