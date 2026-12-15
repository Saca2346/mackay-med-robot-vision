"""Every module the reader imports must be in the repository or installed (14 Dec 2026: the clean branch lost
aipc/tasks/webcam_ends.py, imported only when a webcam box touches the frame's end; the kit failed on the Task 3 stills)."""
import importlib.util
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIRS = ["aipc/tasks", "aipc/det"]
OPTIONAL = {"easyocr", "pytesseract", "openvino"}     # other OCR / runtime variants, never used by the kit's defaults


def test_every_reader_import_resolves():
    for d in [ROOT] + [os.path.join(ROOT, x) for x in DIRS]:
        if d not in sys.path:
            sys.path.insert(0, d)
    missing = []
    for d in DIRS:
        for f in sorted(os.listdir(os.path.join(ROOT, d))):
            if not f.endswith(".py"):
                continue
            text = open(os.path.join(ROOT, d, f), encoding="utf-8").read()
            for m in re.finditer(r"^\s*(?:from\s+([\w.]+)\s+import|import\s+([\w.]+))", text, re.M):
                name = m.group(1) or m.group(2)
                if name.split(".")[0] in OPTIONAL:
                    continue
                try:
                    found = importlib.util.find_spec(name) is not None
                except (ImportError, ValueError):
                    found = False
                if not found:
                    missing.append(f"{d}/{f}: {name}")
    assert not missing, missing
