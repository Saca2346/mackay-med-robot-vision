"""The kit runs on its own on any desktop (15 Dec 2026): the OCR models come from the repository, the local API module
loads without the heavy packages, and every kit import resolves."""
import importlib.util
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KIT = os.path.join(ROOT, "kit")
sys.path.insert(0, KIT)


def test_ocr_models_in_repository_match_rapidocr_hashes():
    import ocr_models
    for name, want in ocr_models.FILES.items():
        path = os.path.join(ROOT, "models", "ocr", name)
        assert os.path.isfile(path), f"models/ocr/{name} missing"
        assert ocr_models.sha256(path) == want, name


def test_ocr_models_hashes_are_rapidocrs_own():
    """The SHA-256 list must be the one the installed rapidocr checks, else it downloads again."""
    import ocr_models
    spec = importlib.util.find_spec("rapidocr")
    if spec is None:
        return                                           # rapidocr not installed here: nothing to compare
    yaml_path = os.path.join(list(spec.submodule_search_locations)[0], "default_models.yaml")
    if not os.path.isfile(yaml_path):
        return
    text = open(yaml_path, encoding="utf-8").read()
    for name, want in ocr_models.FILES.items():
        assert re.search(re.escape(name) + r"\s*\n\s*SHA256:\s*" + want, text), name


def test_vision_api_module_is_light():
    """Importing vision_api (the OCR processes re-import a caller's main script) must not load torch or the reader."""
    before = set(sys.modules)
    import vision_api
    new = set(sys.modules) - before
    assert not {m for m in new if m.split(".")[0] in ("torch", "aipc_tasks", "cv2", "ultralytics")}, new
    assert vision_api.bbox([[1, 2], [5, 2], [5, 9], [1, 9]]) == [1.0, 2.0, 5.0, 9.0]
    assert vision_api.corners([[1.234, 2.0]]) == [[1.2, 2.0]]


def test_run_uses_the_api_code():
    """One copy of steps 1-6: run.py calls Vision.pick."""
    text = open(os.path.join(KIT, "run.py"), encoding="utf-8").read()
    assert "from vision_api import Vision" in text and "v.pick(" in text
    assert "T.read_all(" not in text


def test_every_kit_import_resolves():
    for d in (ROOT, KIT, os.path.join(ROOT, "aipc", "tasks")):
        if d not in sys.path:
            sys.path.insert(0, d)
    missing = []
    for f in sorted(os.listdir(KIT)):
        if not f.endswith(".py"):
            continue
        text = open(os.path.join(KIT, f), encoding="utf-8").read()
        for m in re.finditer(r"^\s*(?:from\s+([\w.]+)\s+import|import\s+([\w.]+))", text, re.M):
            name = m.group(1) or m.group(2)
            try:
                found = importlib.util.find_spec(name) is not None
            except (ImportError, ValueError):
                found = False
            if not found:
                missing.append(f"kit/{f}: {name}")
    assert not missing, missing
