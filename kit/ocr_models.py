"""The text reader's model files from the repository (models/ocr/), so no PC needs to download them.

RapidOCR 3.9.2 downloads PP-OCRv6 small (text finder, reader) and the direction classifier from modelscope.cn on first
use. On 15 Dec 2026 that host could not be reached from a desktop in the lab network: a fresh kit there could not read
any text. The same three files (Apache-2.0, PaddleOCR / RapidOCR) are in models/ocr/ with the SHA-256 that RapidOCR
itself checks; ensure() copies a missing one into the rapidocr package, where RapidOCR finds it as already downloaded.
Same files, same decisions.
"""
import hashlib
import importlib.util
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "models", "ocr")
FILES = {  # SHA-256 from rapidocr 3.9.2 default_models.yaml
    "PP-OCRv6_det_small.onnx": "090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f",
    "PP-OCRv6_rec_small.onnx": "6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884",
    "ch_ppocr_mobile_v2.0_cls_mobile.onnx": "e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def target_dir():
    spec = importlib.util.find_spec("rapidocr")
    if spec is None or not spec.submodule_search_locations:
        return None
    return os.path.join(list(spec.submodule_search_locations)[0], "models")


def ensure():
    """Copy the repository's OCR models into the rapidocr package where one is missing or different.
    Returns the names copied; raises if rapidocr is not installed or a repository file is missing / damaged."""
    dst = target_dir()
    if dst is None:
        raise RuntimeError("the rapidocr package is not installed")
    os.makedirs(dst, exist_ok=True)
    copied = []
    for name, want in FILES.items():
        d = os.path.join(dst, name)
        if os.path.isfile(d) and os.path.getsize(d) == os.path.getsize(os.path.join(SRC, name)) and sha256(d) == want:
            continue
        s = os.path.join(SRC, name)
        if not os.path.isfile(s) or sha256(s) != want:
            raise RuntimeError(f"models/ocr/{name} missing or damaged (git lfs / partial clone?)")
        shutil.copyfile(s, d)
        copied.append(name)
    return copied


if __name__ == "__main__":
    print("copied:", ensure() or "nothing (already in place)")
