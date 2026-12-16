"""Is the OCR really on the GPU? Run by check_kit.py in its own process, set up like the kit's OCR processes (no torch).

15 Dec (desktop, RTX 5060 Ti, Windows): without the CUDA 12 DLLs, or with a cuDNN sub-library that did not load,
onnxruntime quietly made the OCR sessions on the CPU: same decisions, but every PICK 2-3x slower. The kit check said
KIT READY all the same. This script loads the OCR the way the kit does, reads one drawn size text and prints the
provider of every OCR session. Exit 0: all on the GPU; 2: some on the CPU; 1: the OCR did not load at all.
The text models come from the repository's models/ocr/ (check_kit.py puts them in place before this runs): no download.
"""
import gc
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    sys.path.insert(0, os.path.join(REPO, "aipc", "tasks"))
    import ocr_worker
    ocr_worker.init(REPO, device="cuda", threads=2)
    import cv2
    import numpy as np
    import onnxruntime
    img = np.full((96, 420, 3), 255, np.uint8)
    cv2.putText(img, "4.0 x 19 mm", (12, 64), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 3)
    reader = ocr_worker._R
    reader._engine(img)                                    # first call: loads the det / cls / rec sessions
    t = time.perf_counter()
    out = reader._engine(img)
    ms = (time.perf_counter() - t) * 1000
    sessions = [o for o in gc.get_objects() if isinstance(o, onnxruntime.InferenceSession)]
    gpu = [s for s in sessions if s.get_providers()[:1] == ["CUDAExecutionProvider"]]
    text = " ".join(getattr(out, "txts", None) or ())
    print(f"OCR sessions {len(sessions)}, on the GPU {len(gpu)}; one read {ms:.0f} ms; text read: {text!r}")
    if not sessions:
        return 1
    return 0 if len(gpu) == len(sessions) else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # noqa: BLE001
        print(f"OCR did not load: {type(e).__name__}: {e}")
        sys.exit(1)
