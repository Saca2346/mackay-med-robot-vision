"""One OCR process of the AI PC reader (aipc_tasks.py --procs N): its own RapidOCR engine on the GPU, so N processes
run OCR at the same time without sharing Python's interpreter lock. Same engine settings as src/box_ocr.py."""
import os
import sys

_R = None


def cls_on_cpu(engine, threads=2):
    """The text-direction classifier (same model file, same session options) on the CPU: on the A5000 it took ~100 ms
    per call through the CUDA provider against ~6 ms on the CPU (profile_ocr.py, 4 Nov). Det and rec stay on the GPU."""
    import onnxruntime as o
    import rapidocr
    so = o.SessionOptions()
    so.log_severity_level = 4
    so.enable_cpu_mem_arena = False
    so.graph_optimization_level = o.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
    path = os.path.join(os.path.dirname(rapidocr.__file__), "models", "ch_ppocr_mobile_v2.0_cls_mobile.onnx")
    engine.text_cls.session.session = o.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def _models(code_dir):
    return os.path.join(os.path.dirname(os.path.abspath(code_dir)), "ocr_models")


# OCR_VARIANT (6 Nov, the OCR comparison; the decision code is the same for all): the text detector / recogniser files
# given to RapidOCR. v6s = the laptop's (PP-OCRv6 small det + rec, the default); v5det = PaddleOCR PP-OCRv5 server
# detector + v6 small recogniser; v5srv = PP-OCRv5 server det + rec; v5en = PP-OCRv5 server det + PP-OCRv5 English rec.
# Files: ocr_models/ (PaddleOCR's models converted to ONNX, huggingface.co/monkt/paddleocr-onnx). easy / tess: EasyOCR
# 1.7 (CRAFT + English recogniser, GPU) and Tesseract 5 (CPU) in place of RapidOCR.
def _variant_params(code_dir):
    m = _models(code_dir)
    det = {"Det.model_path": os.path.join(m, "v5_server_det.onnx")}
    # 8 Dec: the official PaddlePaddle PP-OCRv6 ONNX exports (huggingface PaddlePaddle/PP-OCRv6_<size>_<det|rec>_onnx),
    # tiny / small / medium, det + rec of the same size; the character list from each model's inference.yml
    p6 = {f"p6{s[0]}": {"Det.model_path": os.path.join(m, f"v6p_{s}_det_inference.onnx"),
                        "Rec.model_path": os.path.join(m, f"v6p_{s}_rec_inference.onnx"),
                        "Rec.rec_keys_path": os.path.join(m, f"v6p_{s}_rec_keys.txt")} for s in ("tiny", "small", "medium")}
    return {**p6, "v6s": {}, "v5det": det,
            "v5srv": dict(det, **{"Rec.model_path": os.path.join(m, "v5_server_rec.onnx"),
                                  "Rec.rec_keys_path": os.path.join(m, "v5_server_dict.txt")}),
            "v5en": dict(det, **{"Rec.model_path": os.path.join(m, "v5_en_rec.onnx"),
                                 "Rec.rec_keys_path": os.path.join(m, "v5_en_dict.txt")})}


def _cudnn_sublibs():
    """15 Dec (desktop, RTX 5060 Ti, Windows): onnxruntime-gpu 1.23.2 with cuDNN 9.29 from pip (nvidia-cudnn-cu12).
    preload_dlls() loads only the cuDNN DLLs it knows; cuDNN then cannot find cudnn_engines_tensor_ir64_9.dll
    (CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED) and the OCR falls back to the CPU without an error. Loading every cuDNN DLL
    of that folder here puts the OCR on the GPU (text finder 120 -> 5 ms). Only in the OCR processes: no torch in them."""
    if os.name != "nt":
        return
    import ctypes
    import glob
    import sysconfig
    k32 = ctypes.windll.kernel32
    old = k32.SetErrorMode(0x0001)   # SEM_FAILCRITICALERRORS: a DLL that fails is skipped, no Windows error box
    try:
        for f in sorted(glob.glob(os.path.join(sysconfig.get_paths()["purelib"], "nvidia", "cudnn", "bin", "cudnn*.dll"))):
            try:
                ctypes.WinDLL(f)
            except OSError:
                pass
    finally:
        k32.SetErrorMode(old)


def init(code_dir, device="cuda", threads=2, cls_cpu=False, variant=None):
    global _R
    sys.path.insert(0, code_dir)
    os.chdir(code_dir)
    import onnxruntime
    onnxruntime.preload_dlls()
    if device == "cuda":
        _cudnn_sublibs()
    import rapidocr
    variant = variant or os.environ.get("OCR_VARIANT", "v6s")   # 9 Dec: the second reader's pool passes its own
    extra = _variant_params(code_dir).get(variant, {})

    class _Arena(rapidocr.RapidOCR):
        """GPU memory arena grown by what is asked, not to the next power of two: 24 processes reached 23 GB of the
        shared 24 GB card (4 Nov evening). Allocation only; the computation is the same."""
        def __init__(self, params=None, **kw):
            p = dict(params or {}, **extra)
            if p.get("EngineConfig.onnxruntime.use_cuda") and os.environ.get("OCR_ARENA", "same") == "same":
                p["EngineConfig.onnxruntime.cuda_ep_cfg.arena_extend_strategy"] = "kSameAsRequested"
            # 8 Nov: aipc_tasks --algo reached only the main process; these spawned processes kept RapidOCR's default
            # EXHAUSTIVE cuDNN search, which tries every algorithm (big workspaces) for each new crop shape. With 2
            # detector views loaded that ran the shared card out of memory (BFCArena errors, reads lost). OCR_ALGO=
            # HEURISTIC sets it here; unset = as before.
            if p.get("EngineConfig.onnxruntime.use_cuda") and os.environ.get("OCR_ALGO"):
                p["EngineConfig.onnxruntime.cuda_ep_cfg.cudnn_conv_algo_search"] = os.environ["OCR_ALGO"]
            super().__init__(params=p, **kw)

    rapidocr.RapidOCR = _Arena
    from src.box_ocr import SizeTextReader
    _R = SizeTextReader(retry_flip_below=0.8, threads=threads, use_cuda=device == "cuda", backend="onnxruntime")
    if cls_cpu and device == "cuda":
        cls_on_cpu(_R._engine, threads)
    if variant in ("easy", "tess"):
        _R._run = _easy_run(device == "cuda", code_dir) if variant == "easy" else _tess_run


def _tokens(items):
    """[(poly, text, conf)] -> OcrTokens in the reading order of SizeTextReader._run (top to bottom, left to right)."""
    import numpy as np
    from src.box_ocr import OcrToken
    items = sorted(items, key=lambda r: (round(np.mean([p[1] for p in r[0]]) / 20), np.mean([p[0] for p in r[0]])))
    return [OcrToken(str(t).strip(), float(c), np.asarray(p, np.float32)) for p, t, c in items if str(t).strip()]


def _easy_run(gpu, code_dir):
    sys.path.append(os.path.join(os.path.dirname(os.path.abspath(code_dir)), "pylib_easy"))
    import easyocr
    reader = easyocr.Reader(["en"], gpu=gpu, verbose=False)

    def run(img, use_cls=True):
        return _tokens([(p, t, c) for p, t, c in reader.readtext(img)])
    return run


def _tess_run(img, use_cls=True):
    import cv2
    import pytesseract
    d = pytesseract.image_to_data(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), config="--psm 11",
                                  output_type=pytesseract.Output.DICT)
    out = []
    for t, c, x, y, w, h in zip(d["text"], d["conf"], d["left"], d["top"], d["width"], d["height"]):
        if str(t).strip() and float(c) >= 0:
            out.append(([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], t, float(c) / 100.0))
    return _tokens(out)


def run(img, use_cls=True):
    """-> [(text, conf, poly)] exactly as SizeTextReader._run returns them (or the OCR_VARIANT engine's tokens).
    7 Nov: an engine error (seen once: onnxruntime BiasSoftmax on the shared GPU) gives NO tokens for that one image
    (nothing read, never a guess) and is logged, instead of ending the whole run (the 12 h v5srv hang of 6-7 Nov)."""
    try:
        return [(t.text, t.conf, t.poly) for t in _R._run(img, use_cls)]
    except Exception as e:                       # noqa: BLE001
        lines = [ln.strip() for ln in str(e).splitlines() if ln.strip()]
        print(f"OCR_ENGINE_ERROR pid {os.getpid()} shape {getattr(img, 'shape', None)}: {type(e).__name__}: "
              f"{(lines[-1] if lines else '')[:400]}", file=sys.stderr, flush=True)
        # 8 Nov: the close-camera recordings gave 13 such errors (wide 800 px crops); one retry of the same image at
        # 0.75 scale (outlines mapped back), logged either way; still nothing read if it fails again
        try:
            import cv2
            small = cv2.resize(img, None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA)
            out = [(t.text, t.conf, t.poly / 0.75) for t in _R._run(small, use_cls)]
            print(f"OCR_ENGINE_RETRY_OK pid {os.getpid()} tokens {len(out)}", file=sys.stderr, flush=True)
            return out
        except Exception as e2:                  # noqa: BLE001
            print(f"OCR_ENGINE_RETRY_FAIL pid {os.getpid()}: {type(e2).__name__}", file=sys.stderr, flush=True)
            return []


def ping(_=None):
    return os.getpid()


# 8 Dec: FAST_LINES=1 experiment (PR #3 fast_lines on the AI PC): the recogniser alone on lines cut by projection
# profiles (no text-detection model), in the crop's upright orientation and turned 180 degrees; only a clear read
# (mean confidence >= clear, a word of >= 4 characters) is returned, else None (the caller reads the normal way).
def _runs(profile, min_val, max_gap):
    out, start, gap = [], None, 0
    for i, v in enumerate(profile > min_val):
        if v:
            start = i if start is None else start
            gap = 0
        elif start is not None:
            gap += 1
            if gap > max_gap:
                out.append((start, i - gap + 1))
                start, gap = None, 0
    if start is not None:
        out.append((start, len(profile) - gap))
    return out


def cut_lines(img, max_lines=12):
    """PR #3 src/box_ocr.cut_lines, unchanged: [(line image, 4x2 corners)]."""
    import cv2
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = gray.shape
    _, b = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg = b == 0 if (b == 0).mean() < 0.5 else b == 255
    fg[:, :max(1, w // 100)] = False
    fg[:, -max(1, w // 100):] = False
    fg[:max(1, h // 50)] = False
    fg[-max(1, h // 50):] = False
    fg[fg.mean(axis=1) > 0.6, :] = False
    fg[:, fg.mean(axis=0) > 0.6] = False
    lines = []
    for x0, x1 in _runs(fg.sum(axis=0), 0, max(3, int(0.04 * w))):
        col = fg[:, x0:x1]
        for y0, y1 in _runs(col.sum(axis=1), max(1, 0.01 * (x1 - x0)), max(1, int(0.01 * h))):
            if y1 - y0 < max(5, 0.04 * h):
                continue
            xs = np.where(col[y0:y1].any(axis=0))[0]
            if xs.size == 0:
                continue
            pad = max(2, (y1 - y0) // 6)
            ya, yb = max(0, y0 - pad), min(h, y1 + pad)
            xa, xb = max(0, x0 + xs[0] - pad), min(w, x0 + xs[-1] + 1 + pad)
            lines.append((img[ya:yb, xa:xb], np.array([[xa, ya], [xb, ya], [xb, yb], [xa, yb]], np.float32)))
    return lines[:max_lines]


def run_fast(crop, clear=0.8):
    """-> (tokens [(text, conf, poly)], flipped) of a clear recogniser-only read, or None."""
    import cv2
    from rapidocr.ch_ppocr_rec import TextRecInput
    try:
        img0 = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE) if crop.shape[0] > 1.5 * crop.shape[1] else crop
        for flipped, img in ((False, img0), (True, cv2.rotate(img0, cv2.ROTATE_180))):
            lines = cut_lines(img)
            if not lines:
                return None
            out = _R._engine.text_rec(TextRecInput(img=[ln for ln, _ in lines]))
            toks = [(str(t).strip(), float(s), q) for t, s, (_, q) in zip(out.txts, out.scores, lines) if str(t).strip()]
            if toks and np.mean([c for _, c, _ in toks]) >= clear and max(len(t) for t, _, _ in toks) >= 4:
                toks.sort(key=lambda r: (round(float(r[2][:, 1].mean()) / 20), float(r[2][:, 0].mean())))
                return toks, flipped or img0 is not crop
    except Exception as e:                       # noqa: BLE001
        print(f"OCR_FAST_ERROR pid {os.getpid()}: {type(e).__name__}: {str(e)[:200]}", file=sys.stderr, flush=True)
    return None
