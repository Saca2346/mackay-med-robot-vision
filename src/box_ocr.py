"""
Membaca teks di dalam crop size_label.

Engine default: RapidOCR (model PP-OCR milik PaddleOCR yang sudah dikonversi ke
ONNX, jalan di onnxruntime CPU, cukup `pip install rapidocr-onnxruntime`).
Cadangan: Tesseract (pytesseract), yang sudah dipakai modul lama proyek ini.

OCR hanya dijalankan pada crop size_label (kecil), tidak pada seluruh frame,
dan tidak di setiap frame -- lihat scripts/test_webcam_box.py.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class OcrToken:
    text: str
    conf: float        # 0..1
    poly: np.ndarray | None = None  # coordinates in the actual OCR input, for evidence crops only


@dataclass
class OcrResult:
    tokens: list[OcrToken] = field(default_factory=list)
    ms: float = 0.0
    flipped: bool = False

    @property
    def text(self) -> str:
        return " ".join(t.text for t in self.tokens)

    @property
    def mean_conf(self) -> float:
        return float(np.mean([t.conf for t in self.tokens])) if self.tokens else 0.0


def _runs(profile: np.ndarray, min_val: float, max_gap: int) -> list[tuple[int, int]]:
    """Index ranges where profile > min_val, gaps up to max_gap bridged."""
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


def cut_lines(img: np.ndarray, max_lines: int = 12) -> list[tuple[np.ndarray, np.ndarray]]:
    """Text lines of an upright label / spine crop WITHOUT the text-detection model: columns from the vertical
    profile (wide gaps), then lines from the horizontal profile inside each column. -> [(line image, 4x2 corners in
    img)]. Text pixels = the minority class of an Otsu threshold; near-solid rows / columns (the dark background
    beside a spine) are not text. Used only by SizeTextReader(fast_lines=True); anything unclear falls back."""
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


class SizeTextReader:
    def __init__(self, engine: str = "rapidocr", retry_flip_below: float = 0.80, det_limit=("max", 1280),
                 threads: int = 0, use_cuda: bool = False, backend: str = "onnxruntime",
                 fast_lines: bool = False, fast_min_side: int = 40, cuda_options: dict | None = None):
        """det_limit: ukuran gambar untuk detektor teks RapidOCR. Bawaan RapidOCR ("min", 736) memperbesar crop
        panjang-tipis sampai detektor gagal (tidak ada teks sama sekali) dan 10x lebih lambat; ("max", 1280)
        membaca paling banyak di 89 crop size_label dataset (lihat docs/BOX_PIPELINE.md).
        threads: thread CPU untuk satu mesin OCR (0 = semua core). Beberapa mesin OCR paralel yang masing-masing
        memakai SEMUA core saling berebut (terukur 1-2 detik per kotak di server) -> bagi core per mesin.
        use_cuda: OCR di GPU NVIDIA (butuh paket onnxruntime-gpu); kalau tidak tersedia RapidOCR kembali ke CPU.
        backend: "onnxruntime" (bawaan) atau "openvino" (CPU Intel). Uji 09-10 di laptop i3: crop punggung besar
        640 vs 1556 ms (teks identik 24/24), TAPI replay pipeline (crop size_label kecil, ukuran berubah-ubah)
        321 vs 281 ms per kotak dan tanpa AMBIL -> jangan dipakai tanpa replay ulang. Gagal dimuat -> onnxruntime.
        fast_lines: read() first tries the recogniser alone on lines cut by cut_lines() (no text-detection model, which
        is ~89 % of one OCR call), in the crop's own orientation and turned 180 degrees; only a clear read (mean
        confidence >= retry_flip_below and a word of >= 4 characters, the same rule as below) is kept, anything else
        goes the normal way. Off by default. Synthetic bench 3 Dec (ocr_bench.py): same reads, 0 wrong, 2-2.4x faster
        at 100-140 px crops; slower below ~40 px (fast_min_side), so smaller crops skip it. Needs rapidocr >= 2.
        cuda_options (with use_cuda, rapidocr >= 2): onnxruntime CUDA provider options, e.g. {"gpu_mem_limit": 1 << 30,
        "arena_extend_strategy": "kSameAsRequested", "cudnn_conv_algo_search": "HEURISTIC"} (docs/TIME_BASED_DETECTION.md).
        RapidOCR's own defaults (kNextPowerOfTwo, EXHAUSTIVE) are kept when None."""
        self.engine_name = engine
        self.retry_flip_below = retry_flip_below
        self.fast_lines, self.fast_min_side = bool(fast_lines), int(fast_min_side)
        self._engine = None
        self._api = 1
        if engine == "rapidocr":
            try:
                from rapidocr_onnxruntime import RapidOCR
                self._engine = RapidOCR(det_limit_type=det_limit[0], det_limit_side_len=det_limit[1])
            except ImportError:
                try:
                    # rapidocr_onnxruntime hanya ada untuk Python < 3.13; penerusnya paket `rapidocr` (>= 2)
                    from rapidocr import RapidOCR
                    params = {"Det.limit_type": det_limit[0], "Det.limit_side_len": det_limit[1]}
                    if threads > 0:
                        params["EngineConfig.onnxruntime.intra_op_num_threads"] = int(threads)
                        params["EngineConfig.onnxruntime.inter_op_num_threads"] = 1
                    if use_cuda:
                        params["EngineConfig.onnxruntime.use_cuda"] = True
                        for key, value in (cuda_options or {}).items():
                            params[f"EngineConfig.onnxruntime.cuda_ep_cfg.{key}"] = value
                    self._engine = None
                    if backend == "openvino" and not use_cuda:
                        try:
                            from rapidocr import EngineType
                            ov = dict(params, **{f"{p}.engine_type": EngineType.OPENVINO for p in ("Det", "Cls", "Rec")})
                            if threads > 0:
                                ov["EngineConfig.openvino.inference_num_threads"] = int(threads)
                            self._engine = RapidOCR(params=ov)
                        except Exception as e:  # noqa: BLE001 - OpenVINO tidak ada / gagal -> mesin bawaan
                            print(f"[ocr] OpenVINO tidak bisa dipakai ({type(e).__name__}: {e}) -> onnxruntime")
                    self.backend = "openvino" if self._engine is not None else "onnxruntime"
                    if self._engine is None:
                        self._engine = RapidOCR(params=params)
                    self._api = 2
                    # tanpa ini setiap crop tanpa teks mencetak "[WARNING] The text detection result is empty"
                    logging.getLogger("RapidOCR").setLevel(logging.ERROR)
                except ImportError as e:
                    # rapidocr >= 2 tidak memasang onnxruntime sendiri -> ImportError saat RapidOCR() dibuat
                    print(f"[ocr] RapidOCR tidak bisa dipakai ({e}) -> coba tesseract. "
                          "Pasang: pip install rapidocr onnxruntime")
                    self.engine_name = "tesseract"
        if self.engine_name == "tesseract":
            try:
                import pytesseract  # noqa: F401
            except ImportError:
                raise SystemExit("OCR tidak tersedia. Pasang: pip install rapidocr onnxruntime "
                                 "(disarankan) atau pytesseract + program Tesseract.")
        # pemanasan: panggilan pertama memuat model OCR (lambat), jangan ikut dihitung
        self._run(np.full((48, 160, 3), 255, dtype=np.uint8))

    def _run(self, img: np.ndarray, use_cls: bool = True) -> list[OcrToken]:
        if self.engine_name == "rapidocr":
            if self._api == 1:
                result, _ = self._engine(img, use_cls=use_cls)
            else:
                out = self._engine(img, use_cls=use_cls)
                result = [] if out.txts is None else list(zip(out.boxes, out.txts, out.scores))
            if not result:
                return []
            # urutkan baca: atas->bawah, kiri->kanan
            result = sorted(result, key=lambda r: (round(np.mean([p[1] for p in r[0]]) / 20), np.mean([p[0] for p in r[0]])))
            return [OcrToken(str(r[1]).strip(), float(r[2]), np.asarray(r[0], np.float32))
                    for r in result if str(r[1]).strip()]
        import pytesseract
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        try:
            d = pytesseract.image_to_data(gray, config="--psm 6", output_type=pytesseract.Output.DICT)
        except pytesseract.TesseractNotFoundError:
            return []
        out = []
        for w, c in zip(d["text"], d["conf"]):
            c = float(c)
            if w.strip() and c >= 0:
                out.append(OcrToken(w.strip(), c / 100.0))
        return out

    def read(self, crop: np.ndarray) -> OcrResult:
        """
        Baca satu crop size_label. Teks ukuran di punggung kemasan berjalan SEPANJANG punggung
        (Terumo, Boston Scientific, iVascular sama), jadi crop yang tegak dibaca dulu setelah diputar
        90 derajat ke kiri, crop yang mendatar dibaca apa adanya; arah lain hanya dicoba kalau hasilnya
        belum jelas. Skor arah = jumlah karakter terbaca x confidence: arah yang salah memecah teks jadi
        potongan pendek ("2", "75", "<L>") padahal arah benar membaca "2.75", "Accuforce".
        Terbalik 180 derajat ditangani classifier arah bawaan RapidOCR.
        """
        t0 = time.perf_counter()
        if crop is None or crop.size == 0 or min(crop.shape[:2]) < 4:
            return OcrResult(ms=0.0)
        if self.fast_lines and self._api == 2 and min(crop.shape[:2]) >= self.fast_min_side:
            res = self._read_lines(crop)
            if res is not None:
                res.ms = (time.perf_counter() - t0) * 1000.0
                return res
        tall = crop.shape[0] > 1.5 * crop.shape[1]
        order = ((cv2.ROTATE_90_COUNTERCLOCKWISE, None, cv2.ROTATE_90_CLOCKWISE) if tall
                 else (None, cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_90_CLOCKWISE))
        best = None
        for rot in order:
            img = crop if rot is None else cv2.rotate(crop, rot)
            res = OcrResult(tokens=self._run(img), flipped=rot is not None)
            score = sum(t.conf * len(t.text) for t in res.tokens)
            if best is None or score > best[0]:
                best = (score, res)
            b = best[1]
            if b.tokens and b.mean_conf >= self.retry_flip_below and max(len(t.text) for t in b.tokens) >= 4:
                break                                        # jelas terbaca: arah lain tidak perlu dicoba
        res = best[1]
        res.ms = (time.perf_counter() - t0) * 1000.0
        return res

    def _read_lines(self, crop: np.ndarray) -> OcrResult | None:
        """fast_lines path: recogniser only, on cut_lines(). None = not clear, read the normal way."""
        from rapidocr.ch_ppocr_rec import TextRecInput
        img0 = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE) if crop.shape[0] > 1.5 * crop.shape[1] else crop
        # RapidOCR 3.10 loads the recogniser lazily (_load_rec_model); 3.9.2 (laptop, AI PC, kit) builds it as text_rec
        eng = self._engine
        rec = eng._load_rec_model() if hasattr(eng, "_load_rec_model") else eng.text_rec
        for flipped, img in ((False, img0), (True, cv2.rotate(img0, cv2.ROTATE_180))):
            lines = cut_lines(img)
            if not lines:
                return None
            out = rec(TextRecInput(img=[ln for ln, _ in lines]))
            toks = [OcrToken(str(t).strip(), float(s), q) for t, s, (_, q) in zip(out.txts, out.scores, lines)
                    if str(t).strip()]
            if toks and np.mean([t.conf for t in toks]) >= self.retry_flip_below and max(len(t.text) for t in toks) >= 4:
                toks.sort(key=lambda t: (round(float(t.poly[:, 1].mean()) / 20), float(t.poly[:, 0].mean())))
                return OcrResult(tokens=toks, flipped=flipped or img0 is not crop)
        return None

    def read_orient(self, crop: np.ndarray, rot) -> OcrResult:
        """Baca crop dalam SATU arah (rot = None atau konstanta cv2.ROTATE_*)."""
        return self.read_once(crop if rot is None or crop is None or crop.size == 0 else cv2.rotate(crop, rot))

    def read_as_is(self, img: np.ndarray) -> OcrResult:
        """One read WITHOUT the built-in 180 degree classifier: upside-down text reads worse than upright text, so the
        orientation of a crop can be told by comparing it with its 180 degree turn (evidence panel only)."""
        if img is None or img.size == 0 or min(img.shape[:2]) < 4:
            return OcrResult()
        return OcrResult(tokens=self._run(img, use_cls=False))

    def read_once(self, img: np.ndarray) -> OcrResult:
        """Satu kali baca tanpa mencoba arah lain (teks panjang yang arahnya sudah diketahui, mis. REF)."""
        t0 = time.perf_counter()
        if img is None or img.size == 0 or min(img.shape[:2]) < 4:
            return OcrResult()
        return OcrResult(tokens=self._run(img), ms=(time.perf_counter() - t0) * 1000.0)
