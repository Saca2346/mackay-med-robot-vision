#!/usr/bin/env python3
"""
Uji pipeline BOX + SIZE_LABEL + verifikasi live dari webcam, dari stream webcam laptop, atau dari foto.

Tahap 1 (tanpa --request): deteksi generik. Semua kotak digambar biru, size_label
oranye. Pakai ini untuk menghitung "x dari 11 item terdeteksi" dan mencatat FPS.

Tahap 2 (dengan --request): cari SATU kotak yang diminta dan verifikasi (src/box_verifier.decide_multi),
dengan alur penyeleksi src/box_session.py: CEK RAK (kosong -> berhenti) -> hitung kotak -> MENCARI ->
DITEMUKAN (AMBIL) / TIDAK ADA / PERLU KONFIRMASI -> TERAMBIL (slot kosong terverifikasi) -> permintaan berikutnya.
  hijau tebal + AMBIL = kotak yang dipilih (MATCH; kalau ada beberapa, yang kedaluwarsa paling dulu)
  hijau      = MATCH      (>= 2 bukti independen: barcode GS1 terverifikasi, atau teks ukuran + kode REF)
  biru muda  = KANDIDAT   (baru satu bukti cocok -> dekatkan kamera / tunjukkan barcode)
  kuning     = CONFIRM    (ragu / bertentangan / terlalu jauh -> minta konfirmasi, tidak menebak)
  abu-abu    = IGNORED    (pasti bukan target: produk ATAU ukuran terbaca berbeda)
  putih      = masih membaca ("cocok? 1/2" = baru 1 dari 2 bacaan; "cek ulang" = sempat keluar layar)
  ungu       = KEDALUWARSA (dari barcode) -> tidak pernah diambil
  banner merah = TIDAK ADA / RAK KOSONG; banner kuning = PERLU KONFIRMASI; banner hijau = DITEMUKAN / SELESAI
Pada sumber live, OCR dan barcode dibaca di thread latar belakang: video tetap jalan.
Peristiwa penting (JUMLAH KOTAK, AMBIL, TERAMBIL, TIDAK ADA, MATCH, KEDALUWARSA, ...) dicatat ke results/verify_log.csv.

Contoh:
  python scripts/test_webcam_box.py                                   # Tahap 1, webcam 0
  python scripts/test_webcam_box.py --request "angiolite,2.5,29"      # Tahap 2
  python scripts/test_webcam_box.py --source data/uji/ --request "accuforce,2.75,20"   # dari foto
  python scripts/test_webcam_box.py --weights models/box_obb.onnx --camera 1
  # di server GPU (lewat Remmina), webcam laptop dikirim scripts/stream_webcam.py + tunnel SSH:
  python scripts/test_webcam_box.py --config config/box_pipeline_config_server.yaml --source http://127.0.0.1:18090/video.mjpg
  # rekam frame kamera asli sambil menguji, lalu putar ulang rekaman yang sama setelah mengubah setelan:
  python scripts/test_webcam_box.py --request "angiolite,2.5,29" --record results/uji_tahap2.mp4
  python scripts/test_webcam_box.py --request "angiolite,2.5,29" --source results/uji_tahap2.mp4

Kamera digerakkan tangan: posisi kotak diikuti lewat optical flow (src/box_motion.py) supaya nomor kotak dan
bacaannya tidak hilang; frame yang buram karena gerakan tidak di-OCR ("KAMERA BERGERAK - tahan diam").
Label "#3 cocok? 1/2" = baru 1 dari 2 bacaan yang dibutuhkan; belum boleh dipakai.

Tombol: q/ESC keluar | s simpan frame (asli + beranotasi) | l catat keadaan saat ini ke CSV
        o paksa baca ulang semua kotak sekarang | r permintaan yang sama sekali lagi (setelah kotak diambil)
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import pathlib
import queue
import re
import sys
import threading
import statistics
import time
from datetime import datetime

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src.box_cascade import refine_candidates
from src.box_catalog import Catalog
from src.box_detector import BoxDetector, group_labels
from src.box_evidence import box_width_px, prepare_crops, read_evidence, redecide
from src.box_expiry import trusted_expiry
from src.box_motion import MotionEstimator, consistent
from src.box_geometry import draw_poly, put_label, to_poly
from src.box_inventory import STATUS_DIAMBIL, Inventory, signature, similarity, spine_crop
from src.box_ocr import SizeTextReader
from src.box_camera import open_camera, sharpness
from src.box_order import OrderQueue, order_command, parse_order
from src.box_scan import card_lines, scan_box
from src.box_session import DITEMUKAN, RAK_KOSONG, SELESAI, TIDAK_ADA, SelectionSession
from src.box_stress import StressRun, load_plan
from src.box_stream import LatestFrame, MjpegReader, VideoRecorder, load_times
from src.box_verifier import (CANDIDATE, CONFIRM, EMPTY, EXPIRED, IGNORED, MATCH, READING, SimpleTracker,
                              combined_score, describe_request, pick_fefo)
from src.box_lock import TargetLock, as_place_map, as_slot_map, lock_order
from src.box_crops import overlay
from src.config import load_config, resolve
import src.box_verifier as box_verifier  # noqa: E402  (module flag REQUIRED_EXPIRY)

COLORS = {  # BGR
    "stage1": (255, 170, 0), "label": (0, 140, 255),
    MATCH: (0, 200, 0), IGNORED: (150, 150, 150), CONFIRM: (0, 215, 255), READING: (255, 255, 255),
    CANDIDATE: (255, 230, 0), EXPIRED: (255, 0, 200),      # kedaluwarsa = ungu (merah khusus TIDAK ADA / RAK KOSONG)
    "lock": (250, 250, 250),                               # target lock: the one box being read (src/box_lock.py)
}
PHASE_BGR = {"white": (255, 255, 255), "red": (0, 0, 230), "green": (0, 200, 0), "yellow": (0, 215, 255)}
TAGS = {MATCH: "MATCH", IGNORED: "", CONFIRM: "CONFIRM", READING: "reading...", CANDIDATE: "CANDIDATE",
        EXPIRED: "EXPIRED"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
NEXT_AFTER_TIDAK_ADA_S = 3.0   # pesanan beberapa barang: TIDAK ADA bertahan sekian detik -> barang berikutnya
SLOW_S = 1.0          # iterasi lebih lama dari ini dicetak sebagai [lambat]
PANEL_S = 12.0        # crops panel of the PICK box stays on screen this long (src/box_crops.py)
WINDOW = "Box pipeline (q quit, v all boxes / target only, a shelf area, s save, b scan details, r request again, o read again)"
LOG_FIELDS = ["time", "request", "track", "state", "reason", "gtin", "lot", "expiry", "text"]


READ_LOG = None       # --debug-readings: satu baris per bacaan (untuk memeriksa apakah nomor kotak pernah tertukar),
LOOK = None           # product look model, role A (src/box_product_id.py): reading order + cross-check only
                      # plus baris decision=stale: kenapa nomor kotak diragukan (pasangan lemah / longgar / masuk layar)
EXPIRY_NEED = 2       # bacaan yang harus memuat tanggal tercetak yang sama (= matching.require_consistent)
EXPIRY_ALLOWED = None  # tanggal kedaluwarsa di inventaris untuk permintaan sekarang (None = tanpa --inventaris)


def _identity_str(ev) -> str:
    t = ev.text
    parts = ["", "", ""]
    if t is not None:
        parts = [t.product if t.product_ok else "", f"{t.diameter:g}" if t.diameter_ok else "",
                 f"{t.length:g}" if t.length_ok else ""]
    refs = ";".join(f"{r.product}:{r.diameter:g}x{r.length:g}" for r in ev.refs)
    codes = ";".join(c.gtin for c in ev.codes)
    return "|".join(parts) + f"|{refs}|{codes}"


def _raw_str(ev) -> str:
    """Teks OCR mentah bacaan ini (label || REF yang dikenali || punggung): untuk mencari asal salah baca."""
    label = ev.text.text if ev.text is not None else ""
    refs = " ".join(r.text for r in ev.refs)
    return f"{label} || {refs} || {ev.spine}".replace('"', "'").replace("\n", " ")


def apply_reading(st, ev, decision, reason, key, ms, n, stats=None, epoch=None):
    if READ_LOG is not None:
        READ_LOG.write(f"{time.monotonic():.2f},{st.tid},{epoch if epoch is not None else ''},{st.epoch},"
                       f"{decision},\"{_identity_str(ev)}\",\"{_raw_str(ev)}\",{ms:.0f},{n}\n")
        READ_LOG.flush()
    st.inflight = max(0, st.inflight - 1)
    st.pending = st.inflight > 0
    if stats is not None:
        stats["ocr_calls"] += n
        stats["ocr_ms"] += ms
        stats["reads"] += 1
    if epoch is not None and epoch != st.epoch:
        return                            # crop diambil SEBELUM nomor kotak diragukan: mungkin kotak lain, dibuang
    st.add(decision, key, getattr(ev, "support", None), ev)
    st.last_text = (ev.text.text if ev.text is not None else "")[:60]
    st.stale = False
    if decision != MATCH and st.combined_match(2):
        reason = f"combined {len([k for _, k in st.history if k != EMPTY][-4:])} readings: {st.combined_sources()}"
    st.last_reason = reason
    code = next((c for c in ev.codes if c.source == "barcode"), ev.codes[0] if ev.codes else None)
    if code is not None:
        st.gtin, st.lot, st.expiry = code.gtin, code.lot or "", code.expiry
        st.expiry_src = "barcode" if code.expiry else ""
    if st.expiry_src != "barcode":
        # tanggal tercetak di punggung (kotak kembar, mis. 4 Sled Bag): hanya untuk FEFO / inventaris, bukan MATCH
        day = trusted_expiry(list(st.dates), EXPIRY_NEED, EXPIRY_ALLOWED)
        st.expiry, st.expiry_src = (day, "text") if day else (None, "")


class OcrWorker:
    """OCR + barcode di thread latar belakang (0,5-3 detik per crop di CPU laptop) supaya jendela video tidak
    membeku. Beberapa pembaca (`ocr.workers`, tiap thread punya mesin OCR sendiri) untuk CPU server yang kuat."""

    def __init__(self, readers, cfg, req, catalog, max_pending: int | None = None, read_fn=None):
        readers = readers if isinstance(readers, list) else [readers]
        self.cfg, self.req, self.catalog = cfg, req, catalog
        self.n_readers = len(readers)
        self.read_fn = read_fn or read_evidence
        # antrean pendek: crop yang menunggu lama sudah basi (kamera sudah pindah), lebih baik ambil yang baru
        self.jobs: queue.Queue = queue.Queue(maxsize=max_pending or len(readers) + 1)
        self.results: queue.Queue = queue.Queue()
        for reader in readers:
            threading.Thread(target=self._loop, args=(reader,), daemon=True).start()

    def submit(self, st, crops) -> bool:
        try:
            self.jobs.put_nowait((st, crops, st.epoch))
            return True
        except queue.Full:
            return False

    def keep_only(self, keep) -> int:
        """Drop queued crops (not yet being read) of boxes that are not in `keep` (TrackStates). Read order only:
        a dropped crop gives no observation at all, the box is simply read again later. Returns the number dropped."""
        kept, dropped = [], 0
        while True:
            try:
                job = self.jobs.get_nowait()
            except queue.Empty:
                break
            if any(job[0] is st for st in keep):
                kept.append(job)
            else:
                job[0].inflight = max(0, job[0].inflight - 1)
                job[0].pending = job[0].inflight > 0
                dropped += 1
        for job in kept:
            self.jobs.put_nowait(job)
        return dropped

    def _loop(self, reader) -> None:
        while True:
            st, crops, epoch = self.jobs.get()
            req = self.req                           # permintaan saat crop ini DIBACA (bisa berganti sesudahnya)
            try:
                kw = {"attempt": st.reads} if getattr(self.read_fn, "uses_attempt", False) else {}
                self.results.put((st, epoch, req,
                                  *self.read_fn(*crops, reader, self.cfg, req, self.catalog, **kw)))
            except Exception as e:  # noqa: BLE001 - satu crop gagal tidak boleh mematikan thread baca
                print(f"[ocr] failed: {type(e).__name__}: {e}")
                st.inflight = max(0, st.inflight - 1)
                st.pending = st.inflight > 0

    def drain(self):
        while True:
            try:
                yield self.results.get_nowait()
            except queue.Empty:
                return


def rates(shown, info) -> dict:
    """fps NYATA 3 detik terakhir: frame yang ditampilkan, dan frame yang masuk dari kamera / stream. Angka "proses
    maks" hanya kecepatan satu iterasi (tanpa menunggu frame), jadi bisa tinggi walau gambar patah-patah."""
    now = time.perf_counter()
    t = [x for x in shown if x >= now - 3.0]
    out = {"real": (len(t) - 1) / (t[-1] - t[0]) if len(t) > 2 and t[-1] > t[0] else None}
    live = info.get("live")
    if live is not None:
        hist = info.setdefault("in_hist", collections.deque(maxlen=200))
        hist.append((now, live.captured))
        old = next(((a, b) for a, b in hist if a >= now - 3.0), None)
        if old and now > old[0]:
            out["inrate"] = (live.captured - old[1]) / (now - old[0])
    return out


REF_FPS = 30.0        # gerak kamera diukur dalam "px per 1/30 detik" (~ panjang buram gerak), apa pun fps kameranya


HINT_MIN = 0.80        # kemiripan tampilan dengan kotak inventaris yang dicari: di atas ini dibaca lebih dulu
HINT_EVERY = 10        # kemiripan tiap kotak dihitung ulang tiap 10 frame (atau setelah nomor kotak diragukan)


def update_hints(frame, groups, ids, tracker, targets, frame_idx, compare=None, early=False):
    """Kemiripan punggung tiap kotak dengan kotak inventaris yang dicari (src/box_inventory.signature). Hanya
    menentukan URUTAN baca: kotak yang dipindah tetap ditemukan lebih dulu; keputusan AMBIL tetap dari verifikasi."""
    every = 2 if early else HINT_EVERY
    for g, tid in zip(groups, ids):
        if tid < 0:
            continue
        st = tracker.state(tid)
        if frame_idx - st.hint_frame < every or box_width_px(g.box.poly) < 16:
            continue
        sig = signature(spine_crop(frame, g.box.poly))
        best = max((((compare or similarity)(sig, t_sig), bid) for bid, t_sig in targets), default=(0.0, ""))
        st.hint, st.hint_id, st.hint_frame = best[0], best[1], frame_idx
        if LOOK is not None:
            LOOK.adjust(st)                   # the product look's reading order survives the colour refresh
    if LOOK is not None and LOOK.active:
        LOOK.drain()                          # a finished background look is applied here (main thread)
        if frame_idx - LOOK.last_submit >= LOOK.every:
            seen = [(g, tid) for g, tid in zip(groups, ids) if tid >= 0 and box_width_px(g.box.poly) >= 16]
            if LOOK.submit([tracker.state(t) for _, t in seen], frame, [g.box.poly for g, _ in seen]):
                LOOK.last_submit = frame_idx


ROI_FILE = "results/area_rak.json"   # area rak yang dipilih dengan tombol a (kamera tripod), dipakai lagi otomatis


def in_roi(poly, roi, w, h) -> bool:
    """Pusat poligon di dalam area rak (x1, y1, x2, y2 dalam pecahan lebar / tinggi frame)?"""
    cx, cy = to_poly(poly).mean(axis=0)
    return roi[0] * w <= cx <= roi[2] * w and roi[1] * h <= cy <= roi[3] * h


WIDE_X = 2.5      # lebar deteksi > 2,5 x median lebar kotak lain di frame = bukan punggung kotak


def roi_cut(groups, roi, w, h, lo: float = 0.15, hi: float = 0.85) -> int:
    """Jumlah kotak yang TERPOTONG batas area rak: sebagian (15-85 % lebar/tinggi kotak) di dalam area. Uji 08-10:
    area dengan batas kiri 0,325 memotong K15 (kotak target) -> K15 tidak dihitung -> 0 AMBIL. Kotak yang terpotong
    harus ditampilkan sebagai peringatan, bukan dibuang diam-diam."""
    if roi is None:
        return 0
    x1, y1, x2, y2 = roi[0] * w, roi[1] * h, roi[2] * w, roi[3] * h
    n = 0
    for g in groups:
        p = to_poly(g.box.poly)
        bx1, by1 = p.min(axis=0)
        bx2, by2 = p.max(axis=0)
        area = max(bx2 - bx1, 1e-6) * max(by2 - by1, 1e-6)
        inside = max(0.0, min(bx2, x2) - max(bx1, x1)) * max(0.0, min(by2, y2) - max(by1, y1)) / area
        n += lo < inside < hi
    return n


def drop_wide(groups, x: float = WIDE_X):
    """Buang deteksi "kotak" yang jauh lebih LEBAR dari punggung kotak lain di frame yang sama (uji D455 08-10: layar
    monitor di belakang rak terdeteksi sebagai kotak di 342 dari 404 frame -> 22 kotak padahal 20). Kotak yang
    terpotong tepi frame tetap: yang memendek panjangnya, bukan lebarnya. Butuh >= 3 kotak untuk median."""
    if len(groups) < 3:
        return groups
    width = [min(np.linalg.norm(p[1] - p[0]), np.linalg.norm(p[2] - p[1]))
             for p in (to_poly(g.box.poly) for g in groups)]
    med = float(np.median(width))
    return [g for g, wd in zip(groups, width) if wd <= x * med]


def load_roi(arg, live):
    """--roi "x1,y1,x2,y2" (pecahan 0-1) / "none"; tanpa --roi: area tersimpan (ROI_FILE), hanya untuk kamera live
    (area itu milik posisi kamera sekarang, bukan rekaman lama)."""
    if arg and arg.lower() == "none":
        return None
    if arg:
        v = [float(x) for x in arg.split(",")]
        if len(v) != 4 or not (0 <= v[0] < v[2] <= 1 and 0 <= v[1] < v[3] <= 1):
            sys.exit('--roi harus "x1,y1,x2,y2" dalam pecahan 0-1, mis. 0.05,0,0.62,0.75')
        return tuple(v)
    p = resolve(ROI_FILE)
    if live and p.exists():
        v = json.loads(p.read_text(encoding="utf-8"))["roi"]
        print(f"[shelf area] loaded from {ROI_FILE} (key a = choose again, --roi none = off)")
        return tuple(v)
    return None


def process(frame, det, reader, tracker, req, cfg, frame_idx, ocr_all=False, stats=None, worker=None,
            catalog=None, motion_est=None, need=2, dt=None, session=None, now=0.0, targets=None, roi=None,
            det_big=None, cascade_cfg=None, lock=None, slots=None, places=None, read_enabled=True, hint_compare=None,
            read_order=None):
    """Deteksi + (Tahap 2) alur penyeleksi + baca bukti. Dengan worker, pembacaan dikirim ke thread latar.
    ids berisi -1 pada frame yang gerakan kameranya tidak terukur (kotak tidak dicocokkan ke nomor lama).
    det_big: model kedua (lebih besar/presisi), dipanggil cuma pada kotak kandidat lewat refine_candidates
    (lihat src/box_cascade.py) -- bukan tiap frame, supaya biayanya murah rata-rata."""
    ocr_ms = 0.0
    if worker is not None:
        for st, epoch, jreq, ev, decision, reason, key, ms, n in worker.drain():
            if req is not None and jreq is not req:  # dibaca untuk permintaan sebelumnya: putuskan untuk yang sekarang
                decision, reason, key, ev.support = redecide(ev, req, cfg, catalog)
            apply_reading(st, ev, decision, reason, key, ms, n, stats=stats, epoch=epoch)
            ocr_ms = ms
    dets, det_ms = det.detect(frame)
    groups, orphans = group_labels(dets, cfg["grouping"].get("min_label_overlap", 0.5))
    h, w = frame.shape[:2]
    groups = drop_wide(groups, cfg["grouping"].get("max_width_x_median", WIDE_X))   # dulu: monitor "terpotong" area
    if stats is not None:
        stats["roi_cut"] = roi_cut(groups, roi, w, h)
        stats["roi_cut_frames"] = stats.get("roi_cut_frames", 0) + (stats["roi_cut"] > 0)
    if roi is not None:                       # area rak (kamera diam): benda di luar rak tidak dihitung sebagai kotak
        groups = [g for g in groups if in_roi(g.box.poly, roi, w, h)]
        orphans = [o for o in orphans if in_roi(o.poly, roi, w, h)]
    polys = [g.box.poly for g in groups]
    max_motion = cfg["ocr"].get("max_motion_px", 6)
    motion, shift = (None, 0.0) if motion_est is None else motion_est.update(frame)
    if motion is not None and not consistent(
            [t["poly"] for t in tracker.tracks.values() if t.get("missed", 0) == 0 and not t.get("was_out")],
            polys, motion):
        motion_est.reject()                   # optical flow terkecoh (tangan di depan kamera diam?): frame dilewati
        motion, shift = None, float("inf")
        if stats is not None:
            stats["rejected"] = stats.get("rejected", 0) + 1
    if motion is None and shift == float("inf"):
        # gerakan kamera tidak terukur (buram berat / tertutup): kotak di frame ini TIDAK dicocokkan ke nomor lama
        # (bisa tertukar dengan kotak sebelah) dan tidak di-OCR; frame berikutnya diukur dari frame terakhir yang
        # berhasil. Terlalu lama hilang -> semua nomor dilupakan (bacaan lama tidak dipakai lagi).
        if stats is not None:
            stats["lost"] = stats.get("lost", 0) + 1
            stats["moving"] = stats.get("moving", 0) + 1
            stats["blur"] = float("inf")
        if motion_est.fails > cfg["ocr"].get("max_lost_frames", 15):
            tracker.reset()
            motion_est.reset()
            if session is not None:
                session.lost(now)
            if stats is not None:
                stats["resets"] = stats.get("resets", 0) + 1
        return dets, groups, orphans, [-1] * len(groups), det_ms, ocr_ms
    ids = tracker.update(polys, motion, (w, h))
    # kecepatan gerak kamera dalam px per 1/30 s (waktu sebenarnya antar frame yang diproses) ~ panjang buram gerak
    blur = shift / max((dt or 0.0) * REF_FPS, 1.0)
    if READ_LOG is not None and getattr(tracker, "doubted", None):
        for tid, why in tracker.doubted:      # kenapa nomor kotak diragukan (untuk analisis kunci AMBIL yang batal)
            READ_LOG.write(f"{time.monotonic():.2f},{tid},,{tracker.state(tid).epoch},stale,"
                           f"\"{why}; camera shift {shift:.1f} px; {len(tracker.doubted)} boxes\"\n")
        READ_LOG.flush()
    if stats is not None:
        stats["blur"] = blur
        stats["moving"] = stats.get("moving", 0) + (blur > max_motion)
    if session is not None:
        session.update(now, ids, polys, tracker, (w, h), motion, blur <= max_motion, frame)
        # a box number dropped by TAKEN in this frame: treat that box as unmatched until the next frame
        ids = [t if t < 0 or t in tracker.tracks else -1 for t in ids]
    if targets and blur <= max_motion:
        # Camera colour can settle after its first frame. Refresh reading hints
        # while the focused view starts; appearance never supplies identity.
        early_hints = (read_order is not None and req is not None and req.diameter is not None and frame_idx < 15
                       and cfg.get("visual", {}).get("early_hint_refresh", True))
        update_hints(frame, groups, ids, tracker, targets, frame_idx, compare=hint_compare, early=early_hints)
        if lock is not None:
            lock.update(now, groups, ids, tracker, need, slots or {}, [b for b, _ in targets], places, (w, h))
    if read_order is not None and worker is not None:
        # Fast visual mode: a read may finish during detection/motion work.
        # Consume it now so its next fresh crop need not wait another frame.
        # Tracker epochs have already been updated, so pre-motion crops cannot
        # revive an uncertain identity.
        for st, epoch, jreq, ev, decision, reason, key, ms, n in worker.drain():
            if req is not None and jreq is not req:
                decision, reason, key, ev.support = redecide(ev, req, cfg, catalog)
            apply_reading(st, ev, decision, reason, key, ms, n, stats=stats, epoch=epoch)
            ocr_ms = ms
    if read_enabled and req is not None and (session is None or session.ocr_allowed):
        n_read = 0
        # kamera bergerak -> frame buram karena gerakan: jangan buang waktu OCR (2-4 s per kotak di CPU laptop)
        still = ocr_all or blur <= max_motion
        if det_big is not None and still:
            # model besar HANYA pada kotak kandidat (pick / CANDIDATE / hint tinggi) -> OBB & size_label lebih
            # presisi tepat di kotak yang sedang diputuskan, tanpa menaikkan biaya tiap frame untuk kotak lain
            groups = refine_candidates(frame, groups, ids, tracker, det_big, session, need,
                                       HINT_MIN, (cascade_cfg or {}).get("pad_frac", 0.25))

        def priority(i):
            if ids[i] < 0:                        # number dropped in this frame (TAKEN): nothing to read, last
                return (True, 9, True, 0.0, 0.0, 0.0)
            st = tracker.state(ids[i])
            c = to_poly(groups[i].box.poly).mean(axis=0)
            off = abs(c[0] / w - 0.5) + abs(c[1] / h - 0.5)        # kotak di tengah layar dulu
            # urutan: kotak AMBIL -> produk/merek sama dengan permintaan tapi ukuran belum pasti (kandidat) -> belum
            # dibaca -> belum terbaca jelas -> sudah pasti (termasuk merek / produk lain: paling akhir)
            rank = {CANDIDATE: 0, READING: 1, CONFIRM: 2}.get(st.stable(need), 3)
            if rank in (1, 2) and st.hint >= HINT_MIN:
                rank = 0.5                        # mirip kotak yang dicari di inventaris: dibaca sebelum yang lain
            pick = session is not None and ids[i] == session.pick
            return (not pick, rank, st.next_ocr_frame > frame_idx, -round(st.hint, 2), round(off, 1),
                    -box_width_px(groups[i].box.poly))

        due = sorted(range(len(groups)), key=priority)
        budget = len(groups) if ocr_all else cfg["ocr"]["max_crops_per_frame"]
        locked = None if ocr_all else lock_order(lock, session.pick if session is not None else None)
        if read_order is not None and not ocr_all:
            locked = read_order(groups, ids, tracker, lock, need)
            if locked and worker is not None and cfg.get("visual", {}).get("drop_stale_reads", True):
                # crops of other boxes queued during the full search would run before the target's next read
                # (D455 22-10, K10: MATCH at 1.10 s, five queued reads of other boxes, second target read 2.79 s)
                getattr(worker, "keep_only", lambda keep: 0)([tracker.state(t) for t in locked if t in tracker.tracks])
        if locked is not None:
            # target lock (src/box_lock.py): ONLY the locked box (and the PICK box) is read, again as soon as its
            # previous reading is done; the other boxes are detected and tracked but not read
            due = [i for t in locked for i in range(len(groups)) if ids[i] == t]
            budget = len(due)
        for i in due:
            if ids[i] < 0:
                continue
            st = tracker.state(ids[i])
            # the locked target may have one read per OCR worker in flight (two consistent readings are needed, so
            # they run side by side instead of one after the other); every other box keeps a single read
            busy = st.pending and not (locked is not None and worker is not None
                                       and cfg.get("visual", {}).get("parallel_target_reads", True)
                                       and st.inflight < getattr(worker, "n_readers", 1))
            if not still or n_read >= budget or busy or (not ocr_all and locked is None
                                                         and st.next_ocr_frame > frame_idx):
                continue
            # kotak AMBIL / kandidat (merek & produk sama, ukuran belum pasti) dibaca ulang lebih sering: bukti keduanya
            # yang ditunggu; kotak lain cukup sesekali
            hot = (session is not None and ids[i] == session.pick) or st.stable(need) == CANDIDATE \
                or (st.hint >= HINT_MIN and st.stable(need) in (READING, CONFIRM))
            st.next_ocr_frame = frame_idx + (cfg["ocr"].get("every_n_frames_candidate", 5) if hot
                                             else cfg["ocr"]["every_n_frames"])
            n_read += 1
            crops = prepare_crops(frame, groups[i], cfg)
            if worker is not None:
                submitted = worker.submit(st, crops)
                st.inflight += int(submitted)
                st.pending = st.inflight > 0
                if not submitted:
                    st.next_ocr_frame = frame_idx + 1      # antrean penuh: coba lagi di frame berikutnya
                continue
            ev, decision, reason, key, ms, n = read_evidence(*crops, reader, cfg, req, catalog)
            apply_reading(st, ev, decision, reason, key, ms, n, stats=stats)
            ocr_ms += ms
    return dets, groups, orphans, ids, det_ms, ocr_ms


def draw(frame, groups, orphans, ids, tracker, req, need, hud, session=None, view="target", lock=None):
    """view "target": with a request only ONE box is drawn: the target once it is PICK (green), before that the
    locked box (white, being read: src/box_lock.py) or, without a lock, the best candidate (blue, one source, not
    verified). view "all": every box with its reading state (diagnosis)."""
    vis = frame.copy()
    ui = hud.get("ui", 1.0)                          # >1 kalau tampilan diperkecil (--view-width): huruf diperbesar
    counts = {s: 0 for s in TAGS}
    if session is not None:
        pick = session.pick
    else:
        pick = pick_fefo({t: tracker.state(t) for t in ids if t >= 0}, need) if req is not None else None
    only_target = view == "target" and req is not None
    for g, tid in zip(groups, ids):
        if not only_target:
            for lab in g.labels:
                draw_poly(vis, lab.poly, COLORS["label"], 1)
        p = to_poly(g.box.poly)
        top = p[np.argmin(p[:, 1])]
        if req is None:
            draw_poly(vis, p, COLORS["stage1"], 2)
            put_label(vis, f"#{tid} box {g.box.conf:.2f}", (top[0], top[1] - 4), COLORS["stage1"], 0.45 * ui)
            continue
        if tid < 0:                                  # gerakan kamera tidak terukur di frame ini: belum dicocokkan
            if not only_target:
                draw_poly(vis, p, COLORS[READING], 1)
            continue
        st = tracker.state(tid)
        s = st.stable(need)
        counts[s] += 1
        held = tid == pick and session is not None and not session.solid
        if only_target:
            if tid == pick:                          # the one bounding box: the verified target
                draw_poly(vis, p, COLORS[CONFIRM] if held else COLORS[MATCH], 5)
                text = (f"TARGET #{tid} {req}" + (" - rechecking" if held else "")
                        + (f" | exp {st.expiry.isoformat()}" if st.expiry and not held else ""))
                put_label(vis, text, (top[0], top[1] - 4), COLORS[CONFIRM] if held else COLORS[MATCH], 0.55 * ui)
            continue
        if held:                                     # dikunci, tapi bacaan terakhir kurang lengkap: jangan diambil
            draw_poly(vis, p, COLORS[CONFIRM], 4)
            text = f"#{tid} PICK? rechecking"
        elif tid == pick:
            draw_poly(vis, p, COLORS[MATCH], 5)
            text = f"#{tid} PICK" + (f" exp {st.expiry.isoformat()}" if st.expiry else "")
        elif st.stale:
            draw_poly(vis, p, COLORS[READING], 1)
            text = f"#{tid} recheck" + (" ..." if st.pending else "")
        elif s == READING and st.history:
            # baru sebagian dari `need` bacaan: tampilkan dugaan sementara, belum boleh dipakai
            d = st.history[-1][0]
            draw_poly(vis, p, COLORS[READING], 1)
            guess = {MATCH: "match", CANDIDATE: "candidate", IGNORED: "not target", CONFIRM: "unsure"}.get(d, "?")
            text = f"#{tid} {guess}? {len(st.history)}/{need}" + (" ..." if st.pending else "")
        else:
            draw_poly(vis, p, COLORS[s], 3 if s in (MATCH, EXPIRED) else 2)
            detail = st.last_reason if s in (CONFIRM, CANDIDATE, EXPIRED) else st.last_text
            text = f"#{tid} {TAGS[s]} {detail[:30]}".strip() + (" ..." if s == READING and st.pending else "")
        label_color = COLORS[CONFIRM] if held else COLORS[MATCH] if tid == pick else COLORS[s]
        if st.hint >= HINT_MIN and tid != pick and s in (READING, CONFIRM, CANDIDATE):
            text += f" | looks like {st.hint_id}"            # petunjuk dari inventaris (belum diverifikasi)
        put_label(vis, text, (top[0], top[1] - 4), label_color, 0.45 * ui)
    locked_tid = lock.tid if lock is not None and lock.active else None
    if only_target and pick is None and locked_tid is not None and locked_tid in ids:
        # target lock: the one box being read (not verified yet)
        g = groups[ids.index(locked_tid)]
        p = to_poly(g.box.poly)
        top = p[np.argmin(p[:, 1])]
        draw_poly(vis, p, COLORS["lock"], 4)
        st = tracker.state(locked_tid)
        put_label(vis, f"LOCKED #{locked_tid} {req} - looks like {lock.box_id}, "
                  + ("1 source only: move closer / scan barcode" if lock.one_source else "verifying")
                  + (f" ({st.combined_sources()})" if st.combined_sources() else ""),
                  (top[0], top[1] - 4), COLORS["lock"], 0.55 * ui)
    elif only_target and pick is None:
        # no verified target yet: show the ONE best candidate, clearly marked as not verified. Ranked by its combined
        # evidence; a box whose evidence does not cover the requested size (e.g. only the brand name read: on a shelf
        # of one brand that is every box) is never shown as the target (task 2, 15-10: 17 such boxes).
        cands = []
        for g, t in zip(groups, ids):
            st = tracker.state(t) if t >= 0 else None
            if st is None or st.stable(need) != CANDIDATE:
                continue
            atoms = frozenset().union(*[a for a, _ in st.support]) if st.support else frozenset()
            score = combined_score(atoms)[0]
            if score >= 1:
                cands.append(((score, len(atoms), len(st.history), -t), g, t, st))
        if cands:
            _, g, tid, st = max(cands, key=lambda c: c[0])
            p = to_poly(g.box.poly)
            top = p[np.argmin(p[:, 1])]
            draw_poly(vis, p, COLORS[CANDIDATE], 4)
            src = st.combined_sources() or "1 source"
            put_label(vis, f"CANDIDATE #{tid} {req} - {src} only, needs a 2nd source"
                      + (f" (+{len(cands) - 1} more)" if len(cands) > 1 else ""),
                      (top[0], top[1] - 4), COLORS[CANDIDATE], 0.55 * ui)
    if not only_target:
        for lab in orphans:
            draw_poly(vis, lab.poly, COLORS["label"], 1)
    rate = (f"shown {hud['real']:.1f} fps" + (f" | input {hud['inrate']:.1f} fps" if hud.get("inrate") is not None
                                                  else "") + f" | process max {hud['fps']:.0f} fps"
            if hud.get("real") is not None else f"FPS {hud['fps']:.1f}")
    lines = [(f"{rate} | detect {hud['det_ms']:.0f} ms | boxes {len(groups)} | "
              f"size_labels {sum(len(g.labels) for g in groups) + len(orphans)}"
              + (f" | sharpness {hud['sharp']:.0f}" if hud.get("sharp") is not None else ""), (40, 40, 40))]
    if hud.get("inv"):
        lines.append((hud["inv"], (120, 60, 0)))
    if hud.get("roi_cut"):
        lines.append((f"SHELF AREA CUTS {hud['roi_cut']} BOX(ES) - press a, draw a wider area "
                      f"(leave one box width beyond the outer boxes)", COLORS[CONFIRM]))
    if session is not None:
        if session.slot is not None and pick not in ids:        # kotak AMBIL tidak terdeteksi: tunjukkan slotnya
            draw_poly(vis, session.slot, COLORS[MATCH], 2)
            q = to_poly(session.slot)
            put_label(vis, f"slot #{pick}", q[np.argmin(q[:, 1])] - (0, 4), COLORS[MATCH], 0.45 * ui)
        if session.watch is not None:
            draw_poly(vis, session.watch[0], COLORS[MATCH], 1)
            q = to_poly(session.watch[0])
            put_label(vis, f"#{session.watch[2]} taken - slot empty", q[np.argmin(q[:, 1])] - (0, 4),
                      COLORS[MATCH], 0.45 * ui)
        lines.append((session.message, PHASE_BGR[session.color]))
        moving = hud.get("moving") and session.phase not in (DITEMUKAN, SELESAI, TIDAK_ADA, RAK_KOSONG)
        detail = "CAMERA MOVING - hold still for 2-3 s so the boxes can be read" if moving else session.detail
        if detail:
            lines.append((detail, (40, 40, 40)))
        if session.warning:
            lines.append((session.warning, COLORS[CONFIRM]))
        if only_target:
            mode = (f"target lock: only #{locked_tid} is read, {len(groups) - 1} other boxes detected, not read"
                    if locked_tid is not None else
                    f"full search: {len(groups)} boxes read in the background" + (f" ({lock.fallback})"
                                                                               if lock is not None and lock.fallback
                                                                               else ""))
            lines.append((f"{mode} | v = show all boxes", (40, 40, 40)))
        else:
            lines.append((f"green PICK {int(pick is not None)} | grey {counts[IGNORED]} not target | yellow "
                          f"{counts[CONFIRM]} unsure | blue {counts[CANDIDATE]} candidate | white {counts[READING]} "
                          f"reading" + (f" | purple {counts[EXPIRED]} expired" if counts[EXPIRED] else "")
                          + f" | OCR {hud['ocr_ms']:.0f} ms | v = target only", (40, 40, 40)))
    elif req is not None:
        lines.append((f"request: {req} | MATCH {counts[MATCH]} | CANDIDATE {counts[CANDIDATE]} | CONFIRM "
                      f"{counts[CONFIRM]} | EXP {counts[EXPIRED]} | reading {counts[READING]} | OCR {hud['ocr_ms']:.0f} ms",
                      (40, 40, 40)))
        if pick is not None:
            st = tracker.state(pick)
            lines.append((f"PICK #{pick}: {st.last_reason[:40]}" + (f" | GTIN {st.gtin}" if st.gtin else "")
                          + (f" | LOT {st.lot}" if st.lot else "") + (f" | exp {st.expiry}" if st.expiry else ""),
                          COLORS[MATCH]))
        elif counts[CANDIDATE]:
            cand = [t for t in ids if t >= 0 and tracker.state(t).stable(need) == CANDIDATE]
            lines.append(("move the camera closer to " + ", ".join(f"#{t}" for t in cand[:4]) + " (candidate) to verify",
                          (40, 40, 40)))
        else:
            lines.append(("target not verified yet", (40, 40, 40)))
    for k, (line, color) in enumerate(lines):
        put_label(vis, line, (10, int((28 + 26 * k) * ui)), color, 0.6 * ui)
    # FPS badge (meeting 15-10: show the speed on the output): frames really shown per second, detector time
    fps_val = hud["real"] if hud.get("real") is not None else hud["fps"]
    det_fps = 1000.0 / hud["det_ms"] if hud.get("det_ms") else 0.0
    badge = f"FPS {fps_val:.1f} | detector {det_fps:.0f} FPS ({hud['det_ms']:.0f} ms)"
    (bw, _), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.9 * ui, 2)
    put_label(vis, badge, (vis.shape[1] - bw - int(16 * ui), int(32 * ui)), (0, 200, 0), 0.9 * ui)
    return vis, counts, pick


def evidence_summary(st) -> str:
    """What was read on a box, for the audit log: sizes read from the text and the REF codes of the stored readings
    (the 60-character text of the last reading alone could not show why a combined PICK was made)."""
    sizes, refs = [], []
    for ev in st.evs:
        if ev is None:
            continue
        t = ev.text
        if t is not None and (t.diameter is not None or t.length is not None):
            d = f"{t.diameter:g}" if t.diameter is not None else "?"
            ln = f"{t.length:g}" if t.length is not None else "?"
            sizes.append(f"{t.product or '?'} {d} x {ln}")
        refs += [h.text for h in ev.refs]
    out = []
    if sizes:
        out.append("text " + ", ".join(dict.fromkeys(sizes)))
    if refs:
        out.append("REF " + ", ".join(dict.fromkeys(refs)))
    return " | ".join(out)


def log_transitions(path, req, ids, tracker, need, pick, session_events=()):
    """Catat sekali setiap kali sebuah kotak menjadi MATCH / KEDALUWARSA / AMBIL, plus peristiwa alur penyeleksi
    (JUMLAH KOTAK, RAK KOSONG, AMBIL, TERAMBIL, TIDAK ADA, BATAL AMBIL, PERINGATAN, PERMINTAAN LAGI)."""
    rows = []
    for tid in ids:
        if tid < 0:
            continue
        st = tracker.state(tid)
        s = "PICK" if tid == pick else st.stable(need)
        if s in ("PICK", MATCH, EXPIRED) and st.logged != s:
            st.logged = s
            rows.append([datetime.now().isoformat(timespec="seconds"), str(req), tid, s, st.last_reason, st.gtin,
                         st.lot, st.expiry.isoformat() if st.expiry else "",
                         " || ".join(x for x in (evidence_summary(st), st.last_text) if x)])
    for _, what, tid, reason, st in session_events:
        rows.append([datetime.now().isoformat(timespec="seconds"), str(req), "" if tid is None else tid, what, reason,
                     st.gtin if st else "", st.lot if st else "",
                     st.expiry.isoformat() if st and st.expiry else "",
                     " || ".join(x for x in (evidence_summary(st), st.last_text) if x) if st else ""])
    if rows:
        new = not path.exists()
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(LOG_FIELDS)
            w.writerows(rows)
        for r in rows:
            print(f"[log] #{r[2]} {r[3]}: {r[4]} {('GTIN ' + r[5]) if r[5] else ''} {('exp ' + r[7]) if r[7] else ''}")


def _mark_taken(inv, req, st) -> str:
    """Kotak TERAMBIL -> entri inventaris yang cocok ditandai 'diambil'. Pilihan: LOT sama (dari barcode), lalu
    tanggal kedaluwarsa sama (barcode / tanggal tercetak), lalu entri yang paling mirip tampilannya (st.hint_id),
    lalu FEFO. -> box_id atau ''."""
    inv.reload()                          # perubahan dari jendela lain (mis. `rak_inventaris kembali`) tidak tertimpa
    cands = inv.candidates(req)
    if not cands:
        return ""
    lot = st.lot if st is not None else ""
    exp = st.expiry.isoformat() if st is not None and st.expiry else ""
    b = next((c for c in cands if lot and c.lot == lot), None) \
        or next((c for c in cands if exp and c.expiry == exp), None) \
        or next((c for c in cands if st is not None and c.box_id == st.hint_id), None) or cands[0]
    b.status, b.taken_at = STATUS_DIAMBIL, datetime.now().isoformat(timespec="seconds")
    inv.save()
    return b.box_id


def is_photo_source(source) -> bool:
    if not source or re.match(r"^[a-z]+://", source, re.I):
        return False
    p = pathlib.Path(source)
    return p.is_dir() or p.suffix.lower() in IMG_EXT


def iter_source(args, cfg, info):
    """(nama, frame, is_photo). Sumber live memberi frame None selama belum ada frame baru."""
    src = args.source
    if is_photo_source(src):
        p = pathlib.Path(src)
        for f in (sorted(x for x in p.iterdir() if x.suffix.lower() in IMG_EXT) if p.is_dir() else [p]):
            yield f.name, cv2.imread(str(f)), True
        return
    if src and not re.match(r"^[a-z]+://", src, re.I):
        # file video (mis. rekaman --record). Default: seperti kamera live - frame yang lewat selama deteksi/OCR
        # dilompati, jadi hasil sama dengan saat live. --all-frames: semua frame diproses (lebih lambat dari aslinya).
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            sys.exit(f"Cannot open video: {src}")
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        times = load_times(src)                     # waktu asli tiap frame dari --record (kalau ada)
        if times is None:
            fps = args.video_fps or cap.get(cv2.CAP_PROP_FPS) or 30.0
            times = [i / fps for i in range(max(n_frames, 1))]
            print(f"video   : {n_frames} frames, assumed {fps:.1f} fps"
                  + ("" if args.video_fps else " (from the file header; old recordings may be slower - use --video-fps)"))
        else:
            print(f"video   : {len(times)} frames, real timing from {pathlib.Path(src).name}.times.csv "
                  f"({(len(times) - 1) / max(times[-1], 1e-6):.1f} fps real)")
        info.update(video_frames=n_frames, video_skipped=0)
        idx, t0 = 0, None
        try:
            while True:
                skip = 0
                if t0 is not None and not args.all_frames:
                    target = times[0] + (time.perf_counter() - t0)       # jam video seiring jam dinding
                    while idx + skip + 1 < len(times) and times[idx + skip + 1] <= target and cap.grab():
                        skip += 1
                ok, frame = cap.read()
                if not ok:
                    break
                if t0 is None:
                    t0 = time.perf_counter()
                idx += skip
                info.update(t=times[min(idx, len(times) - 1)], gap=skip + 1)
                info["video_skipped"] += skip
                idx += 1
                yield None, frame, False
        finally:
            cap.release()
        return
    if src and src.lower().startswith(("http://", "https://")):
        try:
            cap = MjpegReader(src)
        except OSError as e:
            sys.exit(f"Cannot open stream: {src} ({e})\n"
                     "Check on the laptop: scripts/stream_webcam.py is running and the `ssh -N -R ...` tunnel is open.")
    elif src:
        cap = cv2.VideoCapture(src)                              # rtsp:// dan sejenisnya
    else:
        cap, idx, size = open_camera(cfg["camera"], args.camera)
        if cap is None and idx == "realsense":
            sys.exit("Cannot open the RealSense. Plug the USB-C cable into a USB 3 port (check: python scripts/cek_usb_realsense.py "
                     "must say 3.x), close RealSense Viewer, or use a normal webcam: "
                     "--config config/box_pipeline_config_webcam.yaml")
        if cap is None:
            sys.exit("Cannot open the camera. Check the USB webcam cable, close other apps using the camera "
                     "(Zoom, Teams, Camera), or choose one: --camera 0 / --camera 1.")
        want = (int(cfg["camera"]["width"]), int(cfg["camera"]["height"]))
        if size and size != want:
            hint = ("the RealSense uses the nearest colour profile its model supports (D455 max 1280x800); "
                    "smaller frames give box text fewer pixels -> move the camera closer" if idx == "realsense"
                    else "laptop camera is max 640x480 - is the external webcam plugged in?")
            print(f"WARNING: camera #{idx} gives {size[0]}x{size[1]}, not {want[0]}x{want[1]} ({hint})")
    if not cap.isOpened():
        sys.exit("Cannot open the camera / stream. Try --camera 1, close other apps using the "
                 "camera, or (Linux) check `ls /dev/video*`.")
    rec = info.get("recorder")
    live = info["live"] = LatestFrame(cap, on_frame=rec.write if rec is not None else None)
    try:
        while True:
            frame = live.get(0.5)
            if frame is None:
                if live.ended:
                    break
                yield None, None, False
                continue
            if "size" not in info:
                info["size"] = f"{frame.shape[1]}x{frame.shape[0]}"
                print(f"camera  : {info['size']}")
            info.update(t=live.t, gap=live.gap)
            yield None, frame, False
    finally:
        live.stop()


def pick_output(out_dir, req, tid, ids, groups, frame, st, box_id="", reader=None):
    """PICK -> crops of the box (spine, barcode, size label: src/box_crops.py) + structured output, saved to
    out_dir/<time>_<box>/ -> (panel image, extra grasp.jsonl fields). Response to the review, Figure 2."""
    from src.box_barcode import decode_gs1
    from src.box_crops import panel, pick_crops
    from src.box_verifier import brand_of
    if tid not in ids:
        return None, {}
    crops = pick_crops(frame, groups[ids.index(tid)], decode_gs1)
    ref = next((h.text for ev in reversed(list(st.evs)) if ev is not None for h in ev.refs
                if h.product == req.product and h.diameter == req.diameter and h.length == req.length), "")
    fields = {"item": req.product, "brand": brand_of(req.product),
              "size": f"{req.diameter:g} x {req.length:g} mm" if req.diameter is not None else "",
              "REF": ref, "GTIN": st.gtin, "LOT": st.lot, "expiry": st.expiry.isoformat() if st.expiry else "",
              "barcode": ("decoded " + crops["barcode_text"][:22]) if crops["barcode_decoded"] else
                         "located, not decoded" if crops["barcode"] is not None else "not found",
              "verified by": st.combined_sources() or st.last_reason[:30],
              "box": f"#{tid}" + (f" = {box_id}" if box_id else "")}
    pnl = panel(crops, fields, reader=reader)
    d = out_dir / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{tid}"
    d.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(d / "spine.png"), crops["spine"])
    if crops["barcode"] is not None:
        cv2.imwrite(str(d / "barcode.png"), crops["barcode"])
    for k, lab in enumerate(crops["size_labels"], 1):
        cv2.imwrite(str(d / f"size_label_{k}.png"), lab)
    cv2.imwrite(str(d / "panel.png"), pnl)
    extra = {"barcode_px": crops["barcode_px"], "barcode_decoded": crops["barcode_decoded"],
             "barcode_text": crops["barcode_text"]}
    if crops["barcode_px"] is not None:
        extra["barcode_center_px"] = np.asarray(crops["barcode_px"]).mean(axis=0).round(1).tolist()
    (d / "result.json").write_text(json.dumps({"request": str(req), **fields, **extra}, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
    print(f"[crops] #{tid}: spine + barcode ({'decoded' if crops['barcode_decoded'] else 'located' if crops['barcode'] is not None else 'not found'})"
          f" + {len(crops['size_labels'])} size label(s) -> {d}")
    return pnl, extra


def write_grasp(path, req, tid, ids, groups, frame, live, extra=None):
    """PICK -> one JSON line with the grasp data of the box (pixels always; 3D when the RealSense streams depth).
    extra = barcode position from pick_output (with depth also its 3D point, for the scanner on the arm)."""
    from src.box_grasp import grasp_info
    if tid not in ids:
        return
    i = ids.index(tid)
    depth = live.depth_for(frame) if hasattr(live, "depth_for") else None
    intr = live.intrinsics_for(frame) if hasattr(live, "intrinsics_for") else None
    extra = dict(extra or {})
    no_grip = [lab.poly for lab in groups[i].labels]
    if extra.get("barcode_px") is not None:
        no_grip.append(extra["barcode_px"])
    g = grasp_info(groups[i].box.poly, depth, intr,
                   neighbours=[gr.box.poly for j, gr in enumerate(groups) if j != i and ids[j] != -1],
                   no_grip=no_grip)
    if extra.get("barcode_px") is not None and depth is not None and intr is not None:
        extra["barcode_xyz_m"] = grasp_info(extra["barcode_px"], depth, intr)["xyz_m"]
    row = {"time": datetime.now().isoformat(timespec="seconds"), "request": str(req), "track": tid, "status": "PICK",
           "frame_size": [int(frame.shape[1]), int(frame.shape[0])], "intrinsics": intr, **g, **extra}
    path.parent.mkdir(parents=True, exist_ok=True)
    if depth is not None and intr is not None:
        # GraspGen-X takes a segmented point cloud, not a box: object + labelled scene cloud next to the JSON line
        from src.box_grasp import save_pointcloud_npz
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        cloud = save_pointcloud_npz(path.parent / f"grasp_{tid}_{stamp}.npz", groups[i].box.poly, depth, intr,
                                    neighbours=[gr.box.poly for j, gr in enumerate(groups) if j != i and ids[j] != -1],
                                    frame_size=[int(frame.shape[1]), int(frame.shape[0])])
        row["pointcloud"] = cloud
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + chr(10))
    if g["xyz_m"] is not None:
        x, y, z = g["xyz_m"]
        print(f"[grasp] #{tid}: camera xyz {x:+.3f} {y:+.3f} {z:.3f} m | spine {g['spine_width_mm']} x {g['spine_length_mm']} mm"
              f" | gap L {g['gap_left_mm']} R {g['gap_right_mm']} mm | depth valid {g['depth_valid']:.0%} -> {path.name}")
    else:
        print(f"[grasp] #{tid}: pixels only (no valid paired depth; RealSense --depth required) -> {path.name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/box_pipeline_config.yaml")
    ap.add_argument("--weights", default=None, help="override model.weights (.onnx atau .pt)")
    ap.add_argument("--imgsz", default=None,
                    help='override model.imgsz: "960" atau "544,960" (tinggi,lebar; model ekspor: harus sama dengan ekspor)')
    ap.add_argument("--device", default=None, help='override model.device: "intel:gpu.0", "intel:cpu", "cpu", "0"')
    ap.add_argument("--request", default=None,
                    help='mis. "angiolite,2.5,29" (produk,diameter,panjang) atau "permanent sled bag"')
    ap.add_argument("--camera", default=None,
                    help='nomor kamera (0, 1, ...) atau "auto" = resolusi terbesar; default dari config camera.index')
    ap.add_argument("--source", default=None,
                    help="foto / folder foto / video / URL stream (http://127.0.0.1:8090/video.mjpg), pengganti webcam")
    ap.add_argument("--no-window", action="store_true", help="jangan buka jendela (foto: hanya simpan hasil)")
    ap.add_argument("--depth", action="store_true",
                    help="RealSense: also stream depth (aligned to colour); every PICK writes 3D grasp data to grasp.jsonl")
    ap.add_argument("--no-lock", action="store_true",
                    help="turn the target lock off: every box is read (before 16-10); default: with an inventory only "
                         "the box that looks like the requested one is read (src/box_lock.py)")
    ap.add_argument("--lock-only", action="store_true",
                    help="visual target tracking only: one outline, no PICK/TAKEN, grasp or inventory updates")
    ap.add_argument("--verify-target", action="store_true",
                    help="focused two-source verification with observed crops; no PICK/TAKEN or inventory writes")
    ap.add_argument("--evidence-photos", default=None,
                    help="focused modes: directory for automatic and manual paired camera/view photos")
    ap.add_argument("--view", choices=("target", "all"), default="target",
                    help="target (default): with a request only the target box is drawn, once verified; "
                         "all: every detected box with its reading state (diagnosis). Key v switches while running")
    ap.add_argument("--max-frames", type=int, default=0, help="berhenti setelah N frame (uji / perbandingan)")
    ap.add_argument("--record", default=None,
                    help="simpan frame kamera ASLI (tanpa anotasi) ke video .mp4, untuk diputar ulang dengan --source "
                         "dan untuk data latih jarak dekat")
    ap.add_argument("--record-vis", default=None,
                    help="save the ANNOTATED view (boxes, labels, status lines) to an .mp4 - evidence for reports; "
                         "works live and on replays of --record videos")
    ap.add_argument("--record-vis-fps", type=float, default=6.0,
                    help="frame rate of the --record-vis video (default 6 = about the processing rate on the laptop)")
    ap.add_argument("--all-frames", action="store_true",
                    help="sumber file video: proses SEMUA frame (default: lompati frame seperti kamera live)")
    ap.add_argument("--video-fps", type=float, default=0.0,
                    help="fps sebenarnya dari rekaman tanpa file .times.csv (mis. 10.7), kalau beda dari tulisan di file")
    ap.add_argument("--qty", type=int, default=1, help="berapa kotak yang diminta (default 1)")
    ap.add_argument("--expected", type=int, default=0,
                    help="jumlah kotak di rak kalau diketahui (mis. 20). Kalau terdeteksi lebih sedikit, sistem tidak "
                         "akan menyimpulkan TIDAK ADA")
    ap.add_argument("--inventaris", default=None,
                    help="inventaris rak hasil scripts/rak_inventaris.py (mis. data/rak/inventaris.csv): kotak yang "
                         "dicari diketahui lebih dulu dan dicari lewat ciri tampilannya (tetap ketemu walau dipindah)")
    ap.add_argument("--debug-readings", default=None, help="CSV: satu baris per bacaan OCR (diagnosa)")
    ap.add_argument("--roi", default=None,
                    help='area rak "x1,y1,x2,y2" (pecahan 0-1) atau "none". Tanpa ini, kamera live memakai area yang '
                         f"dipilih dengan tombol a ({ROI_FILE}). Deteksi di luar area diabaikan (kamera tripod)")
    ap.add_argument("--view-width", type=int, default=None,
                    help="lebar jendela tampilan (mis. 1280 lewat Remmina supaya RDP lancar); pemrosesan tetap resolusi "
                         "penuh. Default dari config output.view_width, 0 = ukuran asli")
    ap.add_argument("--rencana", default=None,
                    help="stress test: file rencana dari scripts/stress_plan.py (permintaan bergiliran, jeda ganti "
                         "formasi). Mengganti --request")
    ap.add_argument("--waktu-per-barang", type=float, default=90.0,
                    help="stress test: batas waktu per barang (detik); belum AMBIL -> dilewati dan dicatat")
    ap.add_argument("--until-taken", action="store_true",
                    help="with --rencana: an item ends only when the box is TAKEN (empty slot verified), then the next request of the list starts. Without it an item ends at PICK (boxes stay on the shelf)")
    ap.add_argument("--log-stress", default=None, help="stress test: CSV hasil per barang (mis. results/stress_01.csv)")
    ap.add_argument("--pakai-ulang-bacaan", action="store_true",
                    help="stress test: bacaan rak dari barang sebelumnya dipakai lagi (seperti operasi biasa). "
                         "Default: tiap barang dibaca dari nol supaya waktu per kotak bisa dibandingkan")
    args = ap.parse_args()
    if args.lock_only and args.verify_target:
        ap.error("choose --lock-only or --verify-target")
    if args.evidence_photos and not (args.lock_only or args.verify_target):
        ap.error("--evidence-photos requires --verify-target or --lock-only")
    if args.lock_only or args.verify_target:
        from src.box_target_view import run
        return run(args)
    stress = None
    if args.rencana:
        try:
            stress = StressRun(load_plan(resolve(args.rencana)), args.waktu_per_barang,
                               resolve(args.log_stress) if args.log_stress else None,
                               until_taken=args.until_taken)
        except (OSError, ValueError) as e:
            sys.exit(f"Cannot read the stress test plan: {e}")
        args.request = stress.first_request()
        stress.advance()
        while stress.current.kind != "req":         # jeda sebelum permintaan pertama tidak berarti apa-apa
            stress.advance()
        print(f"stress  : {stress.n_req} requests from {args.rencana}, {args.waktu_per_barang:g} s per item"
              + (f", hasil -> {args.log_stress}" if args.log_stress else ""))
    if args.record and args.source and not re.match(r"^[a-z]+://", args.source, re.I):
        sys.exit("--record is only for a live camera / stream (a file source is already a recording / photo)")
    if args.debug_readings:
        global READ_LOG
        READ_LOG = open(args.debug_readings, "w", encoding="utf-8")
        READ_LOG.write("t,track,job_epoch,epoch,decision,identity,teks,ocr_ms,ocr_calls\n")

    cfg = load_config(resolve(args.config))
    if args.depth:
        cfg["camera"]["depth"] = True
    req, orders = None, None
    if args.request:
        try:
            items = parse_order(args.request, cfg.get("catalog"))
        except ValueError as e:
            sys.exit(f"Request not understood: {e}")
        if args.qty > 1 and len(items) == 1 and items[0].qty == 1:
            items[0].qty = args.qty
        orders = OrderQueue(items)
        req = orders.start_next().req
        print("request understood as: " + "; ".join(describe_request(i.req) + (f" x{i.qty}" if i.qty > 1 else "")
                                                        for i in items), flush=True)
    if args.imgsz:
        size = [int(v) for v in args.imgsz.split(",")]
        cfg["model"]["imgsz"] = size[0] if len(size) == 1 else size
    if args.device:
        cfg["model"]["device"] = args.device
    weights = resolve(args.weights or cfg["model"]["weights"])
    if not weights.exists():
        sys.exit(f"Model not found: {weights}\nCopy best.pt from the server to {weights} first.")
    print(f"loading model {weights.name} on {cfg['model']['device']} "
          f"(the first time on a GPU can take 10-60 s, wait for the window) ...", flush=True)
    t_load = time.perf_counter()
    det = BoxDetector(str(weights), cfg["model"]["task"], cfg["model"]["imgsz"], cfg["model"]["device"],
                      cfg["model"]["conf"], cfg["model"]["iou"], cfg["classes"],
                      fixed_input=bool(cfg["model"].get("fixed_input", False)))
    cfg["model"]["imgsz"], cfg["model"]["device"] = det.imgsz, det.device
    cascade_cfg = cfg["model"].get("cascade") or {}
    det_big = None
    if cascade_cfg.get("enabled"):
        big_weights = resolve(cascade_cfg["weights"])
        if not big_weights.exists():
            sys.exit(f"Cascade (large) model not found: {big_weights}")
        det_big = BoxDetector(str(big_weights), cfg["model"]["task"], cascade_cfg.get("imgsz", 1280),
                              cascade_cfg.get("device", cfg["model"]["device"]), cfg["model"]["conf"],
                              cfg["model"]["iou"], cfg["classes"])
        print(f"[kaskade] model besar {big_weights.name} aktif untuk kotak kandidat "
              f"(imgsz {det_big.imgsz}, {det_big.device})")
    photo_mode = is_photo_source(args.source)
    roi = None if photo_mode else load_roi(
        args.roi, live=not args.source or bool(re.match(r"^[a-z]+://", args.source, re.I)))
    n_workers = 1 if photo_mode else max(int(cfg["ocr"].get("workers", 1)), 1)
    # tiap mesin OCR dapat bagian core sendiri (mesin paralel yang semuanya memakai semua core saling berebut)
    ocr_threads = int(cfg["ocr"].get("threads", 0)) or max(1, (os.cpu_count() or 2) // n_workers)
    ocr_cuda = str(cfg["ocr"].get("device", "cpu")).lower() == "cuda"

    def new_reader():
        return SizeTextReader(cfg["ocr"]["engine"], cfg["ocr"]["retry_flip_below"], threads=ocr_threads,
                              use_cuda=ocr_cuda, backend=cfg["ocr"].get("backend", "onnxruntime"),
                              fast_lines=bool(cfg["ocr"].get("fast_lines", False)))

    reader = new_reader() if req else None
    catalog = None
    if req is not None:
        cat_path = resolve(cfg.get("verify", {}).get("catalog_csv", "data/gtin_catalog.csv"))
        catalog = Catalog(cat_path)
        n_ok = sum(1 for e in catalog.entries.values() if e.verified)
        print(f"katalog : {cat_path.name}: {len(catalog.entries)} GTIN, {n_ok} terverifikasi"
              + ("" if n_ok else "  (barcodes cannot be used for MATCH yet - verify them with scripts/enroll_gtin.py)"))
        if catalog.gtins_for(req.product, req.diameter, req.length):
            print(f"          GTIN for this request: {', '.join(catalog.gtins_for(req.product, req.diameter, req.length))}")
    inv = Inventory(resolve(args.inventaris)) if args.inventaris else None
    if inv is not None and not inv.boxes:
        sys.exit(f"Inventory empty / missing: {inv.path}. Run scripts/rak_inventaris.py pindai + cek first.")
    slots: dict = {}                                     # inventory box -> slot order (target lock)
    places: dict = {}                                    # inventory box -> (x, y, width) in the frame (target lock)
    lock_on = not args.no_lock and cfg.get("selection", {}).get("lock_target", True)

    def new_lock(tg):
        """Target lock for a request whose box is in the inventory (src/box_lock.py); None = read every box."""
        return TargetLock(n_shelf=args.expected or 0) if lock_on and tg and not photo_mode else None

    def inv_targets(r):
        """Kotak inventaris (terverifikasi perawat) untuk permintaan r -> (ciri tampilan, baris info layar); the slot
        order of every inventory box goes to `slots` (target lock, src/box_lock.py)."""
        global EXPIRY_ALLOWED
        EXPIRY_ALLOWED = None
        # request for one dated box: MATCH only once that printed date is read (src/box_verifier.REQUIRED_EXPIRY)
        box_verifier.REQUIRED_EXPIRY = getattr(r, "expiry", None)
        if inv is None or r is None:
            return [], ""
        slots.clear()
        slots.update(as_slot_map(inv.boxes.values()))
        places.clear()
        places.update(as_place_map(inv.boxes.values()))
        inv.reload()
        cands = inv.candidates(r)
        EXPIRY_ALLOWED = {b.expiry_date() for b in cands if b.expiry_date()} or None
        if not cands:
            line = f"INVENTORY: no verified {describe_request(r)} on the shelf - searching anyway"
        else:
            line = "INVENTORY: " + ", ".join(f"{b.box_id}" + (f" exp {b.expiry}" if b.expiry else "")
                                              for b in cands[:4]) + f" ({len(cands)} boxes, FEFO: {cands[0].box_id} first)"
        print(f"[inventory] {line[11:]}")
        return [(b.box_id, b.signature()) for b in cands if b.signature() is not None], line

    worker = None
    if req and not photo_mode:
        worker = OcrWorker([reader] + [new_reader() for _ in range(n_workers - 1)], cfg, req, catalog)
    view_width = int(args.view_width if args.view_width is not None else cfg["output"].get("view_width", 0) or 0)
    scan = {"busy": False, "card": None, "until": 0.0, "reader": None}   # tombol b: pindai detail satu kotak

    def start_scan(img):
        """Pindai seluruh gambar (semua barcode / DataMatrix / QR + semua teks) di thread latar."""
        def run():
            try:
                if scan["reader"] is None:
                    scan["reader"] = new_reader()
                cat = catalog or Catalog(resolve(cfg.get("verify", {}).get("catalog_csv", "data/gtin_catalog.csv")))
                card = scan_box(img, scan["reader"], cfg, req, cat)
                out = screens / "pindai"
                out.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                cv2.imwrite(str(out / f"{stamp}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                (out / f"{stamp}.json").write_text(json.dumps(card, ensure_ascii=False, indent=1, default=str),
                                                   encoding="utf-8")
                print("[scan]")
                for line in card_lines(card):
                    print("  " + line)
                print(f"  -> {out / stamp}.jpg / .json")
                scan.update(card=card, until=time.monotonic() + 15.0)
            except Exception as e:  # noqa: BLE001 - pindai gagal tidak boleh menghentikan video
                print(f"[scan] failed: {type(e).__name__}: {e}")
            finally:
                scan["busy"] = False
        scan["busy"] = True
        threading.Thread(target=run, daemon=True).start()
    need = cfg["matching"]["require_consistent"]
    global EXPIRY_NEED
    EXPIRY_NEED = need
    tracker = SimpleTracker(history=cfg["matching"]["history"])
    screens = resolve(cfg["output"]["screens_dir"])
    screens.mkdir(parents=True, exist_ok=True)
    log_path = resolve(cfg["output"]["log_csv"])
    verify_log = resolve(cfg["output"].get("verify_log_csv", "results/verify_log.csv"))
    grasp_log = verify_log.parent / "grasp.jsonl"     # one JSON line per PICK for the arm team (src/box_grasp.py)
    view = args.view                                   # "target" = only the target box is drawn; key v switches

    print(f"model   : {weights.name} ({cfg['model']['task']}, imgsz {cfg['model']['imgsz']}, "
          f"device {cfg['model']['device']}), ready in {time.perf_counter() - t_load:.0f} s")
    print(f"mode    : {'Stage 2 - request ' + str(req) if req else 'Stage 1 - generic detection'}"
          + (f" (OCR {getattr(reader, 'backend', '')} + barcode in {n_workers} background thread(s) x {ocr_threads} cores"
             + (", GPU" if ocr_cuda else "") + ")" if worker else ""))

    motion_est = None if photo_mode else MotionEstimator()
    recorder = None if photo_mode or not args.record else VideoRecorder(resolve(args.record),
                                                                        cfg["camera"].get("fps", 30))
    session = None
    if req is not None and not photo_mode:
        session = SelectionSession(req, need, orders.current.qty, cfg.get("selection"), args.expected)
        print(f"flow    : check shelf -> count boxes -> find {orders.current.qty} x {req}"
              + (f" (shelf holds {args.expected} boxes)" if args.expected else "")
              + " | key r = same request again")
    all_events = []
    new_requests: queue.Queue = queue.Queue()
    if session is not None and sys.stdin is not None and sys.stdin.isatty():
        def read_stdin():
            # a NUMBER from the box list (scripts/demo_daftar_kotak.py) is turned into its request text; ? = list
            box_list = None
            if args.inventaris and pathlib.Path(args.inventaris).exists():
                sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
                from demo_daftar_kotak import groups, show
                box_list = groups(pathlib.Path(args.inventaris))
            for line in sys.stdin:
                s = line.strip()
                if not s:
                    continue
                if box_list is not None and s in ("?", "list", "daftar"):
                    show(box_list)
                    continue
                if box_list is not None and s.lstrip("+").isdigit():
                    plus, n = ("+" if s.startswith("+") else ""), str(int(s.lstrip("+")))
                    hit = [g for g in box_list if g["no"] == n]
                    if not hit:
                        print(f"[request] no number {n} in the list (? = show the list)")
                        continue
                    print(f"[request] #{n} -> {hit[0]['text']}")
                    s = plus + hit[0]["text"]
                new_requests.put(s)
        threading.Thread(target=read_stdin, daemon=True).start()
        print("new request: type it in this terminal and press Enter at any time, e.g. pilih terumo accuforce diameter "
              "2.75 panjang 20 | several items: angiolite 2.5 29; accuforce 2.75 20 jumlah 2 | prefix + = "
              "add to the queue | lewati = next item | a NUMBER from the box list (? = list)")
    targets, inv_line = inv_targets(req)
    lock = new_lock(targets)
    if lock is not None and session is not None:
        session.start_searching()                      # the locked box is read at once; counting goes on meanwhile
        print("lock    : target lock ON - only the box that looks like the requested one is read (--no-lock = all)")
    t_req, found_times = None, []           # waktu permintaan dimulai; (permintaan, detik sampai AMBIL pertama)
    lock_times = []                         # (permintaan, detik sampai kotak pertama dikunci)
    panel_state = {"img": None, "until": 0.0, "req": "", "reader": None}   # crops panel shown after a PICK
    tidak_ada_since = None

    def switch(item, now, why):
        """Barang berikutnya / permintaan baru. Bacaan rak TIDAK dibuang: bukti tiap kotak diputuskan ulang untuk
        permintaan baru (TrackState.redecide); dulu semua nomor kotak dilupakan dan rak dibaca dari nol lagi."""
        nonlocal req, session, targets, inv_line, t_req, tidak_ada_since, lock
        req = item.req
        if worker is not None:
            worker.req = req
        kept = sum(tracker.state(t).redecide(lambda ev: redecide(ev, req, cfg, catalog)) for t in list(tracker.tracks))
        session = SelectionSession(req, need, item.qty, cfg.get("selection"), args.expected)
        session.events.append((now, why, None, str(item) + f" | readings of {kept} boxes reused", None))
        print(f"[{why.lower()}] {orders.describe()} (readings of {kept} boxes reused)")
        targets, inv_line = inv_targets(req)
        lock = new_lock(targets)
        if lock is not None:
            session.start_searching()
        t_req, tidak_ada_since = now, None
    shown = collections.deque(maxlen=60)   # waktu frame yang benar-benar ditampilkan (fps nyata di HUD)
    t_first = None                      # waktu frame pertama: peristiwa dicetak dalam detik sejak mulai
    stats = {"frames": 0, "det_ms": 0.0, "loop_s": 0.0, "ocr_calls": 0, "ocr_ms": 0.0, "reads": 0, "slow": 0,
             "sharp": [], "blur": 0.0, "moving": 0}
    fps, frame_idx, wall0, last_sharp, prev_now = 0.0, 0, None, None, None
    last_counts, pick = {}, None
    info = {"recorder": recorder}
    vis_out = {"w": None, "path": None, "n": 0}
    stress_pause_t, stress_done, stress_started = None, False, False
    stress_tty = sys.stdin is not None and sys.stdin.isatty()

    def stress_next(now):
        """Langkah rencana stress berikutnya: permintaan baru atau jeda. False = rencana selesai."""
        nonlocal orders, stress_pause_t
        while True:
            step = stress.advance()
            if step is None:
                return False
            if step.kind == "pause":
                stress_pause_t = now
                print(f"\n[stress] JEDA: {step.text}\n         "
                      + ("type lanjut and Enter in this terminal to continue" if stress_tty
                         else "(not a terminal: continues automatically after 5 s)"), flush=True)
                return True
            try:
                item = parse_order(step.text, cfg.get("catalog"))[0]
            except ValueError as e:
                print(f"[stress] request not understood, skipped: {step.text} ({e})")
                stress.start_item(now, stats)
                stress.finish_item(now, "TIDAK JELAS", stats, None)
                continue
            orders = OrderQueue([item])
            if not args.pakai_ulang_bacaan:
                tracker.reset()                       # tiap barang dibaca dari nol: waktu per kotak jujur
            switch(orders.start_next(), now, "STRESS")
            stress.start_item(now, stats)
            return True

    def stress_finish(now, result):
        found = stress._found
        teks = tracker.state(found[1]).last_text if found and result == "PICK" and found[1] in tracker.tracks else ""
        row = stress.finish_item(now, result, stats, getattr(session, "shelf_n", None), teks)
        print(f"[stress] {row['no']}/{stress.n_req} {row['permintaan']}: {result} {row['detik']} s"
              + (f" #{row['kotak']} ({row['bukti']})" if row["kotak"] != "" else "")
              + (f", rechecks {row['cek_ulang']}" if row["cek_ulang"] else "")
              + (f", {row['ms_per_bacaan']} ms/read" if row["ms_per_bacaan"] else ""), flush=True)
    for name, frame, is_photo in iter_source(args, cfg, info):
        if frame is None:
            if not args.no_window:
                cv2.waitKey(1)                               # jendela tetap merespons sambil menunggu frame
            continue
        if wall0 is None:
            wall0 = time.perf_counter()
        t0 = time.perf_counter()
        if is_photo:
            tracker = SimpleTracker(history=cfg["matching"]["history"])   # tiap foto berdiri sendiri
        now = info.get("t", time.monotonic())
        while session is not None and not new_requests.empty():
            text = new_requests.get()
            if stress is not None:
                low = text.strip().lower()
                if stress.waiting and low in ("lanjut", "l", "ok", "y", "ya"):
                    tracker.reset()                   # formasi berubah: nomor kotak lama tidak dipakai lagi
                    if motion_est is not None:
                        motion_est.reset()
                    stress_done = not stress_next(now)
                elif not stress.waiting and low in ("lewati", "skip"):
                    stress_finish(now, "DILEWATI")
                    stress_done = not stress_next(now)
                else:
                    print("[stress] during the stress test: type lanjut (in a pause) or lewati (skip the current item)")
                continue
            try:
                kind, items = order_command(text, cfg.get("catalog"))
            except ValueError as e:
                print(f"[request] not understood, ignored (order unchanged): {e}")
                continue
            if kind == "add":
                orders.add(items)
                print(f"[pesanan] ditambahkan | {orders.describe()}")
                continue
            if kind == "skip" and not orders.pending:
                print("[order] no next item - still searching " + str(orders.current))
                continue
            if session.phase == DITEMUKAN and session.pick is not None and t_first is not None:
                # kotak yang sedang dikunci ditinggalkan: TERAMBIL-nya tidak akan tercatat
                all_events.append((now - t_first, "PERMINTAAN DIGANTI", session.pick,
                                   f"AMBIL {req} ditinggalkan sebelum terambil"))
                print(f"[pesanan] AMBIL #{session.pick} {req} ditinggalkan sebelum terambil")
            orders.finish(len(session.taken), "DILEWATI" if kind == "skip" else "DIGANTI")
            if kind == "replace":
                orders.replace(items)
            switch(orders.start_next(), now, "NEW REQUEST")
        t_first = now if t_first is None else t_first
        t_req = now if t_req is None else t_req
        if stress is not None and not stress_started:
            stress.start_item(now, stats)
            stress_started = True
        dt, prev_now = (None if prev_now is None else now - prev_now), now
        dets, groups, orphans, ids, det_ms, ocr_ms = process(
            frame, det, reader, tracker, req, cfg, frame_idx, ocr_all=is_photo, stats=stats, worker=worker,
            catalog=catalog, motion_est=None if is_photo else motion_est, need=1 if is_photo else need,
            dt=dt, session=session, now=now, targets=targets, roi=roi,
            det_big=det_big, cascade_cfg=cfg["model"].get("cascade"), lock=lock, slots=slots, places=places)
        if lock is not None and lock.log:
            for t_l, text in lock.log:
                print(f"[lock] {t_l - t_req:5.1f} s after the request: {text}")
                if lock.first == t_l and "locked" in text:
                    lock_times.append((str(req), t_l - t_req))
            lock.log.clear()
        sharp = None if is_photo or frame_idx % 5 else sharpness(frame)
        if sharp is not None:
            stats["sharp"].append(sharp)
            last_sharp = sharp
        hud = {"fps": fps, "det_ms": det_ms, "ocr_ms": ocr_ms,
               "sharp": None if is_photo else last_sharp,
               "moving": stats["blur"] > cfg["ocr"].get("max_motion_px", 6),
               "roi_cut": stats.get("roi_cut", 0),
               "ui": max(1.0, frame.shape[1] / view_width) if view_width else 1.0,
               "inv": " | ".join(x for x in (
                   stress.status(now) if stress is not None else "",
                   f"{inv_line} | {now - t_req:.1f} s since request" if inv_line else "")
                   if x),
               **rates(shown, info)}
        vis, last_counts, pick = draw(frame, groups, orphans, ids, tracker, req, 1 if is_photo else need, hud,
                                      session, view, lock)
        if roi is not None:
            H, W = frame.shape[:2]
            cv2.rectangle(vis, (int(roi[0] * W), int(roi[1] * H)), (int(roi[2] * W), int(roi[3] * H)), (160, 160, 160), 1)
        if panel_state["img"] is not None and now < panel_state["until"] and panel_state["req"] == str(req):
            overlay(vis, panel_state["img"])               # crops of the PICK box: spine, barcode, size label, output
        if args.record_vis and not is_photo:
            # annotated video (boxes, labels, status) exactly as shown on screen: evidence for reports
            if vis_out["w"] is None:
                p = resolve(args.record_vis)
                p.parent.mkdir(parents=True, exist_ok=True)
                vis_out["w"] = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), args.record_vis_fps,
                                               (vis.shape[1], vis.shape[0]))
                vis_out["path"] = p
            vis_out["w"].write(vis)
            vis_out["n"] += 1
        if req is not None:
            events = session.drain_events() if session is not None else []
            all_events += [(now - t_first, e[1], e[2], e[3]) for e in events]
            log_transitions(verify_log, req, ids, tracker, 1 if is_photo else need,
                            None if session is not None else pick, events)
            for _, what, tid, _, est in events:
                if what == "PICK":
                    if panel_state["reader"] is None:
                        panel_state["reader"] = new_reader()       # turns the size label crop readable
                    pnl, extra = pick_output(screens / "pick", req, tid, ids, groups, frame, tracker.state(tid),
                                             lock.box_id if lock is not None and lock.tid == tid else "",
                                             panel_state["reader"])
                    write_grasp(grasp_log, req, tid, ids, groups, frame, info.get("live"), extra)
                    if pnl is not None:
                        panel_state.update(img=pnl, until=now + PANEL_S, req=str(req))
                if what == "PICK" and (not found_times or found_times[-1][0] != (str(req), t_req)):
                    found_times.append(((str(req), t_req), now - t_req))
                    print(f"[time] {req}: box #{tid} found and verified {now - t_req:.1f} s after the request")
                if what == "TAKEN" and inv is not None:
                    taken = _mark_taken(inv, req, est)
                    if taken:
                        print(f"[inventory] {taken} marked taken -> {inv.path.name}")
            if stress is not None and session is not None and not stress_done:
                stress.on_events(events)
                if stress.waiting:
                    if not stress_tty and now - (stress_pause_t or now) >= 5.0:
                        tracker.reset()
                        stress_done = not stress_next(now)
                else:
                    result = stress.check(now, session.phase, session.pick)
                    if result is not None:
                        stress_finish(now, result)
                        stress_done = not stress_next(now)
            if session is not None and orders is not None and orders.pending:
                # barang berikutnya dalam pesanan: sesudah SELESAI, atau TIDAK ADA bertahan NEXT_AFTER_TIDAK_ADA_S
                tidak_ada_since = (tidak_ada_since or now) if session.phase == TIDAK_ADA else None
                if session.phase == SELESAI or (tidak_ada_since is not None
                                                and now - tidak_ada_since >= NEXT_AFTER_TIDAK_ADA_S):
                    orders.finish(len(session.taken), session.phase)
                    switch(orders.start_next(), now, "PERMINTAAN BERIKUTNYA")
            for _, what, tid, _, _ in events:           # bukti audit: gambar beranotasi tiap peristiwa penting
                if what in ("PICK", "TAKEN", "NOT FOUND", "SHELF EMPTY", "PICK CANCELLED", "WARNING"):
                    ev_dir = screens / "peristiwa"
                    ev_dir.mkdir(parents=True, exist_ok=True)
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    cv2.imwrite(str(ev_dir / f"{stamp}_t{now - t_first:07.1f}_{what.replace(' ', '_')}"
                                              f"{'' if tid is None else '_' + str(tid)}.jpg"), vis,
                                [cv2.IMWRITE_JPEG_QUALITY, 85])
        loop = time.perf_counter() - t0
        fps = 1.0 / loop if fps == 0 else 0.9 * fps + 0.1 * (1.0 / max(loop, 1e-6))
        shown.append(time.perf_counter())
        stats["frames"] += 1
        stats["det_ms"] += det_ms
        stats["loop_s"] += loop
        if loop > SLOW_S and not is_photo:
            stats["slow"] += 1
            print(f"[slow] frame {frame_idx}: {loop * 1000:.0f} ms (detection {det_ms:.0f} ms, "
                  f"OCR/gambar/lainnya {loop * 1000 - det_ms:.0f} ms)")
        frame_idx += 1
        done = (bool(args.max_frames) and stats["frames"] >= args.max_frames) or stress_done

        if is_photo:
            out = screens / f"{pathlib.Path(name).stem}_result.png"
            cv2.imwrite(str(out), vis)
            if pick is not None and req is not None:
                if panel_state["reader"] is None:
                    panel_state["reader"] = new_reader()
                pick_output(screens / "pick", req, pick, ids, groups, frame, tracker.state(pick), "",
                            panel_state["reader"])
            print(f"{name}: boxes {len(groups)}, size_labels {sum(len(g.labels) for g in groups)}, "
                  f"detect {det_ms:.0f} ms"
                  + (f", MATCH {last_counts[MATCH]}, KANDIDAT {last_counts[CANDIDATE]}, CONFIRM {last_counts[CONFIRM]}"
                     f", EXP {last_counts[EXPIRED]}" + (f", AMBIL #{pick}" if pick is not None else "") if req else "")
                  + f" -> {out}")
        if args.no_window:
            if done:
                break
            continue
        show = vis
        if scan["busy"] or (scan["card"] is not None and time.monotonic() < scan["until"]):
            show = vis.copy()
            ui = max(1.0, show.shape[1] / view_width) if view_width else 1.0
            rows = ["SCANNING... hold the box still in front of the camera"] if scan["busy"] else card_lines(scan["card"])
            y0 = show.shape[0] - int((len(rows) * 26 + 12) * ui)
            for k, row in enumerate(rows):
                put_label(show, row[:110], (10, y0 + int((k + 1) * 26 * ui)), (60, 60, 60), 0.6 * ui)
        if view_width and vis.shape[1] > view_width:         # tampilan kecil (Remmina/RDP), simpanan tetap penuh
            s = view_width / vis.shape[1]
            show = cv2.resize(vis, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        cv2.imshow(WINDOW, show)
        key = cv2.waitKey(0 if is_photo else 1) & 0xFF
        while is_photo and key == ord("v"):                 # photo: draw the same result again in the other view
            view = "all" if view == "target" else "target"
            show, _, _ = draw(frame, groups, orphans, ids, tracker, req, 1, hud, session, view)
            if view_width and show.shape[1] > view_width:
                s = view_width / show.shape[1]
                show = cv2.resize(show, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            print(f"[view] {'only the target box' if view == 'target' else 'all boxes (diagnosis)'}")
            cv2.imshow(WINDOW, show)
            key = cv2.waitKey(0) & 0xFF
        if key in (ord("q"), 27) or done:
            break
        if key == ord("b") and not scan["busy"] and not is_photo:
            print("[scan] reading every code + text in this frame ...")
            start_scan(frame.copy())
        if key == ord("a") and not is_photo:
            # pilih area rak (kamera tripod): benda di luar area (kotak kertas, kotak lain) tidak dihitung sebagai kotak
            x, y, rw, rh = cv2.selectROI("Drag a box around the SHELF, then Enter (c = cancel)", frame, showCrosshair=False)
            cv2.destroyWindow("Drag a box around the SHELF, then Enter (c = cancel)")
            if rw > 20 and rh > 20:
                H, W = frame.shape[:2]
                roi = (x / W, y / H, (x + rw) / W, (y + rh) / H)
                p = resolve(ROI_FILE)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps({"roi": [round(v, 4) for v in roi]}), encoding="utf-8")
                print(f"[shelf area] {', '.join(f'{v:.3f}' for v in roi)} saved to {ROI_FILE}; counting again")
                if session is not None and orders is not None and orders.current is not None:
                    switch(orders.current, now, "NEW SHELF AREA")      # jumlah kotak dihitung ulang di area baru
        if key == ord("s"):
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            cv2.imwrite(str(screens / f"{stamp}_raw.png"), frame)
            cv2.imwrite(str(screens / f"{stamp}_vis.png"), vis)
            print(f"[saved] {screens / (stamp + '_vis.png')}")
        if key == ord("v"):
            view = "all" if view == "target" else "target"
            print(f"[view] {'only the target box' if view == 'target' else 'all boxes (diagnosis)'}")
        if key == ord("o") and req is not None:
            for tid in ids:
                if tid >= 0:
                    tracker.state(tid).next_ocr_frame = 0
        if key == ord("r") and session is not None:
            session.request_again(now=now)
            print(f"[request] {req} once more ({session.remaining} left)")
        if key == ord("l") and req is not None:
            new = not log_path.exists()
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["time", "request", "boxes", "match", "candidate", "confirm", "expired", "ignored",
                                "reading", "pick", "pick_gtin", "pick_expiry"])
                st = tracker.state(pick) if pick is not None else None
                w.writerow([datetime.now().isoformat(timespec="seconds"), str(req), len(groups),
                            last_counts[MATCH], last_counts[CANDIDATE], last_counts[CONFIRM], last_counts[EXPIRED],
                            last_counts[IGNORED], last_counts[READING], pick if pick is not None else "",
                            st.gtin if st else "", st.expiry.isoformat() if st and st.expiry else ""])
            print(f"[catat] {log_path}")
    cv2.destroyAllWindows()
    if recorder is not None:
        recorder.close()
    if vis_out["w"] is not None:
        vis_out["w"].release()

    if stats["frames"] == 0:
        print("\nNO FRAMES processed: the camera / stream sends no images.\n"
              "  Unplug and replug the USB camera, close other programs using it (Camera, Zoom, Teams, enroll_gtin),\n"
              "  wait 5 s and run again. Still failing: add --camera 0 or --camera 1.")
        return
    n = max(stats["frames"], 1)
    wall = time.perf_counter() - wall0 if wall0 else 0.0
    print("\nSummary")
    print(f"  model / device     : {weights.name} / {cfg['model']['device']} / imgsz {cfg['model']['imgsz']}")
    if "size" in info:
        print(f"  camera resolution  : {info['size']}")
    if stats["sharp"]:
        print(f"  centre sharpness   : median {statistics.median(stats['sharp']):.0f} "
              f"(max {max(stats['sharp']):.0f}; < 100 = blurry, change the camera distance)")
    print(f"  frames processed   : {stats['frames']}")
    print(f"  mean detection     : {stats['det_ms'] / n:.1f} ms/frame  (= {1000.0 / max(stats['det_ms'] / n, 1e-6):.1f} FPS detection only)")
    print(f"  mean loop          : {1.0 / max(stats['loop_s'] / n, 1e-6):.1f} FPS (detection + OCR + drawing)")
    if not photo_mode and wall > 0:
        print(f"  real FPS           : {stats['frames'] / wall:.1f} (frames shown / {wall:.0f} s, including camera waits)")
        print(f"  iterations > {SLOW_S:.0f} s   : {stats['slow']}")
    live = info.get("live")
    if live is not None:
        print(f"  camera frames      : {live.captured} received, {live.skipped} skipped (replaced by newer frames)")
        if getattr(live.source, "reconnects", 0):
            print(f"  reconnects         : {live.source.reconnects} (the camera failed to read for a moment)")
    if "video_frames" in info:
        print(f"  video frames       : {info['video_frames']}, skipped {info['video_skipped']} "
              + ("(like a live camera)" if not args.all_frames else "(--all-frames)"))
    if not photo_mode:
        print(f"  camera moving      : {stats['moving']} of {stats['frames']} frames "
              f"({100 * stats['moving'] / n:.0f} %; no OCR on these frames)"
              + (f", gerak tak terukur {stats['lost']}" if stats.get("lost") else "")
              + (f" (of which {stats['rejected']} motion did not match the boxes)" if stats.get("rejected") else "")
              + (f", box numbers reset {stats['resets']}x" if stats.get("resets") else ""))
        if stats.get("roi_cut_frames"):
            print(f"  SHELF AREA CUTS    : boxes cut by the area edge in {stats['roi_cut_frames']} frames "
                  f"-> choose a wider area (key a)")
    if stats["reads"]:
        print(f"  verification       : {stats['reads']} box reads, {stats['ocr_calls']} OCR crops, "
              f"mean {stats['ocr_ms'] / stats['reads']:.0f} ms per box")
    if vis_out["n"]:
        print(f"  annotated video    : {vis_out['n']} frames at {args.record_vis_fps:g} fps -> {vis_out['path']}")
    if recorder is not None and recorder.n:
        print(f"  recording          : {recorder.n} frames ({recorder.real_fps:.1f} fps real"
              + (f", {recorder.dropped} dropped because writing could not keep up" if recorder.dropped else "")
              + f") -> {recorder.path}\n                       frame timing -> {VideoRecorder.times_path(recorder.path).name}")
    for r, secs in lock_times:
        print(f"  time to LOCK       : {secs:5.1f} s  ({r}: one box chosen, only that box is read)")
    for (r, _), secs in found_times:
        print(f"  time to PICK       : {secs:5.1f} s  ({r})")
    if session is not None and orders is not None:
        orders.finish(len(session.taken), session.phase)
        if len(orders.results) > 1 or orders.pending:
            print("  order              : " + " | ".join(f"{r} x{q}: {t} taken ({o})" for r, q, t, o in orders.results)
                  + (" | not searched yet: " + ", ".join(str(i) for i in orders.pending) if orders.pending else ""))
    if session is not None:
        print(f"  selection flow     : end = {session.phase} | {session.message}")
        print(f"                       {session.shelf_n} boxes on the shelf, {len(session.taken)} taken, "
              f"{max(session.remaining, 0)} still requested")
        for t, what, tid, reason in all_events:
            print(f"    {t:8.1f} s  {what:<16} {'#' + str(tid) if tid is not None else '':<6} {reason}")
    if stress is not None:
        print("\nStress test")
        for line in stress.summary():
            print("  " + line)
        if stress.log_path is not None and stress.rows:
            print(f"  result per item -> {stress.log_path}")


if __name__ == "__main__":
    main()
