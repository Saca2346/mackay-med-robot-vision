"""
Opens the camera for the box pipeline: camera choice, resolution, backend and format.

Lenovo laptop + external HP w300 webcam (tested 2026-09-27):
  camera 0 = HP w300      1920x1080 30 fps (MSMF + MJPG), DSHOW only 20 fps
  camera 1 = laptop camera 640x480 maximum
Camera numbers on Windows can change (USB plugged / unplugged, boot order), so index "auto" picks the camera with
the largest resolution, i.e. the external webcam when it is connected.

Intel RealSense (D435 / D435i / D415, from 2026-10-08): a completely different path from the plain UVC webcams above.
One RealSense shows up as SEVERAL video nodes in Windows at once (colour, depth, 2x infrared) -- index "auto" (largest
resolution) can pick the depth / infrared node instead of colour. Set `backend: "realsense"` in the config so it is
opened through pyrealsense2 straight to the COLOUR stream (box detection needs no depth), not through MSMF/DSHOW index
enumeration. `pip install pyrealsense2` first.
"""
from __future__ import annotations

import os
import time

# MSMF hardware acceleration (DXVA) for MJPG decoding: without it the FPS is the same (7.3) but the camera is ready
# 11 s sooner, and the occasional "can't grab frame -2147024882" (0x8007000E) error while OpenVINO uses the same iGPU
# is avoided. Must be set before the first MSMF VideoCapture is opened.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

BACKENDS = {"msmf": cv2.CAP_MSMF, "dshow": cv2.CAP_DSHOW, "any": cv2.CAP_ANY}


def _open(index: int, width: int, height: int, fps: float, backend: str, fourcc: str | None):
    cap = cv2.VideoCapture(index, BACKENDS.get(str(backend).lower(), cv2.CAP_ANY))
    if not cap.isOpened():
        return None
    if fourcc:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if fps:
        cap.set(cv2.CAP_PROP_FPS, fps)
    if fourcc and str(backend).lower() == "dshow":
        # DirectShow can reset the stream to YUY2 while negotiating size/FPS.
        # Reapply the requested codec last: C930e 1080p is ~5 FPS in YUY2,
        # versus the requested 20 FPS in MJPG (measured 21 October 2026).
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    return cap


def list_cameras(max_index: int = 4, backend: str = "msmf") -> list[tuple[int, int, int]]:
    """[(index, max width, max height)] for the cameras that open (asks for 3840x2160, reports what it got).
    Stops at the first number that does not exist (Windows numbers cameras in order), so OpenCV prints no warning
    for empty numbers."""
    out = []
    log = getattr(getattr(cv2, "utils", None), "logging", None)
    old = log.getLogLevel() if log else None
    if log:
        log.setLogLevel(log.LOG_LEVEL_ERROR)          # "can't be used to capture by index" for empty numbers
    try:
        for i in range(max_index):
            cap = _open(i, 3840, 2160, 0, backend, "MJPG")
            if cap is None:
                break
            ok, frame = cap.read()
            cap.release()
            if ok and frame is not None:
                out.append((i, frame.shape[1], frame.shape[0]))
    finally:
        if log:
            log.setLogLevel(old)
    return out


class ReconnectingCamera:
    """cv2.VideoCapture that reconnects by itself. USB webcam drivers on Windows fail now and then (MSMF
    "can't grab frame", loose cable, camera briefly used by another program): a failed read() reopens the same
    camera (at most `retries` times in a row, waiting longer each time) and after 2 failures tries the DSHOW backend
    (20 fps, but a different driver). Same interface as VideoCapture: read(), isOpened(), release()."""

    def __init__(self, index: int, cam_cfg: dict, retries: int = 6):
        self.index, self.cfg, self.retries = index, dict(cam_cfg), retries
        self.backend = str(cam_cfg.get("backend", "msmf")).lower()
        self.reconnects = 0
        self.cap = self._make(self.backend)

    def _make(self, backend):
        c = self.cfg
        return _open(self.index, int(c.get("width", 1920)), int(c.get("height", 1080)), float(c.get("fps", 30)),
                     backend, c.get("fourcc", "MJPG"))

    def isOpened(self) -> bool:
        return self.cap is not None and self.cap.isOpened()

    def read(self):
        for attempt in range(self.retries + 1):
            if self.cap is not None:
                ok, frame = self.cap.read()
                if ok and frame is not None:
                    return True, frame
            if attempt == self.retries:
                break
            if self.cap is not None:
                self.cap.release()
            time.sleep(min(0.5 * (attempt + 1), 2.0))
            backend = self.backend if attempt < 2 else ("dshow" if self.backend == "msmf" else "msmf")
            self.cap = self._make(backend)
            self.reconnects += 1
            print(f"[camera] read failed, reconnecting #{self.index} via {backend} "
                  f"(percobaan {attempt + 1}/{self.retries})", flush=True)
        return False, None

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class RealSenseCamera:
    """Intel RealSense camera through pyrealsense2 -- the COLOUR stream only, depth is not enabled at all
    (box detection / OCR need only RGB; depth has its own path when used).
    `cam_cfg["serial"]` is optional: the device serial number when more than one RealSense is connected; leave it
    empty to use the first one found. Same interface as ReconnectingCamera: isOpened(), read(), release()
    -- so other code (test_webcam_box.py) does not need to know the difference."""

    def __init__(self, cam_cfg: dict, retries: int = 6):
        try:
            import pyrealsense2 as rs
        except ImportError as e:
            raise RuntimeError(
                "pyrealsense2 is not installed. pip install pyrealsense2 (see requirements_box.txt), "
                "or set backend to msmf/dshow/any if you are not using a RealSense camera."
            ) from e
        self.rs = rs
        self.cfg = dict(cam_cfg)
        self.retries = retries
        self.reconnects = 0
        self.pipeline = None
        # optional depth (camera.depth: true / test_webcam_box --depth): aligned to the colour image, for grasp data
        self.depth_on = bool(self.cfg.get("depth", False))
        self.align, self.depth_scale, self.intrinsics = None, 0.001, None
        self._depth_ring: list = []                   # [(colour frame array, depth in metres)], newest last
        self._start()

    def _begin(self, width: int, height: int, fps: int) -> None:
        rs_cfg = self.rs.config()
        if self.cfg.get("serial"):
            rs_cfg.enable_device(str(self.cfg["serial"]))
        rs_cfg.enable_stream(self.rs.stream.color, width, height, self.rs.format.bgr8, fps)
        if self.depth_on:
            # D455 depth: 1280x720 (USB 3); the depth image is aligned to the colour image below
            rs_cfg.enable_stream(self.rs.stream.depth, 1280, 720, self.rs.format.z16, fps)
        self.pipeline = self.rs.pipeline()
        prof = self.pipeline.start(rs_cfg)
        try:                                          # colour intrinsics: pixel -> 3D for the grasp data
            vp = prof.get_stream(self.rs.stream.color).as_video_stream_profile().get_intrinsics()
            self.intrinsics = {"fx": vp.fx, "fy": vp.fy, "cx": vp.ppx, "cy": vp.ppy, "width": vp.width, "height": vp.height}
        except Exception:
            self.intrinsics = None
        if self.depth_on:
            self.depth_scale = prof.get_device().first_depth_sensor().get_depth_scale()
            self.align = self.rs.align(self.rs.stream.color)

    def color_profiles(self) -> set[tuple[int, int, int]]:
        """Colour profiles the camera offers: {(width, height, fps)}. Depends on the model and the USB type (USB 2
        offers far fewer than USB 3)."""
        out = set()
        for d in self.rs.context().devices:
            if self.cfg.get("serial") and d.get_info(self.rs.camera_info.serial_number) != str(self.cfg["serial"]):
                continue
            for s in d.sensors:
                for p in s.get_stream_profiles():
                    if p.stream_type() == self.rs.stream.color:
                        v = p.as_video_stream_profile()
                        out.add((v.width(), v.height(), int(p.fps())))
        return out

    def _start(self) -> None:
        c = self.cfg
        want = (int(c.get("width", 1920)), int(c.get("height", 1080)), int(c.get("fps", 30)))
        try:
            self._begin(*want)
        except RuntimeError as e:
            if "resolve" not in str(e).lower():        # "Couldn't resolve requests" = the camera has no such profile
                raise
            have = self.color_profiles()
            # the closest one not above the request: prefer fps >= 15 (below that box tracking stutters),
            # then the most pixels, then the highest fps. D455 on USB 2: 1280x720@15 wins over 1280x800@8.
            ok = [p for p in have if p[0] * p[1] <= want[0] * want[1] and p[2] <= want[2]]
            ok = [p for p in ok if p[2] >= min(15, want[2])] or ok
            alt = max(ok, key=lambda p: (p[0] * p[1], p[2])) if ok else None
            if alt is None or alt == want:
                raise RuntimeError(f"{e}. Colour profile {want} not available; the camera offers: {sorted(have)}. "
                                   "Cek kabel di port USB 3.") from e
            print(f"[camera] RealSense has no colour {want[0]}x{want[1]} @ {want[2]} fps -> using "
                  f"{alt[0]}x{alt[1]} @ {alt[2]} fps", flush=True)
            self._begin(*alt)

    def isOpened(self) -> bool:
        return self.pipeline is not None

    def read(self):
        for attempt in range(self.retries + 1):
            if self.pipeline is not None:
                try:
                    frames = self.pipeline.wait_for_frames(5000)
                    if self.align is not None:
                        frames = self.align.process(frames)
                    color = frames.get_color_frame()
                    if color:
                        img = np.asanyarray(color.get_data()).copy()
                        if self.align is not None:
                            d = frames.get_depth_frame()
                            if d:
                                depth = np.asanyarray(d.get_data()).astype(np.float32) * self.depth_scale
                                self._depth_ring = (self._depth_ring + [(img, depth)])[-4:]
                        return True, img
                except Exception:
                    pass
            if attempt == self.retries:
                break
            self.release()
            time.sleep(min(0.5 * (attempt + 1), 2.0))
            print(f"[camera] RealSense read failed, reconnecting (attempt {attempt + 1}/{self.retries})",
                  flush=True)
            try:
                self._start()
                self.reconnects += 1
            except RuntimeError:
                self.pipeline = None
        return False, None

    def depth_for(self, frame):
        """Aligned depth for exactly this colour frame, or None if its pair is unavailable."""
        ring = list(self._depth_ring)
        for img, depth in reversed(ring):
            if img is frame:
                return depth
        return None

    def release(self) -> None:
        self._depth_ring = []
        self.intrinsics = None
        self.align = None
        if self.pipeline is not None:
            try:
                self.pipeline.stop()
            except Exception:
                pass
            self.pipeline = None


def open_camera(cam_cfg: dict, index_override=None):
    """-> (cam, index, (width, height) actually obtained); cam = ReconnectingCamera or RealSenseCamera.
    cam_cfg = the 'camera' section of the config."""
    backend = str(cam_cfg.get("backend", "msmf")).lower()
    if backend == "realsense":
        try:
            cam = RealSenseCamera(cam_cfg)             # no index enumeration: the SDK talks to the device directly
        except RuntimeError as e:                      # SDK not installed / no camera / USB permission (udev)
            print(f"[camera] cannot open the RealSense: {e}", flush=True)
            return None, "realsense", None
        ok, frame = cam.read()
        if not ok:
            cam.release()
            return None, "realsense", None
        return cam, "realsense", (frame.shape[1], frame.shape[0])
    index = cam_cfg.get("index", "auto") if index_override is None else index_override
    if str(index).lower() == "auto":
        cams = list_cameras(backend=backend)
        if not cams:
            return None, None, None
        index = max(cams, key=lambda c: (c[1] * c[2], -c[0]))[0]
        print("camera  : " + ", ".join(f"#{i} {w}x{h}" for i, w, h in cams) + f" -> using #{index}")
    cam = ReconnectingCamera(int(index), cam_cfg)
    ok, frame = cam.read()
    if not ok:
        cam.release()
        return None, int(index), None
    return cam, int(index), (frame.shape[1], frame.shape[0])


def sharpness(frame: np.ndarray, frac: float = 0.5) -> float:
    """Sharpness of the centre of the frame (Laplacian variance on a grey image 640 px wide).
    Fixed-focus webcam: move the box distance until this number is highest."""
    h, w = frame.shape[:2]
    y0, x0 = int(h * (1 - frac) / 2), int(w * (1 - frac) / 2)
    c = frame[y0:h - y0, x0:w - x0]
    s = 640 / max(1, c.shape[1])
    g = cv2.cvtColor(cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())
