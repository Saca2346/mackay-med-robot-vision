"""
Live video sources for scripts/test_webcam_box.py.

  LatestFrame : reads the camera / stream on its own thread and keeps ONLY the newest frame. When detection is
                slower than the camera, old frames are skipped so the video does not fall further and further behind.
  VideoRecorder: records the original camera frames on its own thread + the time of every frame (for a faithful replay).
  MjpegReader : reads an MJPEG stream over HTTP (e.g. a webcam served by another program on this PC or the local
                network). Same interface as cv2.VideoCapture.
"""
from __future__ import annotations

import pathlib
import re
import threading
import time
import urllib.request

import cv2
import numpy as np


class MjpegReader:
    """Multipart MJPEG stream (every part has a Content-Length) -> read() -> (ok, BGR frame)."""

    def __init__(self, url: str, timeout: float = 10.0):
        self.url = url
        self._resp = urllib.request.urlopen(url, timeout=timeout)
        self._buf = b""

    def isOpened(self) -> bool:
        return self._resp is not None

    def _fill(self) -> bool:
        read1 = getattr(self._resp, "read1", None)
        chunk = read1(65536) if read1 else self._resp.read(4096)
        if not chunk:
            return False
        self._buf += chunk
        return True

    def read(self):
        try:
            while True:
                i = self._buf.find(b"\r\n\r\n")
                if i < 0:
                    if not self._fill():
                        return False, None
                    continue
                m = re.search(rb"content-length:\s*(\d+)", self._buf[:i], re.I)
                start = i + 4
                if not m:                       # boundary without a length header: skip
                    self._buf = self._buf[start:]
                    continue
                n = int(m.group(1))
                while len(self._buf) < start + n:
                    if not self._fill():
                        return False, None
                jpg, self._buf = self._buf[start:start + n], self._buf[start + n:]
                frame = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                if frame is not None:
                    return True, frame
        except OSError:
            return False, None

    def release(self) -> None:
        if self._resp is not None:
            self._resp.close()
            self._resp = None


class VideoRecorder:
    """Saves the original camera frames to .mp4 on its own thread (reading the camera does not slow down) + the time
    of every frame to <file>.times.csv. Cameras often give a lower fps than requested (dim light, busy CPU), so a
    replay uses the real times from this file, not the fps written in the .mp4.
    Queue full (writing too slow) -> frames are dropped and counted in `dropped`."""

    def __init__(self, path, fps: float = 30.0, max_queue: int = 60):
        import queue
        self.path, self.fps = pathlib.Path(path), float(fps)
        self.n = self.dropped = 0
        self._q = queue.Queue(maxsize=max_queue)
        self._times: list[float] = []
        self._writer = None
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    @staticmethod
    def times_path(path) -> pathlib.Path:
        return pathlib.Path(str(path) + ".times.csv")

    def write(self, frame, t: float | None = None) -> None:
        try:
            self._q.put_nowait((frame, time.monotonic() if t is None else t))
        except Exception:  # noqa: BLE001 - queue.Full
            self.dropped += 1

    def _loop(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            frame, t = item
            if self._writer is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps,
                                               (frame.shape[1], frame.shape[0]))
                if not self._writer.isOpened():
                    print(f"[rekam] tidak bisa menulis {self.path}")
                    return
            self._writer.write(frame)
            self._times.append(t)
            self.n += 1

    def close(self) -> None:
        self._q.put(None)
        self._thread.join(timeout=30.0)
        if self._writer is not None:
            self._writer.release()
        if self._times:
            t0 = self._times[0]
            with open(self.times_path(self.path), "w", encoding="utf-8") as f:
                f.write("frame,t\n")
                f.writelines(f"{i},{t - t0:.4f}\n" for i, t in enumerate(self._times))

    @property
    def real_fps(self) -> float:
        return (len(self._times) - 1) / (self._times[-1] - self._times[0]) if len(self._times) > 1 else 0.0


def load_times(video_path) -> list[float] | None:
    """Time of every frame (s) from the <video>.times.csv written by VideoRecorder, or None when there is none."""
    p = VideoRecorder.times_path(video_path)
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        next(f)
        return [float(line.split(",")[1]) for line in f if line.strip()]


class LatestFrame:
    """Reader thread: get() returns the newest frame not taken yet; `t` = the time that frame arrived
    (time.monotonic), used to measure the camera motion speed with real times."""

    def __init__(self, source, on_frame=None):
        self.source = source
        self.on_frame = on_frame   # on_frame(frame, t) for EVERY camera frame (e.g. recording); must be fast
        self.captured = 0          # frames received from the camera / stream
        self.skipped = 0           # frames overwritten before they could be processed
        self.ended = False
        self.gap = 1               # camera frames since the previously taken frame (1 = none skipped)
        self.t = 0.0               # time of the last frame taken with get()
        self._frame, self._frame_t, self._seq, self._taken, self._stop = None, 0.0, 0, 0, False
        self._frame_depth, self._frame_intrinsics = None, None
        self._taken_frame, self._taken_depth, self._taken_intrinsics = None, None, None
        self._cond = threading.Condition()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        try:
            while not self._stop:
                ok, frame = self.source.read()
                t = time.monotonic()
                # Capture the pair before the next camera read can evict it or reconnect with new intrinsics.
                depth = self.source.depth_for(frame) if ok and hasattr(self.source, "depth_for") else None
                intrinsics = getattr(self.source, "intrinsics", None) if ok else None
                intrinsics = dict(intrinsics) if intrinsics is not None else None
                if ok and self.on_frame is not None:
                    self.on_frame(frame, t)
                with self._cond:
                    if not ok:
                        break
                    if self._seq != self._taken:
                        self.skipped += 1
                    self._frame, self._frame_t, self._seq = frame, t, self._seq + 1
                    self._frame_depth, self._frame_intrinsics = depth, intrinsics
                    self.captured += 1
                    self._cond.notify_all()
        finally:
            with self._cond:
                self.ended = True
                self._cond.notify_all()
            self.source.release()

    def get(self, timeout: float = 0.5):
        """A new frame, or None when no new frame came within `timeout` s / the source has ended."""
        with self._cond:
            self._cond.wait_for(lambda: self.ended or self._seq != self._taken, timeout)
            if self._seq == self._taken:
                return None
            self.gap = max(self._seq - self._taken, 1)
            self._taken = self._seq
            self.t = self._frame_t
            # Keep the delivered frame's pair alive while detection and PICK crop OCR process that frame.
            self._taken_frame = self._frame
            self._taken_depth, self._taken_intrinsics = self._frame_depth, self._frame_intrinsics
            return self._frame

    def depth_for(self, frame):
        """Depth pinned to the frame returned by get(); never substitute a newer frame's depth."""
        with self._cond:
            return self._taken_depth if frame is not None and frame is self._taken_frame else None

    def intrinsics_for(self, frame):
        """Colour intrinsics captured with the delivered frame, including across camera reconnects."""
        with self._cond:
            intr = self._taken_intrinsics if frame is not None and frame is self._taken_frame else None
            return dict(intr) if intr is not None else None

    def stop(self) -> None:
        self._stop = True
        self._thread.join(timeout=2.0)
