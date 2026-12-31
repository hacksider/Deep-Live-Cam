import platform
import re
import threading
import time
import warnings
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import cv2
import numpy as np


@dataclass
class WindowsCamera:
    # A device can have different indices in the two lists, or appear in only one.
    dshow_index: int | None = None
    msmf_index: int | None = None


CameraIndex = int | WindowsCamera


def get_windows_cameras() -> tuple[list[CameraIndex], list[str]]:
    """List Windows devices without building a filter graph or opening a stream."""
    try:
        from cv2_enumerate_cameras import enumerate_cameras
    except (ImportError, OSError) as exc:
        warnings.warn(f"Could not load cv2_enumerate_cameras: {exc}")
        return [], ["No cameras found"]

    cameras: list[CameraIndex] = []
    names = []
    by_path: dict[str, WindowsCamera] = {}
    for backend, label in ((cv2.CAP_DSHOW, "DirectShow"), (cv2.CAP_MSMF, "Media Foundation")):
        try:
            devices = enumerate_cameras(backend)
        except Exception as exc:
            warnings.warn(f"{label} camera enumeration failed: {exc}")
            continue

        for device in devices:
            # Windows uses different interface class GUIDs for the same device.
            # Keep the instance and suffix. Names alone can match distinct cameras.
            path = re.sub(r"#\{[0-9a-f-]{36}\}", "", (device.path or "").casefold(), count=1)
            if backend == cv2.CAP_DSHOW:
                camera = WindowsCamera(dshow_index=device.index)
                if path:
                    by_path[path] = camera
            elif path in by_path:
                by_path.pop(path).msmf_index = device.index
                continue
            else:
                camera = WindowsCamera(msmf_index=device.index)
            cameras.append(camera)
            names.append(device.name or f"Camera {device.index}")
    return cameras, names or ["No cameras found"]


def _open_windows_camera(device: CameraIndex, params: list[int]) -> cv2.VideoCapture | None:
    if isinstance(device, int):
        device = WindowsCamera(dshow_index=device)
    for index, backend in ((device.dshow_index, cv2.CAP_DSHOW),
                           (device.msmf_index, cv2.CAP_MSMF)):
        if index is None:
            continue
        # Some virtual cameras reject MJPG or a requested resolution / FPS.
        # Retry their native format before changing backends.
        for args in ((index, backend, params), (index, backend)):
            cap = None
            try:
                cap = cv2.VideoCapture(*args)
                # Drivers can report an open stream before they deliver frames.
                if cap.isOpened() and any(cap.read()[0] for _ in range(3)):
                    return cap
            except (cv2.error, OSError, TypeError, SystemError):
                pass
            if cap is not None:
                cap.release()
    return None


class VideoCapturer:
    def __init__(self, device_index: CameraIndex):
        self.device_index = device_index
        self.frame_callback = None
        self._current_frame = None
        self._frame_ready = threading.Event()
        self.is_running = False
        self.cap = None
        # Actual values reported by the camera after configuration
        self.actual_width: int = 0
        self.actual_height: int = 0
        self.actual_fps: float = 0.0

    def start(self, width: int = 960, height: int = 540, fps: int = 60) -> bool:
        """Initialize and start video capture"""
        try:
            if platform.system() == "Windows":
                # Pass codec + resolution + fps as construction params (OpenCV
                # 4.6+). DSHOW locks the pixel format at open time and ignores
                # later cap.set(CAP_PROP_FOURCC, ...) — without this, DSHOW
                # falls back to uncompressed YUYV at 1080p, which is USB-
                # bandwidth-limited to ~5 fps. Setting MJPG at construction
                # negotiates compressed frames from the first read.
                mjpg = cv2.VideoWriter_fourcc(*'MJPG')
                open_params = [
                    cv2.CAP_PROP_FOURCC, mjpg,
                    cv2.CAP_PROP_FRAME_WIDTH, width,
                    cv2.CAP_PROP_FRAME_HEIGHT, height,
                    cv2.CAP_PROP_FPS, fps,
                ]
                self.cap = _open_windows_camera(self.device_index, open_params)
            elif platform.system() == "Linux":
                self.cap = cv2.VideoCapture(f"/dev/video{self.device_index}")
            elif platform.system() == "Darwin":
                # Prefer AVFoundation on macOS. CAP_ANY can pick OBSENSOR and fail.
                backend_failures = []
                for backend in (cv2.CAP_AVFOUNDATION, cv2.CAP_ANY):
                    backend_name = "AVFoundation" if backend == cv2.CAP_AVFOUNDATION else "Any"
                    capture = None
                    try:
                        capture = cv2.VideoCapture(self.device_index, backend)
                        if capture.isOpened():
                            self.cap = capture
                            break
                        backend_failures.append(f"{backend_name}: opened=False")
                    except Exception as exc:
                        backend_failures.append(f"{backend_name}: {exc}")
                    finally:
                        if capture is not None and capture is not self.cap:
                            capture.release()

                if self.cap is None:
                    print(f"[VideoCapturer] Darwin backend failures: {'; '.join(backend_failures)}", flush=True)
            else:
                self.cap = cv2.VideoCapture(self.device_index)

            if not self.cap or not self.cap.isOpened():
                raise RuntimeError("Failed to open camera")

            # Windows already negotiated its format at open time.
            if platform.system() != "Windows":
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                self.cap.set(cv2.CAP_PROP_FPS, fps)

            # Read back resolution (usually reliable)
            self.actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            # CAP_PROP_FPS is unreliable on DirectShow — often reports 30
            # even when the camera delivers 60.  Measure empirically by
            # timing a burst of frames.
            reported_fps = self.cap.get(cv2.CAP_PROP_FPS)
            self.actual_fps = self._measure_fps(warmup=10, sample=30,
                                                fallback=reported_fps or fps)

            print(f"[VideoCapturer] {self.actual_width}x{self.actual_height} "
                  f"@ {self.actual_fps:.1f}fps (reported={reported_fps:.0f})",
                  flush=True)

            self.is_running = True
            return True

        except Exception as e:
            print(f"Failed to start capture: {str(e)}")
            if self.cap:
                self.cap.release()
            return False

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read a frame from the camera"""
        if not self.is_running or self.cap is None:
            return False, None

        ret, frame = self.cap.read()
        if ret:
            self._current_frame = frame
            if self.frame_callback:
                self.frame_callback(frame)
            return True, frame
        return False, None

    def release(self) -> None:
        """Stop capture and release resources"""
        if self.is_running and self.cap is not None:
            self.cap.release()
            self.is_running = False
            self.cap = None

    def _measure_fps(self, warmup: int = 10, sample: int = 30,
                     fallback: float = 30.0) -> float:
        """Read warmup+sample frames and return measured FPS.

        This is more reliable than CAP_PROP_FPS which often lies on
        DirectShow.  Takes ~0.5-1s at startup but gives a ground-truth
        number for adaptive polling/detection intervals.
        """
        try:
            for _ in range(warmup):
                self.cap.read()
            t0 = time.perf_counter()
            for _ in range(sample):
                ret, _ = self.cap.read()
                if not ret:
                    return fallback
            elapsed = time.perf_counter() - t0
            if elapsed <= 0:
                return fallback
            return sample / elapsed
        except Exception:
            return fallback

    def set_frame_callback(self, callback: Callable[[np.ndarray], None]) -> None:
        """Set callback for frame processing"""
        self.frame_callback = callback
