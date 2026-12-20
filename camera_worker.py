"""DirectShow camera discovery & capture worker for AirSpell.

Opens cameras strictly by exact DirectShow device name via ffmpeg MJPEG pipe
(never by ambiguous numeric index), automatically prioritizing the built-in
laptop webcam and protecting any external monitoring camera from conflict.
"""

from __future__ import annotations

import os
import re
import subprocess
import threading
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# Override with env var MONITOR_CAMERA_NAME if your monitoring camera has a custom name.
DEFAULT_PROTECTED_CAMERA = os.environ.get("MONITOR_CAMERA_NAME", "Web Camera").strip()
_BUSY_CACHE = {"ts": 0.0, "val": False}


def _read_protected_camera_name() -> str:
    return DEFAULT_PROTECTED_CAMERA or "Web Camera"


def is_monitor_running() -> bool:
    """Optional check hook; returns True when external monitor is reserved."""
    now = time.time()
    if now - _BUSY_CACHE["ts"] < 3.0:
        return bool(_BUSY_CACHE["val"])
    val = os.environ.get("AIRSPELL_PROTECT_MONITOR", "0") == "1"
    _BUSY_CACHE["ts"] = now
    _BUSY_CACHE["val"] = val
    return val




def list_video_devices() -> List[Dict[str, object]]:
    """Enumerate DirectShow video cameras via ffmpeg without opening any device."""
    protected_name = _read_protected_camera_name()
    monitor_active = is_monitor_running()
    names: List[str] = []
    try:
        res = subprocess.run(
            ["ffmpeg", "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        text = (res.stderr or "") + "\n" + (res.stdout or "")
        for line in text.splitlines():
            m = re.search(r'"([^"]+)"\s+\(video\)', line)
            if m:
                dev = m.group(1).strip()
                if dev and dev not in names:
                    names.append(dev)
    except Exception:
        pass

    devices: List[Dict[str, object]] = []
    for name in names:
        low = name.lower()
        is_builtin = any(k in low for k in ("integrated", "built-in", "internal", "facetime", "laptop", "hd webcam"))
        is_protected = (name.lower() == protected_name.lower())
        role = "hand" if is_builtin else ("monitor" if is_protected else "external")
        devices.append(
            {
                "name": name,
                "role": role,
                "is_builtin": is_builtin,
                "is_monitor_camera": is_protected,
                "monitor_active": bool(is_protected and monitor_active),
            }
        )
    devices.sort(key=lambda d: (0 if d["is_builtin"] else 1, 1 if d["is_monitor_camera"] else 0, str(d["name"])))
    return devices


def pick_default_camera(devices: Optional[List[Dict[str, object]]] = None) -> Optional[str]:
    """Pick the built-in webcam first; avoid external/monitoring cameras by default."""
    devs = devices if devices is not None else list_video_devices()
    for d in devs:
        if d["is_builtin"] and not d["monitor_active"]:
            return str(d["name"])
    for d in devs:
        if not d["is_monitor_camera"]:
            return str(d["name"])
    return None


class CameraWorker:
    """Thread-safe MJPEG DirectShow frame reader locked to a single named camera."""

    def __init__(self, width: int = 1280, height: int = 720, fps: int = 30):
        self.width = width
        self.height = height
        self.fps = fps
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._proc: Optional[subprocess.Popen] = None
        self._latest_jpg: Optional[bytes] = None
        self._latest_bgr: Optional[np.ndarray] = None
        self._frame_id: int = 0
        self._last_frame_ts: float = 0.0
        self._actual_fps: float = 0.0
        self._device_name: Optional[str] = None
        self._status: str = "idle"
        self._error: str = ""
        self._frame_times: List[float] = []

    @property
    def device_name(self) -> Optional[str]:
        return self._device_name

    def get_status(self) -> Dict[str, object]:
        with self._lock:
            age = time.time() - self._last_frame_ts if self._last_frame_ts > 0 else 999.0
            return {
                "device": self._device_name,
                "status": self._status if age < 3.0 or self._status != "streaming" else "stalled",
                "error": self._error,
                "fps": round(self._actual_fps, 1),
                "frame_id": self._frame_id,
                "width": self.width,
                "height": self.height,
            }

    def start(self, device_name: str) -> None:
        self.stop()
        self._device_name = device_name
        self._stop_evt.clear()
        with self._lock:
            self._status = "starting"
            self._error = ""
            self._latest_jpg = None
            self._latest_bgr = None
            self._last_frame_ts = 0.0
            self._actual_fps = 0.0
            self._frame_times.clear()
        self._thread = threading.Thread(target=self._run_loop, name=f"cam-{device_name}", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.5)
        self._thread = None
        with self._lock:
            self._status = "stopped"
            self._actual_fps = 0.0

    def get_latest(self) -> Tuple[int, Optional[bytes], Optional[np.ndarray]]:
        with self._lock:
            return self._frame_id, self._latest_jpg, self._latest_bgr

    def _run_loop(self) -> None:
        assert self._device_name is not None
        while not self._stop_evt.is_set():
            cmd = [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-fflags", "nobuffer", "-flags", "low_delay",
                "-f", "dshow", "-rtbufsize", "32M",
                "-vcodec", "mjpeg",
                "-video_size", f"{self.width}x{self.height}",
                "-framerate", str(self.fps),
                "-i", f"video={self._device_name}",
                "-c:v", "copy", "-f", "image2pipe", "-",
            ]
            tried_fallback = False
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    bufsize=0,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                self._proc = proc
                with self._lock:
                    self._status = "connecting"

                buf = bytearray()
                got_any_frame = False
                assert proc.stdout is not None
                while not self._stop_evt.is_set():
                    chunk = proc.stdout.read(32768)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    newest: Optional[bytes] = None
                    while True:
                        start = buf.find(b"\xff\xd8")
                        if start < 0:
                            buf.clear()
                            break
                        if start > 0:
                            del buf[:start]
                        end = buf.find(b"\xff\xd9", 2)
                        if end < 0:
                            break
                        newest = bytes(buf[: end + 2])
                        del buf[: end + 2]

                    if newest is not None:
                        arr = np.frombuffer(newest, dtype=np.uint8)
                        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        if bgr is None:
                            continue
                        got_any_frame = True
                        now = time.time()
                        with self._lock:
                            self._latest_jpg = newest
                            self._latest_bgr = bgr
                            self._frame_id += 1
                            self._last_frame_ts = now
                            self._status = "streaming"
                            self._error = ""
                            self._frame_times.append(now)
                            cutoff = now - 2.0
                            while self._frame_times and self._frame_times[0] < cutoff:
                                self._frame_times.pop(0)
                            if len(self._frame_times) >= 2:
                                dt = self._frame_times[-1] - self._frame_times[0]
                                self._actual_fps = (len(self._frame_times) - 1) / max(0.05, dt)

                if not self._stop_evt.is_set():
                    err_text = ""
                    try:
                        if proc.stderr is not None:
                            err_text = proc.stderr.read().decode("utf-8", errors="replace").strip()
                    except Exception:
                        pass
                    if not got_any_frame and not tried_fallback and self.width == 1280:
                        tried_fallback = True
                        self.width, self.height = 640, 480
                    with self._lock:
                        self._status = "reconnecting"
                        self._error = err_text[-200:] if err_text else "Camera disconnected, reconnecting..."
            except Exception as exc:
                with self._lock:
                    self._status = "error"
                    self._error = str(exc)
            finally:
                proc = self._proc
                self._proc = None
                if proc is not None:
                    try:
                        proc.kill()
                        proc.wait(timeout=1)
                    except Exception:
                        pass

            if not self._stop_evt.is_set():
                self._stop_evt.wait(1.5)
