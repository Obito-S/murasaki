"""MediaPipe Hands tracker with One-Euro smoothing & hysteresis gesture engine.

Uses the project-local protobuf 4.25.8 dependency inside AirSpell/deps so the
system-wide Python protobuf remains untouched.
"""

from __future__ import annotations

import math
import os
import sys
import time
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

# Load isolated protobuf<5 BEFORE importing mediapipe.
_DEPS_DIR = str(Path(__file__).resolve().parent / "deps")
if _DEPS_DIR not in sys.path:
    sys.path.insert(0, _DEPS_DIR)

# Silence noisy absl/TFLite startup logs.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("GLOG_minloglevel", "2")

import mediapipe as mp  # noqa: E402


class OneEuroFilter:
    """Adaptive low-pass filter: rock-steady when still, crisp when moving fast."""

    def __init__(self, min_cutoff: float = 1.6, beta: float = 0.08, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: Optional[float] = None
        self._dx_prev: float = 0.0
        self._t_prev: Optional[float] = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(1e-4, cutoff))
        return 1.0 / (1.0 + tau / max(1e-4, dt))

    def filter(self, x: float, t: float) -> float:
        if self._t_prev is None or self._x_prev is None:
            self._x_prev = x
            self._dx_prev = 0.0
            self._t_prev = t
            return x
        dt = max(1e-4, min(0.25, t - self._t_prev))
        dx = (x - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self._x_prev
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = t
        return x_hat


def _dist(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _finger_extended(lm: List[Tuple[float, float, float]], tip: int, pip: int, mcp: int, wrist: Tuple[float, float]) -> bool:
    """Scale-invariant finger extension check using wrist distance + bend ratio."""
    d_tip = _dist((lm[tip][0], lm[tip][1]), wrist)
    d_pip = _dist((lm[pip][0], lm[pip][1]), wrist)
    d_mcp = _dist((lm[mcp][0], lm[mcp][1]), wrist)
    # Must be clearly further from wrist than PIP, and not sharply folded back.
    return d_tip > d_pip * 1.12 and d_tip > d_mcp * 1.32


def _finger_curled(lm: List[Tuple[float, float, float]], tip: int, pip: int, mcp: int, wrist: Tuple[float, float]) -> bool:
    d_tip = _dist((lm[tip][0], lm[tip][1]), wrist)
    d_pip = _dist((lm[pip][0], lm[pip][1]), wrist)
    return d_tip < d_pip * 1.08


class HandTracker:
    """Tracks one hand, smooths landmarks, and outputs stable writing gestures."""

    def __init__(self, pen_mode: str = "pinch"):
        self.pen_mode = pen_mode if pen_mode in ("index", "pinch") else "pinch"
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=1,
            min_detection_confidence=0.60,
            min_tracking_confidence=0.55,
        )
        # Smooth the active cursor tip strongly (eliminates micro jitter while keeping sharp corners).
        self._tip_x = OneEuroFilter(min_cutoff=1.8, beta=12.0, d_cutoff=1.2)
        self._tip_y = OneEuroFilter(min_cutoff=1.8, beta=12.0, d_cutoff=1.2)
        # Lighter smoothing for the 21 skeleton joints.
        self._lm_filters = [(OneEuroFilter(2.5, 8.0), OneEuroFilter(2.5, 8.0)) for _ in range(21)]

        self._history: Deque[str] = deque(maxlen=5)
        self._stable_gesture: str = "NONE"
        self._last_seen_ts: float = 0.0
        self._pinch_latched: bool = False
        self._proc_width: int = 640

    def set_pen_mode(self, mode: str) -> None:
        if mode in ("index", "pinch"):
            self.pen_mode = mode
            self._pinch_latched = False
            self._history.clear()

    def close(self) -> None:
        try:
            self._hands.close()
        except Exception:
            pass

    def _reset_filters(self) -> None:
        self._tip_x.reset()
        self._tip_y.reset()
        for fx, fy in self._lm_filters:
            fx.reset()
            fy.reset()
        self._pinch_latched = False

    def _classify_raw(self, lm: List[Tuple[float, float, float]]) -> Tuple[str, Tuple[float, float], float]:
        """Classify single-frame hand pose into DRAW/HOVER/CONFIRM/CLEAR/UNDO/IDLE."""
        wrist = (lm[0][0], lm[0][1])
        palm = max(0.05, _dist(wrist, (lm[9][0], lm[9][1])))

        idx_ext = _finger_extended(lm, 8, 6, 5, wrist)
        mid_ext = _finger_extended(lm, 12, 10, 9, wrist)
        ring_ext = _finger_extended(lm, 16, 14, 13, wrist)
        pinky_ext = _finger_extended(lm, 20, 18, 17, wrist)

        idx_curled = _finger_curled(lm, 8, 6, 5, wrist)
        mid_curled = _finger_curled(lm, 12, 10, 9, wrist)
        ring_curled = _finger_curled(lm, 16, 14, 13, wrist)
        pinky_curled = _finger_curled(lm, 20, 18, 17, wrist)

        # Thumb extension: tip noticeably further from index MCP & pinky MCP than IP joint.
        thumb_tip = (lm[4][0], lm[4][1])
        thumb_ip = (lm[3][0], lm[3][1])
        pinky_mcp = (lm[17][0], lm[17][1])
        index_mcp = (lm[5][0], lm[5][1])
        thumb_far = _dist(thumb_tip, pinky_mcp) > _dist(thumb_ip, pinky_mcp) * 1.12
        thumb_up_y = (thumb_tip[1] < lm[3][1] - 0.14 * palm) and (thumb_tip[1] < index_mcp[1] - 0.25 * palm)

        pinch_dist = _dist(thumb_tip, (lm[8][0], lm[8][1])) / palm
        pinch_enter = 0.36
        pinch_exit = 0.50
        if self._pinch_latched:
            is_pinch = pinch_dist < pinch_exit
        else:
            is_pinch = pinch_dist < pinch_enter
        self._pinch_latched = is_pinch

        ext_count = sum([idx_ext, mid_ext, ring_ext, pinky_ext])

        # Default cursor = pinch midpoint (thumb+index contact point) in pinch mode.
        if self.pen_mode == "pinch":
            cursor = ((thumb_tip[0] + lm[8][0]) * 0.5, (thumb_tip[1] + lm[8][1]) * 0.5)
        else:
            cursor = (lm[8][0], lm[8][1])

        # 1) Open Palm (4 fingers + thumb spread clearly wide) => CLEAR
        if ext_count == 4 and thumb_far and _dist(lm[8], lm[20]) > 0.82 * palm:
            return "CLEAR", cursor, pinch_dist

        # 2) Thumbs Up (4 fingers curled, thumb pointing straight UP) => CONFIRM
        if idx_curled and mid_curled and ring_curled and pinky_curled and thumb_far and thumb_up_y:
            return "CONFIRM", cursor, pinch_dist

        # 3) Fist (all fingers curled, thumb tucked in) => UNDO
        if idx_curled and mid_curled and ring_curled and pinky_curled and not thumb_up_y:
            if _dist(thumb_tip, (lm[6][0], lm[6][1])) < 0.82 * palm:
                return "UNDO", cursor, pinch_dist

        # 4) Writing gesture depending on selected pen_mode
        if self.pen_mode == "pinch":
            if is_pinch:
                return "DRAW", cursor, pinch_dist
            return "HOVER", cursor, pinch_dist

        # Index-finger air pen mode (default):
        # Require index clearly extended AND middle/ring/pinky bent enough so a half-raised hand
        # entering the frame does not accidentally fire DRAW before the user intends to write.
        if idx_ext and (not mid_ext) and (not ring_ext) and (not pinky_ext) and (mid_curled or ring_curled):
            return "DRAW", cursor, pinch_dist
        # HOVER = peace sign (index + middle up) or relaxed non-writing pose
        if idx_ext and mid_ext:
            return "HOVER", cursor, pinch_dist

        return "IDLE", cursor, pinch_dist

    def process(self, bgr_frame: np.ndarray) -> Dict[str, object]:
        """Mirror frame, detect hand landmarks, smooth coordinates & stabilize gesture."""
        now = time.time()
        mirrored = cv2.flip(bgr_frame, 1)
        h, w = mirrored.shape[:2]
        if w > self._proc_width:
            scale = self._proc_width / float(w)
            small = cv2.resize(mirrored, (self._proc_width, int(round(h * scale))), interpolation=cv2.INTER_AREA)
        else:
            small = mirrored

        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = self._hands.process(rgb)

        if not result.multi_hand_landmarks:
            if now - self._last_seen_ts > 0.35:
                self._reset_filters()
                self._history.clear()
                self._stable_gesture = "NONE"
            return {
                "found": False,
                "gesture": "NONE",
                "raw_gesture": "NONE",
                "tip": None,
                "landmarks": None,
                "handedness": None,
                "pinch": 1.0,
                "mirrored_bgr": mirrored,
            }

        self._last_seen_ts = now
        raw_lm = result.multi_hand_landmarks[0].landmark
        lm_list: List[Tuple[float, float, float]] = [(float(p.x), float(p.y), float(p.z)) for p in raw_lm]

        # Smooth all 21 landmarks for gorgeous stable HUD skeleton.
        smooth_lm: List[List[float]] = []
        for i, (px, py, pz) in enumerate(lm_list):
            fx, fy = self._lm_filters[i]
            sx = max(0.0, min(1.0, fx.filter(px, now)))
            sy = max(0.0, min(1.0, fy.filter(py, now)))
            smooth_lm.append([round(sx, 4), round(sy, 4), round(pz, 4)])

        raw_gesture, raw_cursor, pinch_dist = self._classify_raw(lm_list)
        tx = max(0.0, min(1.0, self._tip_x.filter(raw_cursor[0], now)))
        ty = max(0.0, min(1.0, self._tip_y.filter(raw_cursor[1], now)))

        # Debounce with hysteresis (enter DRAW fast in 2 frames, exit only after 3 consistent frames).
        self._history.append(raw_gesture)
        if len(self._history) >= 2:
            counts: Dict[str, int] = {}
            for g in self._history:
                counts[g] = counts.get(g, 0) + 1
            best_g, best_c = max(counts.items(), key=lambda kv: kv[1])
            if self._stable_gesture == "DRAW" and best_g != "DRAW":
                if list(self._history)[-3:].count(best_g) >= 3:
                    self._stable_gesture = best_g
            elif best_g == "DRAW" and list(self._history)[-2:].count("DRAW") >= 2:
                self._stable_gesture = "DRAW"
            elif best_c >= 3:
                self._stable_gesture = best_g
        else:
            self._stable_gesture = raw_gesture

        handed = None
        if result.multi_handedness:
            # Because frame is mirrored, MediaPipe's label reflects user's actual hand perspective naturally.
            handed = result.multi_handedness[0].classification[0].label

        return {
            "found": True,
            "gesture": self._stable_gesture,
            "raw_gesture": raw_gesture,
            "tip": [round(tx, 4), round(ty, 4)],
            "landmarks": smooth_lm,
            "handedness": handed,
            "pinch": round(float(pinch_dist), 3),
            "mirrored_bgr": mirrored,
        }
