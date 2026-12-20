"""Train a fast, accurate 2-channel CNN for air-written uppercase A-Z letters.

Combines:
  1. Parametric multi-variant human air-writing stroke prototypes (all common
     single-stroke / multi-stroke styles: serif & stick I, serif & hook J,
     plain & slashed Z, looped/angular B/D/P/R, open C vs closed O, etc.) with
     heavy tremor, bowing, corner overshoot, affine & thickness augmentation.
  2. Real Windows print & handwriting fonts (Inkfree, Segoe Print, Comic Sans,
     Bradley Hand, Lucida Handwriting, MV Boli, Arial, Calibri, Verdana, etc.)
     with elastic warp, rotation, shear, and morphological thickness jitter.

Outputs:
  models/letter_cnn.pt
  tests/sample_sheet.png (visual inspection contact sheet)
"""

from __future__ import annotations

import math
import os
import random
import time
from pathlib import Path
from typing import Callable, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, TensorDataset

from strokes_util import (
    IMG_SIZE,
    INNER_BOX,
    LETTERS,
    LETTER_TO_IDX,
    bitmap_to_features,
    normalize_bitmap,
    render_strokes_bitmap,
)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "letter_cnn.pt"
SHEET_PATH = ROOT / "tests" / "sample_sheet.png"


# ---------------------------------------------------------------------------
# Compact ResNet-style CNN (~280K params, <1ms inference on CPU or GPU)
# ---------------------------------------------------------------------------
class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, dropout: float = 0.08):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.gelu(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.gelu(out)


class AirLetterCNN(nn.Module):
    def __init__(self, in_channels: int = 2, num_classes: int = 26):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
        )
        self.stage1 = nn.Sequential(ResBlock(32, 48, stride=2, dropout=0.05), ResBlock(48, 48, stride=1, dropout=0.05))
        self.stage2 = nn.Sequential(ResBlock(48, 80, stride=2, dropout=0.08), ResBlock(80, 80, stride=1, dropout=0.08))
        self.stage3 = nn.Sequential(ResBlock(80, 128, stride=2, dropout=0.10), ResBlock(128, 128, stride=1, dropout=0.10))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(128, 96),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(96, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.pool(x)
        return self.head(x)


# ---------------------------------------------------------------------------
# Parametric Air-Writing Stroke Generators for A-Z
# Coordinates lie roughly in [0..1, 0..1] (y increases downward).
# ---------------------------------------------------------------------------
def _arc(cx: float, cy: float, rx: float, ry: float, deg0: float, deg1: float, n: int = 20) -> List[Tuple[float, float]]:
    pts = []
    for i in range(n):
        t = i / max(1, n - 1)
        ang = math.radians(deg0 + t * (deg1 - deg0))
        pts.append((cx + rx * math.cos(ang), cy + ry * math.sin(ang)))
    return pts


def _line(x0: float, y0: float, x1: float, y1: float, n: int = 12) -> List[Tuple[float, float]]:
    return [(x0 + (x1 - x0) * i / (n - 1), y0 + (y1 - y0) * i / (n - 1)) for i in range(n)]


def make_letter_strokes(letter: str, rng: random.Random) -> List[List[Tuple[float, float]]]:
    """Generate realistic stroke geometry with human style variations."""
    j = lambda s=0.05: rng.uniform(-s, s)
    w = rng.uniform(0.62, 0.94)
    x0 = (1.0 - w) * 0.5
    x1 = x0 + w

    if letter == "A":
        peak_x = 0.5 + j(0.06)
        bar_y = rng.uniform(0.46, 0.70)
        bar_ext = rng.uniform(-0.04, 0.08)
        t_left = (bar_y * (x0 - peak_x) + peak_x, bar_y)
        t_right = (bar_y * (x1 - peak_x) + peak_x, bar_y)
        style = rng.random()
        if style < 0.35:
            # 2-stroke: inverted V + crossbar
            return [
                _line(x0 + j(0.04), 0.95 + j(0.04), peak_x, 0.05 + j(0.04)) + _line(peak_x, 0.05, x1 + j(0.04), 0.95 + j(0.04)),
                _line(t_left[0] - bar_ext, bar_y + j(0.03), t_right[0] + bar_ext, bar_y + j(0.03)),
            ]
        if style < 0.52:
            # Single-stroke continuous A
            return [
                _line(x0 + j(0.04), 0.95, peak_x, 0.05)
                + _line(peak_x, 0.05, x1 + j(0.04), 0.95)
                + _line(x1, 0.95, t_right[0] + 0.02, bar_y)
                + _line(t_right[0], bar_y, t_left[0] - bar_ext, bar_y + j(0.03))
            ]
        return [
            _line(peak_x + j(0.03), 0.05 + j(0.03), x0 + j(0.04), 0.95 + j(0.04)),
            _line(peak_x + j(0.03), 0.05 + j(0.03), x1 + j(0.04), 0.95 + j(0.04)),
            _line(t_left[0] - bar_ext, bar_y + j(0.03), t_right[0] + bar_ext, bar_y + j(0.03)),
        ]

    if letter == "B":
        mid_y = rng.uniform(0.42, 0.54)
        top_w = rng.uniform(0.44, 0.62)
        bot_w = rng.uniform(0.50, 0.72)
        bx = rng.uniform(0.16, 0.28)
        top_loop = _line(bx, 0.06, bx + top_w * 0.55, 0.06) + _arc(bx + top_w * 0.55, (0.06 + mid_y) * 0.5, top_w * 0.45, (mid_y - 0.06) * 0.5, -90, 90, 14) + _line(bx + top_w * 0.55, mid_y, bx, mid_y)
        bot_loop = _line(bx, mid_y, bx + bot_w * 0.55, mid_y) + _arc(bx + bot_w * 0.55, (mid_y + 0.94) * 0.5, bot_w * 0.45, (0.94 - mid_y) * 0.5, -90, 90, 14) + _line(bx + bot_w * 0.55, 0.94, bx, 0.94)
        if rng.random() < 0.45:
            return [_line(bx + j(0.03), 0.05, bx + j(0.03), 0.95), top_loop + bot_loop]
        return [_line(bx, 0.05, bx, 0.95) + _line(bx, 0.95, bx, 0.06) + top_loop + bot_loop]

    if letter == "C":
        gap = rng.uniform(38, 72)
        rx = rng.uniform(0.32, 0.45)
        ry = rng.uniform(0.38, 0.47)
        cx = rng.uniform(0.48, 0.56)
        return [_arc(cx, 0.5 + j(0.03), rx, ry, gap, 360 - gap, 28)]

    if letter == "D":
        bx = rng.uniform(0.15, 0.28)
        dw = rng.uniform(0.54, 0.72)
        belly = _line(bx, 0.06, bx + dw * 0.3, 0.06) + _arc(bx + dw * 0.3, 0.5, dw * 0.7, 0.44, -90, 90, 22) + _line(bx + dw * 0.3, 0.94, bx, 0.94)
        if rng.random() < 0.65:
            return [_line(bx, 0.05, bx, 0.95), belly]
        return [_line(bx, 0.95, bx, 0.05) + belly]

    if letter == "E":
        bx = rng.uniform(0.18, 0.30)
        ex = bx + rng.uniform(0.45, 0.62)
        mid_y = rng.uniform(0.43, 0.55)
        mid_x = bx + (ex - bx) * rng.uniform(0.62, 1.0)
        top_x = ex + j(0.05)
        bot_x = ex + j(0.05)
        if rng.random() < 0.32:
            # Square continuous E + middle bar
            return [
                _line(top_x, 0.08, bx, 0.08) + _line(bx, 0.08, bx, 0.92) + _line(bx, 0.92, bot_x, 0.92),
                _line(bx, mid_y, mid_x, mid_y),
            ]
        return [
            _line(bx, 0.07, bx, 0.93),
            _line(bx, 0.07 + j(0.03), top_x, 0.07 + j(0.03)),
            _line(bx, mid_y + j(0.03), mid_x, mid_y + j(0.03)),
            _line(bx, 0.93 + j(0.03), bot_x, 0.93 + j(0.03)),
        ]

    if letter == "F":
        bx = rng.uniform(0.20, 0.32)
        ex = bx + rng.uniform(0.44, 0.60)
        mid_y = rng.uniform(0.42, 0.56)
        mid_x = bx + (ex - bx) * rng.uniform(0.60, 0.98)
        return [
            _line(bx, 0.07, bx, 0.95),
            _line(bx, 0.07 + j(0.03), ex, 0.07 + j(0.03)),
            _line(bx, mid_y + j(0.03), mid_x, mid_y + j(0.03)),
        ]

    if letter == "G":
        rx = rng.uniform(0.34, 0.44)
        ry = rng.uniform(0.39, 0.46)
        bar_y = rng.uniform(0.48, 0.58)
        start_deg = rng.uniform(-55, -28)
        arc_pts = _arc(0.5, 0.5, rx, ry, 360 + start_deg, 12, 28)
        end_x, end_y = arc_pts[-1]
        if rng.random() < 0.55:
            # Continuous curl + inward crossbar
            return [arc_pts + _line(end_x, end_y, end_x, bar_y) + _line(end_x, bar_y, rng.uniform(0.48, 0.62), bar_y)]
        return [
            arc_pts + _line(end_x, end_y, end_x, bar_y),
            _line(rng.uniform(0.46, 0.60), bar_y + j(0.03), end_x + rng.uniform(0.0, 0.08), bar_y + j(0.03)),
        ]

    if letter == "H":
        mid_y = rng.uniform(0.42, 0.58)
        return [
            _line(x0, 0.06 + j(0.04), x0 + j(0.04), 0.94 + j(0.04)),
            _line(x1, 0.06 + j(0.04), x1 + j(0.04), 0.94 + j(0.04)),
            _line(x0 + j(0.03), mid_y + j(0.03), x1 + j(0.03), mid_y + j(0.03)),
        ]

    if letter == "I":
        if rng.random() < 0.45:
            # Plain single vertical stick I
            return [_line(0.5 + j(0.03), 0.06 + j(0.04), 0.5 + j(0.03), 0.94 + j(0.04))]
        sw = rng.uniform(0.22, 0.44)
        return [
            _line(0.5, 0.07, 0.5, 0.93),
            _line(0.5 - sw * 0.5, 0.07 + j(0.03), 0.5 + sw * 0.5, 0.07 + j(0.03)),
            _line(0.5 - sw * 0.5, 0.93 + j(0.03), 0.5 + sw * 0.5, 0.93 + j(0.03)),
        ]

    if letter == "J":
        jx = rng.uniform(0.56, 0.72)
        hook_r = rng.uniform(0.18, 0.28)
        hook = _line(jx, 0.08, jx, 0.68) + _arc(jx - hook_r, 0.68, hook_r, rng.uniform(0.22, 0.28), 0, 175, 16)
        if rng.random() < 0.42:
            # Top crossbar serif J
            return [hook, _line(jx - rng.uniform(0.22, 0.36), 0.08 + j(0.02), jx + rng.uniform(0.06, 0.16), 0.08 + j(0.02))]
        return [hook]

    if letter == "K":
        bx = rng.uniform(0.16, 0.28)
        mid_y = rng.uniform(0.42, 0.56)
        kx = bx + rng.uniform(0.46, 0.62)
        join_x = bx + rng.uniform(-0.02, 0.14)
        if rng.random() < 0.45:
            return [
                _line(bx, 0.06, bx, 0.94),
                _line(kx, 0.07, bx, mid_y) + _line(bx, mid_y, kx + j(0.04), 0.93),
            ]
        return [
            _line(bx, 0.06, bx, 0.94),
            _line(kx, 0.07, bx, mid_y),
            _line(join_x, mid_y + j(0.05), kx + j(0.04), 0.93),
        ]

    if letter == "L":
        bx = rng.uniform(0.18, 0.30)
        ex = bx + rng.uniform(0.46, 0.66)
        if rng.random() < 0.78:
            return [_line(bx, 0.06, bx, 0.93) + _line(bx, 0.93, ex, 0.93 + j(0.03))]
        return [_line(bx, 0.06, bx, 0.93), _line(bx + j(0.03), 0.93, ex, 0.93 + j(0.03))]

    if letter == "M":
        mid_y = rng.uniform(0.42, 0.90)
        splay = rng.uniform(0.0, 0.08)
        if rng.random() < 0.70:
            return [
                _line(x0, 0.94, x0 + splay, 0.07)
                + _line(x0 + splay, 0.07, 0.5 + j(0.04), mid_y)
                + _line(0.5 + j(0.04), mid_y, x1 - splay, 0.07)
                + _line(x1 - splay, 0.07, x1, 0.94)
            ]
        return [
            _line(x0, 0.07, x0, 0.94),
            _line(x0, 0.07, 0.5, mid_y) + _line(0.5, mid_y, x1, 0.07) + _line(x1, 0.07, x1, 0.94),
        ]

    if letter == "N":
        if rng.random() < 0.65:
            return [
                _line(x0, 0.94, x0, 0.07)
                + _line(x0, 0.07, x1, 0.93)
                + _line(x1, 0.93, x1, 0.07)
            ]
        return [
            _line(x0, 0.07, x0, 0.94),
            _line(x0, 0.07, x1, 0.93),
            _line(x1, 0.07, x1, 0.94),
        ]

    if letter == "O":
        rx = rng.uniform(0.32, 0.45)
        ry = rng.uniform(0.38, 0.47)
        start = rng.uniform(0, 360)
        # Allow minor air-writing closure gap (<= 16 deg) or slight overlap (+20 deg)
        sweep = rng.uniform(342, 382)
        return [_arc(0.5, 0.5, rx, ry, start, start + sweep, 34)]

    if letter == "P":
        bx = rng.uniform(0.18, 0.30)
        pw = rng.uniform(0.46, 0.64)
        mid_y = rng.uniform(0.44, 0.58)
        loop = _line(bx, 0.07, bx + pw * 0.5, 0.07) + _arc(bx + pw * 0.5, (0.07 + mid_y) * 0.5, pw * 0.5, (mid_y - 0.07) * 0.5, -90, 90, 16) + _line(bx + pw * 0.5, mid_y, bx, mid_y)
        if rng.random() < 0.55:
            return [_line(bx, 0.06, bx, 0.94), loop]
        return [_line(bx, 0.94, bx, 0.06) + loop]

    if letter == "Q":
        rx = rng.uniform(0.31, 0.42)
        ry = rng.uniform(0.36, 0.44)
        oval = _arc(0.48, 0.46, rx, ry, -90, 278, 32)
        if rng.random() < 0.65:
            tail = _line(0.52 + j(0.05), 0.62 + j(0.05), 0.86 + j(0.05), 0.94 + j(0.04))
        else:
            tail = _line(0.60, 0.78, 0.88, 0.96)
        return [oval, tail]

    if letter == "R":
        bx = rng.uniform(0.18, 0.30)
        rw = rng.uniform(0.46, 0.62)
        mid_y = rng.uniform(0.44, 0.56)
        loop = _line(bx, 0.07, bx + rw * 0.5, 0.07) + _arc(bx + rw * 0.5, (0.07 + mid_y) * 0.5, rw * 0.5, (mid_y - 0.07) * 0.5, -90, 90, 16) + _line(bx + rw * 0.5, mid_y, bx, mid_y)
        leg_start_x = bx + rw * rng.uniform(0.28, 0.62)
        leg = _line(leg_start_x, mid_y, bx + rw * rng.uniform(0.85, 1.05), 0.94 + j(0.03))
        if rng.random() < 0.45:
            return [_line(bx, 0.06, bx, 0.94), loop + _line(bx, mid_y, leg_start_x, mid_y) + leg]
        return [_line(bx, 0.06, bx, 0.94), loop, leg]

    if letter == "S":
        rx = rng.uniform(0.24, 0.36)
        ry = rng.uniform(0.19, 0.24)
        top = _arc(0.5 + j(0.03), 0.28, rx, ry, -25, -268, 16)
        bot = _arc(0.5 + j(0.03), 0.72, rx * rng.uniform(0.95, 1.12), ry, -92, 155, 16)
        return [top + bot]

    if letter == "T":
        top_y = 0.08 + j(0.04)
        tw = rng.uniform(0.62, 0.92)
        return [
            _line(0.5 - tw * 0.5, top_y, 0.5 + tw * 0.5, top_y + j(0.03)),
            _line(0.5 + j(0.05), top_y, 0.5 + j(0.05), 0.94 + j(0.04)),
        ]

    if letter == "U":
        rx = rng.uniform(0.26, 0.38)
        ry = rng.uniform(0.24, 0.38)
        turn_y = 0.92 - ry
        return [_line(0.5 - rx, 0.07 + j(0.03), 0.5 - rx, turn_y) + _arc(0.5, turn_y, rx, ry, 180, 0, 18) + _line(0.5 + rx, turn_y, 0.5 + rx, 0.07 + j(0.03))]

    if letter == "V":
        vx = 0.5 + j(0.05)
        vw = rng.uniform(0.54, 0.86)
        return [_line(0.5 - vw * 0.5, 0.07 + j(0.04), vx, 0.93 + j(0.03)) + _line(vx, 0.93 + j(0.03), 0.5 + vw * 0.5, 0.07 + j(0.04))]

    if letter == "W":
        mid_y = rng.uniform(0.28, 0.62)
        ww = rng.uniform(0.74, 0.96)
        lx = 0.5 - ww * 0.5
        rx = 0.5 + ww * 0.5
        q1 = lx + ww * rng.uniform(0.20, 0.28)
        q3 = lx + ww * rng.uniform(0.72, 0.80)
        return [
            _line(lx, 0.08, q1, 0.92)
            + _line(q1, 0.92, 0.5 + j(0.03), mid_y)
            + _line(0.5 + j(0.03), mid_y, q3, 0.92)
            + _line(q3, 0.92, rx, 0.08)
        ]

    if letter == "X":
        xw = rng.uniform(0.56, 0.84)
        return [
            _line(0.5 - xw * 0.5 + j(0.04), 0.08 + j(0.04), 0.5 + xw * 0.5 + j(0.04), 0.92 + j(0.04)),
            _line(0.5 + xw * 0.5 + j(0.04), 0.08 + j(0.04), 0.5 - xw * 0.5 + j(0.04), 0.92 + j(0.04)),
        ]

    if letter == "Y":
        yw = rng.uniform(0.54, 0.82)
        mid_y = rng.uniform(0.42, 0.58)
        if rng.random() < 0.55:
            return [
                _line(0.5 - yw * 0.5, 0.07, 0.5, mid_y) + _line(0.5, mid_y, 0.5 + yw * 0.5, 0.07),
                _line(0.5, mid_y, 0.5 + j(0.04), 0.94),
            ]
        return [
            _line(0.5 - yw * 0.5, 0.07, 0.5 + j(0.03), mid_y),
            _line(0.5 + yw * 0.5, 0.07, 0.44 + j(0.05), 0.94),
        ]

    if letter == "Z":
        zw = rng.uniform(0.56, 0.86)
        lx, rx = 0.5 - zw * 0.5, 0.5 + zw * 0.5
        strokes = [
            _line(lx, 0.09 + j(0.03), rx, 0.09 + j(0.03))
            + _line(rx, 0.09 + j(0.03), lx, 0.91 + j(0.03))
            + _line(lx, 0.91 + j(0.03), rx, 0.91 + j(0.03))
        ]
        if rng.random() < 0.28:
            # Optional European middle slash on Z
            strokes.append(_line(0.5 - zw * 0.24, 0.50 + j(0.03), 0.5 + zw * 0.24, 0.50 + j(0.03)))
        return strokes

    raise ValueError(f"Unknown letter: {letter}")


def deform_strokes(strokes: List[List[Tuple[float, float]]], rng: random.Random, hard: bool = False) -> List[List[Tuple[float, float]]]:
    """Apply realistic mid-air hand tremor, bowing, rotation, shear, and scaling."""
    angle = math.radians(rng.uniform(-16, 16) if not hard else rng.uniform(-22, 22))
    shear_x = rng.uniform(-0.18, 0.18) if not hard else rng.uniform(-0.26, 0.26)
    scale_x = rng.uniform(0.84, 1.18)
    scale_y = rng.uniform(0.86, 1.14)
    ca, sa = math.cos(angle), math.sin(angle)

    tremor_amp = rng.uniform(0.004, 0.022 if not hard else 0.032)
    freq = rng.uniform(1.5, 4.2)
    phase = rng.uniform(0, 2 * math.pi)
    bow_x = rng.uniform(-0.04, 0.04)
    bow_y = rng.uniform(-0.04, 0.04)

    out: List[List[Tuple[float, float]]] = []
    for stroke in strokes:
        dx_s = rng.uniform(-0.03, 0.03) if hard else rng.uniform(-0.015, 0.015)
        dy_s = rng.uniform(-0.03, 0.03) if hard else rng.uniform(-0.015, 0.015)
        ns = []
        n = len(stroke)
        for i, (x, y) in enumerate(stroke):
            t = i / max(1, n - 1)
            # Smooth bowing + high-freq air-writing hand wobble
            wob = math.sin(t * math.pi)
            px = x + bow_x * wob + tremor_amp * math.sin(t * freq * math.pi * 2 + phase) + dx_s
            py = y + bow_y * wob + tremor_amp * math.cos(t * freq * math.pi * 2 + phase * 1.3) + dy_s
            # Center, shear, scale, rotate
            px -= 0.5
            py -= 0.5
            px = px * scale_x + shear_x * py
            py = py * scale_y
            rx = px * ca - py * sa + 0.5
            ry = px * sa + py * ca + 0.5
            ns.append((rx, ry))
        out.append(ns)
    return out


# ---------------------------------------------------------------------------
# Font Augmentation Pipeline
# ---------------------------------------------------------------------------
def discover_fonts() -> Tuple[List[Path], List[Path]]:
    win_fonts = Path(r"C:\Windows\Fonts")
    candidates = [
        "arial.ttf", "arialbd.ttf", "ARIALN.TTF", "ARIALNB.TTF", "bahnschrift.ttf",
        "calibri.ttf", "calibrib.ttf", "Candara.ttf", "Candarab.ttf",
        "comic.ttf", "comicbd.ttf", "consola.ttf", "corbel.ttf", "cour.ttf",
        "georgia.ttf", "impact.ttf", "Inkfree.ttf", "LHANDW.TTF", "mvboli.ttf",
        "segoepr.ttf", "segoeprb.ttf", "segoesc.ttf", "segoeui.ttf", "segoeuib.ttf",
        "segoeuil.ttf", "tahoma.ttf", "trebuc.ttf", "trebucbd.ttf", "verdana.ttf",
        "verdanab.ttf", "BRADHITC.TTF",
    ]
    found = [win_fonts / name for name in candidates if (win_fonts / name).exists()]
    # Strictly hold out a few fonts for validation realism!
    holdout_names = {"BRADHITC.TTF", "trebuc.ttf", "Candara.ttf"}
    train_fonts = [p for p in found if p.name not in holdout_names]
    val_fonts = [p for p in found if p.name in holdout_names]
    return train_fonts, val_fonts


def render_font_sample(letter: str, font_obj: ImageFont.FreeTypeFont, rng: random.Random) -> np.ndarray:
    img = Image.new("L", (112, 112), 0)
    draw = ImageDraw.Draw(img)
    bbox = draw.textbbox((0, 0), letter, font=font_obj)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    px = (112 - tw) // 2 - bbox[0]
    py = (112 - th) // 2 - bbox[1]
    draw.text((px, py), letter, fill=255, font=font_obj)
    arr = np.array(img, dtype=np.uint8)

    # Random morphological thickness adjustment (thinner or fatter ink)
    op = rng.random()
    if op < 0.35:
        k = rng.choice([2, 3])
        arr = cv2.erode(arr, np.ones((k, k), np.uint8), iterations=1)
    elif op < 0.72:
        k = rng.choice([2, 3])
        arr = cv2.dilate(arr, np.ones((k, k), np.uint8), iterations=1)

    # Random affine rotation + shear + slight non-uniform stretch
    angle = rng.uniform(-16, 16)
    sx = rng.uniform(0.84, 1.18)
    sy = rng.uniform(0.86, 1.14)
    shear = rng.uniform(-0.18, 0.18)
    M = cv2.getRotationMatrix2D((56, 56), angle, 1.0)
    M[0, 0] *= sx
    M[1, 1] *= sy
    M[0, 1] += shear
    arr = cv2.warpAffine(arr, M, (112, 112), flags=cv2.INTER_LINEAR, borderValue=0)

    # Subtle elastic wave mimicking air-writing wobble
    if rng.random() < 0.6:
        amp = rng.uniform(0.8, 2.5)
        freq = rng.uniform(0.05, 0.12)
        ph = rng.uniform(0, 6.28)
        grid_y, grid_x = np.mgrid[0:112, 0:112].astype(np.float32)
        map_x = grid_x + amp * np.sin(grid_y * freq + ph)
        map_y = grid_y + amp * np.cos(grid_x * freq + ph)
        arr = cv2.remap(arr, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderValue=0)

    arr = normalize_bitmap(arr, size=IMG_SIZE, inner=rng.randint(43, 51))
    # Slight blur jitter
    if rng.random() < 0.35:
        arr = cv2.GaussianBlur(arr, (3, 3), rng.uniform(0.3, 0.8))
    return arr


def build_dataset(
    stroke_per_class: int,
    font_per_class: int,
    fonts: List[Path],
    seed: int,
    hard_strokes: bool = False,
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
    rng = random.Random(seed)
    font_objs = []
    for p in fonts:
        try:
            font_objs.append(ImageFont.truetype(str(p), size=78))
        except Exception:
            pass

    total = len(LETTERS) * (stroke_per_class + (font_per_class if font_objs else 0))
    X = np.zeros((total, 2, IMG_SIZE, IMG_SIZE), dtype=np.float32)
    y = np.zeros(total, dtype=np.int64)
    samples_for_sheet: List[np.ndarray] = []

    idx = 0
    for c_idx, ch in enumerate(LETTERS):
        for s_i in range(stroke_per_class):
            strokes = deform_strokes(make_letter_strokes(ch, rng), rng, hard=hard_strokes or (s_i % 3 == 0))
            thick = rng.randint(2, 6)
            ox = rng.uniform(-2.5, 2.5)
            oy = rng.uniform(-2.5, 2.5)
            sc = rng.uniform(0.90, 1.08)
            bm, _ = render_strokes_bitmap(strokes, thickness=thick, smooth_passes=1, offset_xy=(ox, oy), scale_jitter=sc)
            X[idx] = bitmap_to_features(bm)
            y[idx] = c_idx
            if s_i == 0:
                samples_for_sheet.append(bm)
            idx += 1

        if font_objs:
            for _ in range(font_per_class):
                bm = render_font_sample(ch, rng.choice(font_objs), rng)
                X[idx] = bitmap_to_features(bm)
                y[idx] = c_idx
                idx += 1

    return X[:idx], y[:idx], samples_for_sheet


def save_sample_sheet(bitmaps: List[np.ndarray], out_path: Path) -> None:
    cols = 13
    rows = 2
    cell = 72
    sheet = np.zeros((rows * cell, cols * cell, 3), dtype=np.uint8)
    for i, bm in enumerate(bitmaps[:26]):
        r, c = divmod(i, cols)
        y0, x0 = r * cell + 4, c * cell + 4
        rgb = np.stack([bm, bm, bm], axis=-1)
        sheet[y0 : y0 + IMG_SIZE, x0 : x0 + IMG_SIZE] = rgb
        cv2.putText(sheet, LETTERS[i], (x0 + 2, y0 + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 230, 255), 1, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet)


def main() -> None:
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train] Device: {device}")

    train_fonts, val_fonts = discover_fonts()
    print(f"[Train] Train fonts: {len(train_fonts)}, Held-out val fonts: {[p.name for p in val_fonts]}")

    print("[Train] Generating synthetic air-writing + font dataset...")
    X_train, y_train, sheet_bms = build_dataset(stroke_per_class=900, font_per_class=500, fonts=train_fonts, seed=101)
    X_val, y_val, _ = build_dataset(stroke_per_class=160, font_per_class=90, fonts=val_fonts, seed=999, hard_strokes=True)
    save_sample_sheet(sheet_bms, SHEET_PATH)
    print(f"[Train] Dataset ready in {time.time() - t0:.1f}s | train={X_train.shape}, val={X_val.shape}")

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)

    model = AirLetterCNN(in_channels=2, num_classes=26).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"[Train] AirLetterCNN params: {params:,}")

    epochs = 22
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_acc = 0.0
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            # Minor live Gaussian noise augmentation
            if random.random() < 0.5:
                bx = (bx + 0.02 * torch.randn_like(bx)).clamp(0.0, 1.0)
            optimizer.zero_grad(set_to_none=True)
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * bx.size(0)
        scheduler.step()
        tr_loss /= len(train_ds)

        model.eval()
        correct1 = 0
        correct3 = 0
        total = 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                logits = model(bx)
                top3 = logits.topk(3, dim=1).indices
                correct1 += (top3[:, 0] == by).sum().item()
                correct3 += (top3 == by.unsqueeze(1)).any(dim=1).sum().item()
                total += by.size(0)
        acc1 = correct1 / total
        acc3 = correct3 / total
        if ep in (1, 3, 6, 10, 14, 18, 22) or acc1 > best_acc:
            print(f"  Epoch {ep:02d}/{epochs} | loss={tr_loss:.4f} | val_top1={acc1*100:.2f}% | val_top3={acc3*100:.2f}%")
        if acc1 >= best_acc:
            best_acc = acc1
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "letters": LETTERS,
            "img_size": IMG_SIZE,
            "val_top1": round(best_acc, 5),
        },
        MODEL_PATH,
    )
    print(f"[Train] Saved best model to {MODEL_PATH} | best_val_top1={best_acc*100:.2f}% | total={time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
