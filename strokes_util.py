"""Shared stroke normalization and 2-channel rasterization for AirSpell.

Training and inference call the exact same functions here so there is zero
preprocessing skew between synthetic air-writing training samples and live
webcam/mouse input.
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import cv2
import numpy as np

IMG_SIZE = 64
INNER_BOX = 48
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
LETTER_TO_IDX = {ch: i for i, ch in enumerate(LETTERS)}

Point = Tuple[float, float]
Stroke = List[Point]


def clean_strokes(strokes: Sequence[Sequence[Sequence[float]]]) -> List[Stroke]:
    """Filter degenerate strokes and cast points to float tuples."""
    cleaned: List[Stroke] = []
    for raw in strokes:
        pts: Stroke = []
        for p in raw:
            if len(p) < 2:
                continue
            x, y = float(p[0]), float(p[1])
            if not (math.isfinite(x) and math.isfinite(y)):
                continue
            if not pts or math.hypot(x - pts[-1][0], y - pts[-1][1]) > 1e-4:
                pts.append((x, y))
        if len(pts) >= 2:
            cleaned.append(pts)
    return cleaned


def resample_polyline(pts: Stroke, n: int = 32) -> Stroke:
    """Uniformly resample a polyline by arc length."""
    if len(pts) <= 1:
        return list(pts)
    dists = [0.0]
    for i in range(1, len(pts)):
        dists.append(dists[-1] + math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]))
    total = dists[-1]
    if total < 1e-6:
        return [pts[0]] * n
    out: Stroke = []
    j = 0
    for k in range(n):
        target = (total * k) / max(1, n - 1)
        while j < len(dists) - 2 and dists[j + 1] < target:
            j += 1
        d0, d1 = dists[j], dists[j + 1]
        t = 0.0 if (d1 - d0) < 1e-9 else (target - d0) / (d1 - d0)
        x = pts[j][0] + t * (pts[j + 1][0] - pts[j][0])
        y = pts[j][1] + t * (pts[j + 1][1] - pts[j][1])
        out.append((x, y))
    return out


def smooth_stroke(pts: Stroke, passes: int = 1) -> Stroke:
    """Apply light endpoint-preserving moving average smoothing."""
    if len(pts) <= 2 or passes <= 0:
        return list(pts)
    cur = list(pts)
    for _ in range(passes):
        nxt = [cur[0]]
        for i in range(1, len(cur) - 1):
            x = 0.25 * cur[i - 1][0] + 0.5 * cur[i][0] + 0.25 * cur[i + 1][0]
            y = 0.25 * cur[i - 1][1] + 0.5 * cur[i][1] + 0.25 * cur[i + 1][1]
            nxt.append((x, y))
        nxt.append(cur[-1])
        cur = nxt
    return cur


def _bitmap_to_two_channel(bitmap_u8: np.ndarray) -> np.ndarray:
    """Convert a 64x64 uint8 ink bitmap (0=bg, 255=ink) into (2, 64, 64) float32."""
    ink = bitmap_u8.astype(np.float32) / 255.0
    if bitmap_u8.max() < 16:
        return np.zeros((2, IMG_SIZE, IMG_SIZE), dtype=np.float32)
    # Distance field from ink pixels (smooth gradient across full canvas).
    inv = np.where(bitmap_u8 > 64, 0, 255).astype(np.uint8)
    dist = cv2.distanceTransform(inv, cv2.DIST_L2, 3)
    dist_field = 1.0 / (1.0 + dist / 5.0)
    return np.stack([ink, dist_field.astype(np.float32)], axis=0)


def normalize_bitmap(bitmap_u8: np.ndarray, size: int = IMG_SIZE, inner: int = INNER_BOX) -> np.ndarray:
    """Center non-zero ink pixels into a square canvas preserving aspect ratio."""
    ys, xs = np.nonzero(bitmap_u8 > 24)
    out = np.zeros((size, size), dtype=np.uint8)
    if len(xs) == 0:
        return out
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    w = max(1, x1 - x0 + 1)
    h = max(1, y1 - y0 + 1)
    crop = bitmap_u8[y0 : y1 + 1, x0 : x1 + 1]
    scale = inner / float(max(w, h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(crop, (nw, nh), interpolation=interp)
    ox = (size - nw) // 2
    oy = (size - nh) // 2
    out[oy : oy + nh, ox : ox + nw] = resized
    return out


def render_strokes_bitmap(
    strokes: Sequence[Sequence[Sequence[float]]],
    size: int = IMG_SIZE,
    inner: int = INNER_BOX,
    thickness: int = 4,
    smooth_passes: int = 1,
    offset_xy: Tuple[float, float] = (0.0, 0.0),
    scale_jitter: float = 1.0,
) -> Tuple[np.ndarray, dict]:
    """Rasterize strokes to a centered 64x64 uint8 grayscale bitmap + geometry stats."""
    cleaned = clean_strokes(strokes)
    if not cleaned:
        return np.zeros((size, size), dtype=np.uint8), {"empty": True}

    all_x = [p[0] for s in cleaned for p in s]
    all_y = [p[1] for s in cleaned for p in s]
    min_x, max_x = min(all_x), max(all_x)
    min_y, max_y = min(all_y), max(all_y)
    bw = max(1e-5, max_x - min_x)
    bh = max(1e-5, max_y - min_y)
    aspect = bw / bh  # narrow 'I' ~ 0.05-0.25, normal letter ~ 0.5-1.1

    # Render at 2x resolution then downsample for crisp anti-aliased strokes.
    hi = size * 2
    canvas = np.zeros((hi, hi), dtype=np.uint8)
    span = max(bw, bh)
    eff_inner = inner * 2 * scale_jitter
    scale = eff_inner / span
    cx = (min_x + max_x) * 0.5
    cy = (min_y + max_y) * 0.5
    ox = hi * 0.5 + offset_xy[0] * 2.0
    oy = hi * 0.5 + offset_xy[1] * 2.0
    hi_thick = max(2, int(round(thickness * 2)))

    total_len = 0.0
    for s in cleaned:
        ss = smooth_stroke(s, passes=smooth_passes)
        pts = np.array(
            [[(p[0] - cx) * scale + ox, (p[1] - cy) * scale + oy] for p in ss],
            dtype=np.int32,
        )
        for i in range(1, len(ss)):
            total_len += math.hypot(ss[i][0] - ss[i - 1][0], ss[i][1] - ss[i - 1][1])
        cv2.polylines(canvas, [pts], isClosed=False, color=255, thickness=hi_thick, lineType=cv2.LINE_AA)

    bitmap = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    # Slightly boost contrast after AA downscale.
    if bitmap.max() > 0:
        bitmap = np.clip(bitmap.astype(np.float32) * (255.0 / max(180.0, float(bitmap.max()))), 0, 255).astype(np.uint8)

    # Geometric descriptors (handy for gentle tie-breaking in recognizer).
    bin_mask = (bitmap > 80).astype(np.uint8)
    # Count enclosed holes using contour hierarchy.
    contours, hierarchy = cv2.findContours(bin_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    holes = 0
    if hierarchy is not None:
        for h_info in hierarchy[0]:
            if h_info[3] != -1:
                holes += 1
        # Filter tiny noise holes
        holes = 0
        for idx, h_info in enumerate(hierarchy[0]):
            if h_info[3] != -1 and cv2.contourArea(contours[idx]) >= 14.0:
                holes += 1

    # Quadrant & edge ink ratios inside normalized bbox
    ys, xs = np.nonzero(bin_mask)
    if len(xs) > 0:
        ux0, ux1 = int(xs.min()), int(xs.max())
        uy0, uy1 = int(ys.min()), int(ys.max())
        uw = max(1, ux1 - ux0 + 1)
        uh = max(1, uy1 - uy0 + 1)
        crop = bin_mask[uy0 : uy1 + 1, ux0 : ux1 + 1]
        top_ink = float(crop[: max(1, uh // 4), :].mean())
        mid_ink = float(crop[max(0, uh * 3 // 8) : max(1, uh * 5 // 8), :].mean())
        bot_ink = float(crop[max(0, uh * 3 // 4) :, :].mean())
        left_ink = float(crop[:, : max(1, uw // 4)].mean())
        right_ink = float(crop[:, max(0, uw * 3 // 4) :].mean())
        top_right = float(crop[: max(1, uh // 3), max(0, uw * 2 // 3) :].mean())
        bot_right = float(crop[max(0, uh * 2 // 3) :, max(0, uw * 2 // 3) :].mean())
        mid_right = float(crop[max(0, uh // 3) : max(1, uh * 2 // 3), max(0, uw * 2 // 3) :].mean())
    else:
        top_ink = mid_ink = bot_ink = left_ink = right_ink = 0.0
        top_right = bot_right = mid_right = 0.0

    stats = {
        "empty": False,
        "aspect": round(aspect, 4),
        "num_strokes": len(cleaned),
        "holes": holes,
        "span": round(span, 4),
        "total_len_norm": round(total_len / span, 4),
        "top_ink": round(top_ink, 4),
        "mid_ink": round(mid_ink, 4),
        "bot_ink": round(bot_ink, 4),
        "left_ink": round(left_ink, 4),
        "right_ink": round(right_ink, 4),
        "top_right": round(top_right, 4),
        "mid_right": round(mid_right, 4),
        "bot_right": round(bot_right, 4),
    }
    return bitmap, stats


def strokes_to_tensor_and_stats(
    strokes: Sequence[Sequence[Sequence[float]]],
    thickness: int = 4,
    smooth_passes: int = 1,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Return ((2,64,64) float32 features, (64,64) uint8 bitmap, stats dict)."""
    bitmap, stats = render_strokes_bitmap(strokes, thickness=thickness, smooth_passes=smooth_passes)
    feats = _bitmap_to_two_channel(bitmap)
    return feats, bitmap, stats


def bitmap_to_features(bitmap_u8: np.ndarray) -> np.ndarray:
    """Public helper for training fonts directly."""
    return _bitmap_to_two_channel(bitmap_u8)


def render_clean_ocr_canvas(strokes: Sequence[Sequence[Sequence[float]]], size: int = 256) -> np.ndarray:
    """Render dark thick strokes on crisp white padding for RapidOCR fallback."""
    bitmap, stats = render_strokes_bitmap(strokes, size=128, inner=84, thickness=7, smooth_passes=1)
    if stats.get("empty"):
        return np.full((size, size, 3), 255, dtype=np.uint8)
    big = cv2.resize(bitmap, (size, size), interpolation=cv2.INTER_CUBIC)
    inv = 255 - big
    return cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR)
