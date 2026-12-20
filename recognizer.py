"""Dual-engine uppercase A-Z air-writing recognizer for AirSpell.

Primary engine: Custom 2-channel PyTorch ResNet CNN trained on synthetic
air-writing stroke prototypes + Windows print/handwriting fonts.
Secondary aids:
  - Gentle structural tie-breaker for famously close pairs (I/L/T, O/C/Q/D, E/F, P/R/B)
  - Optional lazy-loaded RapidOCR fallback when CNN confidence < 0.72
"""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np
import torch

from strokes_util import LETTERS, LETTER_TO_IDX, render_clean_ocr_canvas, strokes_to_tensor_and_stats
from train_letter_cnn import AirLetterCNN

MODEL_PATH = Path(__file__).resolve().parent / "models" / "letter_cnn.pt"


def _left_edge_straightness(bitmap_u8: np.ndarray) -> float:
    """Measure how straight and filled the left vertical spine is (helps D vs O, B/P/R/E/F/K)."""
    ys, xs = np.nonzero(bitmap_u8 > 80)
    if len(xs) < 10:
        return 0.0
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    w = max(1, x1 - x0 + 1)
    h = max(1, y1 - y0 + 1)
    strip_w = max(2, w // 6)
    strip = bitmap_u8[y0 : y1 + 1, x0 : x0 + strip_w] > 80
    # Fraction of rows in the middle 80% that have ink near the left edge
    r0, r1 = int(h * 0.10), max(int(h * 0.10) + 1, int(h * 0.90))
    row_has = strip[r0:r1, :].any(axis=1)
    return float(row_has.mean())


def _right_opening_ratio(bitmap_u8: np.ndarray) -> float:
    """Measure openness on the middle-right edge (high = C, low = O/D)."""
    ys, xs = np.nonzero(bitmap_u8 > 80)
    if len(xs) < 10:
        return 0.0
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    w = max(1, x1 - x0 + 1)
    h = max(1, y1 - y0 + 1)
    r0, r1 = int(h * 0.30), max(int(h * 0.30) + 1, int(h * 0.70))
    c0 = x0 + int(w * 0.65)
    zone = bitmap_u8[y0 + r0 : y0 + r1, c0 : x1 + 1] > 80
    if zone.size == 0:
        return 1.0
    row_empty = (~zone.any(axis=1)).mean()
    return float(row_empty)


class LetterRecognizer:
    """Thread-safe fast air-writing letter recognizer."""

    def __init__(self, model_path: Path = MODEL_PATH, enable_ocr_fallback: bool = True):
        self.model_path = model_path
        self.enable_ocr_fallback = enable_ocr_fallback
        self._lock = threading.Lock()
        self._model: Optional[AirLetterCNN] = None
        self._ocr = None
        self._ocr_attempted = False
        self._device = torch.device("cpu")
        self.val_top1: Optional[float] = None
        self._load_model()

    def _load_model(self) -> None:
        if not self.model_path.exists():
            return
        ckpt = torch.load(str(self.model_path), map_location=self._device, weights_only=False)
        model = AirLetterCNN(in_channels=2, num_classes=len(LETTERS))
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        self._model = model
        self.val_top1 = ckpt.get("val_top1")

    def reload_model(self) -> bool:
        with self._lock:
            self._load_model()
            return self._model is not None

    def _get_ocr(self):
        if not self.enable_ocr_fallback:
            return None
        if self._ocr_attempted:
            return self._ocr
        self._ocr_attempted = True
        try:
            from rapidocr_onnxruntime import RapidOCR

            self._ocr = RapidOCR()
        except Exception:
            self._ocr = None
        return self._ocr

    def _apply_structural_refinement(self, probs: np.ndarray, bitmap: np.ndarray, stats: dict) -> np.ndarray:
        """Apply conservative geometric priors only to break genuinely ambiguous ties."""
        out = probs.copy()
        aspect = float(stats.get("aspect", 1.0))
        holes = int(stats.get("holes", 0))
        strokes = int(stats.get("num_strokes", 1))
        top_idx = np.argsort(out)[::-1]
        p1 = float(out[top_idx[0]])

        # Extreme narrow vertical bar (1 stroke, width < 22% of height) is unambiguously 'I'
        if strokes == 1 and aspect < 0.22:
            out[LETTER_TO_IDX["I"]] *= 2.4
            out[LETTER_TO_IDX["L"]] *= 0.4
            out[LETTER_TO_IDX["T"]] *= 0.4
            out[LETTER_TO_IDX["J"]] *= 0.55

        # Wide closed/open loop checks only when top-1 is not already overwhelmingly confident
        if p1 < 0.88:
            left_straight = _left_edge_straightness(bitmap)
            right_open = _right_opening_ratio(bitmap)
            top2 = {LETTERS[int(top_idx[0])], LETTERS[int(top_idx[1])]}
            if len(top_idx) > 2:
                top3 = top2 | {LETTERS[int(top_idx[2])]}
            else:
                top3 = top2

            if "O" in top3 and "C" in top3:
                if holes >= 1 or right_open < 0.15:
                    out[LETTER_TO_IDX["O"]] *= 1.35
                    out[LETTER_TO_IDX["C"]] *= 0.72
                elif right_open > 0.55:
                    out[LETTER_TO_IDX["C"]] *= 1.45
                    out[LETTER_TO_IDX["O"]] *= 0.65

            if "O" in top3 and "D" in top3:
                if left_straight > 0.88:
                    out[LETTER_TO_IDX["D"]] *= 1.30
                elif left_straight < 0.55:
                    out[LETTER_TO_IDX["O"]] *= 1.25

            if "E" in top3 and "F" in top3:
                if float(stats.get("bot_ink", 0.0)) > 0.34:
                    out[LETTER_TO_IDX["E"]] *= 1.28
                elif float(stats.get("bot_ink", 0.0)) < 0.18:
                    out[LETTER_TO_IDX["F"]] *= 1.28

            if "P" in top3 and "R" in top3:
                if float(stats.get("bot_right", 0.0)) > 0.12:
                    out[LETTER_TO_IDX["R"]] *= 1.28
                elif float(stats.get("bot_right", 0.0)) < 0.04:
                    out[LETTER_TO_IDX["P"]] *= 1.28

            if "C" in top3 and "G" in top3:
                if float(stats.get("mid_right", 0.0)) > 0.28 and right_open < 0.35:
                    out[LETTER_TO_IDX["G"]] *= 1.25

        s = float(out.sum())
        if s > 0:
            out /= s
        return out

    def recognize(
        self,
        strokes: Sequence[Sequence[Sequence[float]]],
        use_ocr_when_uncertain: bool = True,
    ) -> Dict[str, object]:
        t0 = time.perf_counter()
        feats, bitmap, stats = strokes_to_tensor_and_stats(strokes, thickness=4, smooth_passes=1)
        if stats.get("empty") or float(bitmap.max()) < 24:
            return {
                "ok": False,
                "reason": "empty",
                "letter": "",
                "confidence": 0.0,
                "top_k": [],
                "engine": "none",
                "stats": stats,
                "latency_ms": 0.0,
            }

        if float(stats.get("total_len_norm", 0.0)) < 0.35 or (
            float(stats.get("span", 100.0)) > 1.5 and float(stats.get("span", 100.0)) < 16.0
        ):
            return {
                "ok": False,
                "reason": "too_small",
                "letter": "",
                "confidence": 0.0,
                "top_k": [],
                "engine": "none",
                "stats": stats,
                "latency_ms": 0.0,
            }

        if self._model is None:
            return {
                "ok": False,
                "reason": "model_missing",
                "letter": "",
                "confidence": 0.0,
                "top_k": [],
                "engine": "none",
                "stats": stats,
                "latency_ms": 0.0,
            }

        with self._lock:
            x = torch.from_numpy(feats).unsqueeze(0).to(self._device)
            with torch.no_grad():
                logits = self._model(x)[0]
                probs = torch.softmax(logits, dim=0).cpu().numpy()

        probs = self._apply_structural_refinement(probs, bitmap, stats)
        engine = "cnn"

        # Optional OCR ensemble vote when CNN top-1 confidence is borderline.
        if use_ocr_when_uncertain and self.enable_ocr_fallback and float(probs.max()) < 0.68:
            ocr = self._get_ocr()
            if ocr is not None:
                try:
                    canvas = render_clean_ocr_canvas(strokes, size=256)
                    res, _ = ocr(canvas, use_det=False, use_cls=False, use_rec=True)
                    if res and len(res) > 0:
                        txt, score = str(res[0][0]).strip().upper(), float(res[0][1])
                        # Map common single-char lookalikes safely
                        txt = {"0": "O", "1": "I", "|": "I", "5": "S"}.get(txt, txt)
                        if len(txt) == 1 and txt in LETTER_TO_IDX and score >= 0.72:
                            ocr_vec = np.zeros_like(probs)
                            ocr_vec[LETTER_TO_IDX[txt]] = score
                            probs = probs * 0.70 + ocr_vec * 0.30
                            probs /= max(1e-9, float(probs.sum()))
                            engine = "cnn+ocr"
                except Exception:
                    pass

        order = np.argsort(probs)[::-1]
        top_k = [
            {"letter": LETTERS[int(i)], "prob": round(float(probs[int(i)]), 4)}
            for i in order[:5]
        ]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "ok": True,
            "reason": "",
            "letter": top_k[0]["letter"],
            "confidence": top_k[0]["prob"],
            "top_k": top_k,
            "engine": engine,
            "stats": stats,
            "latency_ms": round(latency_ms, 2),
        }
