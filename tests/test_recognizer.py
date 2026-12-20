"""Comprehensive held-out air-writing recognition stress test for all 26 letters."""

from __future__ import annotations

import random
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recognizer import LetterRecognizer  # noqa: E402
from strokes_util import LETTERS  # noqa: E402
from train_letter_cnn import deform_strokes, make_letter_strokes  # noqa: E402


def main() -> None:
    rec = LetterRecognizer(enable_ocr_fallback=False)
    assert rec._model is not None, "Model weights missing at models/letter_cnn.pt"
    rng = random.Random(20261220)
    per_letter = 35
    total = 0
    top1 = 0
    top3 = 0
    confusions = Counter()
    latencies = []

    for ch in LETTERS:
        ok1 = 0
        for _ in range(per_letter):
            strokes = deform_strokes(make_letter_strokes(ch, rng), rng, hard=True)
            # Simulate realistic canvas pixel coordinates (e.g., 300x300 box inside 1280x720)
            scaled = [[(p[0] * 260 + 500, p[1] * 260 + 240) for p in s] for s in strokes]
            res = rec.recognize(scaled, use_ocr_when_uncertain=False)
            assert res["ok"], f"Failed on {ch}: {res}"
            latencies.append(float(res["latency_ms"]))
            preds = [x["letter"] for x in res["top_k"][:3]]
            if preds[0] == ch:
                top1 += 1
                ok1 += 1
            else:
                confusions[(ch, preds[0])] += 1
            if ch in preds:
                top3 += 1
            total += 1
        print(f"  {ch}: {ok1:2d}/{per_letter} ({ok1/per_letter*100:5.1f}%)")

    avg_ms = sum(latencies) / max(1, len(latencies))
    print(f"\n[StressTest] Total={total} | Top-1={top1/total*100:.2f}% | Top-3={top3/total*100:.2f}% | Avg latency={avg_ms:.2f}ms")
    if confusions:
        print("[StressTest] Top confusions:", confusions.most_common(10))

    # Sanity check: empty and dot inputs must reject cleanly
    assert not rec.recognize([])["ok"]
    assert not rec.recognize([[(100, 100)]])["ok"]
    print("[StressTest] Edge cases passed!")

    # Verify accuracy bar
    assert top1 / total >= 0.94, f"Top-1 too low: {top1/total:.3f}"
    assert top3 / total >= 0.985, f"Top-3 too low: {top3/total:.3f}"


if __name__ == "__main__":
    main()
