#!/usr/bin/env python3
"""
Fast template-based OCR for the League of Legends Spectator match clock (MM:SS)
located at the top-center HUD.
"""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DIGITS_DIR = ROOT_DIR / "vision" / "assets" / "clock_digits"


def _normalize_glyph(gray_12x16: np.ndarray) -> np.ndarray:
    v = gray_12x16.astype(np.float32).reshape(-1)
    v = v - v.mean()
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-3 else np.zeros_like(v)


class SpectatorClockOCR:
    def __init__(self, digits_dir: Path = DEFAULT_DIGITS_DIR) -> None:
        self.templates: np.ndarray | None = None
        if not digits_dir.exists():
            return
        vecs: list[np.ndarray] = []
        for d in range(10):
            p = digits_dir / f"{d}.png"
            if not p.exists():
                return
            im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if im is None:
                return
            if im.shape != (16, 12):
                im = cv2.resize(im, (12, 16), interpolation=cv2.INTER_AREA)
            vecs.append(_normalize_glyph(im))
        self.templates = np.stack(vecs, axis=0)  # (10, 192)

    @property
    def ready(self) -> bool:
        return self.templates is not None

    def read_seconds(self, frame_bgr: np.ndarray) -> tuple[int | None, float]:
        """
        Read MM:SS from the top-center Spectator HUD.
        Returns (total_seconds, min_digit_confidence), or (None, 0.0) if unreadable.
        """
        if self.templates is None:
            return None, 0.0

        h, w = frame_bgr.shape[:2]
        x1 = int(round(936 * w / 1920.0))
        x2 = int(round(986 * w / 1920.0))
        y1 = int(round(73 * h / 1080.0))
        y2 = int(round(91 * h / 1080.0))
        if x2 <= x1 or y2 <= y1:
            return None, 0.0

        crop = frame_bgr[y1:y2, x1:x2]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (50, 18), interpolation=cv2.INTER_LINEAR)

        # Adaptive threshold based on peak brightness in the clock pill
        peak = float(np.percentile(gray, 97))
        if peak < 110.0:
            return None, 0.0
        thr = max(95.0, peak * 0.62)
        _, bw = cv2.threshold(gray, thr, 255, cv2.THRESH_BINARY)

        num, _, stats, _ = cv2.connectedComponentsWithStats(bw)
        boxes: list[tuple[int, int, int, int]] = []
        for k in range(1, num):
            bx, by, bw_c, bh_c, area = stats[k]
            if bh_c >= 8 and bw_c >= 3 and bw_c <= 14 and area >= 15:
                boxes.append((int(bx), int(by), int(bw_c), int(bh_c)))
        boxes.sort(key=lambda b: b[0])

        if len(boxes) != 4:
            return None, 0.0

        digits: list[int] = []
        min_conf = 1.0
        for bx, by, bw_c, bh_c in boxes:
            g = cv2.resize(gray[by : by + bh_c, bx : bx + bw_c], (12, 16), interpolation=cv2.INTER_AREA)
            vec = _normalize_glyph(g)
            sims = self.templates @ vec
            best_d = int(np.argmax(sims))
            best_c = float(sims[best_d])
            digits.append(best_d)
            if best_c < min_conf:
                min_conf = best_c

        if min_conf < 0.72:
            return None, min_conf

        minutes = digits[0] * 10 + digits[1]
        seconds = digits[2] * 10 + digits[3]
        if seconds >= 60:
            return None, min_conf
        return minutes * 60 + seconds, min_conf
