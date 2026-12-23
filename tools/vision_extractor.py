#!/usr/bin/env python3
"""
YOLOv8n + Two-Stage Motion Tracklet + MobileNetV3 Multi-Frame Re-ID extractor
for OBS Spectator LoL replays.

Pipeline:
1. Auto-detect Minimap ROI (HUD scale 0-100) and extract 10 Spectator sidebar portraits.
2. Run YOLOv8n (blue_champ / red_champ) on GPU at 1 FPS in-game.
3. Build motion-continuous tracklets per team (never locking ID on a single noisy frame).
4. Compute batched MobileNetV3-Small + RGB ZNCC + HSV embeddings on isolated frames
   of each tracklet and solve global multi-frame Hungarian assignment to players #1..#10.
5. Apply early-game fountain anchoring and 3-frame trajectory smoothing, then export
   via timeline_processor.exe to timeline_1fps.json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "tools"))
from clock_ocr import SpectatorClockOCR  # noqa: E402

DEFAULT_MODEL = ROOT_DIR / "vision" / "models" / "minimap_best.pt"
DEFAULT_ONNX_YOLO = ROOT_DIR / "vision" / "models" / "minimap_best.onnx"
DEFAULT_ONNX_EMB = ROOT_DIR / "vision" / "models" / "mobilenet_v3_small.onnx"


def get_standard_minimap_roi(frame: np.ndarray) -> tuple[int, int, int]:
    """
    Fixed standard minimap ROI calibrated to the 24s reference clip (~392x392 on 1080p,
    HUD Minimap Scale ~50-60), scaled proportionally to the video resolution.
    Keeps a minimal 2px inset so champion rings at fountain corners are never clipped.
    """
    h, w = frame.shape[:2]
    sx = w / 1920.0
    sy = h / 1080.0
    rx = int(round(1520.0 * sx))
    ry = int(round(680.0 * sy))
    rsz = int(round(392.0 * min(sx, sy)))
    rx = max(0, min(w - 64, rx))
    ry = max(0, min(h - 64, ry))
    rsz = min(rsz, w - rx, h - ry)
    return rx, ry, rsz


def get_portrait_box(frame_w: int, frame_h: int, player_idx: int) -> tuple[int, int, int]:
    """Return (x, y, size) of Spectator sidebar portrait for player_idx 0..9."""
    sx = frame_w / 1920.0
    sy = frame_h / 1080.0
    slot = player_idx % 5
    is_blue = player_idx < 5
    hp_y = 208.0 + slot * 103.0
    psize = max(16, int(round(40.0 * sy)))
    py = int(round((hp_y - 50.0) * sy))
    center_x = 39.0 if is_blue else (1920.0 - 39.0)
    px = int(round(center_x * sx)) - psize // 2
    px = max(0, min(frame_w - psize, px))
    py = max(0, min(frame_h - psize, py))
    return px, py, psize


def make_circular_mask(size: int, radius_frac: float = 0.44) -> np.ndarray:
    yy, xx = np.ogrid[:size, :size]
    c = (size - 1) * 0.5
    return ((xx - c) ** 2 + (yy - c) ** 2) <= (size * radius_frac) ** 2


CIRC_MASK_24 = make_circular_mask(24, 0.44)
CIRC_MASK_24_NO_LVL = CIRC_MASK_24.copy()
CIRC_MASK_24_NO_LVL[16:, :9] = False
CIRC_MASK_24_NO_LVL[16:, 15:] = False

CIRC_MASK_64 = make_circular_mask(64, 0.44)
CIRC_MASK_64_NO_LVL = CIRC_MASK_64.copy()
CIRC_MASK_64_NO_LVL[44:, :22] = False
CIRC_MASK_64_NO_LVL[44:, 42:] = False


def extract_color_feature(bgr_patch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute normalized RGB vector + 2D Hue-Sat histogram inside circular mask."""
    small = cv2.resize(bgr_patch, (24, 24), interpolation=cv2.INTER_AREA)
    pixels = small[CIRC_MASK_24_NO_LVL].astype(np.float32)
    centered = pixels - pixels.mean(axis=0, keepdims=True)
    norm = float(np.linalg.norm(centered))
    rgb_vec = (centered / norm).reshape(-1) if norm > 1e-3 else np.zeros(centered.size, dtype=np.float32)

    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    mask_u8 = CIRC_MASK_24_NO_LVL.astype(np.uint8) * 255
    hist = cv2.calcHist([hsv], [0, 1], mask_u8, [12, 8], [0, 180, 0, 256]).flatten()
    h_norm = float(np.linalg.norm(hist))
    if h_norm > 1e-5:
        hist /= h_norm
    return rgb_vec, hist.astype(np.float32)


class OnnxYoloDetector:
    """Lightweight Pure-ONNX YOLOv8n detector (no PyTorch/Ultralytics needed — ideal for Surface Pro 5)."""

    def __init__(self, onnx_path: Path) -> None:
        import onnxruntime as ort

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = min(4, max(1, os.cpu_count() or 2))
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(onnx_path), sess_opts, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name

    def predict(
        self,
        img_512_bgr: np.ndarray,
        conf_thr: float = 0.38,
        iou_thr: float = 0.45,
    ) -> list[tuple[int, float, int, int, int, int]]:
        """Return list of (cls, conf, x1, y1, x2, y2) with class-agnostic NMS."""
        rgb = cv2.cvtColor(img_512_bgr, cv2.COLOR_BGR2RGB)
        blob = (rgb.transpose(2, 0, 1).astype(np.float32) * (1.0 / 255.0))[None, ...]
        raw = self.sess.run(None, {self.input_name: blob})[0][0]  # (6, 5376)
        preds = raw.T  # (5376, 6): cx, cy, w, h, p0, p1

        scores = preds[:, 4:]
        cls_ids = np.argmax(scores, axis=1)
        confs = scores[np.arange(len(preds)), cls_ids]
        keep = confs >= conf_thr
        if not np.any(keep):
            return []

        preds = preds[keep]
        cls_ids = cls_ids[keep]
        confs = confs[keep]

        cx, cy, bw, bh = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
        x1 = np.clip(cx - bw * 0.5, 0, 512)
        y1 = np.clip(cy - bh * 0.5, 0, 512)
        boxes_xywh = np.stack([x1, y1, bw, bh], axis=1).tolist()

        # Class-agnostic NMS across both classes
        idxs = cv2.dnn.NMSBoxes(boxes_xywh, confs.tolist(), conf_thr, iou_thr)
        if len(idxs) == 0:
            return []

        out: list[tuple[int, float, int, int, int, int]] = []
        for idx in np.array(idxs).reshape(-1):
            bx1 = int(round(x1[idx]))
            by1 = int(round(y1[idx]))
            bx2 = int(round(min(512.0, x1[idx] + bw[idx])))
            by2 = int(round(min(512.0, y1[idx] + bh[idx])))
            out.append((int(cls_ids[idx]), float(confs[idx]), bx1, by1, bx2, by2))
        return out


class TorchYoloDetector:
    """GPU-accelerated Ultralytics YOLOv8n detector (used when CUDA is available)."""

    def __init__(self, pt_path: Path, device: int | str) -> None:
        from ultralytics import YOLO

        self.model = YOLO(str(pt_path))
        self.device = device

    def predict(
        self,
        img_512_bgr: np.ndarray,
        conf_thr: float = 0.38,
        iou_thr: float = 0.45,
    ) -> list[tuple[int, float, int, int, int, int]]:
        res = self.model.predict(
            img_512_bgr,
            imgsz=512,
            conf=conf_thr,
            iou=iou_thr,
            agnostic_nms=True,
            device=self.device,
            verbose=False,
        )[0]
        out: list[tuple[int, float, int, int, int, int]] = []
        for box in res.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            out.append((cls, conf, x1, y1, x2, y2))
        return out


class OnnxDeepEmbedder:
    """Lightweight Pure-ONNX MobileNetV3-Small feature extractor (no PyTorch needed)."""

    def __init__(self, onnx_path: Path) -> None:
        import onnxruntime as ort

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = min(4, max(1, os.cpu_count() or 2))
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(onnx_path), sess_opts, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name

    def embed_batch(self, patches_bgr: list[np.ndarray], batch_size: int = 32) -> np.ndarray:
        if not patches_bgr:
            return np.zeros((0, 576), dtype=np.float32)
        outs: list[np.ndarray] = []
        for start in range(0, len(patches_bgr), batch_size):
            batch = patches_bgr[start : start + batch_size]
            arr = np.empty((len(batch), 3, 64, 64), dtype=np.float32)
            for i, p in enumerate(batch):
                im64 = cv2.resize(p, (64, 64), interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(im64, cv2.COLOR_BGR2RGB)
                rgb[~CIRC_MASK_64_NO_LVL] = 0
                arr[i] = rgb.transpose(2, 0, 1).astype(np.float32) * (1.0 / 255.0)
            feats = self.sess.run(None, {self.input_name: arr})[0]
            outs.append(feats.astype(np.float32))
        return np.concatenate(outs, axis=0)


class DeepEmbedder:
    """GPU PyTorch MobileNetV3-Small feature extractor for champion Re-ID."""

    def __init__(self, device: str | int) -> None:
        import torch
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

        self.torch = torch
        self.device = torch.device(f"cuda:{device}" if isinstance(device, int) else device)
        self.model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT).to(self.device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    def embed_batch(self, patches_bgr: list[np.ndarray], batch_size: int = 128) -> np.ndarray:
        if not patches_bgr:
            return np.zeros((0, 576), dtype=np.float32)
        torch = self.torch
        outs: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(patches_bgr), batch_size):
                batch = patches_bgr[start : start + batch_size]
                arr = np.empty((len(batch), 64, 64, 3), dtype=np.uint8)
                for i, p in enumerate(batch):
                    im64 = cv2.resize(p, (64, 64), interpolation=cv2.INTER_AREA)
                    rgb = cv2.cvtColor(im64, cv2.COLOR_BGR2RGB)
                    rgb[~CIRC_MASK_64_NO_LVL] = 0
                    arr[i] = rgb
                tensor = torch.from_numpy(arr).to(self.device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
                tensor = (tensor - self.mean) / self.std
                feats = self.model.avgpool(self.model.features(tensor)).flatten(1)
                feats = torch.nn.functional.normalize(feats, p=2, dim=1)
                outs.append(feats.cpu().numpy().astype(np.float32))
        return np.concatenate(outs, axis=0)


def create_vision_backends(model_path: Path, backend: str = "auto") -> tuple[Any, Any, str]:
    """Select GPU PyTorch when available, otherwise lightweight Pure-ONNX CPU runtime."""
    use_onnx = False
    if backend == "onnx":
        use_onnx = True
    elif backend == "auto":
        cuda_ok = False
        try:
            import torch
            cuda_ok = bool(torch.cuda.is_available())
        except Exception:
            cuda_ok = False
        if not cuda_ok and DEFAULT_ONNX_YOLO.exists() and DEFAULT_ONNX_EMB.exists():
            use_onnx = True

    if use_onnx:
        yolo_onnx = model_path if model_path.suffix.lower() == ".onnx" else DEFAULT_ONNX_YOLO
        if not yolo_onnx.exists() or not DEFAULT_ONNX_EMB.exists():
            raise RuntimeError("Thieu file ONNX (vision/models/minimap_best.onnx hoac mobilenet_v3_small.onnx).")
        return OnnxYoloDetector(yolo_onnx), OnnxDeepEmbedder(DEFAULT_ONNX_EMB), "onnx-cpu"

    import torch
    device: int | str = 0 if torch.cuda.is_available() else "cpu"
    return TorchYoloDetector(model_path, device), DeepEmbedder(device), f"torch-{device}"


@dataclass
class DetObs:
    sec: int
    team: int
    conf: float
    wx: float
    wz: float
    x1: int
    y1: int
    x2: int
    y2: int
    patch_bgr: np.ndarray
    isolated: bool = True
    deep_emb: np.ndarray | None = None
    rgb_vec: np.ndarray | None = None
    hsv_hist: np.ndarray | None = None


@dataclass
class Tracklet:
    tid: int
    team: int
    obs: list[DetObs] = field(default_factory=list)

    @property
    def start_sec(self) -> int:
        return self.obs[0].sec

    @property
    def end_sec(self) -> int:
        return self.obs[-1].sec

    def overlaps(self, other: "Tracklet") -> bool:
        return not (self.end_sec < other.start_sec or other.end_sec < self.start_sec)


def build_team_tracklets(
    dets_by_sec: dict[int, list[DetObs]],
    team: int,
) -> list[Tracklet]:
    """Link detections into motion-continuous tracklets using spatial Hungarian matching."""
    active: list[Tracklet] = []
    finished: list[Tracklet] = []
    next_tid = 0

    for sec in sorted(dets_by_sec.keys()):
        dets = dets_by_sec[sec]
        # Retire stale tracklets (gap > 5s)
        still_active: list[Tracklet] = []
        for tr in active:
            if sec - tr.end_sec > 5:
                finished.append(tr)
            else:
                still_active.append(tr)
        active = still_active

        if not dets:
            continue

        # Mark isolated vs crowded detections within same team
        for i, d in enumerate(dets):
            d.isolated = True
            for j, other in enumerate(dets):
                if i == j:
                    continue
                if math.hypot(d.wx - other.wx, d.wz - other.wz) < 650.0:
                    d.isolated = False
                    break

        if not active:
            for d in dets:
                active.append(Tracklet(tid=next_tid, team=team, obs=[d]))
                next_tid += 1
            continue

        cost = np.full((len(active), len(dets)), 1e6, dtype=np.float32)
        for ri, tr in enumerate(active):
            last = tr.obs[-1]
            dt = max(1, sec - last.sec)
            max_gate = 520.0 * dt + 450.0
            for ci, d in enumerate(dets):
                dist = math.hypot(d.wx - last.wx, d.wz - last.wz)
                if dist <= max_gate:
                    # Slight appearance tie-breaker when two teammates are close
                    app_bonus = 0.0
                    if last.deep_emb is not None and d.deep_emb is not None:
                        app_bonus = 350.0 * (1.0 - float(np.dot(last.deep_emb, d.deep_emb)))
                    cost[ri, ci] = dist + app_bonus

        row_ind, col_ind = linear_sum_assignment(cost)
        matched_cols: set[int] = set()
        for ri, ci in zip(row_ind, col_ind):
            if cost[ri, ci] < 1e5:
                active[ri].obs.append(dets[ci])
                matched_cols.add(ci)

        for ci, d in enumerate(dets):
            if ci not in matched_cols:
                active.append(Tracklet(tid=next_tid, team=team, obs=[d]))
                next_tid += 1

    finished.extend(active)
    return finished


def compute_tracklet_slot_scores(
    tracklets: list[Tracklet],
    tpl_deep: np.ndarray,
    tpl_rgb: np.ndarray,
    tpl_hsv: np.ndarray,
) -> np.ndarray:
    """Compute (num_tracklets, 5) multi-frame averaged appearance similarity matrix."""
    scores = np.zeros((len(tracklets), 5), dtype=np.float32)
    for ti, tr in enumerate(tracklets):
        iso_obs = [o for o in tr.obs if o.isolated]
        use_obs = iso_obs if len(iso_obs) >= 3 else tr.obs
        # Weight by detection confidence
        weights = np.array([max(0.1, o.conf) for o in use_obs], dtype=np.float32)
        weights /= weights.sum()

        deep_mat = np.stack([o.deep_emb for o in use_obs], axis=0)  # (N, 576)
        rgb_mat = np.stack([o.rgb_vec for o in use_obs], axis=0)    # (N, D)
        hsv_mat = np.stack([o.hsv_hist for o in use_obs], axis=0)   # (N, H)

        deep_sim = (deep_mat @ tpl_deep.T)  # (N, 5)
        rgb_sim = (rgb_mat @ tpl_rgb.T)     # (N, 5)
        hsv_sim = (hsv_mat @ tpl_hsv.T)     # (N, 5)

        frame_sim = 0.50 * deep_sim + 0.30 * rgb_sim + 0.20 * hsv_sim
        scores[ti] = (frame_sim * weights[:, None]).sum(axis=0)
    return scores


def assign_tracklets_to_slots(
    tracklets: list[Tracklet],
    score_mat: np.ndarray,
    team: int,
) -> dict[int, int]:
    """
    Assign each tracklet tid -> team slot (0..4) using global Hungarian assignment
    for the longest mutually-overlapping anchor tracklets, followed by conflict-free
    assignment with physical anti-teleport gating for shorter fragments.
    """
    if not tracklets:
        return {}

    own_fountain = (400.0, 400.0) if team == 0 else (14300.0, 14300.0)
    enemy_fountain = (14300.0, 14300.0) if team == 0 else (400.0, 400.0)

    order = sorted(range(len(tracklets)), key=lambda i: len(tracklets[i].obs), reverse=True)
    tid_to_slot: dict[int, int] = {}
    slot_tracklets: dict[int, list[Tracklet]] = {s: [] for s in range(5)}

    # Step 1: Pick up to 5 longest mutually-overlapping anchor tracklets and solve globally
    anchors: list[int] = []
    for idx in order:
        if len(tracklets[idx].obs) < 3:
            continue
        if all(tracklets[idx].overlaps(tracklets[a]) for a in anchors):
            anchors.append(idx)
            if len(anchors) == 5:
                break

    if anchors:
        sub_scores = score_mat[anchors]  # (K, 5)
        r_ind, c_ind = linear_sum_assignment(-sub_scores)
        for r, c in zip(r_ind, c_ind):
            tr = tracklets[anchors[r]]
            tid_to_slot[tr.tid] = int(c)
            slot_tracklets[int(c)].append(tr)

    # Step 2: Assign remaining tracklets by length descending with anti-teleport physics gate
    anchor_set = set(anchors)
    for idx in order:
        if idx in anchor_set:
            continue
        tr = tracklets[idx]
        # Reject obvious early-game false positives inside enemy base
        if tr.start_sec < 45 and math.hypot(tr.obs[0].wx - enemy_fountain[0], tr.obs[0].wz - enemy_fountain[1]) < 4500.0:
            continue

        best_slot = -1
        best_score = -1e9
        for s in range(5):
            if any(tr.overlaps(existing) for existing in slot_tracklets[s]):
                continue

            # Find nearest preceding and following tracklets in slot s
            prev_tr = max(
                (e for e in slot_tracklets[s] if e.end_sec < tr.start_sec),
                key=lambda e: e.end_sec,
                default=None,
            )
            next_tr = min(
                (e for e in slot_tracklets[s] if e.start_sec > tr.end_sec),
                key=lambda e: e.start_sec,
                default=None,
            )

            valid = True
            sc = float(score_mat[idx, s])

            if prev_tr is not None:
                dt = max(1, tr.start_sec - prev_tr.end_sec)
                dist = math.hypot(tr.obs[0].wx - prev_tr.obs[-1].wx, tr.obs[0].wz - prev_tr.obs[-1].wz)
                max_walk = 480.0 * dt + 900.0
                at_own_fountain = math.hypot(tr.obs[0].wx - own_fountain[0], tr.obs[0].wz - own_fountain[1]) < 2200.0
                if dist > max_walk and not at_own_fountain:
                    valid = False
                elif dt > 5 and float(score_mat[idx, s]) < 0.22:
                    valid = False
                elif dist <= max_walk:
                    sc += 0.20 * max(0.0, 1.0 - dist / max_walk)

            if valid and next_tr is not None:
                dt = max(1, next_tr.start_sec - tr.end_sec)
                dist = math.hypot(next_tr.obs[0].wx - tr.obs[-1].wx, next_tr.obs[0].wz - tr.obs[-1].wz)
                max_walk = 480.0 * dt + 900.0
                next_at_own_fountain = math.hypot(next_tr.obs[0].wx - own_fountain[0], next_tr.obs[0].wz - own_fountain[1]) < 2200.0
                if dist > max_walk and not next_at_own_fountain:
                    valid = False
                elif dt > 5 and float(score_mat[idx, s]) < 0.22:
                    valid = False
                elif dist <= max_walk:
                    sc += 0.20 * max(0.0, 1.0 - dist / max_walk)

            if valid and sc > best_score:
                best_score = sc
                best_slot = s

        if best_slot >= 0 and best_score > 0.12:
            tid_to_slot[tr.tid] = best_slot
            slot_tracklets[best_slot].append(tr)

    return tid_to_slot


def remove_teleport_spikes(
    pts: list[tuple[int, float, float]],
    own_fountain: tuple[float, float],
) -> list[tuple[int, float, float]]:
    """Drop short 1..4 point outlier spikes that teleport >3000 units away from the main track."""
    if len(pts) < 4:
        return pts
    cleaned = list(pts)
    changed = True
    while changed and len(cleaned) >= 4:
        changed = False
        n = len(cleaned)
        i = 1
        while i < n - 1:
            t_prev, x_prev, z_prev = cleaned[i - 1]
            t_cur, x_cur, z_cur = cleaned[i]
            dt_in = max(1, t_cur - t_prev)
            d_in = math.hypot(x_cur - x_prev, z_cur - z_prev)
            near_fountain = math.hypot(x_cur - own_fountain[0], z_cur - own_fountain[1]) < 2200.0

            if d_in > max(2800.0, 520.0 * dt_in + 1000.0) and not near_fountain:
                # Check if trajectory returns near prev within 1..4 samples
                return_idx = -1
                for span in range(1, min(5, n - i)):
                    t_after, x_after, z_after = cleaned[i + span]
                    dt_span = max(1, t_after - t_prev)
                    if math.hypot(x_after - x_prev, z_after - z_prev) <= 550.0 * dt_span + 1400.0:
                        return_idx = i + span
                        break
                if return_idx != -1:
                    del cleaned[i:return_idx]
                    changed = True
                    break
            i += 1
    return cleaned


def build_1fps_timeline_python(raw_data: dict[str, Any]) -> dict[str, Any]:
    """Pure-Python equivalent of TimelineProcessor.cpp (used when timeline_processor.exe is absent)."""
    duration = max(0, int(raw_data.get("matchDuration", 0)))
    participants = raw_data.get("participants", [])
    teams = {p["id"]: int(p.get("team", 100 if p["id"] <= 5 else 200)) for p in participants}

    movs_by_p: dict[int, list[tuple[float, float, float]]] = {i: [] for i in range(1, 11)}
    for m in raw_data.get("movements", []):
        pid = int(m.get("id", 0))
        if 1 <= pid <= 10:
            movs_by_p[pid].append((float(m["time"]), float(m["x"]), float(m["z"])))
    for pid in movs_by_p:
        movs_by_p[pid].sort(key=lambda t: t[0])

    deaths_by_p: dict[int, list[dict[str, float]]] = {i: [] for i in range(1, 11)}
    for d in raw_data.get("deaths", []):
        pid = int(d.get("id", 0))
        if 1 <= pid <= 10:
            deaths_by_p[pid].append(d)

    def interp(pid: int, target_sec: float) -> tuple[float, float]:
        fountain = (400.0, 400.0) if teams.get(pid, 100 if pid <= 5 else 200) == 100 else (14300.0, 14300.0)
        for d in deaths_by_p[pid]:
            if d["deathTime"] <= target_sec < d["respawnTime"]:
                return d["x"], d["z"]
        movs = movs_by_p[pid]
        if not movs:
            return fountain
        # Binary search
        lo, hi = 0, len(movs)
        while lo < hi:
            mid = (lo + hi) // 2
            if movs[mid][0] < target_sec:
                lo = mid + 1
            else:
                hi = mid
        if lo == 0:
            return movs[0][1], movs[0][2]
        if lo == len(movs):
            return movs[-1][1], movs[-1][2]
        prev_t, prev_x, prev_z = movs[lo - 1]
        next_t, next_x, next_z = movs[lo]
        start_x, start_z, start_t = prev_x, prev_z, prev_t
        for d in deaths_by_p[pid]:
            if prev_t < d["respawnTime"] <= target_sec and d["respawnTime"] < next_t:
                start_x, start_z, start_t = fountain[0], fountain[1], d["respawnTime"]
        dt = next_t - start_t
        alpha = (target_sec - start_t) / dt if dt > 1e-4 else 0.0
        return start_x + (next_x - start_x) * alpha, start_z + (next_z - start_z) * alpha

    frames = []
    for sec in range(duration + 1):
        players = []
        for pid in range(1, 11):
            px, pz = interp(pid, float(sec))
            players.append({"id": pid, "x": round(px, 2), "z": round(pz, 2)})
        frames.append({"second": sec, "players": players})

    return {
        "matchDuration": duration,
        "startClockSec": int(raw_data.get("startClockSec", 0)),
        "fps": 1,
        "mapBounds": {"min": 0.0, "max": 14820.0},
        "participants": participants,
        "frames": frames,
    }


def smooth_player_movements(pts: list[tuple[int, float, float]]) -> list[tuple[int, float, float]]:
    """Gentle 3-frame weighted moving average (0.25, 0.50, 0.25) on continuous segments."""
    if len(pts) < 3:
        return pts
    out = [pts[0]]
    for i in range(1, len(pts) - 1):
        t0, x0, z0 = pts[i - 1]
        t1, x1, z1 = pts[i]
        t2, x2, z2 = pts[i + 1]
        if (
            (t1 - t0) <= 2
            and (t2 - t1) <= 2
            and math.hypot(x1 - x0, z1 - z0) < 1500.0
            and math.hypot(x2 - x1, z2 - z1) < 1500.0
        ):
            sx = 0.25 * x0 + 0.50 * x1 + 0.25 * x2
            sz = 0.25 * z0 + 0.50 * z1 + 0.25 * z2
            out.append((t1, sx, sz))
        else:
            out.append((t1, x1, z1))
    out.append(pts[-1])
    return out


def parse_roi(roi_str: str) -> tuple[int, int, int] | None:
    if not roi_str.strip():
        return None
    parts = [p.strip() for p in roi_str.split(",")]
    if len(parts) != 3:
        raise ValueError("--roi must be x,y,size")
    return int(parts[0]), int(parts[1]), int(parts[2])


def process_video(
    video_path: Path,
    out_1fps_path: Path,
    raw_out_path: Path,
    model_path: Path,
    replay_speed: float = 1.0,
    manual_roi: tuple[int, int, int] | None = None,
    debug_video_path: Path | None = None,
    backend: str = "auto",
) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Khong the mo video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)
    duration_sec = (frame_count / fps) if frame_count > 0 else 1.0
    total_game_sec = max(1, int(math.floor(duration_sec * replay_speed)))

    print(
        f"[Video] {width}x{height}, fps={fps:.2f}, video={duration_sec:.2f}s, "
        f"speed={replay_speed}x -> game={total_game_sec}s",
        flush=True,
    )

    yolo, embedder, active_backend = create_vision_backends(model_path, backend)
    print(f"[Backend] {active_backend}", flush=True)
    clock_ocr = SpectatorClockOCR()

    roi: tuple[int, int, int] | None = manual_roi
    champ_names: list[str] = [f"Blue{i+1}" if i < 5 else f"Red{i-4}" for i in range(10)]
    portrait_patches: list[np.ndarray] = []
    baseline_luma = np.zeros(10, dtype=np.float32)

    is_dead: list[bool] = [False] * 10
    death_start: list[float] = [0.0] * 10
    death_intervals: list[tuple[int, float, float]] = []

    dets_by_team: dict[int, dict[int, list[DetObs]]] = {0: {}, 1: {}}
    all_obs: list[DetObs] = []
    debug_frames: dict[int, np.ndarray] = {}

    portraits_dir = ROOT_DIR / "output" / "portraits"
    portraits_dir.mkdir(parents=True, exist_ok=True)

    initialized = False
    use_ocr = clock_ocr.ready
    start_clock_sec: int | None = None
    last_ocr_sec: int | None = None
    processed_secs: set[int] = set()
    max_rel_sec = 0

    next_game_sec = 0
    frame_idx = 0
    last_pct = -1

    # Pass 1: Read video, sync via Clock OCR (with speed fallback), detect minimap boxes & deaths
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_sec = frame_idx / fps
        frame_idx += 1

        sec: int | None = None
        if use_ocr:
            ocr_sec, _ = clock_ocr.read_seconds(frame)
            if ocr_sec is not None:
                # Reject sudden impossible clock jumps (> 15s backward or > 20s forward in 1 frame)
                if last_ocr_sec is None or (-2 <= (ocr_sec - last_ocr_sec) <= 20):
                    if start_clock_sec is None:
                        start_clock_sec = 0 if ocr_sec <= 5 else ocr_sec
                        print(f"[ClockOCR] Bat dau tai {start_clock_sec // 60:02d}:{start_clock_sec % 60:02d} ({start_clock_sec}s)", flush=True)
                    last_ocr_sec = ocr_sec
                    rel_sec = max(0, ocr_sec - start_clock_sec)
                    if rel_sec in processed_secs:
                        continue
                    sec = rel_sec

        if sec is None:
            if start_clock_sec is not None:
                # OCR already active; skip unreadable/duplicate transition frame
                continue
            # Fallback to video timestamp * replay_speed if clock is not visible
            game_sec = frame_sec * replay_speed
            if game_sec + 0.05 < next_game_sec:
                continue
            sec = next_game_sec
            while next_game_sec <= int(math.floor(game_sec + 0.05)):
                next_game_sec += 1
            if sec in processed_secs:
                continue

        processed_secs.add(sec)
        if sec > max_rel_sec:
            max_rel_sec = sec

        if not initialized:
            if roi is None:
                roi = get_standard_minimap_roi(frame)
            print(f"[Minimap] ROI=({roi[0]}, {roi[1]}, {roi[2]}x{roi[2]})", flush=True)

            for i in range(10):
                px, py, psize = get_portrait_box(width, height, i)
                crop_p = frame[py : py + psize, px : px + psize].copy()
                portrait_patches.append(crop_p)
                center_p = crop_p[psize // 4 : (psize * 3) // 4, psize // 4 : (psize * 3) // 4]
                baseline_luma[i] = float(cv2.cvtColor(center_p, cv2.COLOR_BGR2GRAY).mean())

                icon_64 = cv2.resize(crop_p, (64, 64), interpolation=cv2.INTER_CUBIC)
                cv2.imwrite(str(portraits_dir / f"p{i+1}.png"), icon_64)
                cv2.imwrite(str(portraits_dir / f"p{i+1}.bmp"), icon_64)

            initialized = True

        # Death state from sidebar portrait brightness
        for i in range(10):
            if i == 9 and roi[1] < int(height * 0.57):
                continue
            px, py, psize = get_portrait_box(width, height, i)
            center_p = frame[
                py + psize // 4 : py + (psize * 3) // 4,
                px + psize // 4 : px + (psize * 3) // 4,
            ]
            luma = float(cv2.cvtColor(center_p, cv2.COLOR_BGR2GRAY).mean())
            dead_now = (baseline_luma[i] > 12.0) and (luma < baseline_luma[i] * 0.52)
            if dead_now and not is_dead[i]:
                is_dead[i] = True
                death_start[i] = float(sec)
            elif not dead_now and is_dead[i]:
                is_dead[i] = False
                death_intervals.append((i, death_start[i], float(sec)))

        rx, ry, rsz = roi
        minimap_crop = frame[ry : ry + rsz, rx : rx + rsz]
        inp = cv2.resize(minimap_crop, (512, 512), interpolation=cv2.INTER_LINEAR)
        if debug_video_path is not None:
            debug_frames[sec] = inp

        boxes = yolo.predict(inp, conf_thr=0.38, iou_thr=0.45)
        frame_obs: list[DetObs] = []

        for cls, conf, x1, y1, x2, y2 in boxes:
            bw, bh = x2 - x1, y2 - y1
            if bw < 10 or bh < 10:
                continue
            if max(bw, bh) / max(1, min(bw, bh)) > 1.7:
                continue
            cx = (x1 + x2) * 0.5
            cy = (y1 + y2) * 0.5
            if cx < 10.0 or cy < 10.0:
                continue

            pad_x = max(1, bw // 8)
            pad_y = max(1, bh // 8)
            patch = inp[
                max(0, y1 + pad_y) : min(512, y2 - pad_y),
                max(0, x1 + pad_x) : min(512, x2 - pad_x),
            ]
            if patch.size == 0:
                patch = inp[max(0, y1) : min(512, y2), max(0, x1) : min(512, x2)]

            wx = max(0.0, min(14820.0, (cx / 512.0) * 14820.0))
            wz = max(0.0, min(14820.0, (1.0 - cy / 512.0) * 14820.0))
            frame_obs.append(DetObs(
                sec=sec, team=cls, conf=conf, wx=wx, wz=wz,
                x1=x1, y1=y1, x2=x2, y2=y2, patch_bgr=patch.copy(),
            ))

        all_obs.extend(frame_obs)

        pct = int(frame_idx * 85 / max(1, frame_count)) if frame_count > 0 else 85
        if pct != last_pct:
            last_pct = pct
            print(f"[Progress] {pct}/100", flush=True)

    cap.release()
    if not initialized:
        raise RuntimeError("Khong doc duoc frame nao tu video.")

    final_duration = max(1, max_rel_sec)
    effective_start_clock = start_clock_sec or 0

    for i in range(10):
        if is_dead[i]:
            death_intervals.append((i, death_start[i], float(final_duration + 10)))

    # Pass 2: Batched MobileNetV3 + Color feature extraction on GPU
    portrait_deep = embedder.embed_batch(portrait_patches)
    portrait_rgb = np.stack([extract_color_feature(p)[0] for p in portrait_patches], axis=0)
    portrait_hsv = np.stack([extract_color_feature(p)[1] for p in portrait_patches], axis=0)

    if all_obs:
        obs_deep = embedder.embed_batch([o.patch_bgr for o in all_obs])
        for o, emb in zip(all_obs, obs_deep):
            o.deep_emb = emb
            o.rgb_vec, o.hsv_hist = extract_color_feature(o.patch_bgr)
            o.patch_bgr = np.empty(0, dtype=np.uint8)  # Free patch memory early (important on 8GB RAM)

            # Hard fountain laser-zone ownership (enemy champions cannot stand in enemy fountain)
            if o.wx < 1400.0 and o.wz < 1400.0:
                o.team = 0
            elif o.wx > 13400.0 and o.wz > 13400.0:
                o.team = 1
            else:
                # Cross-Team Re-ID correction ONLY for border-clipped boxes (where YOLO loses the team ring)
                touches_edge = (o.x1 <= 8) or (o.y1 <= 8) or (o.x2 >= 504) or (o.y2 >= 504)
                if touches_edge:
                    sims = (
                        0.50 * (portrait_deep @ o.deep_emb)
                        + 0.30 * (portrait_rgb @ o.rgb_vec)
                        + 0.20 * (portrait_hsv @ o.hsv_hist)
                    )
                    best_blue = float(sims[:5].max())
                    best_red = float(sims[5:].max())
                    if o.team == 1 and (best_blue > best_red + 0.04):
                        o.team = 0
                    elif o.team == 0 and (best_red > best_blue + 0.04):
                        o.team = 1

            # Group into dets_by_team after cross-team verification
            dets_by_team[o.team].setdefault(o.sec, []).append(o)

        for team_idx in (0, 1):
            for sec_k in list(dets_by_team[team_idx].keys()):
                dets_by_team[team_idx][sec_k] = sorted(
                    dets_by_team[team_idx][sec_k], key=lambda x: x.conf, reverse=True
                )[:5]

    # Pass 3: Motion Tracklets + Global Multi-Frame Re-ID Assignment
    player_pts: dict[int, list[tuple[int, float, float]]] = {i: [] for i in range(10)}
    assigned_obs_by_sec: dict[int, list[tuple[int, DetObs]]] = {}

    for team_idx in (0, 1):
        offset = team_idx * 5
        tracklets = build_team_tracklets(dets_by_team[team_idx], team_idx)
        score_mat = compute_tracklet_slot_scores(
            tracklets,
            portrait_deep[offset : offset + 5],
            portrait_rgb[offset : offset + 5],
            portrait_hsv[offset : offset + 5],
        )
        tid_to_slot = assign_tracklets_to_slots(tracklets, score_mat, team_idx)

        for tr in tracklets:
            if tr.tid not in tid_to_slot:
                continue
            pid = offset + tid_to_slot[tr.tid]
            for o in tr.obs:
                player_pts[pid].append((o.sec, o.wx, o.wz))
                if debug_video_path is not None:
                    assigned_obs_by_sec.setdefault(o.sec, []).append((pid, o))

    # Early-game Fountain Anchor: only when match clock actually starts at 00:00
    early_det_count = sum(
        len(dets_by_team[0].get(s, [])) + len(dets_by_team[1].get(s, []))
        for s in range(0, 4)
    )
    starts_at_fountain = (effective_start_clock == 0) and (early_det_count <= 4)

    movements: list[dict[str, Any]] = []
    for pid in range(10):
        pts = sorted(player_pts[pid], key=lambda p: p[0])
        # Deduplicate same second
        dedup: list[tuple[int, float, float]] = []
        for p in pts:
            if not dedup or dedup[-1][0] != p[0]:
                dedup.append(p)
        own_fountain = (400.0, 400.0) if pid < 5 else (14300.0, 14300.0)
        pts = remove_teleport_spikes(dedup, own_fountain)
        pts = smooth_player_movements(pts)

        if starts_at_fountain:
            fx, fz = (400.0, 400.0) if pid < 5 else (14300.0, 14300.0)
            if not pts:
                pts = [(0, fx, fz)]
            elif pts[0][0] > 0:
                first_t = pts[0][0]
                if first_t <= 55:
                    # Keep at fountain until ~15s (wall drop) if first detection is later
                    if first_t > 16:
                        pts.insert(0, (15, fx, fz))
                    pts.insert(0, (0, fx, fz))

        player_pts[pid] = pts
        for sec_i, wx, wz in pts:
            movements.append({
                "id": pid + 1,
                "time": float(sec_i),
                "x": round(wx, 2),
                "z": round(wz, 2),
            })

    # Convert death intervals to DeathEvent JSON (filter out false <5s dips or alive-on-lane dips)
    deaths: list[dict[str, Any]] = []
    for pid, d_start, d_end in death_intervals:
        if (d_end - d_start) < 5.0:
            continue
        # Confirm player was actually absent from minimap during most of the death interval
        seen_during = sum(1 for sec_i, _, _ in player_pts[pid] if (d_start + 1.0) <= sec_i <= (d_end - 1.0))
        if seen_during > max(2, int((d_end - d_start) * 0.35)):
            continue
        dx, dz = (400.0, 400.0) if pid < 5 else (14300.0, 14300.0)
        for sec_i, wx, wz in player_pts[pid]:
            if sec_i <= d_start:
                dx, dz = wx, wz
            else:
                break
        deaths.append({
            "id": pid + 1,
            "deathTime": d_start,
            "respawnTime": d_end,
            "x": round(dx, 2),
            "z": round(dz, 2),
        })

    # Optional debug video rendering
    if debug_video_path is not None and debug_frames:
        debug_video_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(debug_video_path), fourcc, 4.0, (512, 512))
        for sec in sorted(debug_frames.keys()):
            vis = debug_frames[sec].copy()
            for pid, o in assigned_obs_by_sec.get(sec, []):
                col = (255, 195, 40) if pid < 5 else (55, 55, 255)
                cv2.rectangle(vis, (o.x1, o.y1), (o.x2, o.y2), col, 2)
                cv2.putText(
                    vis,
                    f"#{pid+1} {champ_names[pid]}",
                    (o.x1, max(12, o.y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    col,
                    1,
                    cv2.LINE_AA,
                )
            cv2.putText(vis, f"t={sec}s", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            writer.write(vis)
        writer.release()

    print("[Progress] 100/100", flush=True)

    raw_data = {
        "matchDuration": final_duration,
        "startClockSec": effective_start_clock,
        "participants": [
            {"id": i + 1, "team": 100 if i < 5 else 200, "champion": champ_names[i]}
            for i in range(10)
        ],
        "movements": movements,
        "deaths": deaths,
    }

    raw_out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_out_path.write_text(json.dumps(raw_data, indent=2, ensure_ascii=False), encoding="utf-8")

    out_1fps_path.parent.mkdir(parents=True, exist_ok=True)
    tp_exe = ROOT_DIR / "timeline_processor.exe"
    if tp_exe.exists():
        proc = subprocess.run(
            [str(tp_exe), str(raw_out_path), str(out_1fps_path)],
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Loi timeline_processor.exe: {proc.stderr or proc.stdout}")
        result = json.loads(out_1fps_path.read_text(encoding="utf-8"))
        result["startClockSec"] = effective_start_clock
        out_1fps_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        return result

    # Fallback when timeline_processor.exe is not compiled (e.g., Surface Pro 5 without g++)
    result = build_1fps_timeline_python(raw_data)
    out_1fps_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="YOLOv8n + MobileNetV3 Tracklet Minimap Extractor")
    parser.add_argument("video", type=Path, help="Input OBS video (.mp4/.mkv)")
    parser.add_argument("output", type=Path, nargs="?", default=Path("output/timeline_1fps.json"))
    parser.add_argument("--raw-out", type=Path, default=Path("data/obs_raw.json"))
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--speed", type=float, default=1.0, help="Replay speed (1, 2, 4, 8)")
    parser.add_argument("--roi", type=str, default="", help="Manual ROI x,y,size")
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "onnx", "torch"])
    parser.add_argument("--debug-video", type=Path, default=None, help="Optional debug mp4 output")
    args = parser.parse_args()

    process_video(
        video_path=args.video,
        out_1fps_path=args.output,
        raw_out_path=args.raw_out,
        model_path=args.model,
        replay_speed=args.speed,
        manual_roi=parse_roi(args.roi),
        debug_video_path=args.debug_video,
        backend=args.backend,
    )
    print(f"Da xuat timeline 1 FPS ra: {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
