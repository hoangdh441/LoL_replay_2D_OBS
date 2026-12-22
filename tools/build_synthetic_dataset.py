#!/usr/bin/env python3
"""
Download Riot Data Dragon champion icons and generate a realistic synthetic
YOLOv8 dataset for detecting Blue (class 0) and Red (class 1) champion icons
on League of Legends Spectator minimaps (including Winter/elemental tints,
turrets, minion waves, white camera rectangle, and overlapping champions).
"""

from __future__ import annotations

import concurrent.futures
import json
import random
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT_DIR / "vision" / "assets"
CHAMPS_DIR = ASSETS_DIR / "champions"
DATASET_DIR = ROOT_DIR / "vision" / "dataset"

# Normalized Summoner's Rift structure positions (x, y in [0, 1], y=0 top)
BLUE_STRUCTURES = [
    (0.105, 0.892), (0.118, 0.851), (0.145, 0.882),
    (0.078, 0.760), (0.216, 0.784), (0.233, 0.919),
    (0.067, 0.713), (0.246, 0.754), (0.287, 0.929),
    (0.101, 0.548), (0.341, 0.676), (0.466, 0.902),
    (0.067, 0.298), (0.395, 0.568), (0.708, 0.933),
]
RED_STRUCTURES = [
    (0.894, 0.109), (0.850, 0.123), (0.877, 0.150),
    (0.759, 0.082), (0.783, 0.217), (0.918, 0.241),
    (0.705, 0.079), (0.752, 0.244), (0.935, 0.288),
    (0.536, 0.092), (0.658, 0.318), (0.901, 0.447),
    (0.290, 0.065), (0.604, 0.426), (0.935, 0.696),
]


def download_ddragon_champions() -> list[Path]:
    CHAMPS_DIR.mkdir(parents=True, exist_ok=True)
    existing = sorted(CHAMPS_DIR.glob("*.png"))
    if len(existing) >= 140:
        print(f"[Assets] Using {len(existing)} cached champion icons.")
        return existing

    versions = json.loads(
        urllib.request.urlopen("https://ddragon.leagueoflegends.com/api/versions.json", timeout=15).read()
    )
    ver = versions[0]
    champ_json = json.loads(
        urllib.request.urlopen(
            f"https://ddragon.leagueoflegends.com/cdn/{ver}/data/en_US/champion.json", timeout=15
        ).read()
    )
    names = list(champ_json["data"].keys())
    print(f"[Assets] Downloading {len(names)} champion icons (Data Dragon {ver})...")

    def fetch_one(name: str) -> Path | None:
        out = CHAMPS_DIR / f"{name}.png"
        if out.exists() and out.stat().st_size > 500:
            return out
        url = f"https://ddragon.leagueoflegends.com/cdn/{ver}/img/champion/{name}.png"
        try:
            data = urllib.request.urlopen(url, timeout=15).read()
            out.write_bytes(data)
            return out
        except Exception:
            return None

    paths: list[Path] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        for res in pool.map(fetch_one, names):
            if res is not None:
                paths.append(res)
    print(f"[Assets] Downloaded {len(paths)} champion icons.")
    return paths


def make_variant_background(base_map: np.ndarray, rng: random.Random) -> np.ndarray:
    img = base_map.copy().astype(np.float32)
    mode = rng.choice(["normal", "winter", "dark", "warm"])
    if mode == "winter":
        # Shift toward cool icy blue/slate tones like Winter Summoner's Rift
        img[:, :, 0] = np.clip(img[:, :, 0] * rng.uniform(1.05, 1.25) + 12, 0, 255)
        img[:, :, 1] = np.clip(img[:, :, 1] * rng.uniform(0.92, 1.08), 0, 255)
        img[:, :, 2] = np.clip(img[:, :, 2] * rng.uniform(0.75, 0.92), 0, 255)
    elif mode == "dark":
        img *= rng.uniform(0.65, 0.88)
    elif mode == "warm":
        img[:, :, 2] = np.clip(img[:, :, 2] * rng.uniform(1.05, 1.20), 0, 255)
        img[:, :, 0] = np.clip(img[:, :, 0] * rng.uniform(0.82, 0.95), 0, 255)
    else:
        img *= rng.uniform(0.85, 1.12)
    return np.clip(img, 0, 255).astype(np.uint8)


def draw_distractors(canvas: np.ndarray, size: int, rng: random.Random) -> None:
    # Turret icons
    turret_r = max(4, int(round(size * rng.uniform(0.015, 0.022))))
    for tx, ty in BLUE_STRUCTURES:
        if rng.random() < 0.85:
            cx, cy = int(tx * size), int(ty * size)
            cv2.circle(canvas, (cx, cy), turret_r, (215, 145, 25), -1, cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), turret_r, (25, 25, 25), 1, cv2.LINE_AA)
    for tx, ty in RED_STRUCTURES:
        if rng.random() < 0.85:
            cx, cy = int(tx * size), int(ty * size)
            cv2.circle(canvas, (cx, cy), turret_r, (45, 45, 210), -1, cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), turret_r, (25, 25, 25), 1, cv2.LINE_AA)

    # Minion waves (clusters of small blue/red dots)
    dot_r = max(2, int(round(size * 0.006)))
    for _ in range(rng.randint(2, 8)):
        bx = rng.randint(int(0.08 * size), int(0.92 * size))
        by = rng.randint(int(0.08 * size), int(0.92 * size))
        col = (230, 165, 35) if rng.random() < 0.5 else (45, 45, 220)
        for _ in range(rng.randint(2, 5)):
            dx = rng.randint(-dot_r * 3, dot_r * 3)
            dy = rng.randint(-dot_r * 3, dot_r * 3)
            cv2.circle(canvas, (bx + dx, by + dy), dot_r, col, -1)

    # Jungle camp timers
    for _ in range(rng.randint(2, 7)):
        tx = rng.randint(int(0.12 * size), int(0.88 * size))
        ty = rng.randint(int(0.12 * size), int(0.88 * size))
        txt = rng.choice(["55", "1:07", "3", "43", "31"])
        cv2.putText(
            canvas, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
            size / 950.0, (220, 220, 220), max(1, size // 300), cv2.LINE_AA,
        )

    # White Spectator camera rectangle
    if rng.random() < 0.9:
        rw = int(size * rng.uniform(0.18, 0.30))
        rh = int(rw * 0.56)
        rx = rng.randint(0, max(1, size - rw - 1))
        ry = rng.randint(0, max(1, size - rh - 1))
        cv2.rectangle(canvas, (rx, ry), (rx + rw, ry + rh), (245, 245, 245), max(1, size // 260))


def paste_champion_icon(
    canvas: np.ndarray,
    champ_img: np.ndarray,
    cx: int,
    cy: int,
    dia: int,
    team: int,
    rng: random.Random,
) -> tuple[int, int, int, int]:
    h, w = canvas.shape[:2]
    r = max(6, dia // 2)
    icon = cv2.resize(champ_img, (2 * r, 2 * r), interpolation=cv2.INTER_AREA)

    # Create circular mask
    yy, xx = np.ogrid[: 2 * r, : 2 * r]
    dist = np.sqrt((xx - r + 0.5) ** 2 + (yy - r + 0.5) ** 2)
    inner_mask = dist <= (r - max(1.2, r * 0.14))

    x1 = max(0, cx - r)
    y1 = max(0, cy - r)
    x2 = min(w, cx + r)
    y2 = min(h, cy + r)
    if x2 <= x1 or y2 <= y1:
        return (0, 0, 0, 0)

    ix1, iy1 = x1 - (cx - r), y1 - (cy - r)
    ix2, iy2 = ix1 + (x2 - x1), iy1 + (y2 - y1)

    roi = canvas[y1:y2, x1:x2]
    m_sub = inner_mask[iy1:iy2, ix1:ix2]
    roi[m_sub] = icon[iy1:iy2, ix1:ix2][m_sub]

    # Team ring (BGR)
    if team == 0:  # Blue
        ring_col = (
            rng.randint(205, 255),
            rng.randint(135, 185),
            rng.randint(10, 55),
        )
    else:  # Red
        ring_col = (
            rng.randint(20, 65),
            rng.randint(25, 70),
            rng.randint(200, 255),
        )
    ring_thick = max(1, int(round(dia * rng.uniform(0.06, 0.095))))
    cv2.circle(canvas, (cx, cy), max(4, r - ring_thick // 2), ring_col, ring_thick, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), r, (15, 15, 15), 1, cv2.LINE_AA)

    return (x1, y1, x2, y2)


def extract_real_structure_patches(real_bg: np.ndarray) -> list[np.ndarray]:
    """Crop real turret and inhibitor icons from a 512x512 real minimap screenshot."""
    patches = []
    # Known coordinates on 512x512 real minimap (blue/red turrets & inhibitors)
    coords = [
        (25, 146, 30),   # Blue Top T1
        (40, 270, 30),   # Blue Top T2
        (190, 278, 30),  # Blue Mid T1
        (230, 444, 30),  # Blue Bot T2
        (356, 464, 30),  # Blue Bot T1
        (106, 446, 26),  # Blue Bot Inhib
        (140, 28, 30),   # Red Top T1
        (266, 36, 30),   # Red Top T2
        (328, 152, 30),  # Red Mid T2
        (456, 214, 30),  # Red Bot T2
        (472, 346, 30),  # Red Bot T1
        (382, 28, 26),   # Red Top Inhib
    ]
    h, w = real_bg.shape[:2]
    for cx, cy, sz in coords:
        r = sz // 2
        x1, y1 = max(0, cx - r), max(0, cy - r)
        x2, y2 = min(w, cx + r), min(h, cy + r)
        if x2 > x1 and y2 > y1:
            patches.append(real_bg[y1:y2, x1:x2].copy())
    return patches


def generate_split(
    split_name: str,
    count: int,
    base_map: np.ndarray,
    real_bg: np.ndarray | None,
    champ_imgs: list[np.ndarray],
    seed: int,
) -> None:
    rng = random.Random(seed)
    img_dir = DATASET_DIR / "images" / split_name
    lbl_dir = DATASET_DIR / "labels" / split_name
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    real_patches = extract_real_structure_patches(real_bg) if real_bg is not None else []
    target_size = 512

    for idx in range(count):
        # Simulate real OBS minimap sizes from HUD scale 0 (~192px) to 100 (~512px)
        sim_size = rng.randint(192, 512)
        use_real_bg = (real_bg is not None) and (rng.random() < 0.65)
        if use_real_bg:
            bg = cv2.resize(make_variant_background(real_bg, rng), (sim_size, sim_size), interpolation=cv2.INTER_AREA)
            # Also add random minion waves & white camera box on top of real background
            if rng.random() < 0.7:
                rw = int(sim_size * rng.uniform(0.18, 0.30))
                rh = int(rw * 0.56)
                rx = rng.randint(0, max(1, sim_size - rw - 1))
                ry = rng.randint(0, max(1, sim_size - rh - 1))
                cv2.rectangle(bg, (rx, ry), (rx + rw, ry + rh), (245, 245, 245), max(1, sim_size // 260))
        else:
            bg = cv2.resize(make_variant_background(base_map, rng), (sim_size, sim_size), interpolation=cv2.INTER_AREA)
            draw_distractors(bg, sim_size, rng)
            # Stamp real turret/inhibitor patches onto classic map as hard negatives
            if real_patches:
                for _ in range(rng.randint(6, 14)):
                    patch = rng.choice(real_patches)
                    psz = max(10, int(round(sim_size * rng.uniform(0.045, 0.068))))
                    pr = cv2.resize(patch, (psz, psz), interpolation=cv2.INTER_AREA)
                    px = rng.randint(0, max(1, sim_size - psz - 1))
                    py = rng.randint(0, max(1, sim_size - psz - 1))
                    bg[py:py+psz, px:px+psz] = pr

        dia = int(round(sim_size * rng.uniform(0.062, 0.088)))
        margin = max(6, dia // 2 + 2)

        n_blue = rng.randint(2, 5)
        n_red = rng.randint(2, 5)
        chosen = rng.sample(champ_imgs, n_blue + n_red)

        placements: list[tuple[int, int, int]] = []  # (team, cx, cy)
        for t_idx, team in enumerate([0] * n_blue + [1] * n_red):
            # 35% chance to cluster near an existing champion to train occlusion handling
            if placements and rng.random() < 0.35:
                _, px, py = rng.choice(placements)
                cx = int(np.clip(px + rng.randint(-int(dia * 0.9), int(dia * 0.9)), margin, sim_size - margin))
                cy = int(np.clip(py + rng.randint(-int(dia * 0.9), int(dia * 0.9)), margin, sim_size - margin))
            else:
                cx = rng.randint(margin, sim_size - margin)
                cy = rng.randint(margin, sim_size - margin)
            placements.append((team, cx, cy))

        labels: list[str] = []
        for (team, cx, cy), c_img in zip(placements, chosen):
            x1, y1, x2, y2 = paste_champion_icon(bg, c_img, cx, cy, dia, team, rng)
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            bx = ((x1 + x2) * 0.5) / sim_size
            by = ((y1 + y2) * 0.5) / sim_size
            bw = (x2 - x1) / sim_size
            bh = (y2 - y1) / sim_size
            labels.append(f"{team} {bx:.6f} {by:.6f} {bw:.6f} {bh:.6f}")

        # Simulate H.264 / OBS compression artifacts & resize to 512x512
        if rng.random() < 0.6:
            q = rng.randint(55, 92)
            _, enc = cv2.imencode(".jpg", bg, [cv2.IMWRITE_JPEG_QUALITY, q])
            bg = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        out_img = cv2.resize(bg, (target_size, target_size), interpolation=cv2.INTER_LINEAR)

        stem = f"{split_name}_{idx:05d}"
        cv2.imwrite(str(img_dir / f"{stem}.jpg"), out_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (lbl_dir / f"{stem}.txt").write_text("\n".join(labels), encoding="utf-8")


def main() -> None:
    champ_paths = download_ddragon_champions()
    champ_imgs = []
    for p in champ_paths:
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if im is not None:
            champ_imgs.append(im)

    base_map_path = ROOT_DIR / "viewer" / "minimap.png"
    base_map = cv2.imread(str(base_map_path), cv2.IMREAD_COLOR)
    if base_map is None:
        raise RuntimeError(f"Missing {base_map_path}")

    real_bg_path = ASSETS_DIR / "bg_winter_real.png"
    real_bg = cv2.imread(str(real_bg_path), cv2.IMREAD_COLOR) if real_bg_path.exists() else None
    print(f"[Dataset] Real background loaded: {real_bg is not None}")

    print("[Dataset] Generating 1600 train + 250 val synthetic minimap images...")
    generate_split("train", 1600, base_map, real_bg, champ_imgs, seed=42)
    generate_split("val", 250, base_map, real_bg, champ_imgs, seed=99)

    yaml_text = (
        f"path: {DATASET_DIR.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: blue_champ\n"
        "  1: red_champ\n"
    )
    (DATASET_DIR / "data.yaml").write_text(yaml_text, encoding="utf-8")
    print(f"[Dataset] Done! Config written to {DATASET_DIR / 'data.yaml'}")


if __name__ == "__main__":
    main()
