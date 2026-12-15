#!/usr/bin/env python3
"""
Lấy dữ liệu tọa độ 10 người chơi (1 frame/phút + events) từ Riot Match-v5 Timeline API
và xuất ra JSON chuẩn cho LoL_replay_2D (để lol_replay_2d.exe nội suy về 1 FPS).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


PLATFORM_TO_ROUTING = {
    "NA1": "americas", "BR1": "americas", "LA1": "americas", "LA2": "americas",
    "EUW1": "europe", "EUN1": "europe", "TR1": "europe", "RU": "europe", "ME1": "europe",
    "KR": "asia", "JP1": "asia",
    "OC1": "sea", "PH2": "sea", "SG2": "sea", "TH2": "sea", "TW2": "sea", "VN2": "sea",
}


def normalize_match_id(raw: str) -> str:
    """Chuyển 'VN2-1658760764.rofl' hoặc 'VN2-1658760764' -> 'VN2_1658760764'."""
    name = Path(raw).stem if raw.lower().endswith(".rofl") else raw.strip()
    return re.sub(r"^([A-Za-z0-9]+)-(\d+)$", r"\1_\2", name)


def detect_routing(match_id: str) -> str:
    platform = match_id.split("_", 1)[0].upper()
    return PLATFORM_TO_ROUTING.get(platform, "sea")


def riot_get(url: str, api_key: str) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={
            "X-Riot-Token": api_key,
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) LoL_replay_2D/1.0",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code} khi goi {url}: {body}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Loi ket noi {url}: {e.reason}") from e


def fetch_match_timeline(match_id: str, api_key: str, routing: str) -> dict[str, Any]:
    base = f"https://{routing}.api.riotgames.com/lol/match/v5/matches/{match_id}"
    match_data = riot_get(base, api_key)
    timeline_data = riot_get(f"{base}/timeline", api_key)

    info = match_data.get("info", {})
    duration_sec = int(info.get("gameDuration", 0))
    # Riot cũ trả ms nếu gameEndTimestamp không có, chuẩn mới trả giây
    if duration_sec > 10000:
        duration_sec = int(round(duration_sec / 1000.0))

    participants: list[dict[str, Any]] = []
    for p in info.get("participants", []):
        participants.append({
            "id": int(p.get("participantId", 0)),
            "team": int(p.get("teamId", 100)),
            "champion": str(p.get("championName", "Unknown")),
        })
    participants.sort(key=lambda x: x["id"])

    movements: list[dict[str, Any]] = []
    deaths: list[dict[str, Any]] = []
    frames = timeline_data.get("info", {}).get("frames", [])
    for frame in frames:
        t_sec = round(float(frame.get("timestamp", 0)) / 1000.0, 2)
        pframes = frame.get("participantFrames", {})
        for pid_str, pf in pframes.items():
            pos = pf.get("position")
            if not pos:
                continue
            pid = int(pf.get("participantId", pid_str))
            if 1 <= pid <= 10:
                movements.append({
                    "id": pid,
                    "time": t_sec,
                    "x": float(pos.get("x", 0.0)),
                    "z": float(pos.get("y", 0.0)),
                })

        # Bổ sung tọa độ từ events (kill, building, monster...) để đường đi mượt hơn
        for ev in frame.get("events", []):
            pos = ev.get("position")
            if not pos:
                continue
            ev_time = round(float(ev.get("timestamp", 0)) / 1000.0, 2)
            if ev.get("type") == "CHAMPION_KILL":
                victim_id = ev.get("victimId")
                if isinstance(victim_id, int) and 1 <= victim_id <= 10:
                    death_dur = min(52.0, 10.0 + (ev_time / 60.0) * 1.2)
                    deaths.append({
                        "id": victim_id,
                        "deathTime": ev_time,
                        "respawnTime": round(ev_time + death_dur, 2),
                        "x": float(pos.get("x", 0.0)),
                        "z": float(pos.get("y", 0.0)),
                    })
            for key in ("participantId", "killerId", "victimId"):
                pid = ev.get(key)
                if isinstance(pid, int) and 1 <= pid <= 10:
                    movements.append({
                        "id": pid,
                        "time": ev_time,
                        "x": float(pos.get("x", 0.0)),
                        "z": float(pos.get("y", 0.0)),
                    })

    if duration_sec <= 0 and frames:
        duration_sec = int(round(float(frames[-1].get("timestamp", 0)) / 1000.0))

    return {
        "matchDuration": duration_sec,
        "matchId": match_id,
        "participants": participants,
        "movements": movements,
        "deaths": deaths,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Lay toa do 10 nguoi choi tu Riot Match-v5 Timeline API cho LoL_replay_2D."
    )
    parser.add_argument(
        "match_id",
        help="Match ID hoac ten file .rofl (vd: VN2_1658760764 hoac VN2-1658760764.rofl)",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("RIOT_API_KEY", ""),
        help="Riot API Key (hoac dat bien moi truong RIOT_API_KEY)",
    )
    parser.add_argument(
        "--routing",
        default="",
        choices=["", "americas", "europe", "asia", "sea"],
        help="Regional routing (tu dong nhan dien theo Match ID neu bo trong)",
    )
    parser.add_argument(
        "-o", "--output",
        type=Path,
        default=Path("data/parsed_match.json"),
        help="File JSON dau ra (mac dinh: data/parsed_match.json)",
    )

    args = parser.parse_args()
    if not args.api_key:
        print("[Loi] Thieu Riot API Key. Truyen --api-key <KEY> hoac set RIOT_API_KEY.", file=sys.stderr)
        return 1

    match_id = normalize_match_id(args.match_id)
    routing = args.routing or detect_routing(match_id)

    try:
        data = fetch_match_timeline(match_id, args.api_key, routing)
    except Exception as exc:
        print(f"[Loi] {exc}", file=sys.stderr)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(
        f"[OK] Da tai {match_id} ({routing}): {len(data['participants'])} players, "
        f"{len(data['movements'])} moc toa do, duration={data['matchDuration']}s -> {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
