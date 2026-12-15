#!/usr/bin/env python3
"""
Local App Server cho LoL_replay_2D:
- Phục vụ giao diện Minimap 2D tại http://127.0.0.1:8765/
- API /api/matches: Tra cứu Riot ID (GameName#TagLine) -> PUUID -> Match History
- API /api/timeline: Tải timeline trận đấu -> chạy timeline_processor.exe nội suy 1 FPS -> trả JSON cho UI
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "tools"))

from riot_timeline_fetcher import (  # noqa: E402
    PLATFORM_TO_ROUTING,
    detect_routing,
    fetch_match_timeline,
    normalize_match_id,
    riot_get,
)

PORT = 8765


def get_routing_for_platform(platform: str) -> str:
    return PLATFORM_TO_ROUTING.get(platform.upper(), "sea")


def get_account_routing(platform: str) -> str:
    # Account-v1 dùng americas / europe / asia (SEA dùng asia cho account-v1)
    r = get_routing_for_platform(platform)
    return "asia" if r == "sea" else r


def handle_matches(query: dict[str, list[str]]) -> tuple[int, dict[str, Any]]:
    riot_id = (query.get("riotId", [""])[0]).strip()
    platform = (query.get("platform", ["VN2"])[0]).strip().upper()
    api_key = (query.get("apiKey", [""])[0]).strip()
    count = min(20, max(1, int(query.get("count", ["10"])[0] or 10)))

    if not api_key:
        return 400, {"error": "Vui long nhap Riot API Key."}
    if "#" not in riot_id:
        return 400, {"error": "Riot ID phai co dang TenGame#Tag (vd: Player#VN2)."}

    game_name, tag_line = riot_id.split("#", 1)
    acc_routing = get_account_routing(platform)
    match_routing = get_routing_for_platform(platform)

    acc_url = (
        f"https://{acc_routing}.api.riotgames.com/riot/account/v1/accounts/by-riot-id/"
        f"{urllib.parse.quote(game_name)}/{urllib.parse.quote(tag_line)}"
    )
    account = riot_get(acc_url, api_key)
    puuid = account["puuid"]

    ids_url = (
        f"https://{match_routing}.api.riotgames.com/lol/match/v5/matches/by-puuid/"
        f"{puuid}/ids?start=0&count={count}"
    )
    match_ids = riot_get(ids_url, api_key)

    matches: list[dict[str, Any]] = []
    for mid in match_ids:
        try:
            m_data = riot_get(
                f"https://{match_routing}.api.riotgames.com/lol/match/v5/matches/{mid}",
                api_key,
            )
            info = m_data.get("info", {})
            duration = int(info.get("gameDuration", 0))
            if duration > 10000:
                duration = int(round(duration / 1000.0))

            me = next(
                (p for p in info.get("participants", []) if p.get("puuid") == puuid),
                {},
            )
            matches.append({
                "matchId": mid,
                "champion": me.get("championName", "Unknown"),
                "win": bool(me.get("win", False)),
                "kills": me.get("kills", 0),
                "deaths": me.get("deaths", 0),
                "assists": me.get("assists", 0),
                "duration": duration,
                "gameMode": info.get("gameMode", "CLASSIC"),
                "gameCreation": info.get("gameCreation", 0),
            })
        except Exception:
            matches.append({"matchId": mid, "champion": "Unknown", "duration": 0})

    return 200, {"riotId": f"{account.get('gameName')}#{account.get('tagLine')}", "matches": matches}


def handle_timeline(query: dict[str, list[str]]) -> tuple[int, dict[str, Any]]:
    match_id = (query.get("matchId", [""])[0]).strip()
    platform = (query.get("platform", ["VN2"])[0]).strip().upper()
    api_key = (query.get("apiKey", [""])[0]).strip()

    if not api_key or not match_id:
        return 400, {"error": "Thieu matchId hoac apiKey."}

    routing = get_routing_for_platform(platform)
    raw_data = fetch_match_timeline(match_id, api_key, routing)

    parsed_path = ROOT_DIR / "data" / "parsed_match.json"
    out_path = ROOT_DIR / "output" / "timeline_1fps.json"
    parsed_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    parsed_path.write_text(json.dumps(raw_data, indent=2, ensure_ascii=False), encoding="utf-8")

    exe_path = ROOT_DIR / "timeline_processor.exe"
    if exe_path.exists():
        proc = subprocess.run(
            [str(exe_path), str(parsed_path), str(out_path)],
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            return 500, {"error": f"Loi timeline_processor.exe: {proc.stderr or proc.stdout}"}
        return 200, json.loads(out_path.read_text(encoding="utf-8"))

    return 500, {"error": "Khong tim thay timeline_processor.exe."}


def handle_rofl_post(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    file_name = str(body.get("fileName", "")).strip()
    api_key = str(body.get("apiKey", "")).strip()
    platform = str(body.get("platform", "")).strip().upper()

    if not file_name:
        return 400, {"error": "Thieu ten file .rofl."}
    if not api_key:
        return 400, {"error": "Vui long nhap Riot API Key o thanh phia tren."}

    match_id = normalize_match_id(file_name)
    if "_" not in match_id:
        return 400, {"error": f"Khong nhan dien duoc Match ID tu ten file '{file_name}' (can dang VN2-1658760764.rofl)."}

    routing = get_routing_for_platform(platform) if platform else detect_routing(match_id)
    if "_" in match_id:
        routing = detect_routing(match_id)

    raw_data = fetch_match_timeline(match_id, api_key, routing)

    parsed_path = ROOT_DIR / "data" / "parsed_match.json"
    out_path = ROOT_DIR / "output" / "timeline_1fps.json"
    parsed_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    parsed_path.write_text(json.dumps(raw_data, indent=2, ensure_ascii=False), encoding="utf-8")

    exe_path = ROOT_DIR / "timeline_processor.exe"
    if not exe_path.exists():
        return 500, {"error": "Khong tim thay timeline_processor.exe."}

    proc = subprocess.run(
        [str(exe_path), str(parsed_path), str(out_path)],
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return 500, {"error": f"Loi timeline_processor.exe: {proc.stderr or proc.stdout}"}

    return 200, json.loads(out_path.read_text(encoding="utf-8"))


class AppHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=str(ROOT_DIR), **kwargs)

    def send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/":
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", "/viewer/index.html")
            self.end_headers()
            return

        if parsed.path == "/api/matches":
            try:
                status, data = handle_matches(urllib.parse.parse_qs(parsed.query))
            except Exception as exc:
                status, data = 500, {"error": str(exc)}
            self.send_json(status, data)
            return

        if parsed.path == "/api/timeline":
            try:
                status, data = handle_timeline(urllib.parse.parse_qs(parsed.query))
            except Exception as exc:
                status, data = 500, {"error": str(exc)}
            self.send_json(status, data)
            return

        super().do_GET()

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/rofl":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length).decode("utf-8")
                body = json.loads(raw_body) if raw_body else {}
                status, data = handle_rofl_post(body)
            except Exception as exc:
                status, data = 500, {"error": str(exc)}
            self.send_json(status, data)
            return

        self.send_json(404, {"error": "Not found"})


def main() -> None:
    url = f"http://127.0.0.1:{PORT}/"
    try:
        server = ThreadingHTTPServer(("127.0.0.1", PORT), AppHandler)
    except OSError as exc:
        print(f"[LoL_replay_2D] Cong {PORT} dang duoc su dung ({exc}). Dang mo {url}...")
        webbrowser.open(url)
        return

    print(f"[LoL_replay_2D] Dang chay tai {url}")
    print("[LoL_replay_2D] Nhan Ctrl+C de tat ung dung.")
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[LoL_replay_2D] Da tat server.")
        server.server_close()


if __name__ == "__main__":
    main()
