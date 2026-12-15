#!/usr/bin/env python3
"""
CLI parser đọc file .rofl (League of Legends Replay) và xuất JSON chuẩn cho LoL_replay_2D.

Hỗ trợ:
- Đọc Header & Metadata JSON từ file .rofl (tự động tìm khối JSON metadata chứa gameLength / statsJson).
- Trích xuất đủ 10 participants (id 1..10, team 100/200, champion).
- Khung mở rộng để gắn Chunk/Packet Decoder (Blowfish + Zstd + Waypoint packets) theo từng patch.

Lưu ý:
- Phần payload (chunks) trong .rofl được nén và mã hóa theo từng patch của Riot.
- Nếu chạy ở chế độ mặc định khi chưa có packet decoder cho patch tương ứng, script vẫn xuất
  đầy đủ khung JSON gồm matchDuration + 10 participants để kiểm tra pipeline.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path
from typing import Any


def find_metadata_json(raw_bytes: bytes) -> dict[str, Any]:
    """
    Tìm và giải mã khối Metadata JSON trong file .rofl.
    Trong hầu hết các phiên bản .rofl, metadata nằm gần cuối hoặc đầu file dưới dạng UTF-8 JSON
    có chứa khóa "gameLength" và "statsJson".
    """
    marker = b'"gameLength"'
    idx = raw_bytes.rfind(marker)
    if idx == -1:
        idx = raw_bytes.find(marker)
    if idx == -1:
        raise ValueError("Khong tim thay metadata 'gameLength' trong file .rofl.")

    # Lùi về dấu '{' mở đầu object JSON chứa gameLength
    start = raw_bytes.rfind(b"{", 0, idx)
    if start == -1:
        raise ValueError("Khong tim thay diem bat dau JSON metadata.")

    # Cân bằng ngoặc nhọn để tìm đúng dấu '}' kết thúc object
    depth = 0
    in_string = False
    escape = False
    end = -1

    for pos in range(start, len(raw_bytes)):
        b = raw_bytes[pos]
        if escape:
            escape = False
            continue
        if b == 0x5C and in_string:  # '\'
            escape = True
            continue
        if b == 0x22:  # '"'
            in_string = not in_string
            continue
        if not in_string:
            if b == 0x7B:  # '{'
                depth += 1
            elif b == 0x7D:  # '}'
                depth -= 1
                if depth == 0:
                    end = pos + 1
                    break

    if end == -1:
        raise ValueError("Metadata JSON bi cat cut hoac khong hop le.")

    text = raw_bytes[start:end].decode("utf-8", errors="strict")
    return json.loads(text)


def extract_participants(metadata: dict[str, Any]) -> list[dict[str, Any]]:
    """Trích xuất danh sách 10 người chơi từ statsJson trong metadata .rofl."""
    stats_raw = metadata.get("statsJson", "[]")
    if isinstance(stats_raw, str):
        stats_list = json.loads(stats_raw)
    elif isinstance(stats_raw, list):
        stats_list = stats_raw
    else:
        stats_list = []

    participants: list[dict[str, Any]] = []
    for idx, p in enumerate(stats_list[:10], start=1):
        team_raw = p.get("TEAM", "100" if idx <= 5 else "200")
        try:
            team = int(team_raw)
        except (TypeError, ValueError):
            team = 100 if idx <= 5 else 200

        champ = (
            p.get("SKIN")
            or p.get("CHAMPION_NAME")
            or p.get("championName")
            or "Unknown"
        )
        participants.append({
            "id": idx,
            "team": team if team in (100, 200) else (100 if idx <= 5 else 200),
            "champion": str(champ),
        })

    return participants


def decode_rofl_header_info(raw_bytes: bytes) -> dict[str, Any]:
    """Đọc magic bytes và thông tin header cơ bản của file .rofl."""
    magic = raw_bytes[:6]
    info: dict[str, Any] = {
        "magic": magic.decode("ascii", errors="replace"),
        "fileSize": len(raw_bytes),
    }
    if magic.startswith(b"RIOT") and len(raw_bytes) >= 288:
        # Format ROFL v1 phổ biến: header 288 bytes (magic + signature + lengths...)
        info["format"] = "ROFL_V1"
    elif magic.startswith(b"ROFL2") or b"ROFL" in magic:
        info["format"] = "ROFL_V2"
    else:
        info["format"] = "UNKNOWN"
    return info


def extract_movements_stub(
    raw_bytes: bytes,
    metadata: dict[str, Any],
    external_movements_json: Path | None = None,
) -> list[dict[str, Any]]:
    """
    Điểm nối cho Chunk/Packet Decoder (Blowfish + Zstd + Waypoint packets).
    Nếu truyền --movements-json (từ một packet decoder ngoài theo patch), hàm sẽ nạp và chuẩn hóa.
    """
    if external_movements_json is not None:
        with external_movements_json.open("r", encoding="utf-8") as f:
            ext = json.load(f)
        if isinstance(ext, dict) and "movements" in ext:
            return list(ext["movements"])
        if isinstance(ext, list):
            return ext
        raise ValueError("File --movements-json phai la list hoac object co key 'movements'.")

    # Chưa tích hợp bộ giải mã packet theo patch cụ thể
    return []


def parse_rofl(
    rofl_path: Path,
    external_movements_json: Path | None = None,
) -> dict[str, Any]:
    raw_bytes = rofl_path.read_bytes()
    header_info = decode_rofl_header_info(raw_bytes)
    metadata = find_metadata_json(raw_bytes)

    game_length_ms = metadata.get("gameLength", 0)
    match_duration_sec = max(0, int(round(float(game_length_ms) / 1000.0)))
    game_version = metadata.get("gameVersion", "Unknown")

    participants = extract_participants(metadata)
    movements = extract_movements_stub(raw_bytes, metadata, external_movements_json)

    print(f"[ROFL] File: {rofl_path.name} ({header_info['fileSize']} bytes, format={header_info['format']})")
    print(f"[ROFL] Patch/Version: {game_version} | Duration: {match_duration_sec}s | Players: {len(participants)}")
    if not movements:
        print(
            "[Canh bao] Chua co du lieu movements (can packet decoder dung patch "
            f"{game_version} hoac truyen --movements-json)."
        )

    return {
        "matchDuration": match_duration_sec,
        "gameVersion": game_version,
        "participants": participants,
        "movements": movements,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Parse file .rofl (LoL Replay) sang JSON cho LoL_replay_2D."
    )
    parser.add_argument("rofl_file", type=Path, help="Duong dan toi file .rofl")
    parser.add_argument(
        "-o", "--output",
        type=Path,
        default=Path("data/parsed_match.json"),
        help="File JSON dau ra (mac dinh: data/parsed_match.json)",
    )
    parser.add_argument(
        "--movements-json",
        type=Path,
        default=None,
        help="File JSON chua mang movements tu packet decoder ngoai (neu co)",
    )

    args = parser.parse_args()
    if not args.rofl_file.exists():
        print(f"[Loi] Khong tim thay file: {args.rofl_file}", file=sys.stderr)
        return 1

    try:
        result = parse_rofl(args.rofl_file, args.movements_json)
    except Exception as exc:
        print(f"[Loi] Khong the parse file .rofl: {exc}", file=sys.stderr)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"[OK] Da xuat JSON ra: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
