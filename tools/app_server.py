#!/usr/bin/env python3
"""
Local App Server cho LoL_replay_2D:
- Phục vụ giao diện Minimap 2D tại http://127.0.0.1:8765/
- API POST /api/upload-video: Stream video OBS theo chunk ra đĩa -> chạy obs_extractor.exe ở background -> trả jobId
- API GET /api/job?id=...: Trả tiến độ % và kết quả timeline_1fps.json khi hoàn tất
"""

from __future__ import annotations

import json
import re
import subprocess
import threading
import urllib.parse
import uuid
import webbrowser
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
PORT = 8765
CHUNK_SIZE = 4 * 1024 * 1024  # 4 MB

JOBS_LOCK = threading.Lock()
EXTRACTOR_LOCK = threading.Lock()
JOBS: dict[str, dict[str, Any]] = {}
PROGRESS_RE = re.compile(r"\[Progress\]\s*(\d+)\s*/\s*(\d+)")


def sanitize_filename(name: str) -> str:
    base = Path(name).name.strip() or "replay.mp4"
    return re.sub(r"[^A-Za-z0-9._-]", "_", base)


def update_job(job_id: str, **fields: Any) -> None:
    with JOBS_LOCK:
        if job_id in JOBS:
            JOBS[job_id].update(fields)


def run_extraction_job(job_id: str, video_path: Path, roi: str, speed: str = "1") -> None:
    raw_out_path = ROOT_DIR / "data" / f"obs_raw_{job_id}.json"
    out_path = ROOT_DIR / "output" / "timeline_1fps.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_out_path.parent.mkdir(parents=True, exist_ok=True)

    venv_python = ROOT_DIR / ".venv" / "Scripts" / "python.exe"
    vision_script = ROOT_DIR / "tools" / "vision_extractor.py"
    yolo_pt = ROOT_DIR / "vision" / "models" / "minimap_best.pt"
    yolo_onnx = ROOT_DIR / "vision" / "models" / "minimap_best.onnx"
    model_file = yolo_pt if yolo_pt.exists() else yolo_onnx

    if not (venv_python.exists() and vision_script.exists() and model_file.exists()):
        update_job(
            job_id,
            status="error",
            error="Thieu moi truong .venv, tools/vision_extractor.py hoac model trong vision/models/.",
        )
        video_path.unlink(missing_ok=True)
        return

    cmd = [
        str(venv_python),
        str(vision_script),
        str(video_path),
        str(out_path),
        "--raw-out",
        str(raw_out_path),
        "--model",
        str(model_file),
    ]

    if roi.strip():
        cmd.extend(["--roi", roi.strip()])
    if speed.strip():
        cmd.extend(["--speed", speed.strip()])

    try:
        with EXTRACTOR_LOCK:
            update_job(job_id, status="running", progress=0, message="Dang khoi tao bo giai ma video...")
            proc = subprocess.Popen(
                cmd,
                cwd=str(ROOT_DIR),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )

            logs: list[str] = []
            if proc.stdout is not None:
                for line in proc.stdout:
                    line_s = line.strip()
                    if line_s:
                        logs.append(line_s)
                        m = PROGRESS_RE.search(line_s)
                        if m:
                            cur_s = int(m.group(1))
                            tot_s = max(1, int(m.group(2)))
                            pct = min(99, int(cur_s * 100 / tot_s))
                            update_job(
                                job_id,
                                progress=pct,
                                message=f"Dang xu ly video: {pct}% ({cur_s}/{tot_s}s)",
                            )

            rc = proc.wait()
            if rc != 0:
                tail = "\n".join(logs[-5:]) if logs else f"Exit code {rc}"
                update_job(job_id, status="error", error=f"Loi vision_extractor.py: {tail}")
                return

            if not out_path.exists():
                update_job(job_id, status="error", error="Khong tao duoc file timeline_1fps.json.")
                return

            result = json.loads(out_path.read_text(encoding="utf-8"))
            update_job(
                job_id,
                status="done",
                progress=100,
                message="Hoan tat!",
                result=result,
            )
    except Exception as exc:
        update_job(job_id, status="error", error=str(exc))
    finally:
        video_path.unlink(missing_ok=True)
        raw_out_path.unlink(missing_ok=True)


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

        if parsed.path == "/api/job":
            query = urllib.parse.parse_qs(parsed.query)
            job_id = (query.get("id", [""])[0]).strip()
            with JOBS_LOCK:
                job = JOBS.get(job_id)
                payload = dict(job) if job else None
            if payload is None:
                self.send_json(404, {"error": "Khong tim thay job."})
                return
            self.send_json(200, payload)
            return

        super().do_GET()

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/upload-video":
            try:
                query = urllib.parse.parse_qs(parsed.query)
                file_name = urllib.parse.unquote(
                    self.headers.get("X-File-Name")
                    or query.get("filename", ["replay.mp4"])[0]
                )
                roi = (query.get("roi", [""])[0]).strip()
                speed = (query.get("speed", ["1"])[0]).strip()
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0:
                    self.send_json(400, {"error": "Thieu du lieu video (Content-Length = 0)."})
                    return

                job_id = uuid.uuid4().hex[:12]
                uploads_dir = ROOT_DIR / "data" / "uploads"
                uploads_dir.mkdir(parents=True, exist_ok=True)
                video_path = uploads_dir / f"{job_id}_{sanitize_filename(file_name)}"

                remaining = length
                with video_path.open("wb") as f:
                    while remaining > 0:
                        chunk = self.rfile.read(min(CHUNK_SIZE, remaining))
                        if not chunk:
                            break
                        f.write(chunk)
                        remaining -= len(chunk)

                if remaining > 0:
                    video_path.unlink(missing_ok=True)
                    self.send_json(400, {"error": "Upload bi ngat giua chung."})
                    return

                with JOBS_LOCK:
                    JOBS[job_id] = {
                        "jobId": job_id,
                        "status": "queued",
                        "progress": 0,
                        "message": "Da nhan video, dang cho xu ly...",
                    }

                t = threading.Thread(
                    target=run_extraction_job,
                    args=(job_id, video_path, roi, speed),
                    daemon=True,
                )
                t.start()
                self.send_json(202, {"jobId": job_id})
            except Exception as exc:
                self.send_json(500, {"error": str(exc)})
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
