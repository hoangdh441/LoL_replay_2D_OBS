# LoL Replay 2D — OBS Minimap Vision Extractor

Ứng dụng quét **Minimap từ video replay OBS (chế độ Spectator)** bằng **YOLOv8n + MobileNetV3-Small Re-ID + Clock OCR**, nội suy về chuẩn **1 FPS** bằng C++17 (`TimelineProcessor`), và chiếu vị trí **10 người chơi** (kèm icon tướng thật & quỹ đạo di chuyển) lên **Minimap 2D** (Summoner's Rift).

## Tính năng chính
- **Quét Minimap từ Video OBS (`.mp4` / `.mkv`)**:
  - Hỗ trợ quay nhanh **8x ở 10 FPS** (trận 30 phút chỉ tốn ~50–150 MB và xử lý trong **< 1 phút** trên GPU NVIDIA).
  - **Clock OCR (`tools/clock_ocr.py`)**: Tự động đọc đồng hồ trận đấu `MM:SS` ở giữa-trên HUD Spectator, khớp thời gian in-game chính xác kể cả khi đầu video dừng ở `00:00`, pause, hoặc cắt từ giữa trận.
  - **YOLOv8n (`vision/models/minimap_best.pt`)**: Đã train sẵn (`mAP50 = 98.5%`, `Precision = 99.7%`), loại bỏ trụ/nhà lính/lính/tuyết bản đồ mùa đông và phát hiện chuẩn cả cụm tướng chồng lấn.
  - **Tracklet + MobileNetV3-Small Re-ID**: Nối quỹ đạo 2 tầng, bầu chọn ngoại hình đa khung hình, lọc gai teleport và lọc báo chết giả.
- **Xử lý & Nội suy 1 FPS (C++17)**: `TimelineProcessor` lấp đầy các giây bị che khuất, giữ vị trí chết và snap về bệ đá cổ khi hồi sinh.
- **Giao diện Web Minimap 2D (`viewer/index.html`)**: Tải video theo chunk `4 MB` (chịu được file lớn 2–4 GB không tràn RAM), thanh tiến độ `%`, hiển thị sẵn nền Summoner's Rift + 10 icon tướng cắt từ HUD.

---

## Yêu cầu cài đặt trên máy mới (Windows)
1. **Python 3.10 – 3.12** (khuyên dùng Python 3.12 bản chuẩn Windows từ [python.org](https://www.python.org/)).
2. **Trình biên dịch C++17 (`g++`)** (ví dụ qua MSYS2/MinGW) để biên dịch `timeline_processor.exe` và `LoL_Replay_2D.exe`.
3. **GPU NVIDIA (khuyên dùng)** để xử lý nhanh gấp 5–10 lần (vẫn chạy được trên CPU thuần nếu máy không có card NVIDIA).

---

## Hướng dẫn cài đặt & chạy từ đầu

### Bước 1: Clone dự án
```powershell
git clone https://github.com/hoangdh441/LoL_replay_2D_OBS.git
cd LoL_replay_2D_OBS
```

### Bước 2: Cài đặt thư viện Python

#### Phương án A: Máy cấu hình yếu / không có GPU NVIDIA (Surface Pro 5, Laptop văn phòng — ~120 MB, KHÔNG cần cài `g++` hay PyTorch!)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lite.txt
```
*(Hệ thống tự động dùng `vision/models/minimap_best.onnx` + `mobilenet_v3_small.onnx` qua `onnxruntime` CPU và tự dùng bộ nội suy Python nếu chưa biên dịch `timeline_processor.exe`).*

#### Phương án B: Máy có GPU NVIDIA (RTX/GTX — tốc độ tối đa)
```powershell
# (Tùy chọn) Biên dịch bộ nội suy C++17 & Launcher 1-click
g++ -std=c++17 -O2 -static -Iinclude src/main.cpp src/TimelineProcessor.cpp -o timeline_processor.exe
g++ -std=c++17 -O2 -static src/launcher.cpp -o LoL_Replay_2D.exe

# Tạo môi trường ảo và cài PyTorch CUDA
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Bước 4: Khởi động ứng dụng
```powershell
.\.venv\Scripts\python.exe tools/app_server.py
```
*(Hoặc bấm đúp **`LoL_Replay_2D.exe`**).*

Trình duyệt sẽ tự mở tại **`http://127.0.0.1:8765/`**:
1. Chọn file video OBS quay ở **chế độ Spectator** (khuyên dùng **Minimap Scale ~50–60**, tốc độ **8x**, **10 FPS** ở độ phân giải 1080p).
2. Chờ thanh tiến độ `%` xử lý hoàn tất $\rightarrow$ Minimap 2D sẽ tự động phát vị trí 10 người chơi ở chuẩn 1 FPS.

### Chạy bằng dòng lệnh (tùy chọn xuất video debug)
```powershell
.\.venv\Scripts\python.exe tools/vision_extractor.py path\to\replay.mp4 output/timeline_1fps.json --debug-video output/debug.mp4
```

---

## Cấu trúc thư mục
- `tools/vision_extractor.py`: Pipeline thị giác máy tính (ROI + YOLOv8n + MobileNetV3 Tracklet Re-ID).
- `tools/clock_ocr.py`: Đọc đồng hồ trận đấu `MM:SS` từ HUD Spectator.
- `tools/build_synthetic_dataset.py`: Sinh dữ liệu giả lập từ Data Dragon để train lại YOLO nếu cần.
- `tools/app_server.py`: Local web server (upload theo chunk `4 MB` + background job + tiến độ `%`).
- `include/`, `src/`: Mã nguồn C++17 (`TimelineProcessor`, `main.cpp`, `launcher.cpp`).
- `vision/models/minimap_best.pt`: Model YOLOv8n đã huấn luyện sẵn (`6.5 MB`).
- `vision/assets/clock_digits/`: 10 mẫu chữ số `0–9` của đồng hồ Spectator.
- `viewer/`: Giao diện web Minimap 2D (`index.html`, `minimap.png`).
