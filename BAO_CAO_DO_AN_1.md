# BÁO CÁO ĐỒ ÁN 1

**Đề tài:** Xây dựng hệ thống trích xuất vị trí 10 người chơi từ video replay League of Legends (OBS Spectator) bằng Thị giác máy tính và tái hiện trên Minimap 2D ở chuẩn 1 FPS

**Kho mã nguồn:** [https://github.com/hoangdh441/LoL_replay_2D_OBS](https://github.com/hoangdh441/LoL_replay_2D_OBS)

---

## MỤC LỤC
1. [Chương 1: Mở đầu](#chương-1-mở-đầu)
2. [Chương 2: Cơ sở lý thuyết và Công nghệ sử dụng](#chương-2-cơ-sở-lý-thuyết-và-công-nghệ-sử-dụng)
3. [Chương 3: Phân tích và Thiết kế hệ thống](#chương-3-phân-tích-và-thiết-kế-hệ-thống)
4. [Chương 4: Triển khai chi tiết](#chương-4-triển-khai-chi-tiết)
5. [Chương 5: Thực nghiệm và Đánh giá kết quả](#chương-5-thực-nghiệm-và-đánh-giá-kết-quả)
6. [Chương 6: Hạn chế và Hướng phát triển](#chương-6-hạn-chế-và-hướng-phát-triển)
7. [Chương 7: Kết luận](#chương-7-kết-luận)

---

## Chương 1: Mở đầu

### 1.1. Lý do chọn đề tài
Trong phân tích chiến thuật trò chơi *League of Legends (LoL)*, việc theo dõi quỹ đạo di chuyển của cả 10 người chơi theo thời gian (macro, đảo đường, kiểm soát mục tiêu lớn) đóng vai trò rất quan trọng. Tuy nhiên, các nguồn dữ liệu chính thức như Riot Match-v5 Timeline API chỉ cung cấp tọa độ ở tần suất rất thưa (**1 khung hình / phút**), trong khi định dạng file replay `.rofl` bị mã hóa và thay đổi cấu trúc theo từng bản cập nhật (patch).

Một hướng tiếp cận độc lập với patch và áp dụng được cho mọi nguồn video (video quay bằng OBS, VOD YouTube/Twitch) là **ứng dụng Thị giác máy tính (Computer Vision)** để quét trực tiếp vùng Minimap từ video replay chế độ Spectator, trích xuất tọa độ 10 người chơi về chuẩn **1 FPS** và chiếu lên một bản đồ 2D trực quan có thể tua, xem quỹ đạo và phân tích.

### 1.2. Mục tiêu đề tài
- Xây dựng pipeline tự động đọc file video OBS (`.mp4`/`.mkv`) quay ở chế độ **Spectator**, trích xuất tọa độ 2D `(x, z)` trong hệ tọa độ Summoner's Rift `[0, 14820]` của đủ 10 người chơi ở chuẩn **1 FPS**.
- Đọc chính xác **đồng hồ trận đấu (`MM:SS`)** trực tiếp từ HUD để đồng bộ thời gian thực, hỗ trợ quay nhanh **8x ở 10 FPS** giúp xử lý trận đấu 30 phút trong vòng ~1 phút.
- Xử lý nội suy cho các giây bị che khuất, nhận diện trạng thái chết/hồi sinh và lọc các lỗi nhảy vị trí bất thường.
- Xây dựng giao diện web cục bộ (Minimap 2D Viewer) hỗ trợ tải lên video dung lượng lớn (2–4 GB) theo chunk, hiển thị thanh tiến độ `%`, nền bản đồ Summoner's Rift và 10 icon tướng thật cắt từ HUD.

### 1.3. Phạm vi nghiên cứu
- **Đầu vào**: Video quay bằng OBS ở chế độ **Spectator** (tắt sương mù, nhìn thấy cả 10 tướng và 2 cột portrait ở hai bên HUD), tỉ lệ màn hình 16:9 (chuẩn hóa ở độ phân giải `1920×1080`, Minimap Scale `~50–60`, có hỗ trợ nhập tay ROI cho các scale khác).
- **Đầu ra**: File `timeline_1fps.json` chứa tọa độ 10 người chơi theo từng giây trong game, kèm 10 ảnh đại diện tướng (`p1.png .. p10.png`) và giao diện web phát lại trực quan.

---

## Chương 2: Cơ sở lý thuyết và Công nghệ sử dụng

### 2.1. Phát hiện đối tượng với YOLOv8n
**YOLOv8n (You Only Look Once v8 Nano)** là mô hình phát hiện đối tượng một giai đoạn (one-stage), không dùng anchor cố định (**Anchor-Free**) với kiến trúc backbone **C2f** và đầu ra tách nhánh (**Decoupled Head**).
- **Ưu điểm cho bài toán**: Kích thước rất nhẹ (~3.13 triệu tham số, `8.6 GFLOPs`, tệp trọng số sau tối ưu chỉ `6.5 MB`), tốc độ suy luận đạt `1.3 ms/ảnh` (`512×512`) trên GPU RTX 5060.
- **Hàm mất mát**: Kết hợp **CIoU Loss** (tối ưu diện tích giao, khoảng cách tâm và tỉ lệ khung hình vuông `1:1`), **DFL (Distribution Focal Loss)** giúp định vị tâm icon mượt tới mức pixel, và **Task-Aligned Assigner (TAL)** giúp tách riêng các icon đứng chồng lên nhau.
- **Class-Agnostic NMS (`agnostic_nms=True`)**: Khử trùng lặp bounding box xuyên lớp để một vị trí icon không sinh đồng thời cả nhãn đội Xanh và đội Đỏ.

### 2.2. Sinh dữ liệu giả lập (Synthetic Dataset) & Hard Negative Mining
Do không có sẵn bộ dữ liệu gán nhãn cho minimap LoL qua các mùa (như bản đồ mùa đông), hệ thống sử dụng kỹ thuật **Synthetic Data Generation** kết hợp **Domain Randomization**:
- Tự động ghép 173 icon tướng từ Riot Data Dragon lên nền bản đồ với đa dạng kích thước (`192–512 px`), tông màu (`normal`, `winter`, `dark`, `warm`), độ nén JPEG (mô phỏng codec H.264/OBS) và cố tình xếp chồng icon (`35%` xếp cụm).
- **Hard Negative Mining**: Đưa trực tiếp nền minimap thật tại giây `00:00` (chứa trụ `5`, nhà lính, nhà chính thật) và cắt dán 12 mảnh trụ/nhà lính thật lên nền thường nhưng **không gán nhãn**, ép mô hình học cách phân biệt tuyệt đối giữa icon tướng và công trình.

### 2.3. Nhận diện danh tính (Re-ID) với MobileNetV3-Small & Đặc trưng màu sắc
- **MobileNetV3-Small** (pretrained trên ImageNet, trích xuất vector đặc trưng 576 chiều chuẩn hóa L2 từ ảnh tròn `64×64`) giúp nắm bắt đặc trưng cấu trúc khuôn mặt tướng.
- Kết hợp với **RGB ZNCC** (Zero-mean Normalized Cross-Correlation — bất biến độ sáng) và **HSV 2D Histogram** (`12×8` bin Hue-Saturation) theo công thức tổ hợp:
  $$S = 0.50 \cdot \text{Cosine}_{\text{MobileNetV3}} + 0.30 \cdot \text{ZNCC}_{\text{RGB}} + 0.20 \cdot \text{Cosine}_{\text{HSV}}$$

### 2.4. Theo dõi đa đối tượng (Multi-Object Tracking) & Thuật toán Hungarian
Thay vì gán ID độc lập từng khung hình (dễ bị hoán đổi ID khi 2 tướng đi sát nhau), hệ thống dùng kiến trúc **Tracking 2 tầng**:
1. **Motion Tracklet**: Nối các detection gần nhau theo thời gian thành các đoạn quỹ đạo liên tục bằng bài toán gán tối ưu **Hungarian Algorithm** (`scipy.optimize.linear_sum_assignment`).
2. **Multi-Frame Re-ID Voting**: Tính điểm ngoại hình trung bình trên các khung hình tách biệt (không bị chồng lấn) của cả tracklet rồi giải gán toàn cục 1-1 cho 5 người chơi mỗi đội, kèm ràng buộc vận tốc tối đa và bộ lọc gai teleport.

### 2.5. Nhận diện đồng hồ trận đấu (Clock OCR)
Ô đồng hồ `MM:SS` nằm cố định ở giữa-trên màn hình Spectator với chữ trắng trên nền tối. Hệ thống dùng **Adaptive Thresholding** $\rightarrow$ **Connected Components Labeling** để tách 4 chữ số $\rightarrow$ so khớp **ZNCC** với 10 mẫu chữ số `0–9` trích từ font gốc của game, kết hợp kiểm tra tính đơn điệu theo thời gian.

### 2.6. Nội suy chuỗi thời gian 1 FPS (C++17) & Giao diện Web
- **C++17 (`TimelineProcessor`)**: Nội suy tuyến tính tọa độ `(x, z)` cho mọi giây bị che khuất, xử lý sự kiện chết (`DeathEvent`) giữ nguyên vị trí chết trong thời gian đếm số và đưa về bệ đá cổ (`(400, 400)` / `(14300, 14300)`) khi hồi sinh.
- **Web Server & Viewer**: Python `ThreadingHTTPServer` hỗ trợ stream upload theo chunk `4 MB`, chạy trích xuất ở luồng nền có khóa đồng bộ (`EXTRACTOR_LOCK`), và HTML5 Canvas vẽ trực tiếp 10 icon tướng + quỹ đạo lên ảnh nền Summoner's Rift.

---

## Chương 3: Phân tích và Thiết kế hệ thống

### 3.1. Quá trình lựa chọn và tiến hóa giải pháp
Trong quá trình xây dựng đồ án, hệ thống đã trải qua hai giai đoạn thiết kế:
- **Giai đoạn 1 — Thử nghiệm MVP C++17 thuần (Windows Media Foundation + lọc màu RGB)**:
  - *Ưu điểm*: Không cần cài thư viện ngoài, tự biên dịch thành một file `.exe`.
  - *Nhược điểm bộc lộ khi thử nghiệm thực tế*: Nhạy cảm với màu nền bản đồ mùa đông (tuyết/sông màu xanh nhạt gây nhiễu kênh Blue), dễ nhận nhầm trụ/lính, bỏ sót tướng khi đứng chồng 2–4 người, không đọc được đồng hồ trận đấu và giải mã CPU 60 FPS chậm (~1x realtime).
- **Giai đoạn 2 — Kiến trúc AI Thị giác máy tính (YOLOv8n + MobileNetV3 + Clock OCR + C++17 TimelineProcessor)**:
  - Loại bỏ hoàn toàn phần lọc màu thủ công, giữ lại bộ nội suy C++17 đã ổn định, tận dụng GPU RTX 5060 để tăng tốc độ lẫn độ chính xác lên mức vượt trội.

### 3.2. Kiến trúc tổng thể hệ thống

```mermaid
flowchart TD
    A["Video OBS (.mp4 / .mkv)"] --> B["app_server.py (Chunk Upload 4MB + Background Job)"]
    B --> C["vision_extractor.py"]
    subgraph CV ["Module Thị giác máy tính (Python + CUDA)"]
        C --> D["Clock OCR (MM:SS) + Cắt Minimap ROI + Cắt 10 Portrait"]
        D --> E["YOLOv8n (minimap_best.pt, agnostic_nms=True)"]
        E --> F["MobileNetV3-Small + RGB ZNCC + HSV Embedding"]
        F --> G["Hard Fountain Zone + Edge Cross-Team Re-ID"]
        G --> H["Motion Tracklet + Multi-Frame Hungarian + Anti-Teleport"]
        H --> I["Spike Filter + 3-Frame Smoothing + Death Filter"]
    end
    I --> J["data/obs_raw.json"]
    J --> K["timeline_processor.exe (C++17 Nội suy 1 FPS)"]
    K --> L["output/timeline_1fps.json + output/portraits/p1..p10.png"]
    L --> M["viewer/index.html (HTML5 Canvas + Summoner's Rift 2D)"]
```

### 3.3. Cấu trúc thư mục dự án
- `tools/vision_extractor.py`: Pipeline thị giác máy tính chính (Pass 1–3).
- `tools/clock_ocr.py`: Module đọc đồng hồ `MM:SS` từ HUD Spectator.
- `tools/build_synthetic_dataset.py`: Script tải 173 icon Data Dragon và sinh tập dữ liệu huấn luyện YOLO.
- `tools/app_server.py`: Local HTTP server phục vụ giao diện, API `/api/upload-video` và `/api/job`.
- `include/` & `src/`: Mã nguồn C++17 (`Models.hpp`, `TimelineProcessor.hpp/cpp`, `main.cpp`, `launcher.cpp`).
- `vision/models/minimap_best.pt`: Trọng số YOLOv8n đã huấn luyện (`6.5 MB`).
- `vision/assets/clock_digits/`: 10 mẫu chữ số `0.png .. 9.png` chuẩn font LoL.
- `viewer/`: Giao diện web `index.html` và ảnh bản đồ `minimap.png`.

### 3.4. Quy đổi hệ tọa độ
Minimap cắt ra được chuẩn hóa về ảnh vuông `512×512`. Tâm bounding box `(cx, cy)` được quy đổi sang hệ tọa độ Summoner's Rift `[0, 14820]` (trục `z` đảo chiều so với trục `y` ảnh OpenCV):
$$x = \frac{cx}{512} \times 14820, \qquad z = \left(1 - \frac{cy}{512}\right) \times 14820$$

---

## Chương 4: Triển khai chi tiết

### 4.1. Huấn luyện mô hình YOLOv8n (2 giai đoạn)
1. **Giai đoạn 1 (`minimap_v1`)**: Sinh 2.000 ảnh train + 300 ảnh val trên nền bản đồ thường (biến đổi 4 tông màu), train `yolov8n.pt` qua 16 epochs (`imgsz=512`, `batch=32`, `RTX 5060`).
2. **Giai đoạn 2 (`minimap_v2` — Fine-tuning với Hard Negatives)**: Sinh 1.600 ảnh train + 250 ảnh val kết hợp `65%` nền minimap thật (`bg_winter_real.png`) và `35%` nền thường có dán `6–14` mảnh trụ/nhà lính thật. Fine-tune từ trọng số `v1/best.pt` thêm 10 epochs (mất ~2 phút 29 giây) và lưu mô hình cuối tại `vision/models/minimap_best.pt`.

### 4.2. Pipeline 3 Pass trong `vision_extractor.py`
- **Pass 1 (Đọc video, Clock OCR & Detection)**:
  - Đọc từng frame video, dùng `SpectatorClockOCR` lấy giây thật `sec` trong game (tự động bỏ qua các frame trùng giây hoặc đoạn đứng yên tại `00:00`).
  - Cắt 10 portrait ở 2 cột HUD (`x = 39` và `x = 1920 - 39`, kích thước `40×40` chuẩn hóa theo độ phân giải) để lưu làm icon hiển thị và mẫu Re-ID; theo dõi độ sáng trung tâm portrait để ghi nhận khoảng nghi ngờ chết.
  - Cắt minimap tại ROI chuẩn `(1520, 680, 392×392)` (trên `1080p`), resize về `512×512`, chạy `yolo.predict(conf=0.38, iou=0.45, agnostic_nms=True)` và lọc hình học (`bw, bh >= 10`, tỉ lệ khung `<= 1.7`).
- **Pass 2 (Batched Embedding & Sửa lỗi phân đội ở mép)**:
  - Chạy batch **MobileNetV3-Small** trên GPU (`batch_size=128`) cho toàn bộ vùng lõi (cắt lùi `1/8` cạnh để loại bỏ viền màu đội) cùng `RGB ZNCC + HSV Histogram`.
  - Áp dụng **Hard Fountain Zone** (góc tia laser bệ đá cổ Xanh `< 1400` luôn thuộc Blue; góc Đỏ `> 13400` luôn thuộc Red) và **Edge Cross-Team Re-ID** cho các box chạm mép (`<= 8 px` từ biên).
- **Pass 3 (Tracklet, Global Hungarian & Hậu xử lý)**:
  - Nối các box thành `Tracklet` theo khoảng cách không gian (cổng `520 * dt + 450`, tách đánh dấu khung hình `isolated` khi cách đồng đội `>= 650 units`).
  - Chọn tối đa 5 tracklet dài nhất giao nhau về thời gian làm mỏ neo để giải Hungarian toàn cục theo điểm ngoại hình trung bình nhiều frame; ghép các mảnh ngắn còn lại với cổng vật lý chống teleport (`480 * dt + 900`, chỉ cho phép nhảy về đúng bệ đá cổ đội mình).
  - Áp dụng bộ lọc gai (`remove_teleport_spikes`), lọc chết giả (yêu cầu tối liên tục `>= 5s` và vắng mặt trên minimap), neo điểm xuất phát tại bệ đá cổ nếu trận bắt đầu từ `00:00`, làm mượt 3 điểm `(0.25, 0.50, 0.25)` rồi gọi `timeline_processor.exe`.

### 4.3. Giao diện Web & Tối ưu file dung lượng lớn
- **Upload theo chunk `4 MB`**: Trong `app_server.py`, thay vì đọc toàn bộ video vào RAM, server đọc-ghi từng khối `4 MB` xuống đĩa và xóa ngay file tạm sau khi xong.
- **Xử lý bất đồng bộ + Thanh tiến độ `%`**: Trả ngay `202 Accepted` kèm `jobId`; trình duyệt dùng `XMLHttpRequest.upload.onprogress` để hiển thị `%` tải lên và polling `GET /api/job` mỗi `800 ms` để hiển thị `%` xử lý theo log `[Progress] pct/100`.

---

## Chương 5: Thực nghiệm và Đánh giá kết quả

### 5.1. Môi trường thực nghiệm
- **Phần cứng**: Windows 64-bit, GPU **NVIDIA GeForce RTX 5060 (8 GB VRAM)**.
- **Phần mềm**: Python 3.12 (`.venv`), PyTorch `2.11.0+cu128`, Ultralytics `8.4.250`, OpenCV `5.1.0`, SciPy `1.18.1`, trình biên dịch `g++` (MSYS2 UCRT64, C++17).
- **Dữ liệu kiểm thử thực tế**: 4 video quay OBS độ phân giải `1920×1080` ở các mức Minimap Scale khác nhau (`0`, `20`, `100`, và clip quay `8x` ở `10 FPS` dài `24.38s` cùng video gốc cả trận `15 phút 47 giây`).

### 5.2. Kết quả huấn luyện và kiểm thử YOLOv8n

| Phiên bản Model | Tập dữ liệu | Precision (Val) | Recall (Val) | mAP50 (Val) | Kết quả trên khung hình OBS thật |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `minimap_v1` | 2.300 ảnh nền thường (16 epochs) | 99.3% | 98.0% | 98.9% | Bắt đủ 10 tướng nhưng nhận nhầm ~25–30 trụ/nhà lính |
| **`minimap_v2`** | 1.850 ảnh có nền thật + Hard Negatives (fine-tune 10 epochs) | **99.7%** | **97.5%** | **98.5%** | **Loại sạch 100% trụ/nhà lính**, bắt chuẩn 10/10 tướng (kể cả cụm 4 tướng chồng nhau ở Bot) |

### 5.3. Kết quả nhận diện đồng hồ trận đấu (Clock OCR)
- Kiểm thử trên 5 khung hình đơn lẻ ở nhiều thời điểm (`00:00`, `00:24`, `00:30`, `00:51`, `01:07`): chính xác **5/5** (`confidence = 0.804 – 0.999`).
- Kiểm thử toàn bộ **244 khung hình** của clip `24.38s` quay 8x: đọc thành công **244/244 frames (`100%`)**, dải thời gian `00:00 → 02:58` (`178s`), số lỗi không đơn điệu = **`0`** (khắc phục hoàn toàn độ lệch 17 giây do 2 giây đầu video đứng ở `00:00`).

### 5.4. Kết quả định vị, Tracking và khắc phục lỗi

| Phiên bản Pipeline | Tốc độ xử lý (Clip 24s 8x / `179 frames`) | Tướng Đỏ lạc sang bệ đá cổ Xanh | Tướng Xanh lạc sang bệ đá cổ Đỏ | Nhận xét chất lượng |
| :--- | :---: | :---: | :---: | :--- |
| MVP C++17 (lọc màu thủ công) | ~26 giây | Nhiều | Nhiều | Nhiễu tuyết bản đồ mùa đông, lệch ROI do khung camera trắng |
| YOLOv8n + Greedy 1-frame | ~11 giây | Có (ở mép) | 0 | Vị trí chuẩn nhưng hoán đổi ID `#6 ↔ #8` |
| **YOLOv8n + MobileNetV3 Tracklet + Clock OCR + Anti-Teleport (Bản cuối)** | **~22–24 giây** | **`0`** | **`0`** | **10/10 ID & vị trí chuẩn theo lane**, khớp đồng hồ thật `00:00..02:58` |

### 5.5. Đánh giá hiệu năng cho trận đấu đầy đủ (30 phút)
- Nếu quay ở **1x, 60 FPS** (108.000 frame): file nặng ~2–4 GB, giải mã tốn nhiều thời gian.
- Với cấu hình khuyến nghị **8x, 10 FPS (1080p)**: video 30 phút rút gọn chỉ còn **3 phút 45 giây** (~2.250 frame, dung lượng **50–150 MB**), tổng thời gian trích xuất trên RTX 5060 chỉ khoảng **40–60 giây** trong khi vẫn đảm bảo **1.25 mẫu/giây in-game** (đủ chuẩn 1 FPS).

---

## Chương 6: Hạn chế và Hướng phát triển

### 6.1. Hạn chế hiện tại
- **Phụ thuộc bố cục HUD Spectator 16:9**: Vị trí 10 portrait và đồng hồ `MM:SS` được tính theo tỉ lệ giao diện Spectator chuẩn; nếu ẩn HUD hoặc quay ở chế độ POV 1 người chơi (có Fog of War) sẽ cần cơ chế khác.
- **Tỉ lệ Minimap cố định theo mức chuẩn (~50–60)**: Các mức scale khác cần nhập tay ROI; ở scale 100 minimap đè lên portrait thứ 5 đội Đỏ.
- **Giao tranh 5v5 phức tạp trên video dài**: Trong một số pha chồng lấn kéo dài nhiều giây, đặc trưng MobileNetV3 pretrained trên ImageNet vẫn có thể chưa phân biệt tuyệt đối các tướng có tông màu gần giống nhau.

### 6.2. Hướng phát triển
1. **Chuyển YOLO về 1 lớp (`champion`) + Train mô hình `LoL Champion Re-ID` riêng**: Huấn luyện mạng Metric Learning (ArcFace/SupCon) trực tiếp trên 173 tướng Data Dragon có mô phỏng cắt mép và che khuất 40%, giúp nhận diện đúng cả tên tướng lẫn đội mà không phụ thuộc vào màu viền.
2. **Đóng gói nhẹ không cần cài Python/PyTorch**: Export `minimap_best.pt` và mạng Re-ID sang định dạng **ONNX** chạy qua `onnxruntime` (CPU/DirectML) và đóng gói 1-click (~150–200 MB).
3. **Mở rộng phân tích chiến thuật trên Viewer 2D**: Bổ sung bản đồ nhiệt (**Heatmap**), tính khoảng cách đội hình, phát hiện pha gank/giao tranh và xuất báo cáo thống kê từng đường.

---

## Chương 7: Kết luận

Đồ án đã xây dựng thành công hệ thống hoàn chỉnh từ khâu xử lý video OBS đến giao diện trực quan hóa **Minimap 2D ở chuẩn 1 FPS** cho 10 người chơi *League of Legends*. Việc chuyển đổi từ phương pháp xử lý ảnh thủ công sang mô hình học sâu (**YOLOv8n** huấn luyện trên dữ liệu giả lập có Hard Negatives) kết hợp **MobileNetV3-Small Tracklet Re-ID**, **Clock OCR** và **TimelineProcessor (C++17)** đã giải quyết hiệu quả các thách thức đặc thù như bản đồ mùa đông, nhiễu công trình, chồng lấn trong giao tranh và sai lệch thời gian khi tua nhanh 8x. Hệ thống hoạt động ổn định, xử lý nhanh trên GPU phổ thông và đã được đóng gói gọn gàng trên GitHub để dễ dàng triển khai sang máy khác.

---

## Tài liệu tham khảo
1. Ultralytics YOLOv8 Documentation — [https://docs.ultralytics.com/](https://docs.ultralytics.com/)
2. Howard et al., *Searching for MobileNetV3*, ICCV 2019 (PyTorch / Torchvision Pretrained Models).
3. Kuhn, H. W., *The Hungarian Method for the Assignment Problem*, Naval Research Logistics Quarterly, 1955 (`scipy.optimize.linear_sum_assignment`).
4. Riot Games Data Dragon Assets — [https://developer.riotgames.com/docs/lol#data-dragon](https://developer.riotgames.com/docs/lol#data-dragon).
5. OpenCV Documentation — [https://docs.opencv.org/](https://docs.opencv.org/).
