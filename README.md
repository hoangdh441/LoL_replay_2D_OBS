# LoL_replay_2D

Ứng dụng xem lại vị trí di chuyển của **10 người chơi ở chuẩn 1 FPS** trên **Minimap 2D** (Summoner's Rift), hỗ trợ tra cứu trực tiếp theo **In-game (Riot ID)**, chọn trận từ **Match History**, hoặc mở file `.rofl` / `.json`.

## Tính năng chính
- **Tra cứu Match History theo In-game (`Ten#Tag`)** và chọn trận đấu muốn xem.
- **Tích hợp đọc file `.rofl`**: tự nhận diện Match ID từ tên file (vd: `VN2-1658760764.rofl`) để lấy tọa độ 1 frame/phút + events từ Riot Match-v5 Timeline API.
- **Xử lý & Nội suy 1 FPS bằng C++17** (`timeline_processor.exe`): nội suy tọa độ 10 người chơi về từng giây, có xử lý sự kiện chết (`CHAMPION_KILL`) để giữ vị trí chết và snap về bệ đá cổ khi hồi sinh.
- **Minimap 2D Viewer** (`viewer/index.html`): hiển thị 10 tướng theo màu đội (Blue/Red), quỹ đạo di chuyển, thanh tua thời gian, `Play/Pause`, và tốc độ `1x / 2x / 5x / 10x`.

---

## Yêu cầu môi trường (cho máy mới)
1. **Python 3.10+** (chỉ dùng thư viện chuẩn, không cần `pip install` thêm gói ngoài).
2. **Trình biên dịch C++17** (khuyên dùng `g++` qua MSYS2/MinGW trên Windows).
3. **Riot API Key** (lấy miễn phí tại [developer.riotgames.com](https://developer.riotgames.com/) — lưu ý Development Key hết hạn sau 24 giờ).

---

## Cài đặt & Build trên máy mới

```powershell
# 1. Clone repo (nếu dùng nhánh mới nhất có đầy đủ app & xử lý chết)
git clone -b feat/death-event-handling https://github.com/hoangdh441/LoL_replay_2D.git
cd LoL_replay_2D

# 2. Biên dịch bộ xử lý nội suy 1 FPS
g++ -std=c++17 -O2 -Iinclude src/main.cpp src/TimelineProcessor.cpp -o timeline_processor.exe

# 3. Biên dịch launcher 1-click (Windows)
g++ -std=c++17 -O2 src/launcher.cpp -o LoL_Replay_2D.exe
```

---

## Hướng dẫn sử dụng

### Cách 1: Dùng App 1-click (Khuyên dùng)
1. Mở **`LoL_Replay_2D.exe`** (hoặc chạy `python tools/app_server.py`).
2. Trình duyệt tự mở tại `http://127.0.0.1:8765/`.
3. Nhập **In-game (`Ten#Tag`)**, chọn Server (`VN2`, `KR`...), dán **Riot API Key** $\rightarrow$ bấm **Tim Match History**.
4. Bấm chọn một trận bất kỳ trong danh sách bên trái $\rightarrow$ Minimap 2D sẽ tự động phát.
   *(Hoặc dùng nút **"Chon file .rofl"** ở bảng bên phải để chọn trực tiếp file `.rofl` trên máy).*

### Cách 2: Test nhanh offline (không cần Riot API Key)
```powershell
.\timeline_processor.exe data/sample_raw.json output/timeline_1fps.json
```
Sau đó mở `viewer/index.html` trên trình duyệt và bấm **"Mo file timeline_1fps.json offline"** để chọn `output/timeline_1fps.json`.

### Cách 3: Chạy CLI thủ công với Match ID / `.rofl`
```powershell
python tools/riot_timeline_fetcher.py VN2_1672753095 --api-key "RGAPI-xxxx" -o data/parsed_match.json
.\timeline_processor.exe data/parsed_match.json output/timeline_1fps.json
```

---

## Cấu trúc thư mục
- `include/`, `src/`: Mã nguồn C++ (`TimelineProcessor`, `main.cpp`, `launcher.cpp`).
- `tools/`: Script Python (`app_server.py`, `riot_timeline_fetcher.py`, `rofl_parser.py`).
- `viewer/index.html`: Giao diện web Minimap 2D (HTML5 Canvas).
- `data/`, `output/`: Dữ liệu JSON đầu vào và kết quả `timeline_1fps.json`.
