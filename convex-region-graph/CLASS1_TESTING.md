# Hướng dẫn chạy test & kiểm tra nhãn lớp 1 (Class-1 Labels)

Tài liệu này hướng dẫn cách thiết lập môi trường Python, chạy bộ unit test và chạy gán nhãn lớp 1 trên bản đồ 2D mẫu (ví dụ `flappy`) trong thư mục `convex-region-graph/`.

## 1. Môi trường Python (`.venv`)

Repo sử dụng `unittest` chuẩn của Python cùng hai thư viện trong `requirements.txt` (`numpy` và `shapely`).

Từ thư mục `LLM-guided-convex-region-planning/convex-region-graph/`:

```powershell
# Tạo .venv (nếu chưa có)
python -m venv .venv

# Cài đặt thư viện
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 2. Chạy bộ unit test cho nhãn lớp 1

Chạy toàn bộ các bài test liên quan đến đặc trưng hình học, dựng đồ thị và gán nhãn lớp 1:

```powershell
.venv\Scripts\python.exe -m unittest tests.test_descriptors tests.test_query_scoring tests.test_portal_labels test_build_graph -v
```

Các nhóm test được kiểm tra:
- `tests.test_descriptors`: kiểm tra moment đa giác, bán kính hình tròn nội tiếp lớn nhất ($r_{\text{in}}(R)$) và tỷ lệ trục ellipse nội tiếp diện tích lớn nhất ($e(R) = a_{\max}/a_{\min}$).
- `tests.test_query_scoring`: kiểm tra $k$-best sequences (Yen), nhãn vùng/cạnh (`spacious`, `corridor`, `junction`, `dead_end`, `pocket`, `narrow`, `critical`, `alternative_route`), cấu hình mặc định/override `robot_radius`.
- `tests.test_portal_labels`: kiểm tra tính `narrow` từ nửa độ dài `safe_portal` trên bản đồ 2D và xác nhận 4 map (`flappy`, `hole`, `narrow`, `room`) không còn nhãn `unavailable`.
- `test_build_graph`: kiểm tra dựng đồ thị vùng lồi 2D.

> **Lưu ý:** Hai module `tests.test_acd` và `tests.test_acd2d_reference` kiểm tra checksum tham chiếu ACD2D riêng; nếu chạy `unittest discover` trên Windows có thể báo lỗi checksum nếu file JSON bị đổi line ending (CRLF/LF). Để kiểm tra riêng phần nhãn lớp 1, hãy chạy đúng 4 module ở lệnh trên.

## 3. Chạy thử gán nhãn lớp 1 trên bản đồ mẫu (`flappy`)

Các map có sẵn trong `research/data/`: `flappy`, `hole`, `narrow`, `room`.

```powershell
# Chạy với robot_radius từ graph.json (hoặc mặc định 0.1 nếu graph thiếu)
.venv\Scripts\python.exe prepare_scoring_data.py --map flappy
```

Hoặc truyền bán kính robot tùy chọn qua dòng lệnh (`--robot-radius`), ví dụ `0.15`:

```powershell
.venv\Scripts\python.exe prepare_scoring_data.py --map flappy --robot-radius 0.15
```

Kết quả JSON sẽ được ghi ra `outputs/flappy/query_labeled_data.json` gồm:
- `sequences`: $k$ đường đi ngắn nhất trên đồ thị vùng lồi.
- `regions`: đặc trưng, `memberships` và `labels` cho từng vùng (`spacious`, `corridor`, `junction`, `dead_end`, `pocket`, `alternative_route`).
- `connections`: đặc trưng, `memberships` và `labels` cho từng cổng 2D (`narrow`, `critical`, `alternative_route`).
- `missing_features`: danh sách đặc trưng/nhãn thiếu (với `flappy` là `[]` / `0` mục thiếu).
