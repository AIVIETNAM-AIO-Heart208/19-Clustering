# CDC Clustering

Đồ án tái hiện thuật toán CDC của Peng và cộng sự trên dữ liệu tổng hợp và ảnh khuôn mặt ORL, kèm một ablation về bán kính kết nối và đánh giá trên Palmer Penguins. [Bài báo gốc](paper/s41467-022-33136-9.pdf)

## Thành viên và phân công

| Thành viên | Họ tên | MSSV | Công việc |
|---|---|---|---|
| TV1 | Điền họ tên | Điền MSSV | Thuật toán CDC, CDP và LGC, notebook 01 và 03 |
| TV2 | Điền họ tên | Điền MSSV | Chuẩn bị dữ liệu, độ đo, K-means và DBSCAN, notebook 02 và 04 |

Xem [checklist và lịch bàn giao](PROJECT_CHECKLIST.md).

## Tài liệu nghiên cứu

| Tài liệu | Nội dung |
|---|---|
| [Phương pháp](docs/methodology.md) | Ký hiệu, công thức và giả mã CDC |
| [Phân tích lý thuyết](docs/theoretical_analysis.md) | Cực trị, bất biến, mở rộng nhiều chiều và chọn tham số |
| [Độ phức tạp](docs/complexity_analysis.md) | Thời gian, bộ nhớ và giả định của các phương pháp đối chứng |
| [Phân tích phê bình](docs/critical_analysis.md) | Bằng chứng, hạn chế kỹ thuật và hướng mở |
| [Đặc tả triển khai](docs/implementation_spec.md) | Hợp đồng đầu vào, quy tắc tái hiện và ca kiểm thử |

Chạy kiểm chứng toán học từ thư mục gốc bằng lệnh sau.

    python scripts/verify_mathematics.py

Thêm tùy chọn --ds1 PATH nếu đã có bản DS1 gốc và muốn kiểm tra số dòng trùng.

Mã nguồn hình nằm trong [thư mục SVG](report/figures/source/). Để xuất lại ba PDF vector, chạy lệnh sau với đường dẫn Chrome, Chromium hoặc Edge trên máy.

    python scripts/generate_figures.py --browser "C:/Program Files/Google/Chrome/Application/chrome.exe"

## Cài đặt và mở notebook

Từ thư mục gốc repo, chạy các lệnh sau trong PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m marimo edit notebooks/01_synthetic.py
```

Bốn notebook hiện là khung để hai thành viên triển khai. Khi hoàn thành, chạy **Run All** trong từng notebook. Xem [nguồn và cách bố trí dữ liệu](data/README.md).

## Notebook và kết quả

| Notebook | Người phụ trách | Molab | W&B |
|---|---|---|---|
| [01 — DS1–DS3](notebooks/01_synthetic.py) | TV1 | Chờ công bố | Chờ chạy |
| [02 — ORL](notebooks/02_orl_faces.py) | TV2 | Chờ công bố | Chờ chạy |
| [03 — Ablation bán kính](notebooks/03_radius_ablation.py) | TV1 | Chờ công bố | Chờ chạy |
| [04 — Palmer Penguins](notebooks/04_new_dataset.py) | TV2 | Chờ công bố | Chờ chạy |

Thêm link project W&B công khai và đặt `Report.pdf` ở gốc repo khi hoàn thành.
