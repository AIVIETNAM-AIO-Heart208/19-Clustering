# CDC Clustering

Đồ án tái hiện thuật toán CDC của Peng và cộng sự trên dữ liệu tổng hợp và ảnh khuôn mặt ORL, kèm một ablation về bán kính kết nối và đánh giá trên Palmer Penguins. [Bài báo gốc](paper/s41467-022-33136-9.pdf)

## Thành viên và phân công

| Thành viên | Họ tên | MSSV | Công việc |
|---|---|---|---|
| TV1 | Điền họ tên | Điền MSSV | Thuật toán CDC, CDP và LGC, notebook 01 và 03 |
| TV2 | Điền họ tên | Điền MSSV | Chuẩn bị dữ liệu, độ đo, K-means và DBSCAN, notebook 02 và 04 |

Xem [checklist và lịch bàn giao](PROJECT_CHECKLIST.md).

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
