# Dữ liệu thực nghiệm

Các hàm trong `src/data.py` tự tải dữ liệu về thư mục này khi chạy lần đầu. Thư mục `data/` không được commit, trừ file này.

## Nguồn và kiểm toàn vẹn (SHA-256)

| Bộ dữ liệu | Nguồn | Hàm |
|---|---|---|
| DS1–DS3 | [Toolkit của tác giả CDC](https://github.com/ZPGuiGroupWhu/ClusteringDirectionCentrality), commit `8569c6a`, `Toolkit/Synthetic Data Analysis/SyntheticDatasets/` | `load_synthetic(name)` |
| ORL | Bài báo dẫn [Kaggle](https://www.kaggle.com/datasets/jagadeeshkasaraneni/orlfaces). Nhóm dùng bản PGM trong repo tác giả ở commit `8569c6a`, `Toolkit/Face Recognition/ORL Face/<người>/<ảnh>.pgm` (400 ảnh 92 × 112, khoảng 5 MB) | `load_orl()` |
| Palmer Penguins | Horst, Hill và Gorman (2020), bản `v0.1.0` của [repo chính thức](https://github.com/allisonhorst/palmerpenguins), file `inst/extdata/penguins.csv` ([trang dữ liệu](https://allisonhorst.github.io/palmerpenguins/)) | `load_penguins()` |

SHA-256 của từng file (3 bộ tổng hợp, `penguins.csv` và 400 ảnh ORL) nằm trong [SHA256SUMS](SHA256SUMS). Kiểm bằng `python scripts/verify_data.py` từ thư mục gốc repo, hoặc `sha256sum -c data/SHA256SUMS` trên Git Bash.

## Đầu vào cho các thuật toán

| Bộ | $X$ | Nhãn thật | Thứ tự hàng | Hàng / vị trí phân biệt |
|---|---|---|---|---|
| DS1–DS3 | Tọa độ gốc, không biến đổi | Cột thứ ba của file | Thứ tự dòng trong file `DSx.txt` | DS1 999 / 974 · DS2 459 / 459 · DS3 7247 / 7247 |
| ORL | Embedding UMAP 2D của đặc trưng Gabor sau PCA (bên dưới) | Người 1..40; ảnh thứ `i` (đếm từ 0) có nhãn `i // 10 + 1` | Người 1..40, mỗi người ảnh 1..10 | 400 hàng |
| Penguins | Chiều dài và độ sâu mỏ, chuẩn hóa z-score | Loài, mã 0..2 theo thứ tự chữ cái (Adelie, Chinstrap, Gentoo) | `row_id`: số dòng dữ liệu trong CSV gốc, đếm từ 0 | 342 / 338 |

- **DS1:** 25 vị trí xuất hiện hai lần; mỗi cặp trùng có cùng nhãn thật. DS2 và DS3 không có điểm trùng.
- **Penguins:** file có 344 dòng. Bỏ 2 dòng thiếu cả hai số đo mỏ (`row_id` 3 và 271), không điền giá trị thiếu. Bốn cặp trùng tọa độ, mỗi cặp cùng loài: dòng 52 và 100, 28 và 104 (Adelie); 173 và 184, 196 và 199 (Gentoo). Z-score tính trên 342 mẫu còn lại.
- **ORL:** pipeline theo `Toolkit/Face Recognition/main.m` của tác giả; bộ lọc Gabor tự cài theo Haghighat, Zonouz và Abdel-Mottaleb (CloudID, *Expert Systems with Applications*, 2015). Gabor 5 tỉ lệ × 8 hướng, bộ lọc 39 × 39, lấy mẫu bước 15 rồi z-score từng bộ lọc, được 2240 chiều. Sau đó min–max từng cột trên 400 ảnh, PCA 80 chiều (`svd_solver="full"`, tất định), rồi UMAP 2D (`n_neighbors = 8`, `min_dist = 0.1`). UMAP là bước ngẫu nhiên duy nhất; notebook 02 chạy 20 seed `0..19`.

## Độ đo (`src/metrics.py`)

- ACC dùng Hungarian matching trên bảng chéo chữ nhật, nên chạy được khi số cụm khác số lớp.
- NMI dùng `average_method="geometric"` theo Supplementary Note 3 của bài báo.
- Các hàm độ đo coi `-1` như mọi nhãn khác. Với DBSCAN, gọi `src.baselines.noise_as_singletons` trước khi chấm để mỗi điểm nhiễu thành một cụm riêng (`src.baselines.grid_search_dbscan` đã làm vậy).

Khi bổ sung hàm tải hoặc đọc dữ liệu, ghi lại phiên bản và đường dẫn để notebook chạy lại được.
