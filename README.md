# CDC Clustering

Đồ án tái hiện thuật toán CDC của Peng và cộng sự trên dữ liệu tổng hợp và ảnh khuôn mặt ORL, kèm một ablation về bán kính kết nối và đánh giá trên Palmer Penguins. [Bài báo gốc](paper/s41467-022-33136-9.pdf)

## Thành viên và phân công

| Thành viên | Họ tên | MSSV | Công việc đã làm |
|---|---|---|---|
| TV1 | Nguyễn Văn Minh | 24127205 | Cài CDC (`src/cdc.py`) và CDP (`src/cdp.py`) kèm bộ kiểm thử `tests/`; notebook 01 (DS1–DS3) và 03 (ablation bán kính); chạy CDC của nhóm trong notebook 02 và 04; đồng bộ W&B; chương Phương pháp, phê bình kỹ thuật, thực nghiệm DS1–DS3 và ablation; ghép `Report.pdf` |
| TV2 | Lưu Minh Quân | 24127223 | Tải và tiền xử lý dữ liệu (`src/data.py`), độ đo ACC/NMI/ARI (`src/metrics.py`), K-means và DBSCAN (`src/baselines.py`), ghi W&B (`src/tracking.py`); notebook 02 (ORL) và 04 (Palmer Penguins); đối chiếu mã gốc (`scripts/run_reference_cdc.py`), xuất Colab (`scripts/export_colab.py`); chương Giới thiệu, phê bình bằng chứng và tiền xử lý, thực nghiệm ORL và Penguins; README, nộp bài |

LGC chưa được cài: nhóm không truy cập được toàn văn bài IEEE gốc (`10.1109/TCYB.2017.2695218`) để kiểm công thức, nên cột LGC trong notebook 01 để trống và ghi rõ lý do. Giảng viên đã xác nhận ngày 17/12/2026 rằng nhóm không cần chạy lại các phương pháp đối chứng này. Xem [checklist và lịch bàn giao](PROJECT_CHECKLIST.md).

## Dữ liệu

Mọi bộ dữ liệu tự tải về `data/` ở lần chạy đầu; repo không chứa dữ liệu.

| Bộ dữ liệu | Nguồn | Dùng ở |
|---|---|---|
| DS1–DS3 | [Toolkit của tác giả CDC](https://github.com/ZPGuiGroupWhu/ClusteringDirectionCentrality), commit `8569c6a`, thư mục `Toolkit/Synthetic Data Analysis/SyntheticDatasets/` | Notebook 01, 03 |
| ORL (400 ảnh khuôn mặt, 40 người) | Bản PGM trong repo tác giả, commit `8569c6a`; bài báo dẫn [Kaggle](https://www.kaggle.com/datasets/jagadeeshkasaraneni/orlfaces) | Notebook 02 |
| Palmer Penguins | Horst, Hill và Gorman (2020), [repo chính thức](https://github.com/allisonhorst/palmerpenguins) bản `v0.1.0` | Notebook 04 |

ORL là bản sao lưu trong repo tác giả, không phải bản Kaggle mà bài báo dẫn, nên nhóm ghi SHA-256 cho cả 404 file dữ liệu trong [data/SHA256SUMS](data/SHA256SUMS). Sau khi chạy notebook (dữ liệu đã tải về), kiểm bằng `.\.venv\Scripts\python.exe scripts/verify_data.py`. Mã băm của ba bộ tổng hợp và Penguins:

| File | SHA-256 |
|---|---|
| `DS1.txt` | `37bab62e4cbe69801b5988294a2a4286931ffb08e093f4ea13743f39164c8e33` |
| `DS2.txt` | `fb5b536a09bb9ad5b2435754ac308458e182540559e5c07aaeb204a53398c299` |
| `DS3.txt` | `57ae56761ad8fb357c2a0d77560e2833636e9d53173083cb1b0007ee603ec27d` |
| `penguins.csv` | `f204db2c753b0937caac3cb35258562c14f073e4bbc76be24b4c51ce22767a93` |

Phép biến đổi, xử lý giá trị thiếu và quy ước độ đo: [data/README.md](data/README.md).

## Tài liệu nghiên cứu

| Tài liệu | Nội dung |
|---|---|
| [Phương pháp](docs/methodology.md) | Ký hiệu, công thức và giả mã CDC |
| [Phân tích lý thuyết](docs/theoretical_analysis.md) | Cực trị, bất biến, mở rộng nhiều chiều và chọn tham số |
| [Độ phức tạp](docs/complexity_analysis.md) | Thời gian, bộ nhớ và giả định của các phương pháp đối chứng |
| [Phân tích phê bình](docs/critical_analysis.md) | Bằng chứng, hạn chế kỹ thuật và hướng mở |
| [Đặc tả triển khai](docs/implementation_spec.md) | Hợp đồng đầu vào, quy tắc tái hiện và ca kiểm thử |

Chạy kiểm chứng toán học và bộ kiểm thử tự động từ thư mục gốc, sau khi cài đặt (mục dưới) và chạy notebook 01 hoặc `scripts/run_synthetic_baselines.py` một lần để tải DS1 về `data/`:

```powershell
.\.venv\Scripts\python.exe scripts/verify_mathematics.py --ds1 data/synthetic/DS1.txt
.\.venv\Scripts\python.exe -m pytest -v tests/
```

Mã nguồn hình nằm trong [thư mục SVG](report/figures/source/). Để xuất lại ba PDF vector, chạy lệnh sau với đường dẫn Chrome, Chromium hoặc Edge trên máy.

    python scripts/generate_figures.py --browser "C:/Program Files/Google/Chrome/Application/chrome.exe"

## Cài đặt và mở notebook

Từ thư mục gốc repo, chạy các lệnh sau trong PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m marimo edit notebooks/01_synthetic.py
```

Ngoài các thư viện đề cho phép (`numpy`, `scipy`, `scikit-learn`), nhóm dùng `umap-learn` theo chấp thuận của giảng viên ngày 17/12/2026. Thư viện này chỉ dùng ở bước tiền xử lý của notebook 02: nhúng đặc trưng ORL từ PCA 80 chiều xuống 2 chiều trước khi chạy CDC, giống quy trình của bài báo. Chỗ gọi duy nhất là hàm `embed_umap` trong [src/data.py](src/data.py); CDC do nhóm tự cài trong [src/cdc.py](src/cdc.py).

Mỗi notebook chạy được bằng **Run All**; dữ liệu tự tải về `data/` ở lần chạy đầu. Xem [nguồn dữ liệu, phép biến đổi và quy ước độ đo](data/README.md).

Chạy lại các kết quả không nằm trong notebook:

```powershell
.\.venv\Scripts\python.exe scripts/run_synthetic_baselines.py
.\.venv\Scripts\python.exe scripts/ds2_dbscan_dilemma.py
```

Lệnh đầu chạy K-means và DBSCAN trên DS1–DS3 (kết quả trong `results/`). Lệnh sau vẽ Hình 1 của báo cáo.

### Đối chiếu với mã gốc của tác giả

```powershell
.\.venv\Scripts\python.exe scripts/run_reference_cdc.py
.\.venv\Scripts\python.exe scripts/run_reference_cdc.py --synthetic
```

Script tải hàm `cdc_cluster` trong `Toolkit/Python/cdc.py` của repo [ZPGuiGroupWhu/ClusteringDirectionCentrality](https://github.com/ZPGuiGroupWhu/ClusteringDirectionCentrality) (commit `8569c6a`, Peng và cộng sự, 2022) vào `data/reference/`, kiểm SHA-256, rồi gọi nguyên trạng trên đúng đầu vào của notebook 02 và 04 (lệnh thứ hai: DS1–DS3 với tham số Supplementary Table 7). Repo của tác giả không kèm giấy phép nên mã đó **không được chép** vào repo này; nó chỉ dùng để lấy cột "số từ mã gốc" trong bảng sai lệch. Bản CDC của nhóm là `src/cdc.py`, tự cài theo bài báo. Kết quả: `results/tables/*_reference_cdc*.csv`, `results/configs/reference_cdc.json`.

## Bản Colab và đồng bộ W&B

Theo thông báo của giảng viên ngày 06/12/2026, nhóm chưa được duyệt tài khoản Molab thì xuất bản notebook trên Google Colab, nên bảng ở mục dưới ghi link Colab ở vị trí link Molab. Bốn bản `.ipynb` trong `notebooks/colab/` được xuất từ notebook marimo và giữ sẵn toàn bộ output/hình vẽ của lần chạy gần nhất. Trên Colab, chọn *Runtime → Run all*; ô đầu tiên tự tải repo và cài thư viện (riêng `02_orl_faces.ipynb` mất khoảng 4–5 phút ở lần chạy đầu trên Colab do tải 400 ảnh ORL và chạy 20 seed UMAP đơn luồng). Để xuất lại mà không tạo run W&B trùng lặp:

```powershell
$env:WANDB_MODE = "disabled"
.\.venv\Scripts\python.exe scripts/export_colab.py 01_synthetic 02_orl_faces 03_radius_ablation 04_new_dataset
```

Khi máy chưa đăng nhập W&B, các run được lưu cục bộ ở `wandb/offline-run-*`. Sau khi đăng nhập (`wandb login`), đồng bộ lên project công khai bằng:

```powershell
.\.venv\Scripts\python.exe -m wandb sync wandb/offline-run-*
```

## Notebook và kết quả

- **Project W&B công khai (đủ 20 run):** [minh2082006-hcmus/cdc-clustering](https://wandb.ai/minh2082006-hcmus/cdc-clustering) ([bảng tổng hợp 20 run](https://wandb.ai/minh2082006-hcmus/cdc-clustering/table))

| Notebook | Người phụ trách | Colab | Số run W&B |
|---|---|---|---|
| [01 — DS1–DS3](notebooks/01_synthetic.py) | TV1 | [Mở trên Colab](https://colab.research.google.com/github/AIVIETNAM-AIO-Heart208/19-Clustering/blob/main/notebooks/colab/01_synthetic.ipynb) | 12 run (bảng dưới) |
| [02 — ORL](notebooks/02_orl_faces.py) | TV2 | [Mở trên Colab](https://colab.research.google.com/github/AIVIETNAM-AIO-Heart208/19-Clustering/blob/main/notebooks/colab/02_orl_faces.ipynb) | 3 run, 20 seed mỗi run (bảng dưới) |
| [03 — Ablation bán kính](notebooks/03_radius_ablation.py) | TV1 | [Mở trên Colab](https://colab.research.google.com/github/AIVIETNAM-AIO-Heart208/19-Clustering/blob/main/notebooks/colab/03_radius_ablation.ipynb) | 2 run (bảng dưới) |
| [04 — Palmer Penguins](notebooks/04_new_dataset.py) | TV2 | [Mở trên Colab](https://colab.research.google.com/github/AIVIETNAM-AIO-Heart208/19-Clustering/blob/main/notebooks/colab/04_new_dataset.ipynb) | 3 run (bảng dưới) |

### Danh sách 20 run W&B

Tên run theo mẫu `<notebook>/<bộ dữ liệu>/<phương pháp>[/seed<seed>]`. Mỗi run lưu cấu hình (`params`), seed, phiên bản thư viện (`env`) và ACC/NMI/ARI. Ba run ORL chạy 20 seed nên ACC/NMI/ARI là trung bình, kèm `*_std` và `*_max`; hai run ORL có số bài báo để so (K-means Gabor, CDC) lưu thêm số bài báo (`paper/*`) và độ lệch (`deviation/*`). CDC, CDP và DBSCAN không có bước ngẫu nhiên nên không có seed.

| Tên run | ID | Seed | Kết quả trong báo cáo |
|---|---|---|---|
| `01_synthetic/DS1/CDC` | [j7yyc1ki](https://wandb.ai/minh2082006-hcmus/cdc-clustering/runs/j7yyc1ki) | không ngẫu nhiên | Mục IV-A: bảng định lượng DS1–DS3, Hình 5 (tái hiện Hình 1 bài báo) |
| `01_synthetic/DS1/K-means/seed0` | [ivx0x17z](https://wandb.ai/minh2082006-hcmus/cdc-clustering/runs/ivx0x17z) | 0 | Mục IV-A |
| `01_synthetic/DS1/CDP` | [068ahmr6](https://wandb.ai/minh2082006-hcmus/cdc-clustering/runs/068ahmr6) | không ngẫu nhiên | Mục IV-A |
| `01_synthetic/DS1/DBSCAN` | [4wryns9k](https://wandb.ai/minh2082006-hcmus/cdc-clustering/runs/4wryns9k) | không ngẫu nhiên | Mục IV-A |
| `01_synthetic/DS2/CDC` | [86wts4bf](https://wandb.ai/minh2082006-hcmus/cdc-clustering/runs/86wts4bf) | không ngẫu nhiên | Mục IV-A |
| `01_synthetic/DS2/K-means/seed0` | [f6aoiefb](https://wandb.ai/minh2082006-hcmus/cdc-clustering/runs/f6aoiefb) | 0 | Mục IV-A |
| `01_synthetic/DS2/CDP` | [ms8qy03u](https://wandb.ai/minh2082006-hcmus/cdc-clustering/runs/ms8qy03u) | không ngẫu nhiên | Mục IV-A |
| `01_synthetic/DS2/DBSCAN` | [acr9pydu](https://wandb.ai/minh2082006-hcmus/cdc-clustering/runs/acr9pydu) | không ngẫu nhiên | Mục IV-A |
| `01_synthetic/DS3/CDC` | [84prxcrt](https://wandb.ai/minh2082006-hcmus/cdc-clustering/runs/84prxcrt) | không ngẫu nhiên | Mục IV-A |
| `01_synthetic/DS3/K-means/seed0` | [mdzkng9g](https://wandb.ai/minh2082006-hcmus/cdc-clustering/runs/mdzkng9g) | 0 | Mục IV-A |
| `01_synthetic/DS3/CDP` | [qthlhuqi](https://wandb.ai/minh2082006-hcmus/cdc-clustering/runs/qthlhuqi) | không ngẫu nhiên | Mục IV-A |
| `01_synthetic/DS3/DBSCAN` | [zd51wnq1](https://wandb.ai/minh2082006-hcmus/cdc-clustering/runs/zd51wnq1) | không ngẫu nhiên | Mục IV-A |
| `02_orl_faces/ORL/CDC (UMAP 2D)` | [1l6nlrcy](https://wandb.ai/minh2082006-hcmus/cdc-clustering/runs/1l6nlrcy) | 0–19 (20 seed) | Mục IV-C: bảng ORL, bảng sai lệch ORL, hình violin |
| `02_orl_faces/ORL/K-means (UMAP 2D)` | [b77ghrvw](https://wandb.ai/minh2082006-hcmus/cdc-clustering/runs/b77ghrvw) | 0–19 (20 seed) | Mục IV-C |
| `02_orl_faces/ORL/K-means (Gabor)` | [93xw8yx2](https://wandb.ai/minh2082006-hcmus/cdc-clustering/runs/93xw8yx2) | 0–19 (20 seed) | Mục IV-C |
| `03_radius_ablation/DS2/CDC-standard` | [p7r862k0](https://wandb.ai/minh2082006-hcmus/cdc-clustering/runs/p7r862k0) | không ngẫu nhiên | Mục IV-B: bảng cắt bỏ bán kính |
| `03_radius_ablation/DS2/CDC-median-radius` | [gat18yl7](https://wandb.ai/minh2082006-hcmus/cdc-clustering/runs/gat18yl7) | không ngẫu nhiên | Mục IV-B |
| `04_new_dataset/PalmerPenguins/K-means/seed0` | [vsz21mm7](https://wandb.ai/minh2082006-hcmus/cdc-clustering/runs/vsz21mm7) | 0 | Mục IV-D: bảng Palmer Penguins |
| `04_new_dataset/PalmerPenguins/CDC-default` | [hyckf8jt](https://wandb.ai/minh2082006-hcmus/cdc-clustering/runs/hyckf8jt) | không ngẫu nhiên | Mục IV-D |
| `04_new_dataset/PalmerPenguins/CDC-best-ARI` | [f2pjvfsr](https://wandb.ai/minh2082006-hcmus/cdc-clustering/runs/f2pjvfsr) | không ngẫu nhiên | Mục IV-D |

Bảng số liệu của từng notebook nằm trong `results/tables/` (`synthetic_summary.csv`, `ds2_radius_ablation.csv`, `ds2_radius_quantiles.csv`, `orl_summary.csv`, `penguins_results.csv`, và các bảng đối chứng `*_reference_cdc*.csv`).

## Báo cáo

- **Báo cáo hoàn chỉnh (IEEE conference, 15 trang — 13,8 trang nội dung chính + 13 tài liệu tham khảo):** [Report.pdf](Report.pdf)
- **Mã nguồn LaTeX:** [report/main.tex](report/main.tex) ghép Chương 1–5 trong `report/sections/` và `report/references.bib`. Biên dịch lại từ thư mục `report/` bằng XeLaTeX + BibTeX:

```powershell
cd report
xelatex main.tex; bibtex main; xelatex main.tex; xelatex main.tex
Copy-Item main.pdf ..\Report.pdf -Force
```
