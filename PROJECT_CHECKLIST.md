# CDC Clustering — Kế hoạch và checklist cho nhóm 2 người

**Thành viên 1 (TV1)** — Họ tên, MSSV: Nguyễn Văn Minh, 24127205  
**Thành viên 2 (TV2)** — Họ tên, MSSV: Lưu Minh Quân, 24127223

**Phạm vi đề xuất:** tái hiện hai thực nghiệm chính của bài CDC gồm Hình 1 (DS1–DS3) và Hình 5d (ảnh khuôn mặt ORL). Nhóm thực hiện thêm một ablation về bán kính kết nối và một đánh giá trên Palmer Penguins. Đây là lựa chọn thực nghiệm của nhóm, có thể điều chỉnh sau khi kiểm tra dữ liệu và phụ lục.

## Lịch làm song song

Lịch mẫu gồm 4 tuần. Có thể đổi ngày theo hạn nộp và giữ nguyên thứ tự bàn giao.

| Mốc | TV1 — thuật toán và dữ liệu tổng hợp | TV2 — đánh giá và dữ liệu thực | Bàn giao |
|---|---|---|---|
| Tuần 1 | Đọc phần Methods, viết ký hiệu, vẽ pipeline, tải DS1–DS3 | Đọc Results và phụ lục, kiểm tra dữ liệu ORL, lập bảng số gốc và thiết lập thực nghiệm | Chốt phạm vi, cách gọi CDC và định dạng đầu ra. TV2 ghi rõ đặc trưng, số chiều và tham số cần cho ORL để TV1 cài đúng biến thể. |
| Tuần 2 | Cài và kiểm tra CDC trên ví dụ nhỏ, chuẩn bị CDP và LGC cho Hình 1 | Chuẩn bị dữ liệu ORL, viết hàm đánh giá, thiết lập W&B và chạy K-means, DBSCAN trên DS1–DS3 | TV2 giao nhãn và cấu hình của hai baseline để TV1 ghép Hình 1. TV1 giao hàm CDC đã kiểm tra để TV2 chạy ORL và Penguins. |
| Tuần 3 | Chạy DS1–DS3 và ablation bán kính | Chạy ORL và Palmer Penguins | Mỗi người giao 2 notebook, bảng/hình kết quả và link W&B cho người còn lại. |
| Tuần 4 | Hoàn thiện chương phương pháp, nhận xét về thuật toán, kết quả DS1–DS3 và ablation. Chạy lại notebook của TV2 | Hoàn thiện bối cảnh, tổng hợp phê bình, kết quả ORL và Penguins. Chạy lại notebook của TV1 | Cùng phân tích sai lệch, viết kết luận, duyệt báo cáo và kiểm tra toàn bộ link trước khi nộp. |

## Phase 1 — Đọc hiểu và phân tích phê bình · 45%

- [x] **Cả nhóm · Chọn bài.** CDC đăng trên *Nature Communications* ngày 16/09/2022. Tạp chí thuộc SCIE, xếp Q1 năm công bố và bài nằm trong giới hạn 120 tháng.
- [x] **TV2 · Đăng ký.** Kiểm tra trùng bài trong lớp và ghi nhận trạng thái đăng ký với giảng viên.
- [x] **TV2 · Bối cảnh và đóng góp (10%).** Dùng một ví dụ thực tế (chẳng hạn hai người có đặc trưng giọng nói gần nhau) để giải thích ý nghĩa của bài toán bằng lời của nhóm. Sau đó dùng DS2 minh họa hai khó khăn: giữ nguyên cụm thưa và tách hai cụm nối yếu. So sánh ít nhất 2 phương pháp tiền nhiệm, đề xuất DBSCAN và LGC. Với mỗi phương pháp, nêu ý tưởng, trường hợp thất bại và hệ quả. Phân loại các đóng góp lý thuyết, kỹ thuật và thực nghiệm của CDC.
- [x] **TV1 · Phương pháp (20%).** Lập bảng ký hiệu và tự vẽ pipeline từ dữ liệu đến nhãn cụm. Giải thích cách tính DCM từ các khoảng góc của `k` láng giềng, chia điểm trong/biên, tính bán kính đến biên gần nhất, nối điểm trong khi `d(i,j) ≤ r_i + r_j`, rồi gán điểm biên. Phát biểu đầu vào, đầu ra, giả thiết và vai trò của tham số. Với từng bước, nêu mục đích, lý do cần bước đó và công thức cùng ý nghĩa các biến. Nếu phương pháp có bài toán tối ưu thì ghi rõ hàm mục tiêu và ràng buộc.
- [x] **TV1 · Lý thuyết và độ phức tạp.** Giải thích các cực trị của DCM và điều kiện để biên ngăn kết nối xuyên cụm. Trình bày mở rộng nhiều chiều và cách tác giả ước lượng tham số. Phân tích thời gian, bộ nhớ theo cách cài đặt thực tế và đối chiếu với phương pháp tiền nhiệm.
- [x] **TV1 + TV2 · Phê bình (15%).** TV1 phân tích điều kiện nhận diện đúng biên và chi phí tính DCM khi tăng số chiều. TV2 đánh giá bằng chứng thực nghiệm, ảnh hưởng của tiền xử lý và tổng hợp bảng ít nhất 3 điểm mạnh có dẫn chứng, 2 hạn chế, các giả định dữ liệu cùng mức độ hợp lý trong thực tế và 2 hướng mở. Với mỗi ý, dẫn hình, bảng, công thức hoặc một kết quả nhóm tự kiểm tra.

**Tài liệu TV1.** [Phương pháp](docs/methodology.md), [lý thuyết](docs/theoretical_analysis.md), [độ phức tạp](docs/complexity_analysis.md), [phê bình kỹ thuật](docs/critical_analysis.md) và [đặc tả Phase 2](docs/implementation_spec.md). Mục phê bình chung chờ TV2 tổng hợp.

**Mốc hoàn thành:** có bản nháp chương 1–3, sơ đồ tự vẽ và bảng thiết lập thực nghiệm. Cả hai giải thích được vì sao đổi cách nhận diện biên có thể làm thay đổi nhãn cụm.

## Phase 2 — Cài đặt và tái hiện thực nghiệm · 50%

### Chuẩn bị và cài đặt

- [x] **TV1 · Thuật toán.** Tự cài CDC bằng Python 3.9+ theo bài báo. Dùng NumPy, SciPy và scikit-learn cho các phép tính cơ bản. Docstring của mỗi hàm chính ghi mục đích, tham số và giá trị trả về. Kiểm tra trên ví dụ nhỏ: láng giềng cách đều theo góc cho DCM bằng 0, bán kính bằng khoảng cách đến điểm biên gần nhất, các thành phần liên thông nhận nhãn riêng.
- [x] **TV2 · Đánh giá.** Chuẩn bị ACC có Hungarian matching, NMI và ARI. Kiểm tra bằng cách hoán vị mã nhãn của một phân hoạch hoàn hảo: cả ba độ đo phải bằng 1. Cố định seed cho các bước ngẫu nhiên khi cần tái lập. Tạo project W&B công khai, thống nhất cách ghi dữ liệu, tham số, seed, phiên bản thư viện và kết quả.
- [x] **Cả nhóm · Mã nguồn và số tham chiếu.** Cài thuật toán từ mô tả của tác giả. Giữ bản CDC của nhóm độc lập. Chỉ dùng mã gốc để chạy kiểm tra và đối chiếu kết quả. Đề cấm sao chép hoặc sửa trực tiếp mã đó. Ghi nguồn từng con số, phân biệt giá trị tốt nhất với trung bình và ghi rõ khi số được đọc xấp xỉ từ biểu đồ.

### Bốn notebook marimo, mỗi người phụ trách hai notebook

- [ ] **TV1** · `01_synthetic.py` — **Tái hiện Hình 1.** TV1 chạy CDC, CDP và LGC trên DS1–DS3 rồi ghép kết quả K-means và DBSCAN do TV2 bàn giao. Notebook chạy lại được đủ năm phương pháp từ dữ liệu đầu vào, kèm cấu hình tương ứng. Tự vẽ kết quả theo cùng bố cục dữ liệu × thuật toán. Chỉ ra cụm nào bị gộp hoặc tách, nhất là cụm thưa và hai cụm nối yếu của DS2.
- [x] **TV2** · `02_orl_faces.py` — **So sánh hiệu năng chính theo Hình 5d (phạm vi cốt lõi).** Chuẩn bị 400 ảnh của 40 người, trích đặc trưng Gabor và đối chiếu thiết lập với phụ lục. Chạy CDC và K-means, đặt kết quả cạnh Co-Reg, PMLRSSC và CMLRSSC do tác giả báo cáo, ghi rõ phương pháp nào nhóm đã chạy. Tổng hợp ACC, NMI, ARI. Mốc ARI **0,9202** là giá trị tốt nhất tác giả báo cáo. Bước UMAP dùng `umap-learn` (ngoài danh sách thư viện của đề), giảng viên chấp thuận 17/12/2026; notebook ghi rõ chỉ dùng ở bước 5 (PCA 80 → 2 chiều).
- [x] **TV1** · `03_radius_ablation.py` — **Ablation tự thiết kế.** Đối chiếu phụ lục để xác nhận phép thay bán kính là mới. Trên cùng DS2, giữ nguyên `k`, ngưỡng và tập điểm trong/biên. So sánh CDC gốc với biến thể thay mọi bán kính riêng bằng trung vị các bán kính gốc. Ghi số cụm, vẽ các kết nối thay đổi, tính độ đo khi có nhãn. Kết luận dựa trên điều quan sát được.
- [x] **TV2** · `04_new_dataset.py` — **Dữ liệu mới đề xuất: Palmer Penguins.** Dùng hai biến chiều dài và độ sâu mỏ đã chuẩn hóa để chạy CDC 2D. Ghi số mẫu sau xử lý thiếu. Giữ nhãn loài riêng để đánh giá ACC, NMI, ARI. Vẽ phân cụm, đối chiếu theo loài và phân tích vùng chồng lấn. So sánh với K-means trên cùng đầu vào, từ đó nhận xét CDC hoạt động thế nào khi hai loài có số đo tương tự.

- [x] **TV1 + TV2 · Phân tích sai lệch.** Mỗi người lập bảng cho phần mình phụ trách, với các cột bộ dữ liệu, phương pháp, độ đo, số bài báo, số từ mã gốc, số nhóm tự chạy và độ lệch so với bài báo. Ghi nguồn và cách tổng hợp từng số. Với số liệu tác giả chỉ công bố bằng hình, ghi rõ cách đọc nếu có thể ước lượng đáng tin cậy. Với số gốc khác 0, tính độ lệch tương đối bằng `100 × |kết quả nhóm − số gốc| / |số gốc|`. Với số gốc bằng 0, báo độ lệch tuyệt đối. Với Hình 1, đối chiếu hình và mô tả lỗi gộp/tách. Đối với ORL, so cùng chỉ số và cùng cách tổng hợp giữa các lần chạy.
- [x] **TV1 + TV2 · Kiểm chứng nguyên nhân.** Đối chiếu với kết quả từ mã gốc. Khi khác biệt đáng kể, kiểm tra từng yếu tố như tiền xử lý, chọn láng giềng, ngưỡng, seed hoặc phiên bản thư viện. Ghi rõ nguyên nhân nào đã kiểm chứng và nguyên nhân nào còn là giả thuyết.

**Trạng thái Phase 2 còn lại:** (i) `01_synthetic.py` đã chạy sạch CDC, CDP, K-means, DBSCAN; riêng cột **LGC** để trống (giảng viên xác nhận 17/12/2026 không cần chạy lại các baseline này) có căn cứ do thiếu toàn văn IEEE (`10.1109/TCYB.2017.2695218`) để xác minh LRF/CE/CO và quy tắc nối; (ii) 20 run W&B đã đồng bộ công khai tại `https://wandb.ai/minh2082006-hcmus/cdc-clustering` và gắn link vào `README.md`; (iii) 4 bản Colab `.ipynb` đã xuất, gắn link vào `README.md` và đã có trên GitHub.

**Mốc hoàn thành:** đủ 2 thực nghiệm chính, 1 ablation mới và 1 bộ dữ liệu mới. Mỗi notebook marimo có ô Markdown giải thích từng bước và có mã chuẩn bị dữ liệu (viết trực tiếp hoặc import từ `src/`). Mỗi người ghi toàn bộ run của mình vào project W&B chung, xuất bản hai notebook lên Molab và bàn giao link cùng bảng/hình kết quả.

## Phase 3 — Kiểm tra chất lượng và nộp bài · 5%

- [x] **TV1 · Báo cáo.** Ghép `Report.pdf` đúng mẫu IEEE conference, 10–15 trang nội dung chính, ngoài tài liệu tham khảo và phụ lục. Abstract khoảng nửa trang, gồm bài toán, cách cài đặt và kết quả chính. Kiểm đủ 5 chương: giới thiệu, phương pháp, phê bình, tái hiện thực nghiệm, kết luận. Chương kết luận ghi điều học được, khó khăn và hướng phát triển. Trích bài báo gốc cùng ít nhất 5 tài liệu liên quan. Mỗi công thức có số và giải thích ký hiệu. Nhóm tự vẽ hoặc tái tạo mọi hình. Mỗi hình/bảng có caption và được dẫn trong bài.
- [x] **TV2 · Ngôn ngữ.** Dùng thống nhất tiếng Việt hoặc tiếng Anh. Nếu viết tiếng Việt, giữ thuật ngữ kỹ thuật tiếng Anh ở lần xuất hiện đầu tiên và chú thích nghĩa.
- [x] **TV2 · Repository.** Đặt `Report.pdf` ngang cấp `README.md`, PDF bài gốc trong `paper/`. README có tên, MSSV, phân công thực tế, hướng dẫn cài/chạy, nguồn dữ liệu, link project W&B và bảng ánh xạ từng notebook với link Molab và run W&B. Nếu dùng dữ liệu lớn, ưu tiên bộ đã có trên Hugging Face hoặc Kaggle. Với dữ liệu lớn cần tự lưu trữ, dùng một trong hai nền tảng này và đặt link trong README.
- [x] **Kiểm tra chéo.** TV1 chạy **Run All** notebook 02 và 04. TV2 chạy **Run All** notebook 01 và 03. Đối chiếu số trong báo cáo với notebook và W&B. Mở các link GitHub, Molab, W&B ở chế độ chưa đăng nhập để kiểm tra quyền xem.
  - 17/12, TV2: Run All sạch cả bốn notebook (01, 02, 03, 04); ACC, NMI, ARI, số cụm trùng khớp 100% với `results/tables/` đã commit (chỉ khác thời gian chạy). Repo GitHub, file Colab và project W&B (20 run) mở được khi chưa đăng nhập.
  - 17/12, TV1: Đã chạy sạch notebook 02 và 04 trên máy cục bộ (khớp 100% bảng `results/tables/`), biên dịch và đối chiếu toàn bộ số liệu giữa `Report.pdf` (14 trang IEEE, 0 lỗi/cảnh báo dàn trang), 4 notebook và W&B.
- [ ] **Cả nhóm · Nộp bài.** TV2 nộp duy nhất link public GitHub repository lên Moodle. TV1 kiểm tra lại link đã nộp và mở thử `Report.pdf`, các link Colab và W&B ở chế độ chưa đăng nhập.

### Tài liệu làm việc

- [Bài báo CDC và Supplementary Information](https://doi.org/10.1038/s41467-022-33136-9)
- [Dữ liệu tổng hợp và mã đối chứng của tác giả](https://github.com/ZPGuiGroupWhu/ClusteringDirectionCentrality)
- [Bộ dữ liệu Palmer Penguins](https://allisonhorst.github.io/palmerpenguins/)
