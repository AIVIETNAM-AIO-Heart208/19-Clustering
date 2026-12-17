# Đặc tả triển khai CDC

## Giao diện CDC 2D

    cdc(X, *, k, ratio=None, threshold=None, return_details=False) -> labels hoặc (labels, details)

$X$ của bản đầu là ma trận tọa độ số thực hữu hạn $N\times 2$. Lõi dùng khoảng cách Euclid trên $n$ vị trí phân biệt. Chọn đúng một trong tỷ lệ nội bộ hoặc ngưỡng. Nhãn, DCM và mặt nạ trong/biên được ánh xạ về $N$ hàng theo thứ tự đầu vào. Bán kính theo thứ tự các hàng nội bộ trong đầu vào gốc, kể cả những hàng cùng vị trí. Số thành phần và cạnh, nếu cần thu, được tính trên đồ thị các vị trí nội bộ.

| Module | Vai trò và giao diện |
|---|---|
| CDC (`src/cdc.py`) | Module cốt lõi chia các bước KNN, DCM, phân vai, bán kính, kết nối, thành phần và gán biên. Giữ bước nối nhận dãy bán kính tường minh để notebook 03 chạy biến thể cắt bỏ |
| Dữ liệu (`src/data.py`) | Cung cấp $X$, nhãn thật, ID hàng, phép biến đổi, số chiều, seed và quy trình xử lý dữ liệu thiếu. Với ORL cài bộ lọc Gabor, PCA 80 chiều và cấu hình embedding UMAP 2D |
| Độ đo (`src/metrics.py`) | Nhận nhãn thật và nhãn dự đoán cùng thứ tự hàng. Cài ACC (Hungarian matching cho số cụm khác số lớp), NMI (`geometric`) và ARI; xử lý nhãn nhiễu của DBSCAN bằng singleton |
| Tham số tùy chọn | Ước lượng $k$ và TIN cấp đầu vào cho lõi. Tiền lọc nhiễu, PCA và UMAP nằm trước lõi |

## Quy ước triển khai CDC 2D

- **Đầu vào và điểm đồng vị trí.** Chuyển tọa độ sang float64 và kiểm số hữu hạn, hai cột. Gộp các hàng có cả hai tọa độ bằng nhau thành một vị trí, sắp các vị trí theo thứ tự từ điển và lưu ánh xạ từ từng hàng gốc sang vị trí tương ứng. Đây là quy ước của nhóm cho bản CDC 2D. Chỉ dùng tọa độ khi gộp, giữ nhãn thật cho bước đánh giá. Nhân bản nhãn từ mỗi vị trí cho tất cả hàng gốc thuộc vị trí đó.
- **KNN.** Dùng $k$ vị trí khác vị trí tâm, mỗi vị trí chỉ tính một lần. Kiểm $k$ nguyên và $2\le k<n$ sau khi gộp. Nếu thiếu vị trí láng giềng, báo lỗi kèm $k$ và $n$. Các hiệu tọa độ dùng để tính góc đều khác vectơ 0. Hai láng giềng ở hai vị trí khác nhau trên cùng tia vẫn cho hai hướng bằng nhau và khoảng góc bằng 0.
- **Chế độ ratio.** Với $0<\rho<1$, chọn đúng $m=\lfloor n\rho\rfloor$ vị trí đầu khi sắp theo DCM tăng dần. Lấy phần nguyên theo giá trị thập phân của tỷ lệ cấu hình, chẳng hạn $90\times0{,}70$ cho 63 vị trí. Số hàng gốc mang vai trò nội bộ sau khi ánh xạ phụ thuộc vào số bản ghi tại mỗi vị trí đã chọn.
- **Chế độ threshold.** Với ngưỡng hữu hạn $\tau$, chọn nội bộ khi $D_i\le\tau$ và chọn biên khi $D_i>\tau$ theo Note 2. Cả hai chế độ đều báo lỗi nếu tập nội bộ hoặc tập biên rỗng.
- **Phá hòa.** Dùng cặp tọa độ theo thứ tự từ điển làm khóa phụ khi chọn KNN, cắt theo ratio và gán biên. Mỗi khóa đại diện cho đúng một vị trí sau khi gộp. Sắp thành phần theo tọa độ nhỏ nhất của vị trí nội bộ thuộc thành phần rồi đánh số từ 1. CDC tự xây lại ánh xạ khi đổi thứ tự hàng. Khi kiểm thử bằng hoán vị, dùng hoán vị nghịch hoặc số dòng trong file nguồn đi kèm từng bản ghi để đối chiếu nhãn. ID hàng chỉ phục vụ đối chiếu và đánh giá.
- **Cạnh.** Xét cạnh khi $\delta(x_i,x_j)\le r_i+r_j$, kể cả trường hợp bằng nhau. Bản đầu dùng phép so sánh float64 trực tiếp. Mốc kiểm chứng là duyệt mọi cặp nội bộ trên dữ liệu nhỏ, sau đó xác định thành phần liên thông bằng Union-Find.
- **Phạm vi cấu hình.** Dùng $k$ và ratio từ Bảng S7 cho DS1–DS3. Ước lượng thích nghi bằng TIN và nhánh hull nhiều chiều sẽ được đặc tả riêng khi cần. Nếu bật TIN sau này, ghi rõ dùng ngưỡng như phụ lục hay chọn đúng số điểm biên theo thứ hạng. Khóa phiên bản thư viện và seed cho các bước ngẫu nhiên.

## Đối chiếu tỷ lệ và ngưỡng

$\rho$ là tỷ lệ nội bộ mục tiêu. Methods, trang 10, mô tả lấy DCM ở hạng giảm dần tương ứng với $n(1-\rho)$ và để ngỏ cách làm tròn chỉ số này. Thuật toán 1 trong Note 2 nhận $\tau$ trực tiếp và dùng $D_i\le\tau$. Thuật toán 2 dùng chỉ số từ 1 và trả DCM thứ $\widehat b$ theo thứ tự giảm dần khi TIN đã ước lượng số biên. [Bài gốc](../paper/s41467-022-33136-9.pdf) · [Note 2][supp]

| Thuộc tính | Ngưỡng theo Note 2 | Chọn theo thứ hạng của nhóm |
|---|---|---|
| Cách chia | Với $\tau$ đã biết, $I=\{i:D_i\le\tau\}$ | Chọn $m=\lfloor n\rho\rfloor$ vị trí đầu khi sắp tăng theo DCM và phá hòa bằng tọa độ |
| Số nội bộ | Với $\tau$ ở hạng giảm dần $j$ tính từ 1 và mọi DCM phân biệt, có $n-j+1$ vị trí | Đúng $m$ trên $n$ vị trí làm việc |
| Hòa ở điểm cắt | Mọi vị trí bằng $\tau$ vào nội bộ | Nhóm hòa có thể bị chia tại điểm cắt |
| Điều kiện biên | Bản cài nhóm báo lỗi nếu một tập rỗng | Bản cài nhóm báo lỗi nếu $m=0$ hoặc $m=n$ |
| Tái lập | Cần cố định cách xác định $\tau$ và tính DCM | Cần cố định cách tính DCM, khóa tọa độ và phép lấy phần nguyên |

Script MATLAB tổng hợp công khai sắp DCM tăng dần, lấy $\tau$ ở hạng $\lceil n\rho\rceil$ tính từ 1 và dùng $D_i<\tau$ cho nội bộ. Khi không hòa, số nội bộ là $\lceil n\rho\rceil-1$. Nếu hòa ở ngưỡng, số này có thể giảm thêm. Giá trị nguyên của $n\rho$ tạo chênh lệch một điểm với cách chọn của nhóm ngay cả khi mọi DCM phân biệt. Dùng phép chọn đúng số lượng cho bản cài độc lập DS1–DS3 và chạy MATLAB gốc làm đối chứng. Để cô lập ảnh hưởng của phép chia, áp dụng hai quy tắc lên cùng vector DCM trước khi so mặt nạ, bán kính, cạnh và nhãn. Hành vi MATLAB được xác minh bằng đọc mã ở commit đã ghim. [Mã đối chứng][matlab]

Ví dụ dưới đây dùng chỉ số giảm dần $j=n-\lfloor n\rho\rfloor$ để minh họa ngưỡng kiểu Note 2. Các ô ghi số nội bộ trước khi báo lỗi tập rỗng.

| DCM tăng dần | $\rho$ | Ngưỡng giảm dần, $D_i\le\tau$ | Hạng chính xác | MATLAB, $D_i<\tau$ |
|---|---:|---:|---:|---:|
| 0,1 / 0,2 / 0,3 / 0,4 | 0,60 | 3 | 2 | 2 |
| 0,1 / 0,2 / 0,2 / 0,4 | 0,50 | 3 | 2 | 1 |
| 0,2 / 0,2 / 0,2 / 0,2 | 0,50 | 4 | 2 | 0 |
| 0,1 / 0,2 / 0,3 / 0,4 | 0,01 | 1 | 0 | 0 |
| 0,1 / 0,2 / 0,3 / 0,4 | 0,99 | 4 | 3 | 3 |
| 0,1 / 0,2 / 0,3 / 0,4 | 0,50 | 3 | 2 | 1 |

## Đối chiếu bước nối

Hai quy tắc chia nội bộ có thể sinh mặt nạ khác nhau. Khi cần xác định nguyên nhân sai lệch trên DS1–DS3, trước tiên căn theo tọa độ và so DCM, mặt nạ và bán kính. Sau đó cố định tập nội bộ và bán kính để đối chiếu riêng cách nối. Bản cài của nhóm lấy thành phần liên thông trên mọi cạnh thỏa (4). MATLAB duyệt theo bán kính giảm dần và chỉ mở rộng điểm chưa có nhãn, nên có thể bỏ qua cạnh giữa hai nhóm đã có nhãn. So sánh phân hoạch nội bộ đến phép đổi tên nhãn, rồi kiểm tra bước gán biên nếu phân hoạch nội bộ khớp. Tính ACC, NMI và ARI trên cùng các hàng gốc. [Ví dụ bước nối](methodology.md#giả-mã-tự-viết) · [Mã đối chứng][matlab]

## Ổn định số

- So sánh trùng chính xác sau khi chuyển sang float64. Giữ các tọa độ rất gần nếu vẫn phân biệt được. Dùng chuẩn Euclid có chia thang nội bộ như hàm hypot để tránh bình phương trực tiếp các số rất lớn hoặc nhỏ. Báo lỗi có ngữ cảnh nếu hiệu tọa độ, khoảng cách hoặc tổng bán kính không hữu hạn, hoặc độ dài giữa hai vị trí phân biệt được tính thành 0. Có thể đổi đơn vị đồng nhất ở bước tiền xử lý nếu ghi lại hệ số.
- Đưa góc về $[0,2\pi)$, ánh xạ giá trị bị làm tròn lên $2\pi$ về 0 và tính khoảng vòng bằng $(2\pi-\theta_{i,k})+\theta_{i,1}$. Dùng tổng có bù sai số cho bình phương độ lệch. Kẹp sai số khi vượt cận $[0,1]$ tối đa $8\epsilon_{64}$, với $\epsilon_{64}$ là khoảng cách từ 1 đến số float64 kế tiếp. Báo lỗi nếu vượt phạm vi này hoặc DCM không hữu hạn. Quy ước này chỉ áp dụng ở cận lý thuyết của DCM 2D.
- So hòa khoảng cách và kiểm cạnh trực tiếp trên giá trị float64 đã tính. Dùng $\delta(x_i,x_j)\le r_i+r_j$ kể cả khi bằng nhau. Kiểm bằng số float64 liền trước và liền sau của 3 khi $r_i+r_j=3$.

## Ca kiểm thử toán học đề xuất

| Ca | Đầu vào hoặc thiết lập | Kỳ vọng |
|---|---|---|
| Đều | Hướng $0,90,180,270$ độ | $D_i=0$ |
| Dồn hướng | Hướng $0,15,30,45$ độ | $D_i=25/36$ |
| Cực trị | Bốn điểm khác nhau trên cùng tia | $D_i=1$ |
| Tuần hoàn | Quay mẫu đều thêm $350^\circ$ | Tập khoảng vẫn là bốn góc $90^\circ$ |
| Bán kính | Nội bộ $(0,0)$, biên $(0,2),(3,0)$ | $r=2$ |
| Sát ngưỡng | Hai tâm tại $(0,0),(3,0)$ và bán kính $1,2$ cấp trực tiếp | Có cạnh. Dịch tâm thứ hai sang $(3.01,0)$ thì mất cạnh |
| Bắc cầu | Tâm $0,2,4,10$ trên trục và mọi bán kính 1 | Hai thành phần $\{0,2,4\},\{10\}$ dù $0$ không nối trực tiếp $4$ |
| Nối qua hai điểm đã có nhãn | Tâm $0,2,4,6$ trên trục, với bán kính lần lượt $1{,}3$, $1{,}1$, $1{,}0$, $1{,}2$ | CDC của nhóm phải trả một thành phần. Vòng lặp gán nhãn trong MATLAB cho hai nhóm $\{0,2\}$ và $\{4,6\}$ |
| Gán và hòa | Nội bộ $(0,0),(4,0)$ mang hai nhãn. Biên ở $(1,0),(2,0)$ | Cả hai điểm biên nhận nhãn của $(0,0)$. Điểm $(2,0)$ được phân theo khóa tọa độ |
| Ratio và hòa | 90 điểm có DCM bằng nhau với ratio $0{,}70$, kiểm riêng bước chia tập | Chọn đúng 63 điểm theo thứ tự tọa độ |
| Hoán vị hàng | Đổi thứ tự hàng trong ca có tọa độ trùng bên dưới rồi áp dụng hoán vị nghịch cho đầu ra | Nhãn và mặt nạ trùng với đầu ra theo thứ tự ban đầu |
| Hai tập rỗng một phía | DCM đều bằng 0, thử ngưỡng $-0.1$ và 0 | Hai lỗi rõ cho trường hợp thiếu nội bộ hoặc biên |
| Mẫu đồng vị trí | Dùng hai hình dấu cộng với tâm $(0,0)$ và $(10,0)$. Mỗi tâm theo sau bởi bốn điểm cách một đơn vị lần lượt sang phải, lên, trái và xuống. Thêm bản sao của $(0,0)$ ở dòng 11. Dùng $k=4$, $\rho=0{,}20$ | Có 10 vị trí, hai tâm là nội bộ và nhận nhãn 1, 2. Kỳ vọng 11 nhãn theo thứ tự $[1,1,1,1,1,2,2,2,2,2,1]$ |
| $k$ sai | Dùng ca trên với $k=1$ hoặc $k=10$ | Báo lỗi cho từng trường hợp, kể cả $k=10$ vì mỗi tâm chỉ có 9 vị trí khác |
| Nhiều chiều | Bốn đỉnh tứ diện đều trên mặt cầu đơn vị | Bốn simplex phẳng có độ đo bằng nhau, $D_i=0$ trong sai số số học |
| Euler | Tam giác đơn, $V=3,F=1,C=1$ | $\widehat b=3$ nếu không loại tam giác |

## Gắn với bốn thực nghiệm đã chốt

- **Notebook 01 (DS1–DS3).** Hình 1 so sánh trực quan DS1–DS3. Bảng S7 xác nhận lần lượt ($k$, ratio) = (30, 0.70), (8, 0.67), (11, 0.92). DS1 có 999 hàng, gồm 949 vị trí xuất hiện một lần và 25 vị trí xuất hiện hai lần. Cả 25 cặp có nhãn thật trùng nhau. Cấu hình của nhóm chọn $\lfloor974\times0{,}70\rfloor=681$ vị trí nội bộ và 293 vị trí biên, rồi trả 999 nhãn. Khi so với mã gốc, căn theo từng hàng để đối chiếu mặt nạ, số thành phần, ACC, NMI và ARI. Ghi cách gộp, cách chia và thứ tự phá hòa trước khi diễn giải sai lệch. [Bảng S7][supp] · [Dữ liệu DS1][ds1]
- **Notebook 03 (Ablation bán kính trên DS2).** Trên cùng DS2 và cùng mặt nạ, thay từng $r_i$ bằng trung vị của vectơ bán kính gốc. Chỉ đổi bước tạo cạnh. Bước gán biên y nguyên về quy tắc nhưng nhãn nguồn có thể đổi. Theo dõi số thành phần, cạnh qua vùng cầu và ACC/NMI/ARI. Có thể thấy tăng gộp hoặc tăng vỡ vì bán kính chung vừa nới một số điểm, vừa siết số khác.
- **Notebook 02 (ORL).** Bảng S3 ghi 400 ảnh, 40 lớp và 2240 chiều đặc trưng. Hình 5d báo ACC, NMI và ARI. Script công khai dùng Gabor 5 thang × 8 hướng, bộ lọc $39\times39$, lấy mẫu bước 15 theo hai trục, chuẩn hóa từng cột min–max, truyền 80 thành phần PCA vào UMAP (2 chiều đầu ra, 8 láng giềng, khoảng cách tối thiểu 0,1), rồi gọi CDC 2D với $k=5$, $\rho=0{,}70$. Chi tiết nguồn ảnh, thứ tự nhãn, 20 seed UMAP và đối chiếu với Hình 5d được ghi trong `data/README.md` và notebook 02. ARI 0,9202 là mức tốt nhất bài báo nêu. [Bài gốc](../paper/s41467-022-33136-9.pdf) · [Bảng S3][supp] · [Script ORL][orl]
- **Notebook 04 (Palmer Penguins).** Áp dụng trực tiếp CDC 2D trên hai đặc trưng mỏ chuẩn hóa z-score. Giữ nhãn loài ngoài $X$ để đánh giá ACC, NMI, ARI và ghi rõ cách chọn cấu hình (mặc định so với lưới $k \times \rho$) khi báo cáo kết quả.

Thiết kế thay bán kính bằng trung vị được đề xuất sau khi đối chiếu phần Results và các thí nghiệm bổ sung về nhiễu, độ nhạy và ước lượng thích nghi.

[supp]: https://media.springernature.com/full/springer-static/esm/art%3A10.1038%2Fs41467-022-33136-9/MediaObjects/41467_2022_33136_MOESM1_ESM.pdf
[ds1]: https://github.com/ZPGuiGroupWhu/ClusteringDirectionCentrality/blob/8569c6ad6b60a74bc471701030301e3619c1a3b3/Toolkit/Synthetic%20Data%20Analysis/SyntheticDatasets/DS1.txt
[matlab]: https://github.com/ZPGuiGroupWhu/ClusteringDirectionCentrality/blob/8569c6ad6b60a74bc471701030301e3619c1a3b3/Toolkit/Synthetic%20Data%20Analysis/CDC.m
[orl]: https://github.com/ZPGuiGroupWhu/ClusteringDirectionCentrality/blob/8569c6ad6b60a74bc471701030301e3619c1a3b3/Toolkit/Face%20Recognition/main.m
