# Bàn giao kỹ thuật CDC cho Phase 2

## Giao diện CDC 2D đã chốt cho TV1

    cdc(X, *, k, ratio=None, threshold=None, return_details=False) -> labels hoặc (labels, details)

$X$ của bản đầu là ma trận tọa độ số thực hữu hạn $N\times 2$. Lõi dùng khoảng cách Euclid trên $n$ vị trí phân biệt. Chọn đúng một trong tỷ lệ nội bộ hoặc ngưỡng. Nhãn, DCM và mặt nạ trong/biên được ánh xạ về $N$ hàng theo thứ tự đầu vào. Bán kính theo thứ tự các hàng nội bộ trong đầu vào gốc, kể cả những hàng cùng vị trí. Số thành phần và cạnh, nếu cần thu, được tính trên đồ thị các vị trí nội bộ.

| Công đoạn | Trách nhiệm và giao tiếp |
|---|---|
| TV1 · CDC | Module cốt lõi chia các bước KNN, DCM, phân vai, bán kính, kết nối, thành phần và gán biên. Giữ bước nối có thể nhận dãy bán kính để notebook 03 gọi biến thể |
| TV2 · Dữ liệu | Bàn giao $X$, nhãn thật, ID hàng, phép biến đổi, số chiều, seed và quy trình xử lý dữ liệu thiếu. Với ORL ghi đặc trưng Gabor, cấu hình embedding nếu có và nguồn thiết lập |
| TV2 · Độ đo | Nhận nhãn thật và nhãn dự đoán cùng thứ tự hàng. Kiểm thao tác Hungarian cho số cụm khác số lớp, quy ước NMI và nhãn nhiễu nếu baseline có |
| Tham số tùy chọn | Ước lượng $k$ và TIN cấp đầu vào cho lõi. Tiền lọc nhiễu, PCA và UMAP nằm trước lõi. DCM nhiều chiều chỉ cần cài theo giao thức đã xác nhận |

## Quy ước triển khai CDC 2D

- **Đầu vào và điểm đồng vị trí.** Chuyển tọa độ sang float64 và kiểm số hữu hạn, hai cột. Gộp các hàng có cả hai tọa độ bằng nhau thành một vị trí, sắp các vị trí theo thứ tự từ điển và lưu ánh xạ từ từng hàng gốc sang vị trí tương ứng. Đây là quy ước của nhóm cho bản CDC 2D. Chỉ dùng tọa độ khi gộp, giữ nhãn thật cho bước đánh giá. Nhân bản nhãn từ mỗi vị trí cho tất cả hàng gốc thuộc vị trí đó.
- **KNN.** Dùng $k$ vị trí khác vị trí tâm, mỗi vị trí chỉ tính một lần. Kiểm $k$ nguyên và $2\le k<n$ sau khi gộp. Nếu thiếu vị trí láng giềng, báo lỗi kèm $k$ và $n$. Các hiệu tọa độ dùng để tính góc đều khác vectơ 0. Hai láng giềng ở hai vị trí khác nhau trên cùng tia vẫn cho hai hướng bằng nhau và khoảng góc bằng 0.
- **Chế độ ratio.** Với $0<\rho<1$, chọn đúng $m=\lfloor n\rho\rfloor$ vị trí đầu khi sắp theo DCM tăng dần. Lấy phần nguyên theo giá trị thập phân của tỷ lệ cấu hình, chẳng hạn $90\times0{,}70$ cho 63 vị trí. Số hàng gốc mang vai trò nội bộ sau khi ánh xạ phụ thuộc vào số bản ghi tại mỗi vị trí đã chọn.
- **Chế độ threshold.** Với ngưỡng hữu hạn $\tau$, chọn nội bộ khi $D_i\le\tau$ và chọn biên khi $D_i>\tau$ theo Note 2. Cả hai chế độ đều báo lỗi nếu tập nội bộ hoặc tập biên rỗng.
- **Phá hòa.** Dùng cặp tọa độ theo thứ tự từ điển làm khóa phụ khi chọn KNN, cắt theo ratio và gán biên. Mỗi khóa đại diện cho đúng một vị trí sau khi gộp. Sắp thành phần theo tọa độ nhỏ nhất của vị trí nội bộ thuộc thành phần rồi đánh số từ 1. CDC tự xây lại ánh xạ khi đổi thứ tự hàng. Khi kiểm thử bằng hoán vị, dùng hoán vị nghịch hoặc số dòng trong file nguồn đi kèm từng bản ghi để đối chiếu nhãn. ID hàng chỉ phục vụ đối chiếu và đánh giá.
- **Cạnh.** Xét cạnh khi $\delta(x_i,x_j)\le r_i+r_j$, kể cả trường hợp bằng nhau. Bản đầu dùng phép so sánh float64 trực tiếp. Mốc kiểm chứng là duyệt mọi cặp nội bộ trên dữ liệu nhỏ, sau đó xác định thành phần liên thông bằng Union-Find.
- **Phạm vi cấu hình.** Dùng $k$ và ratio từ Bảng S7 cho DS1–DS3. Ước lượng thích nghi bằng TIN và nhánh hull nhiều chiều sẽ được đặc tả riêng khi cần. Nếu bật TIN sau này, ghi rõ dùng ngưỡng như phụ lục hay chọn đúng số điểm biên theo thứ hạng. Khóa phiên bản thư viện và seed cho các bước ngẫu nhiên.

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
| Gán và hòa | Nội bộ $(0,0),(4,0)$ mang hai nhãn. Biên ở $(1,0),(2,0)$ | Cả hai điểm biên nhận nhãn của $(0,0)$. Điểm $(2,0)$ được phân theo khóa tọa độ |
| Ratio và hòa | 90 điểm có DCM bằng nhau với ratio $0{,}70$, kiểm riêng bước chia tập | Chọn đúng 63 điểm theo thứ tự tọa độ |
| Hoán vị hàng | Đổi thứ tự hàng trong ca có tọa độ trùng bên dưới rồi áp dụng hoán vị nghịch cho đầu ra | Nhãn và mặt nạ trùng với đầu ra theo thứ tự ban đầu |
| Hai tập rỗng một phía | DCM đều bằng 0, thử ngưỡng $-0.1$ và 0 | Hai lỗi rõ cho trường hợp thiếu nội bộ hoặc biên |
| Mẫu đồng vị trí | Dùng hai hình dấu cộng với tâm $(0,0)$ và $(10,0)$. Mỗi tâm theo sau bởi bốn điểm cách một đơn vị lần lượt sang phải, lên, trái và xuống. Thêm bản sao của $(0,0)$ ở dòng 11. Dùng $k=4$, $\rho=0{,}20$ | Có 10 vị trí, hai tâm là nội bộ và nhận nhãn 1, 2. Kỳ vọng 11 nhãn theo thứ tự $[1,1,1,1,1,2,2,2,2,2,1]$ |
| $k$ sai | Dùng ca trên với $k=1$ hoặc $k=10$ | Báo lỗi cho từng trường hợp, kể cả $k=10$ vì mỗi tâm chỉ có 9 vị trí khác |
| Nhiều chiều | Bốn đỉnh tứ diện đều trên mặt cầu đơn vị | Bốn simplex phẳng có độ đo bằng nhau, $D_i=0$ trong sai số số học |
| Euler | Tam giác đơn, $V=3,F=1,C=1$ | $\widehat b=3$ nếu không loại tam giác |

## Gắn với bốn thực nghiệm đã chốt

- **Notebook 01, TV1.** Hình 1 so sánh trực quan DS1–DS3. Bảng S7 xác nhận lần lượt ($k$, ratio) = (30, 0.70), (8, 0.67), (11, 0.92). DS1 có 999 hàng và 974 vị trí phân biệt. Cấu hình của nhóm chọn $\lfloor974\times0{,}70\rfloor=681$ vị trí nội bộ và 293 vị trí biên, rồi trả 999 nhãn để đánh giá theo từng hàng gốc. Ghi quy ước gộp khi phân tích sai lệch so với tham chiếu. [Bảng S7][supp] · [Dữ liệu DS1][ds1]
- **Notebook 03, TV1.** Trên cùng DS2 và cùng mặt nạ, thay từng $r_i$ bằng trung vị của vector bán kính gốc. Chỉ đổi bước tạo cạnh. Bước gán biên y nguyên về quy tắc nhưng nhãn nguồn có thể đổi. Theo dõi số thành phần, cạnh qua vùng cầu và ACC/NMI/ARI. Có thể thấy tăng gộp hoặc tăng vỡ vì bán kính chung vừa nới một số điểm, vừa siết số khác.
- **Notebook 02, ORL.** [Bài gốc, trang 7–8](../paper/s41467-022-33136-9.pdf) mô tả trích đặc trưng Gabor và báo cáo ACC, NMI, ARI ở Hình 5d. [Bảng S3 trong phụ lục][supp] ghi 400 ảnh, 40 lớp và 2240 chiều. **Chờ TV2 xác minh** cách trích Gabor, phép giảm chiều nếu có, số chiều thực sự đưa vào CDC, $k$, tỷ lệ hoặc ngưỡng và cách chọn kết quả đối chứng. Các thông tin đã có chưa đủ để chọn nhánh góc hay hull cho ORL.
- **Notebook 04, Palmer Penguins.** Bàn giao giao diện CDC 2D và quy tắc đối chiếu nhãn. Giữ nhãn loài ngoài $X$ và ghi rõ cách chọn cấu hình khi báo cáo kết quả.

Thiết kế thay bán kính bằng trung vị được đề xuất sau khi đối chiếu phần Results và các thí nghiệm bổ sung về nhiễu, độ nhạy và ước lượng thích nghi.

[supp]: https://media.springernature.com/full/springer-static/esm/art%3A10.1038%2Fs41467-022-33136-9/MediaObjects/41467_2022_33136_MOESM1_ESM.pdf
[ds1]: https://github.com/ZPGuiGroupWhu/ClusteringDirectionCentrality/blob/8569c6ad6b60a74bc471701030301e3619c1a3b3/Toolkit/Synthetic%20Data%20Analysis/SyntheticDatasets/DS1.txt
