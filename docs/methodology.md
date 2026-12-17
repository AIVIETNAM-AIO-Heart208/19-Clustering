# CDC — Phát biểu và phương pháp

Nguồn chính là [Peng và cộng sự, 2022][cdc], Methods trang 9–12. Ký hiệu dưới đây dùng chung cho [phân tích lý thuyết](theoretical_analysis.md), [độ phức tạp](complexity_analysis.md) và [đặc tả triển khai](implementation_spec.md).

## Bài toán

Cho $X=(x_1,\ldots,x_n)$ trong $\mathbb R^d$, $d\ge2$, sau tiền xử lý nếu có. Dữ liệu thô có thể có $D$ chiều, khác với $d$ chiều mà CDC thực sự nhìn thấy. Dùng khoảng cách Euclid $\delta(x,y)=\lVert x-y\rVert_2$ cho giao thức tái hiện. Tìm phân hoạch của các chỉ số mẫu và vector nhãn $y$, không cần cung cấp trước số cụm. Khi lọc nhiễu trước CDC, phân hoạch áp dụng cho các mẫu còn lại. Cách lưu nhãn nhiễu là một quyết định của quy trình thực nghiệm.

Mục tiêu phân cụm tổng quát là gom các mẫu có cấu trúc chung. Hai khó khăn là **mật độ không đồng nhất** (cụm thưa có thể biến mất hoặc vỡ khi dùng cùng một bán kính lân cận) và **kết nối yếu** (chuỗi điểm giữa hai cụm có thể tạo đường nối bắc cầu). CDC dùng hướng láng giềng để nhận diện biên rồi chỉ cho điểm trong tạo cạnh. Mô tả CDC của tác giả xác định nhãn bằng quy tắc hình học và thành phần liên thông. Tác giả không phát biểu một hàm mục tiêu tối ưu toàn cục cho CDC.

## Ký hiệu

| Ký hiệu | Định nghĩa | Miền | Vai trò |
|---|---|---|---|
| $X,N,n,D,d$ | Dữ liệu làm việc, số hàng trước khi gộp, số điểm làm việc, số chiều thô và số chiều làm việc | $X\in\mathbb R^{n\times d}$, $n\le N$, $D,d$ nguyên dương | Biểu diễn và chi phí |
| $\delta,k,N_i$ | Khoảng cách, số láng giềng, tập chỉ số láng giềng của $i$ | $\delta\ge0$, $2\le k<n$, $N_i\subseteq[n]\setminus\{i\}$ | Lân cận địa phương |
| $z_{ij},u_{ij}$ | Hiệu tọa độ $x_j-x_i$ và hướng đơn vị | $\mathbb R^d,\mathbb S^{d-1}$ | Biểu diễn hướng |
| $\theta_{i,t},a_{i,t}$ | Góc đã sắp và khoảng góc tuần hoàn | $[0,2\pi),[0,2\pi]$ | DCM 2D |
| $W_i,D_i$ | Phương sai thô và DCM chuẩn hóa | $W_i\ge0$, $D_i\in[0,1]$ trong 2D | Xếp hạng mức lệch hướng |
| $\tau,\rho$ | Ngưỡng DCM và tỷ lệ nội bộ mục tiêu | $\tau$ hữu hạn, $0<\rho<1$ | Phân chia nội bộ/biên |
| $I,B,m,b$ | Tập chỉ số nội bộ, tập biên, kích thước tương ứng | $I,B\subseteq[n]$, $m+b=n$ | Hai tập đầu vào cho kết nối |
| $r_i,G,E_G,e$ | Bán kính, đồ thị nội bộ, tập cạnh, số cạnh | $i\in I$, $r_i\ge0$, $e=\lvert E_G\rvert$ | Thành phần liên thông |
| $C_\ell,L,y$ | Thành phần nội bộ thứ $\ell$, số thành phần, nhãn cuối | $1\le\ell\le L\le m$, $y\in[L]^n$ | Phân hoạch |
| $V,E_T,F,C,H$ | Số đỉnh, cạnh, mặt tam giác, thành phần và lỗ của TIN | Các số nguyên không âm | Ước lượng ngưỡng trong 2D |
| $\widehat b,\sigma$ | Số điểm biên ước lượng và chỉ báo láng giềng có hướng | $\widehat b$ nguyên, $\sigma\in\{0,1\}$ | Xếp hạng DCM để chọn ngưỡng |
| $f_i,s_{i,h},A_{i,h}$ | Số mặt simplex, simplex thứ $h$, ma trận các vectơ cạnh | $1\le h\le f_i$, $A_{i,h}\in\mathbb R^{(d-1)\times d}$ | Hình học nhiều chiều |
| $v_{i,h},S_d,\tilde v_{i,h}$ | Độ đo simplex phẳng, diện tích mặt cầu đơn vị, giá trị sau hiệu chỉnh | $v_{i,h}\ge0$, $S_d>0$, $\tilde v_{i,h}\in\mathbb R$ | DCM nhiều chiều |
| $T_1,T_2,T_3,h_i$ | Chi phí chia điểm, nối điểm, gán biên và dựng hull tại $i$ | Thời gian | Phân tích triển khai |

Trong bài, $d$ vừa chỉ khoảng cách vừa chỉ số chiều, $B$ chỉ số lượng biên trong (11)–(15), $E$ là số cạnh TIN, $p_i,q_j$ lần lượt là tọa độ điểm trong/biên. Ở đây dùng $\delta$, $b$, $E_T$ và $x_i,x_j$ với chỉ số thuộc $I,B$. $\tau=T_{\rm DCM}$, $\rho=\mathrm{ratio}$, $a_{i,t}=\alpha_t$, $S_d=S$ và $f_i=f$ tại mẫu $i$. Ký hiệu $C$ dành cho TIN, $L$ dành cho nhãn CDC.

## Pipeline

[Mở Hình 1 — Pipeline CDC](../report/figures/cdc_pipeline.pdf)

**Hình 1.** Pipeline CDC. Các bước tiền xử lý và ước lượng tham số có thể bật theo giao thức. Nhánh nhiều chiều thay cách đo hướng, sau đó dùng chung đồ thị nội bộ.

| Bước | Đầu vào | Phép tính | Đầu ra | Mục đích |
|---|---|---|---|---|
| Tiền xử lý tùy chọn | Dữ liệu thô | Đặc trưng, chuẩn hóa, PCA/UMAP hoặc lọc nhiễu | $X$ | Tạo hình học phù hợp với miền dữ liệu |
| Tìm KNN | $X,k,\delta$ | Chọn $k$ chỉ số gần nhất, bỏ tâm | $N_i$ | Xác định vùng địa phương |
| Biểu diễn hướng | $X,N_i$ | Hiệu tọa độ, góc 2D hoặc chuẩn hóa lên mặt cầu | $\theta$ hoặc $u$ | Mô tả mức bao quanh |
| DCM | Góc hoặc mặt simplex | Phương sai chuẩn hóa | $D_i$ | Đo khoảng trống theo hướng |
| Tách điểm | $D_i,\tau$ hoặc $\rho$ | Ngưỡng trực tiếp hoặc thống kê thứ tự | $I,B$ | Chọn điểm được tạo cạnh |
| Bán kính | $I,B,\delta$ | Tìm biên gần nhất | $r_i$ | Điều chỉnh tầm nối cho từng điểm |
| Nối nội bộ | $I,r,\delta$ | So khoảng cách với tổng bán kính | $G$ | Tạo kết nối hình học |
| Thành phần | $G$ | Duyệt hoặc hợp nhất tập rời | $C_\ell$ | Xác định cụm nội bộ |
| Gán biên | $B,I,C_\ell$ | Tìm điểm nội bộ gần nhất và kế thừa nhãn | $y$ | Hoàn thiện phân hoạch |

UMAP/PCA thay đổi không gian làm việc, có thể làm thay đổi thứ tự KNN. Tác giả cũng thử tiền lọc IDM (nghịch đảo tổng khoảng cách KNN), RKNN (số lần được chọn làm láng giềng) và LOF (bất thường theo mật độ tương đối) trên DS10–DS13, Results trang 7. Lọc sai có thể xóa biên thưa hoặc gỡ cầu thật. Hai lựa chọn thích nghi ở [phân tích lý thuyết](theoretical_analysis.md) cấp $k$ hoặc $\tau$ cho pipeline khi được bật.

## Các bước cốt lõi

### KNN và DCM 2D

Với bản 2D của nhóm, gộp các hàng đồng vị trí và lưu ánh xạ về hàng gốc trước khi tìm KNN. Trong các công thức bên dưới, $n$ đếm vị trí phân biệt sau khi gộp. Nhãn của mỗi vị trí được trả về cho tất cả hàng gốc tương ứng. [Đặc tả triển khai](implementation_spec.md)

Phương trình (1)–(2) và giả mã Note 2 mô tả hướng từ điểm tâm đến $k$ láng giềng. Chúng để ngỏ cách xử lý mẫu trùng, vectơ 0 và phá hòa khoảng cách. Công thức DCM chấp nhận khoảng góc 0 khi hai hướng hợp lệ trùng nhau. Mã MATLAB tổng hợp loại hàng đồng vị trí trước KNN, dùng thứ tự xuất hiện đầu tiên và mở rộng nhãn về tất cả hàng. Bản cài nhóm sắp vị trí theo tọa độ để xác định thứ tự khi hòa. [Note 2][supp] · [Mã MATLAB đối chứng][matlab]

Sắp các chỉ số $j\ne i$ theo $\delta(x_i,x_j)$ và lấy $k$ chỉ số đầu. KNN giữ số quan sát để đo hướng, trong khi lân cận bán kính cố định giữ thang khoảng cách. Vùng lấy mẫu của KNN vì vậy tự rộng ra trong cụm thưa. Nó cũng dễ chạm sang cụm khác, nhất là khi $k$ lớn hoặc vùng đặc trưng méo. $k$ quá nhỏ làm khoảng góc biến động theo vài quan sát. Đơn vị đặc trưng, số chiều và chuẩn hóa ảnh hưởng trực tiếp đến láng giềng, DCM và đồ thị sau đó.

Tính $z_{ij}=x_j-x_i$, lấy $\theta=\operatorname{atan2}(z_{ij,2},z_{ij,1})\bmod 2\pi$ rồi sắp tăng. Với $t<k$, $a_{i,t}=\theta_{i,t+1}-\theta_{i,t}$. Khoảng góc cuối là $a_{i,k}=2\pi+\theta_{i,1}-\theta_{i,k}$. Tổng bằng $2\pi$, trung bình $2\pi/k$. DCM trong (1) và (2) của bài là

$$W_i=\frac1k\sum_{t=1}^k(a_{i,t}-2\pi/k)^2,\qquad
D_i=\frac{k}{4(k-1)\pi^2}\sum_{t=1}^k(a_{i,t}-2\pi/k)^2.$$

Hướng tỏa đều cho $D_i$ thấp. Điểm gần biên thường có một khoảng góc trống, cho $D_i$ cao hơn. Một điểm nằm trên manifold mỏng có thể mang tín hiệu tương tự ngay giữa cụm. Trật tự sai của $D_i$ chuyển thẳng thành sai phân loại biên khi đặt ngưỡng. Xem chứng minh cận ở [lý thuyết](theoretical_analysis.md).

**Ví dụ tự xây dựng.** Với $k=4$, hướng $(0,\pi/2,\pi,3\pi/2)$ cho bốn khoảng $\pi/2$. Tổng bình phương sai lệch bằng $0$, do đó $W_i=D_i=0$. Hướng $(0,\pi/12,\pi/6,\pi/4)$ cho các khoảng $(\pi/12,\pi/12,\pi/12,7\pi/4)$. Lấy mỗi khoảng trừ $\pi/2$ được ba lần $-5\pi/12$ và một lần $5\pi/4$. Tổng bình phương là $25\pi^2/12$, nên $W_i=25\pi^2/48$ và $D_i=25/36$. Hai cấu hình được tự vẽ ở Hình 2.

[Mở Hình 2 — Hai cấu hình DCM](../report/figures/dcm_geometry.pdf)

**Hình 2.** Bốn hướng đều và bốn hướng nằm trong cung $45^\circ$. Các tia minh họa hướng, chiều dài tia chỉ để quan sát.

### Chia điểm trong và điểm biên

Theo Methods trang 10, DCM thấp thường ứng với điểm trong. $\rho$ là tỷ lệ **điểm trong** mục tiêu. Khi giảm $\rho$, nhóm dự kiến chọn thêm điểm biên, thu nhỏ nhiều bán kính và thường làm khó việc nối các cụm gần nhau. Dùng $\rho$ dễ diễn giải hơn ngưỡng tuyệt đối vì nó dựa trên phân bố xếp hạng của từng bộ dữ liệu. Tác giả gợi ý 70–99% và báo cáo $\rho$ ít nhạy hơn ngưỡng DCM trực tiếp trong khảo sát ở trang 8.

Thuật toán 1 của Note 2 nhận $\tau$ và dùng $I=\{i:D_i\le\tau\}$, $B=[n]\setminus I$. Chế độ tỷ lệ của nhóm chọn đúng $m=\lfloor n\rho\rfloor$ DCM thấp nhất, dùng tọa độ làm khóa phụ. Một ngưỡng số duy nhất có thể tạo số nội bộ khác khi có DCM hòa tại điểm cắt. MATLAB tổng hợp sử dụng hạng $\lceil n\rho\rceil$ theo thứ tự tăng với điều kiện nội bộ $D_i<\tau$. Gán nhầm biên thật vào $I$ có thể vừa bỏ một vật cản bán kính vừa tạo thêm đỉnh bắc cầu. Gán nhầm điểm trong sang $B$ có thể làm mất đường đi và sinh nhãn vỡ cụm. [Note 2][supp] · [Đối chiếu các cách chia](implementation_spec.md#đối-chiếu-tỷ-lệ-và-ngưỡng)

### Bán kính và thành phần liên thông

Với $i\in I$, bán kính theo (3) là $r_i=\min_{j\in B}\delta(x_i,x_j)$. Quả cầu mở tâm $x_i$ bán kính $r_i$ không chứa mẫu biên. Trong cùng cụm, điểm ở sâu có thể nối xa hơn điểm sát biên. Bán kính phản ánh khoảng cách đến **biên quan sát được**. Lấy mẫu thưa hoặc bỏ sót biên có thể làm $r_i$ lớn hơn mức hợp lý, còn nhận nhầm biên có thể thu nhỏ nó. Ablation ở notebook 03 giữ cố định cách phát hiện biên và thay $r_i$ bằng một bán kính chung để cô lập ảnh hưởng của bước này.

[Mở Hình 3 — Bán kính đến biên gần nhất](../report/figures/reachable_distance.pdf)

**Hình 3.** Ví dụ tự vẽ với hai bán kính khác nhau. Hai đĩa kín chạm nhau khi khoảng cách hai tâm bằng tổng bán kính.

Đồ thị vô hướng $G=(I,E_G)$ có cạnh $\{i,j\}$ nếu $i\ne j$ và $\delta(x_i,x_j)\le r_i+r_j$ theo (4). Trong Euclid, điều kiện tương đương hai quả cầu **kín** giao nhau. Cụm nội bộ là thành phần liên thông. Nếu $i$ nối $h$ và $h$ nối $j$, cả ba cùng cụm dù $i,j$ không thỏa (4). Một cạnh xuyên cụm đủ để hợp nhất hai thành phần. Điều kiện hình học ở [phân tích lý thuyết](theoretical_analysis.md) cho biết mức độ ràng buộc thực sự của mẫu biên.

### Gán biên

Với $q\in B$, lấy $j^\star\in\arg\min_{j\in I}\delta(x_q,x_j)$ và đặt $y_q=y_{j^\star}$. Việc gán diễn ra sau khi chốt các thành phần nên điểm biên không thể nối hai cụm. Một điểm ở vùng chồng lấn vẫn phải nhận một nhãn, dù khoảng cách về hai phía gần bằng nhau. Khi khoảng cách hòa, bản cài đặt dùng quy tắc phá hòa xác định theo thứ tự từ điển tọa độ. Bước này giả định có ít nhất một điểm nội bộ.

## Giả mã tự viết

    CDC(X, k, một trong {tau, rho}, lựa chọn DCM)
      kiểm tra dữ liệu hữu hạn và kích thước
      nếu bật tiền xử lý thì nhận X từ quy trình đã xác định
      nếu d = 2, gộp hàng đồng vị trí và lưu ánh xạ về hàng gốc
      nếu bật ước lượng k thì chọn k trong dải hợp lệ
      kiểm tra tham số trên tập điểm làm việc
      với từng chỉ số i
        tìm k láng giềng khác i
        tính D_i từ khoảng góc tuần hoàn nếu d = 2
        tính D_i từ các mặt simplex nếu d >= 3
      nếu bật TIN thì ước lượng b và chọn ngưỡng từ thứ hạng DCM
      chia I, B bằng chế độ đã chọn, kiểm tra cả hai tập khác rỗng
      với i thuộc I, lấy r_i là khoảng cách đến biên gần nhất
      tạo đồ thị với các đỉnh I, kể cả đỉnh cô lập
      xét từng cặp i < j trong I
        nối i và j khi khoảng cách không vượt quá r_i + r_j
      gán nhãn từng thành phần liên thông của đồ thị
      với q thuộc B, sao nhãn từ điểm nội bộ gần nhất
      nếu đã gộp, ánh xạ nhãn và chi tiết theo từng hàng gốc
      trả vector nhãn cùng thông tin chẩn đoán nếu được yêu cầu

Giả mã của nhóm lấy các thành phần liên thông của đồ thị chứa mọi cạnh thỏa (4). Thuật toán 1 trong Note 2 và bản MATLAB tổng hợp chỉ mở rộng điểm nội bộ chưa có nhãn. Ví dụ, cho các điểm nội bộ $0,2,4,6$ trên một trục với bán kính lần lượt $1{,}3$, $1{,}1$, $1{,}0$, $1{,}2$. Đồ thị theo (4) có đường đi $0$–$2$–$4$–$6$. MATLAB duyệt theo bán kính giảm dần, nên 0 gán nhãn cho 2 và 6 gán nhãn cho 4. Cả 2 và 4 đã có nhãn khi đến lượt, nên vòng lặp bỏ qua cạnh nối hai nhóm. Với mặt nạ và bán kính đã cho, đồ thị có một thành phần còn vòng lặp gán hai nhãn. Bán kính phân biệt giúp cố định thứ tự duyệt trong ví dụ. [Note 2][supp] · [Mã MATLAB đối chứng][matlab]

Phép so sánh này kiểm tra riêng bước nối. Xem quy ước đối chiếu mặt nạ, bán kính và phân hoạch khi tái hiện DS1–DS3. [Đặc tả triển khai](implementation_spec.md#đối-chiếu-bước-nối)

[cdc]: ../paper/s41467-022-33136-9.pdf
[supp]: https://media.springernature.com/full/springer-static/esm/art%3A10.1038%2Fs41467-022-33136-9/MediaObjects/41467_2022_33136_MOESM1_ESM.pdf
[matlab]: https://github.com/ZPGuiGroupWhu/ClusteringDirectionCentrality/blob/8569c6ad6b60a74bc471701030301e3619c1a3b3/Toolkit/Synthetic%20Data%20Analysis/CDC.m
