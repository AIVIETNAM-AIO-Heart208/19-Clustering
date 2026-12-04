# CDC — Lý thuyết, nhiều chiều và chọn tham số

## Cực trị và bất biến trong 2D

**Kiểm chứng toán học từ [(1)–(2), trang 10][cdc] và [Supplementary Note 1][supp].** Đặt $a_t=a_{i,t}$, với $a_t\ge0$ và $\sum_t a_t=2\pi$. Khai triển $W_i=\sum_t a_t^2/k-4\pi^2/k^2$. Jensen hoặc tổng bình phương cho cận dưới $0$, đạt đúng khi mọi khoảng bằng $2\pi/k$. Vì $(\sum_t a_t)^2=\sum_t a_t^2+2\sum_{t<s}a_ta_s$, tổng bình phương tối đa $4\pi^2$ đạt khi đúng một khoảng bằng $2\pi$. Vậy $W_i\le4\pi^2(k-1)/k^2$, và chia cho cận này cho (2). Note 1 viết các góc dương nhưng trường hợp đạt cực đại dùng các góc bằng 0. Trên miền góc dương, cận trên chỉ là supremum. Cực đại tương ứng với tất cả hướng trùng nhau, vẫn có thể đến từ những điểm khác nhau trên cùng tia.

| Biến đổi | Kết luận của nhóm | Điều kiện |
|---|---|---|
| Tịnh tiến | Hiệu tọa độ và DCM giữ nguyên | Khoảng cách Euclid, số học chính xác |
| Quay | Góc đổi đồng loạt, chỉ thứ tự vòng có thể dịch | Cùng KNN tại các khoảng cách hòa |
| Co giãn đồng nhất dương | Hướng giữ nguyên. Khoảng cách và bán kính đổi cùng hệ số | Có thể giữ cả phân hoạch nếu giữ cách chia, phá hòa và bỏ tiền xử lý phụ thuộc thang |
| Co giãn khác nhau theo trục | Có thể đổi góc và KNN | Tia $45^\circ$ thành $\arctan(1/2)$ nếu nhân đôi trục ngang |
| Hoán vị dòng | KNN, mặt nạ, đồ thị và nhãn giữ nguyên sau khi ánh xạ về thứ tự gốc | Bản 2D gộp vị trí và phá hòa theo tọa độ. Khóa dựa vào chỉ số hàng hiện tại có thể đổi kết quả |
| Thay KNN | DCM nói chung thay đổi | Có thể giữ nguyên nếu chỉ thay khoảng cách dọc cùng tập tia, giữ bội số |

Bất biến của DCM là tính chất của đại lượng địa phương. Khi phép biến đổi giữ KNN và mặt nạ, tịnh tiến, quay và co giãn đều dương giữ điều kiện cạnh trong số học chính xác. Để giữ phân hoạch cuối, còn phải giữ lựa chọn điểm nội bộ gần nhất khi gán biên. Khi quay $180^\circ$, điểm biên ở $(0,0)$ hòa khoảng cách tới hai điểm trong $(-1,0)$ và $(1,0)$ thuộc hai cụm khác nhau. Khóa tọa độ trước và sau phép quay chọn hai điểm nguồn khác nhau. Ngay cả khi phân hoạch giữ nguyên, thứ tự đánh số thành phần theo tọa độ có thể đổi. So sánh phân hoạch đến phép đổi tên nhãn. Trong float64, phép biến đổi còn có thể làm thay đổi kết quả tại điểm hòa hoặc sát ngưỡng.

**Mẫu đồng vị trí.** Giữ hai bản ghi ở $(1,0)$ làm hai phiếu hướng cho tâm $(0,0)$ với $k=2$ sẽ cho $D_i=1$. Gộp tọa độ để láng giềng thứ hai nằm ở $(0,2)$ cho $D_i=1/4$. Một láng giềng trùng hẳn với tâm tạo vectơ 0 và không có góc xác định. Giữ các dòng, bỏ vectơ 0 nhưng vẫn đếm bội số của các vị trí khác sẽ giữ trọng số do lấy mẫu lặp. Cách gộp cho chính xác một phiếu trên mỗi vị trí và áp dụng ratio trên số vị trí. Thay đổi KNN hoặc điểm cắt có thể đổi mặt nạ, bán kính, cạnh và nhãn cuối. Sau khi mở rộng nhãn về hàng gốc, bội số vẫn ảnh hưởng đến bảng đếm của ACC/NMI và các cặp dùng trong ARI. So sánh các kết quả trên cùng 999 hàng. Tách tác động của gộp tọa độ khỏi tác động của ngưỡng bằng cách kiểm tra từng thay đổi riêng. [Đặc tả CDC](implementation_spec.md)

## Phạm vi của cơ chế biên

**Tác giả:** Hình 6 và trang 10 minh họa biên tạo vùng giới hạn nối trên DS5 và DS7. Discussion trang 9 thừa nhận DCM có thể nhận sai khi mật độ không đều và khi manifold nằm trong chiều lớn.

**Suy luận của nhóm:** Nếu đoạn $[x_i,x_j]$ chứa một điểm biên quan sát $q$, thì $r_i+r_j\le\delta(x_i,q)+\delta(q,x_j)=\delta(x_i,x_j)$. Nếu có ít nhất một bất đẳng thức nghiêm, cạnh bị loại. Nếu cả hai đạt bằng, (4) vẫn cho cạnh. Do đó để tách hai cụm bằng đồ thị, điều kiện đủ là mọi cặp nội bộ khác cụm có $\delta>r_i+r_j$, và để mỗi cụm nguyên vẹn, đồ thị con của nó phải liên thông.

Phản ví dụ **cho quy tắc nối khi nhãn trong/biên đã cho**: hai hình chữ nhật rời nhau tâm $(-0.5,0)$ và $(0.5,0)$, nửa bề rộng $0.4$, nửa chiều cao $1$. Cho tám điểm góc là biên. Mỗi tâm cách biên gần nhất $\sqrt{1.16}$, nên hai tâm cách nhau $1$ vẫn nối được. Mỗi đường bao hình chữ nhật khép kín khi nội suy cạnh, nhưng các điểm góc thưa không chặn được hai đĩa. Ví dụ này cô lập (4), không giả định một cấu hình $k,\tau$ sẽ tạo đúng nhãn trong/biên đã cho. Thiếu biên có thể làm bán kính quá lớn và gộp nhầm. Thêm biên giả có thể thu nhỏ bán kính, bỏ đỉnh trên đường đi và làm vỡ cụm.

## DCM nhiều chiều, đối chiếu (18)–(23)

Tại $x_i$, chiếu $z_{ij}\ne0$ thành $u_{ij}=z_{ij}/\|z_{ij}\|_2\in\mathbb S^{d-1}$. Trong 2D, đo trực tiếp độ dài cung đơn vị bằng góc. Trong 3D, diện tích một tam giác trên mặt cầu đơn vị là góc khối. Trong $d$ chiều, đại lượng tương ứng là độ đo $(d-1)$ chiều trên mặt cầu. Bài sử dụng [Qhull][quickhull] dựng bao lồi của các hướng phân biệt và biểu diễn các mặt bằng $(d-1)$-simplex. Một mặt có $d$ đỉnh độc lập affine. Với mặt không simplicial phải tam giác hóa. Nếu số hướng độc lập không đủ để có hull đầy chiều, bước này suy biến.

Với mặt $s_{i,h}$, lấy một đỉnh làm gốc và đặt từng vectơ cạnh vào hàng của $A_{i,h}$. Ma trận Gram $A_{i,h}A_{i,h}^{\top}$ ghi các tích vô hướng. Căn định thức cho thể tích hình hộp song song $(d-1)$ chiều ở (18), và độ đo **phẳng** của simplex là

$$v_{i,h}=\frac{\sqrt{\det(A_{i,h}A_{i,h}^{\top})}}{(d-1)!}.$$

Mẫu số giai thừa là vế phải (19) và đúng theo công thức simplex. Vế giữa in $\Gamma(d-1)$, tương ứng $(d-2)!$. Dòng cuối Note 6 của [phụ lục][supp] cũng lệch khi đổi từ giai thừa sang hàm gamma. Với mặt $(d-1)$ chiều, mẫu số tương ứng là $\Gamma(d)=(d-1)!$. Chẳng hạn với $d=3$, tam giác phải có diện tích bằng một nửa hình bình hành, không phải toàn bộ hình bình hành.

Theo (20)–(21), với $\bar v_i=f_i^{-1}\sum_h v_{i,h}$,

$$S_d=\frac{2\pi^{d/2}}{\Gamma(d/2)},\qquad
\tilde v_{i,h}=v_{i,h}+\frac{S_d-\sum_{g=1}^{f_i}v_{i,g}}{f_i}.$$

Hiệu chỉnh đồng đều làm tổng $\tilde v$ bằng $S_d$. Phương trình (22) trên [bản PDF, trang 12][cdc] tính phương sai bằng bình phương độ lệch so với $S_d/f_i$. Phương trình (23) chuẩn hóa đại lượng đó.

$$W_i=\frac1{f_i}\sum_h(\tilde v_{i,h}-S_d/f_i)^2,\qquad
D_i=\frac{f_i}{(f_i-1)S_d^2}\sum_h(\tilde v_{i,h}-S_d/f_i)^2.$$

**Kiểm chứng nhóm:** $\tilde v_{i,h}-S_d/f_i=v_{i,h}-\bar v_i$. Bù sai số giữ nguyên phương sai các diện tích phẳng. Cận $[0,1]$ của mẫu (23) suy ra khi $f_i>1$ và mọi $\tilde v_{i,h}\ge0$, bằng cùng lập luận với các khoảng góc. Khi tâm nằm nghiêm ngặt trong hull, chiếu xuyên tâm các mặt phủ mặt cầu theo từng miền; chỗ này cung cấp điều kiện hình học để nói về phân hoạch theo mặt. Trên mỗi mặt phẳng cách tâm $a\in(0,1]$, phép chiếu có hệ số diện tích $a/\|x\|^d$, có thể nhỏ hơn 1 gần các đỉnh. Vì vậy không thể áp dụng một hệ số hiệu chỉnh hình học chung cho từng simplex chỉ từ đơn điệu. Cũng có thể suy ra $\sum v_{i,h}\le S_d$ cho hull lồi nằm trong quả cầu đơn vị bằng tính đơn điệu diện tích biên của vật lồi, nên hiệu chỉnh đều trong phép tính hull chuẩn là không âm. Nếu gốc nằm ngoài hoặc trên hull, ảnh xuyên tâm có thể chồng lấp hoặc không phủ bề mặt. Điểm số đại số vẫn có thể tính khi hull đầy chiều, song diễn giải là phương sai của một phân hoạch mặt cầu mất cơ sở.

Tác giả lập luận thứ tự DCM được bảo toàn giữa góc tổng quát thật và xấp xỉ. Đơn điệu của từng độ đo riêng không suy ra thứ tự của phương sai giữa các tập. Phản ví dụ 3D do nhóm xây dựng dùng ba hướng đơn vị $e_1,e_2,e_3$. Hướng thứ tư lần lượt là chuẩn hóa của $(-1,-1,-1)$ và $(-1,-1,-12)$. Gốc nằm trong cả hai tứ diện vì bốn đỉnh độc lập affine và có tổ hợp tuyến tính bằng 0 với mọi hệ số dương.

Với ba hướng đơn vị $a,b,c$ của một mặt, diện tích phẳng là $\|(b-a)\times(c-a)\|/2$. Góc khối theo [van Oosterom–Strackee][solid-angle] là

$$\Omega(a,b,c)=2\operatorname{atan2}\bigl(|a\cdot(b\times c)|,\;1+a\cdot b+b\cdot c+c\cdot a\bigr).$$

Áp dụng (23) với bốn mặt và $S_3=4\pi$ cho hai loại độ đo.

| Hướng thứ tư trước chuẩn hóa | DCM xấp xỉ theo diện tích phẳng | DCM theo góc khối |
|---|---:|---:|
| $(-1,-1,-1)$ | 0,0005182744 | 0,0277777778 |
| $(-1,-1,-12)$ | 0,0001998812 | 0,0745257386 |

Hai cột đảo thứ tự dù hai tứ diện đều chứa gốc và có cùng số mặt. Kết quả kiểm tra mệnh đề bảo toàn hạng với (19)–(23) của bài báo, dùng mẫu số giai thừa ở vế phải (19). Nhánh nhiều chiều trong MATLAB tổng hợp dùng tọa độ đỉnh mặt trong định thức Gram và lấy phương sai mẫu các giá trị thu được. Với cùng hai tứ diện, biểu thức MATLAB cho khoảng $0{,}044658$ và $0{,}278353$, theo đúng thứ tự của điểm số góc khối trong ví dụ này. Tác động lên nhãn phân cụm cần được đánh giá riêng. [Mã MATLAB đối chứng][matlab]

Khi $d$ tăng, số mặt có thể tăng nhanh và KNN khó phân biệt nếu khoảng cách tập trung. Kiểm tra vectơ bằng 0, hướng lặp, hạng của ma trận và hull sát suy biến. SVD hoặc QR tránh bình phương số điều kiện như khi lập Gram tường minh. PCA tuyến tính có thể bỏ chiều phân biệt, còn UMAP có thể dồn các vùng, thay đổi khoảng cách và góc. Script ORL công khai dùng CDC 2D sau PCA và UMAP. TV2 cần xác minh thiết lập dùng để đối chiếu Hình 5d. [UMAP][umap] · [Cấu hình ORL](implementation_spec.md#gắn-với-bốn-thực-nghiệm-đã-chốt)

## Ước lượng thích nghi

### Dải $k$ thực nghiệm

Phương trình (9), trang 10, đề xuất các đầu mút nguyên như sau.

$$k\in
\begin{cases}
[\lceil n/50\rceil,\lceil n/20\rceil],&100\le n\le1000,\\
[\lceil\log_2(n)+10\rceil,5\lceil\log_2(n)\rceil],&n\ge1000.
\end{cases}$$

Ở $n=1000$ cả hai dải là $[20,50]$. Nhánh sau tăng chậm theo log. Đây là dải ứng viên, không phải tiêu chí chọn duy nhất. Tác giả đối chiếu các $k$ tốt nhất trên 17 dữ liệu tổng hợp và 9 dữ liệu thực, trang 9. Dữ liệu dưới 100, cụm ít điểm, dữ liệu xa miền khảo sát hoặc metric khác cần đánh giá lại. Lưới thí nghiệm tách riêng điểm tốt nhất có dùng nhãn đối chiếu với cấu hình chọn không giám sát.

### Ngưỡng từ TIN

Dựng mạng tam giác bất quy tắc (triangulated irregular network, TIN) bằng Delaunay trong 2D. Với một thành phần được phủ tam giác, biên là đa giác đơn và miền không lỗ, tổng bậc là $2E_T$ theo (10). Đếm cạnh theo mặt cho $3F=2E_T-b$ theo (11), vì cạnh ngoài thuộc một tam giác. Euler với $F$ chỉ đếm tam giác cho $V+F-E_T=1$ theo (12). Khử $E_T$ cho $b=2V-F-2$ theo (13). Cộng qua $C$ thành phần dẫn đến (14)–(15), $\widehat b=2V-F-2C$. Chỉ số tổng ở (14) được diễn giải theo $C$ thành phần, vì $m$ đã dùng cho số điểm nội bộ ở Methods.

Ban đầu $V=n$. Với tam giác $(v_1,v_2,v_3)$, (16)–(17) đánh dấu tam giác xuyên cụm nếu tổng sáu quan hệ có hướng $\sum_{a\ne c}\sigma(v_a,v_c)<3$, trong đó $\sigma(v_a,v_c)=1$ nếu $v_c$ thuộc KNN của $v_a$. KNN không nhất thiết đối xứng. Sau khi trừ số tam giác bị đánh dấu, dùng $F$ ước lượng, đặt $C=1$ nếu chưa biết theo tác giả, rồi lấy $\widehat b$ điểm DCM lớn nhất theo thứ hạng. Tỷ lệ nội bộ mục tiêu là $1-\widehat b/n$. Supplementary Note 2 trả DCM thứ $\widehat b$ làm ngưỡng. Nếu áp đúng phép $D_i>\tau$ của thuật toán 1, khi DCM khác nhau sẽ có $\widehat b-1$ điểm biên. Chọn đúng $\widehat b$ điểm bằng thứ hạng là chế độ đề xuất riêng. Phá hòa, $\widehat b$ vượt miền và không có tam giác là các quyết định cần ghi trong Phase 2.

**Giới hạn:** Một tam giác dài vẫn có thể đạt ít nhất ba quan hệ KNN. Tam giác hợp lệ của cụm thưa cũng có thể bị loại. TIN sau lọc có thể có lỗ, cạnh treo hoặc điểm cô lập. Với $H$ lỗ và biên là các chu trình rời ở mạng phủ tam giác đúng nghĩa, Euler cho $V-E_T+F=C-H$, do đó đếm tất cả biên cho $b=2V-F-2C+2H$. Mô hình đếm của tác giả khi áp dụng lên TIN đã lọc nên được xem là ước lượng. Đặt $C=1$ làm tăng $\widehat b$ thêm $2(C-1)$ so với công thức không lỗ dùng cùng $V,F$ và $C$ thật.

[Phụ lục][supp] cho thấy Hình S11b ghi số điểm biên 105, 357, 126 và 97 trên đồ thị, trong khi chú thích ghi 110, 342, 127 và 87. Các số này cần đối chiếu thêm trước khi dùng làm mốc tái hiện.

Note 7 và Bảng S6 mô tả quét phân tầng lưới 10×10, đổi từng tham số và tổng hợp qua 5 lượt. Với DS8 và bước đổi 0,20, chỉ số độ nhạy của ngưỡng là 0,9813, còn của tỷ lệ là 0,3662. Các con số thuộc cửa sổ khảo sát của bài. Nếu áp dụng lại, cần xử lý ARI âm và trường hợp mẫu số bằng 0. [Phụ lục][supp]

[cdc]: ../paper/s41467-022-33136-9.pdf
[supp]: https://media.springernature.com/full/springer-static/esm/art%3A10.1038%2Fs41467-022-33136-9/MediaObjects/41467_2022_33136_MOESM1_ESM.pdf
[quickhull]: https://cise.ufl.edu/~ungor/courses/fall06/papers/QuickHull.pdf
[umap]: https://joss.theoj.org/papers/10.21105/joss.00861
[solid-angle]: https://pubmed.ncbi.nlm.nih.gov/6832789/
[matlab]: https://github.com/ZPGuiGroupWhu/ClusteringDirectionCentrality/blob/8569c6ad6b60a74bc471701030301e3619c1a3b3/Toolkit/Synthetic%20Data%20Analysis/CDC.m#L55
