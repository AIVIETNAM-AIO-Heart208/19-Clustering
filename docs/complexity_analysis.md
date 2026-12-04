# Độ phức tạp của CDC

Dùng ký hiệu trong [phương pháp](methodology.md). Các biểu thức dưới đây đếm phép toán Euclid $O(d)$, trừ phần riêng cho hình học mặt cầu.

## Phân tích tác giả và mô hình triển khai

[Bài gốc, trang 10][cdc], (5) tách $T_{\rm CDC}=T_1+T_2+T_3$. Phương trình (6) dùng quét lặp để chọn $k$ láng giềng, cho $O(kn^2)$ trong 2D. Công thức gộp $nk$ cho DCM, trong khi nếu cần sắp góc riêng thì triển khai so sánh cần $O(nk\log k)$. Phương trình (7) cho $T_2=O(mb+m^2)=O(mn)$ trong 2D, còn (8) cho $T_3=O(mb+b)$. Bài mô tả xấp xỉ $O(n^2)$ và nhắc đến $O(n\log n)$ khi dùng chỉ mục. Với $\rho$ tác giả gợi ý, $m$ có thể tỷ lệ lớn với $n$, nên tăng tốc KNN không loại bỏ vòng lặp $\binom m2$.

| Giai đoạn | Thời gian triển khai trực tiếp | Bộ nhớ phụ và lựa chọn |
|---|---|---|
| KNN | $O(n^2d+n^2\log n)$ nếu sắp toàn bộ từng hàng. Heap kích thước $k$ cho $O(n^2(d+\log k))$ | $O(nk+n)$ nếu xử lý từng hàng. Ma trận đầy đủ tốn $O(n^2)$ |
| DCM 2D | $O(nk\log k)$ cho sắp hướng | $O(k+n)$ khi xử lý từng điểm, cộng bảng KNN nếu giữ |
| DCM $d\ge3$ | $O(nkd+\sum_i (h_i+f_i d^3))$ khi chuẩn hóa và xử lý từng mặt bằng đại số tuyến tính dày | Khi xử lý lần lượt từng điểm $i$, lưu hướng tốn $O(kd)$, danh sách $f_i$ mặt với $d$ chỉ số mỗi mặt tốn $O(f_i d)$, và ma trận cho một mặt tốn $O(d^2)$. Cộng vùng làm việc của Qhull |
| Chọn biên | $O(n)$ với ngưỡng, $O(n\log n)$ với sắp thứ hạng | $O(n)$ cho chỉ số hoặc mặt nạ |
| Bán kính | $O(mbd)$ khi quét, có thể dùng cây chứa $B$ | $O(m)$ cho bán kính. Kết hợp một lượt quét cho bán kính và gán biên cần thêm $O(b)$ bộ nhớ |
| Kiểm tra cạnh | $O(m^2d)$ khi xét mọi cặp | $O(m+e)$ nếu lưu danh sách cạnh. Có thể hợp nhất ngay khi tìm thấy cạnh |
| Thành phần | DFS/BFS $O(m+e)$, hoặc Union-Find $O(m+e\alpha(m))$ theo tổng chi phí khấu hao | DFS/BFS cần đồ thị đã lưu. Union-Find tốn $O(m)$ và bỏ lưu cạnh nếu chỉ cần nhãn |
| Gán biên | $O(bmd+b)$, hoặc $O(b)$ sau bước quét kết hợp đã lưu láng giềng nội bộ | $O(n)$ cho nhãn |
| TIN tùy chọn | $O(n\log n)$ cho Delaunay 2D chuẩn. Kiểm tra sáu quan hệ mỗi tam giác có tổng kỳ vọng $O(n)$ nếu tra hash KNN | $O(n+nk)$. Nếu tra bằng duyệt tuyến tính danh sách KNN, thêm $O(nk)$ thời gian |

Cộng bộ nhớ đầu vào $O(nd)$ và không gian của tiền xử lý khi đo toàn pipeline. Với cây k-d cân bằng, số chiều thấp và truy vấn có thể tỉa nhánh hiệu quả, dùng mô hình $O(n\log n+n k)$ cho build và KNN theo hành vi thuận lợi. Một truy vấn suy biến vẫn có thể duyệt tuyến tính. Tăng tốc tìm biên gần nhất và gán biên cũng không tự động tăng tốc bước nối.

Trong bản 2D của nhóm, $n$ đếm số vị trí phân biệt. Gộp $N$ hàng bằng sắp xếp theo tọa độ và lưu ánh xạ ngược cần $O(N\log N)$ thời gian, $O(N)$ bộ nhớ phụ. Mở rộng nhãn về $N$ hàng cần thêm $O(N)$ thời gian. Các cận của lõi trong bảng tính sau bước gộp.

Trong 2D, nếu giữ bảng KNN, tính khoảng cách theo từng lượt và lưu danh sách cạnh, bộ nhớ phụ là $O(nk+n+e)$. Nếu chỉ trả nhãn và hợp nhất từng cạnh ngay khi phát hiện, bỏ hạng $e$. Nếu lưu toàn bộ ma trận khoảng cách, cộng $O(n^2)$. Với nhánh nhiều chiều xử lý tuần tự, gọi $M_i$ là bộ nhớ làm việc nội bộ của Qhull tại điểm $i$. Một cận trên cho bộ nhớ phụ là $O(nk+n+e+\max_i(kd+f_i d+d^2+M_i))$ khi vẫn giữ bảng KNN và có xuất danh sách cạnh. Khoản cực đại áp dụng khi giải phóng dữ liệu hull của mỗi điểm trước khi xử lý điểm tiếp theo.

Đồ thị có thể có $\Theta(m^2)$ cạnh. Chẳng hạn đặt $m$ điểm trong gần nhau và mọi điểm biên đủ xa để tổng bán kính vượt mọi khoảng cách nội bộ. Nếu xuất toàn bộ cạnh thì riêng đầu ra đã bậc hai. Có thể tìm ứng viên bằng chỉ mục: mỗi cạnh phải nằm trong truy vấn bán kính $r_i+\max_j r_j$ quanh $x_i$, rồi lọc theo (4). Cải thiện chỉ xảy ra khi truy vấn trả ít ứng viên và cây tỉa tốt. Một bán kính cực đại lớn có thể làm chiến lược này trở lại bậc hai. Union-Find giảm bộ nhớ ngay cả khi thời gian xét cặp không giảm.

Trong $d$ chiều cố định ở vị trí tổng quát, số facet của hull của $k$ điểm có thể tăng đến bậc $k^{\lfloor d/2\rfloor}$, xem [Quickhull][quickhull] và phân tích theo kích thước đầu ra. Chi phí Qhull phụ thuộc số chiều, cấu hình và độ suy biến. Mô hình giữ $h_i$ riêng để tránh gán một cận chạy phổ quát từ số facet.

## So sánh baseline

| Phương pháp | Thời gian | Bộ nhớ phụ | Giả định | Nút thắt |
|---|---|---|---|---|
| [CDC][cdc] | Xem bảng trên. Thường bậc hai khi xét toàn bộ cặp nội bộ | 2D: $O(nk+n+e)$ khi giữ bảng KNN, quét khoảng cách theo lượt và lưu cạnh. Nhiều chiều cộng bộ nhớ hull theo mô hình trên | Bộ nhớ phụ, chưa tính dữ liệu đầu vào và tiền xử lý | KNN, đồ thị, hull khi tăng chiều |
| [Lloyd K-means][lloyd] | $O(tnLd)$ cho $L$ tâm, $t$ vòng trong một lần khởi tạo | $O(n+Ld)$ khi quét tâm, $O(nL)$ nếu lưu khoảng cách | Lloyd chuẩn, số cụm cấp trước | Gán mẫu về tâm gần nhất |
| [DBSCAN][dbscan] | Trung bình $O(n\log n)$ trong mô hình truy vấn không gian thuận lợi của bài gốc. Quét trực tiếp $O(n^2d)$ | $O(n)$ cho nhãn/hàng mở rộng khi truy vấn theo lượt, cộng chỉ mục. Lưu tất cả lân cận có thể tốn $O(n^2)$ | Dữ liệu có thể lập chỉ mục, số láng giềng nhỏ cho mô hình thuận lợi | Truy vấn bán kính và mở rộng |
| [CDP][cdp] | $O(n^2d+n\log n)$ với tính mật độ và điểm gần nhất có mật độ cao hơn bằng cặp, bỏ chi phí chọn tâm tương tác | $O(n^2)$ nếu lưu khoảng cách. Có thể quét lại cặp để giảm bộ nhớ | Công thức mật độ và khoảng cách bản cơ bản | Các lượt duyệt cặp và chọn đỉnh mật độ |
| [LGC][lgc] | KNN theo chiến lược tìm kiếm. Một lượt cộng lực trên $k$ láng giềng tốn $O(nkd)$. Cận tổng còn thiếu dữ liệu về các lượt nối và gán | $O(nk+nd)$ nếu giữ KNN và một vectơ lực mỗi điểm. Cộng bộ nhớ cho các cấu trúc nối nếu có | Cận của các công đoạn theo triển khai giả định bên dưới | KNN, CE/CO và nối cụm |

Các ước lượng trên đếm thao tác của các phiên bản được nêu. Hình 1 so chất lượng phân cụm. Khi đối chiếu thời gian, dùng cùng môi trường và ghi riêng tiền xử lý.

### Chi phí từng công đoạn của LGC

Tóm tắt bản công bố xác nhận mô hình lực tổng hợp địa phương (LRF) và hai độ đo centrality (CE), coordination (CO). Tác giả còn mô tả phương pháp communication with local agents riêng. Các cận sau là phân tích của nhóm theo thao tác và điều kiện lưu trữ. Bản toàn văn và mã đủ chi tiết để xác minh thuật toán nối chưa truy cập được trong lần rà soát này. [Bài LGC][lgc] · [Gói LGC công khai][lgc-code]

| Công đoạn | Thời gian | Bộ nhớ phụ và giả định |
|---|---|---|
| Lập KNN | $O(n^2d+n^2\log n)$ với quét và sắp mọi hàng | $O(nk+n)$ với bảng KNN và một hàng khoảng cách. Giữ cả ma trận tốn $O(n^2)$ |
| Tính lực tổng hợp | $O(nkd)$ cho một lượt nếu mỗi láng giềng đóng góp một vectơ $d$ chiều | $O(nd)$ nếu giữ một lực tổng hợp mỗi điểm, thêm $O(d)$ khi cộng từng đóng góp |
| Mean shift | Một bước tổng hợp trên $k$ láng giềng cố định cho mọi điểm có chi phí $O(nkd)$. Nếu thực hiện $t_s$ lượt, nhân chi phí bước với $t_s$ và cộng chi phí tìm lại láng giềng nếu có | $O(nd)$ để lưu vị trí cập nhật một lượt và $O(nk)$ nếu giữ bảng KNN. Các cận có điều kiện, số lượt trong LGC chưa xác minh |
| CE và CO | $O(nkd)$ nếu từng điểm thực hiện một lượt tích vô hướng theo KNN với các vectơ lực đã có | $O(n)$ cho hai dãy điểm số, ngoài bảng KNN và lực. Chưa xác minh số lượt quét hoặc công thức đầy đủ |
| Chọn điểm và nối cụm | Một lần sắp $n$ điểm theo điểm số tốn $O(n\log n)$. Chi phí luật chọn và số ứng viên nối chưa xác minh | $O(n)$ nếu chỉ giữ thứ tự và nhãn. Cấu trúc ứng viên phụ thuộc thuật toán nối |
| Gán nhãn | Ghi nhãn đã xác định cho $n$ điểm tốn $O(n)$. Chi phí tìm cụm nhận nhãn chưa xác minh | $O(n)$ cho nhãn, cộng cấu trúc tra cứu nếu dùng |

Chưa có căn cứ để gán một phép lặp mean shift độc lập, quy tắc chia trong/biên kiểu CDC, hoặc một cận trung bình và xấu nhất cho toàn bộ LGC.

[cdc]: ../paper/s41467-022-33136-9.pdf
[lloyd]: https://web.stanford.edu/class/ee398a/handouts/papers/Lloyd%20-%20Least%20Squares%20Q%20in%20PCM.pdf
[dbscan]: https://cdn.aaai.org/KDD/1996/KDD96-037.pdf
[quickhull]: https://cise.ufl.edu/~ungor/courses/fall06/papers/QuickHull.pdf
[cdp]: https://doi.org/10.1126/science.1242072
[lgc]: https://pubmed.ncbi.nlm.nih.gov/28475072/
[lgc-code]: https://www.mathworks.com/matlabcentral/fileexchange/64779-clustering-algorithm-lgc-clustering
