# Phân tích phê bình phương pháp CDC

Phạm vi tài liệu này là nhận xét kỹ thuật về thuật toán; phần tổng hợp phê bình bằng chứng thực nghiệm và tiền xử lý nằm trong Chương 3 của báo cáo. Các hình và kết quả thực nghiệm được dẫn từ bài gốc. Ví dụ hình học và phản ví dụ nhiều chiều do nhóm kiểm chứng. [Bài gốc](../paper/s41467-022-33136-9.pdf) · [Phân tích lý thuyết](theoretical_analysis.md)

| Nhận định | Cơ chế | Bằng chứng | Phạm vi |
|---|---|---|---|
| Hướng KNN cung cấp tín hiệu hữu ích khi mật độ biến thiên | Phương sai khoảng góc phản ánh phần hướng bỏ trống. Chọn số láng giềng cố định cho phép thang quan sát đổi theo mật độ | (1)–(2) cho DCM giữ nguyên theo co giãn đồng nhất. Hình 1 cho thấy cụm thưa DS2 được giữ trong kết quả CDC | Co giãn cả lân cận khác với mật độ biến thiên theo từng phía. KNN vẫn chịu ảnh hưởng của cách lấy mẫu |
| Biên hạn chế vai trò của điểm cầu | Chỉ điểm trong tạo cạnh, với tầm nối bị giới hạn bởi biên quan sát | (3)–(4), Hình 6 trên DS5 và DS7 | Nếu một điểm cầu có DCM thấp và được vào đồ thị, nó vẫn có thể nối hai thành phần |
| Thành phần liên thông mô tả cụm phi lồi | Đường đi của các cạnh địa phương giữ cấu trúc kéo dài hoặc rỗng | Hình 1 trên DS2 và DS3 cho thấy cụm hình vòng được nhận diện | Chất lượng phụ thuộc liên thông nội cụm. Kết quả này không suy rộng thành bảo đảm cho mọi cụm phi lồi |

## Hai giới hạn ưu tiên

**A. Lỗi nhận diện biên lan truyền qua nhiều bước.** Discussion (trang 9) thừa nhận mật độ không đồng nhất có thể gây sai khi chia điểm. Theo phân tích của nhóm, với $I$ cố định, mất một biên chỉ có thể tăng hoặc giữ $r_i$ cho từng điểm trong. Trong pipeline, nếu điểm biên bị chuyển thành điểm trong, còn có thêm đỉnh và cạnh có thể tạo cầu. Ngược lại, biên giả có thể cắt một đường đi nội cụm. Ngưỡng toàn cục khó phản ánh đồng thời cụm dày và cụm thưa nếu hai phân bố DCM chồng nhau. Phản ví dụ hình học và điều kiện tách nằm trong [phân tích lý thuyết](theoretical_analysis.md). Trong thực nghiệm cắt bỏ (notebook 03), nhóm ghi lại mặt nạ biên, phân bố bán kính và tập cạnh thay đổi để phân biệt trực tiếp các cơ chế này.

**B. Hình học nhiều chiều và phép giảm chiều có thể thay đổi tín hiệu.** Tác giả nêu chi phí tăng theo số simplex và nguy cơ dồn điểm khi giảm chiều (Discussion trang 9). Phân tích của nhóm cho thấy khi tâm không trong hull, góc tổng quát không còn là phép phân hoạch mặt cầu bằng chiếu xuyên tâm. Phép cộng bù ở (21) giữ phương sai diện tích phẳng, nên các giá trị vẫn phụ thuộc hình dạng từng facet và cách tam giác hóa. Với dữ liệu gần manifold, phải theo dõi cấu hình suy biến và đổi láng giềng sau embedding. Để đánh giá tác động, có thể so độ trùng KNN, số lần hull suy biến và hạng DCM trên nhiều seed. Đây là tiêu chí kiểm tra cho nghiên cứu sau.

| Giả định | Vai trò | Khi hợp lý | Khi yếu |
|---|---|---|---|
| Hình học địa phương được lấy mẫu đủ | KNN cho ước lượng góc ổn định | Có đủ mẫu quanh điểm | Cụm ít điểm hoặc có biên rất thưa |
| Hướng của điểm trong phủ rộng | DCM thấp ưu tiên điểm trong | Cụm có chiều nội tại gần chiều làm việc | Dải cong mỏng, manifold thấp chiều |
| Biên phân biệt được bằng DCM | Một ngưỡng đủ để tạo hai tập có ý nghĩa | Có khoảng trống hướng rõ | Vùng chồng lấn, mật độ lệch một phía |
| KNN chủ yếu nội cụm | Hướng phản ánh cấu trúc đúng | Khoảng cách trong cụm đủ nhỏ so với khe tách | $k$ lớn so với cụm nhỏ |
| Metric và biểu diễn phù hợp | Chi phối KNN, bán kính, nhãn biên | Các biến có đơn vị tương thích hoặc chuẩn hóa hợp lý | Biến có phương sai lớn nhưng ít giá trị phân biệt |
| Đồ thị liên thông trong cụm, tách giữa cụm | Quyết định nhãn cuối | Vùng trung tâm được lấy mẫu dày và biên đủ sát | Cụm hình eo, cầu sót, biên giả |

## Hướng mở để thảo luận

1. **Ngưỡng thích nghi theo vùng.** Với hai vùng có mật độ lệch, thử hiệu chỉnh DCM theo thứ hạng trong các vùng lân cận và giữ cùng tỷ lệ biên tổng thể. Giả thuyết là bớt bỏ sót biên thưa. Rủi ro là chuẩn hóa mất tín hiệu biên thật nếu cả vùng đều ở sát biên. Kiểm tra trên dữ liệu tổng hợp có khoảng cách giữa hai cụm và độ dốc mật độ được điều khiển độc lập. So độ đúng của mặt nạ biên khi có nhãn biên thiết kế và ARI của phân hoạch.
2. **Chỉ mục cho đĩa hoặc quả cầu bán kính biến thiên.** Bước xét mọi cặp gây chậm khi $m$ lớn. Có thể phân tầng theo chặn trên bán kính, truy vấn từng tầng rồi lọc đúng (4). Kỳ vọng giảm ứng viên khi đĩa thưa. Cụm cực dày hoặc bán kính lớn vẫn có thể khiến truy vấn bậc hai. Kiểm tra tính đúng trước bằng đối chiếu tập cạnh hoặc phân hoạch với vét cạn, sau đó đo thời gian, bộ nhớ và lượng ứng viên theo $n$, $d$ và phân bố bán kính.

Hai hướng trên là giả thuyết kỹ thuật đề xuất mở rộng tiếp từ các thực nghiệm tái hiện trong đồ án.
