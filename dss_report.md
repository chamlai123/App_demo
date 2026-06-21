# Báo Cáo Phân Tích Ứng Dụng Hỗ Trợ Quyết Định (DSS) Bất Động Sản: Sự Tích Hợp Của Mô Hình CatBoost

Trong quá trình thiết kế hệ thống DSS hỗ trợ quyết định mua bán và đầu tư bất động sản, trái tim của toàn bộ hệ thống là mô hình học máy **CatBoost** (Categorical Boosting). Trái với việc chỉ đơn thuần đưa ra một con số dự đoán, mô hình này đã được cấu hình chuyên sâu để phục vụ 4 chức năng nghiệp vụ cốt lõi, biến các thông số kỹ thuật thành các quyết định có giá trị thực tiễn. 

Dưới đây là phân tích chi tiết về 4 chức năng của ứng dụng, tập trung vào cách CatBoost tạo ra các con số đằng sau màn hình.

---

## 1. Chức năng "Mô phỏng Giá & What-If" (What-If Simulation)

**Cách hệ thống ra được con số:**
Khi người dùng nhập các thông số diện tích, vị trí, hay tình trạng nội thất (Furnishing), hệ thống sẽ đóng gói thành một bản ghi dữ liệu duy nhất và đẩy vào hàm suy diễn của CatBoost (`model.predict()`). Để tạo ra phân tích "What-If", khi người dùng thay đổi thử một thuộc tính (ví dụ từ *Semi-Furnished* lên *Furnished*), hệ thống lập tức gọi hàm suy diễn lần hai cho kịch bản mới và lấy hiệu số (Delta) giữa hai kết quả.

**Điểm nhấn kỹ thuật của CatBoost:**
- **Xử lý Native Categorical:** Đây là điểm mạnh tuyệt đối của CatBoost. Thông thường các biến phân loại như Khu vực (`location`) hay Tình trạng nội thất (`Furnishing`) phải trải qua bước One-Hot Encoding làm loãng dữ liệu. Tuy nhiên, CatBoost có khả năng hiểu trực tiếp dữ liệu dạng chuỗi (text), giúp mô hình tránh hiện tượng phân mảnh thông tin, từ đó việc chạy dự đoán trên giao diện người dùng trở nên cực kỳ nhẹ và nhanh (real-time).

> 📸 **Gợi ý chèn ảnh:** Thêm *Ảnh chụp màn hình giao diện tab "Mô phỏng Giá & What-If" tại khoảnh khắc người dùng chọn đổi "Tình trạng nội thất", chú trọng làm nổi bật hộp thoại thông báo màu xanh/đỏ (Insight) báo hiệu số tiền chênh lệch.*

---

## 2. Chức năng "Phân tích Rủi ro" (Uncertainty & Confidence Intervals)

**Cách hệ thống ra được con số:**
Đây không phải là một phép tính cộng trừ biên độ cố định (như ±10%). Thay vì xuất ra 1 mức giá duy nhất, mô hình tự nhận thức được việc nó "tự tin" đến đâu vào mức giá đó dựa trên mật độ dữ liệu huấn luyện ở khu vực tương ứng. Độ lệch chuẩn thu được sẽ được nhân với 1.96 (tương đương độ tin cậy 95% trong thống kê phân phối chuẩn) để tính ra Giá Tối Thiểu (Lower Bound) và Giá Tối Đa (Upper Bound).

**Điểm nhấn kỹ thuật của CatBoost:**
Đây là tính năng nâng cao và cốt lõi nhất của bản cập nhật. 
- Mô hình không được huấn luyện bằng hàm mất mát RMSE thông thường, mà sử dụng hàm mục tiêu chuyên biệt: `loss_function='RMSEWithUncertainty'`.
- Tham số `posterior_sampling=True` được kích hoạt để đánh giá **Độ bất định tri thức (Knowledge/Epistemic Uncertainty)** — hiểu đơn giản là khi gặp một căn nhà có thiết kế dị thường hoặc ở khu vực quá ít lịch sử giao dịch, mô hình CatBoost sẽ phản hồi lại mức độ "thiếu chắc chắn" của nó.
- Do đó, khi gọi `model.predict()`, CatBoost trả về mảng đa trị `[mean, variance]`. Chúng ta bóc tách giá trị `variance` (phương sai) để tính toán rủi ro trực tiếp (Spread).

> 📸 **Gợi ý chèn ảnh:** Thêm *Ảnh chụp màn hình tab "Phân tích Rủi ro", đánh dấu rõ vào các con số Biên độ phân tán (ví dụ: ±15%) và các lời khuyên đàm phán mua/bán ở dưới.*

---

## 3. Chức năng "Trợ lý Đàm phán" (SHAP Value Analysis)

**Cách hệ thống ra được con số:**
Một mức giá dự đoán 120 Lacs là một hộp đen. Để mở hộp đen này, ứng dụng dùng thư viện `shap` tính toán giá trị đóng góp của từng yếu tố. Cụ thể, nó lấy mức giá trị trung bình cơ sở của toàn thị trường (Base Value), sau đó cộng dồn giá trị đóng góp biên (Marginal Contribution) của từng biến: Diện tích kéo lên bao nhiêu, ít phòng vệ sinh kéo xuống bao nhiêu... để dẫn đến mức giá cuối cùng.

**Điểm nhấn kỹ thuật của CatBoost:**
Bản chất của CatBoost là một tập hợp các Cây quyết định (Gradient Boosting Decision Trees).
- Thay vì phải dùng các thuật toán xấp xỉ chậm chạp, hệ thống sử dụng thuật toán `TreeExplainer` được thiết kế tối ưu riêng cho cấu trúc hình cây của CatBoost.
- Thuật toán duyệt ngược các đường đi trong rừng cây phân loại để tính chính xác (về mặt toán lý thuyết trò chơi - Shapley Values) tác động cục bộ (Local Interpretability) của căn nhà đó một cách gần như tức thì.

> 📸 **Gợi ý chèn ảnh:** Thêm *Ảnh xuất trực tiếp Biểu đồ Waterfall của SHAP (các thanh biểu đồ đỏ hướng lên và xanh hướng xuống). Nếu được, ghép thêm đoạn văn bản "Nhận xét tự động" do hệ thống trích xuất từ biểu đồ này bên cạnh.*

---

## 4. Chức năng "Bảng Tính Đầu Tư" (Investment Dashboard)

**Cách hệ thống ra được con số:**
Các chỉ số như Tiền trả góp (EMI) được tính bằng công thức khấu hao tài chính kinh điển: `[P x R x (1+R)^N]/[(1+R)^N-1]`. Chỉ số Dòng tiền hàng tháng (Monthly Cash Flow) được tính từ Giá thuê trừ đi EMI. Tỷ suất cho thuê (Rental Yield) được tính bằng Doanh thu thuê cả năm chia cho Tổng giá trị bất động sản.

**Mối liên hệ gián tiếp với CatBoost:**
Về bề mặt, CatBoost không can thiệp vào phép nhân chia tài chính. **Tuy nhiên**, biến số nền tảng quyết định độ chính xác của toàn bộ Bảng tính Đầu tư (biến `P` - Total Price) được cấp nguồn trực tiếp từ `Mean Prediction` của mô hình CatBoost (Ở chức năng số 1). 
- Một dự đoán giá sai lệch của mô hình sẽ dẫn đến việc đánh giá sai EMI và biến một khoản đầu tư từ "dòng tiền dương" thành "dòng tiền âm". Độ chính xác cao của CatBoost (r2 score > 0.9) chính là bệ phóng an toàn để chức năng này khả thi trong thực tế.

> 📸 **Gợi ý chèn ảnh:** Thêm *Ảnh chụp màn hình tab "Bảng Tính Hiệu quả Đầu tư", đặc biệt chú ý chụp rõ phần bảng điều khiển thanh trượt (slider) tỷ lệ trả trước và kết quả Dòng tiền (màu xanh lá/đỏ).*
