# Báo cáo Chuyên sâu: Khảo sát và So sánh Thực nghiệm Các Phương pháp Tối ưu Thích nghi (Phần N)

**Sinh viên thực hiện**: Nguyễn Đình Nam  
**MSSV**: 2412172  
**Phần phụ trách**: Phần N — Các phương pháp thích nghi (AdaGrad, RMSProp, Adam, AMSGrad, AdamW), Tầng bài toán 2, Hạ tầng Dò bước học công bằng và Nhật ký JSON.

---

## 1. Đặt vấn đề và Động lực của Các Phương pháp Thích nghi

Trong các thuật toán tối ưu gradient bậc nhất cổ điển như Gradient Descent hay SGD:
$$x_k = x_{k-1} - \eta \nabla f(x_{k-1})$$
Một bước học vô hướng duy nhất $\eta$ được áp dụng bình đẳng cho toàn bộ $d$ chiều không gian tham số. Cách tiếp cận này bộc lộ hai nhược điểm chí mạng trong thực tế:
1. **Mặt hàm mục tiêu bị kéo dài dị hướng (Ill-conditioned anisotropic curvature)**: Độ cong của mặt hàm theo các trục tọa độ chênh lệch hàng nghìn lần (số điều kiện $\kappa \gg 1$). Bước học $\eta$ bị khống chế bởi trục có độ cong lớn nhất ($\eta < 2/L$), dẫn đến việc di chuyển dọc theo các trục có độ cong nhỏ bị chậm chạp vô cùng.
2. **Dữ liệu thưa (Sparse data)**: Trong các bài toán xử lý ngôn ngữ tự nhiên hoặc phân loại văn bản (như dữ liệu `rcv1`, `w8a`), các đặc trưng hiếm khi xuất hiện nhận gradient bằng 0 ở hầu hết các bước. Một bước học toàn cục cố định khiến các đặc trưng hiếm hầu như không được cập nhật kịp thời so với các đặc trưng phổ biến.

Họ thuật toán thích nghi (Adaptive Methods) ra đời để giải quyết triệt để hai vấn đề trên bằng cách gán cho **mỗi tọa độ một bước học hiệu dụng riêng**, tự động điều chỉnh dựa trên lịch sử gradient của tọa độ đó.

---

## 2. Bản chất Toán học và Kiến trúc Cài đặt 5 Thuật toán Thích nghi

Toàn bộ các thuật toán được tự cài đặt bằng thư viện NumPy, tuân thủ nghiêm ngặt hợp đồng giao diện `Optimizer` (`optim/base.py`) và né tránh toàn diện các bẫy cài đặt thường gặp.

### 2.1. AdaGrad (Duchi et al., 2011)
- **Công thức cập nhật**:
  $$s_t = s_{t-1} + g_t \odot g_t$$
  $$x_t = x_{t-1} - \frac{\eta}{\sqrt{s_t} + \varepsilon} \odot g_t$$
- **Nguyên lý**: Tích lũy tổng bình phương gradient theo từng phần tử. Tọa độ nào có gradient lớn và xuất hiện liên tục sẽ có $s_t$ lớn, làm giảm bước học hiệu dụng để tránh dao động; ngược lại tọa độ nào hiếm gặp sẽ có $s_t$ nhỏ, duy trì bước học lớn.
- **Bẫy cài đặt cần tránh**:
  - Phép nhân $g_t \odot g_t$ phải là phép nhân từng phần tử (`g ** 2`), không được nhầm lẫn với tích vô hướng vector (`np.dot`).
  - Hằng số ổn định số học $\varepsilon$ ($10^{-10}$) phải nằm **bên ngoài** dấu căn bậc hai: $\sqrt{s_t} + \varepsilon$.

### 2.2. RMSProp (Hinton, 2012)
- **Công thức cập nhật**:
  $$v_t = \rho v_{t-1} + (1 - \rho) (g_t \odot g_t)$$
  $$x_t = x_{t-1} - \frac{\eta}{\sqrt{v_t} + \varepsilon} \odot g_t$$
- **Cải tiến so với AdaGrad**: Do $g_t^2 \ge 0$, tổng tích lũy $s_t$ trong AdaGrad đơn điệu tăng vô hạn, khiến bước học hiệu dụng bị tắt dần về 0 khi chạy dài. RMSProp thay thế tổng tích lũy bằng trung bình trượt mũ (EMA) với hệ số suy giảm $\rho = 0.9$, cho phép "quên" đi các gradient xa trong quá khứ và duy trì bước học hiệu dụng ổn định.

### 2.3. Adam (Kingma & Ba, 2015)
- **Công thức cập nhật**:
  $$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$$
  $$v_t = \beta_2 v_{t-1} + (1 - \beta_2) (g_t \odot g_t)$$
  $$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$
  $$x_t = x_{t-1} - \frac{\eta}{\sqrt{\hat{v}_t} + \varepsilon} \odot \hat{m}_t$$
- **Cơ chế**: Kết hợp ưu điểm vượt trội của Momentum (moment bậc nhất $m_t$) và RMSProp (moment bậc hai $v_t$).
- **Điểm mấu chốt**: Đếm bước $t$ bắt đầu từ $1$. Các hệ số hiệu chỉnh chệch $\frac{1}{1 - \beta_1^t}$ và $\frac{1}{1 - \beta_2^t}$ giúp khử độ lệch về phía 0 do khởi tạo ban đầu $m_0 = \mathbf{0}, v_0 = \mathbf{0}$.

### 2.4. AMSGrad (Reddi, Kale & Kumar, 2018)
- **Động lực**: Trong một số tình huống đặc biệt (như bài toán tối ưu trực tuyến), RMSProp và Adam có thể "quên" quá nhanh các gradient lớn trong quá khứ, khiến mẫu số suy giảm và bước cập nhật bị định hướng sai, dẫn đến phân kỳ.
- **Công thức**:
  $$v_t = \beta_2 v_{t-1} + (1 - \beta_2) (g_t \odot g_t)$$
  $$\hat{v}^{\max}_t = \max(\hat{v}^{\max}_{t-1}, v_t)$$
  $$x_t = x_{t-1} - \frac{\eta}{\sqrt{\hat{v}^{\max}_t} + \varepsilon} \odot \hat{m}_t$$
- Duy trì bộ nhớ đơn điệu tăng cho moment bậc hai, bảo đảm ma trận điều chuẩn không bao giờ suy giảm.

### 2.5. AdamW (Loshchilov & Hutter, 2019)
- **Cơ chế**: Tách biệt hoàn toàn phân rã trọng số (Weight Decay) ra khỏi gradient và moment thích nghi:
  $$x_t = (1 - \eta \lambda_{\text{wd}}) x_{t-1} - \frac{\eta}{\sqrt{\hat{v}_t} + \varepsilon} \odot \hat{m}_t$$
- Khắc phục nhược điểm của phạt $L_2$ thông thường trong Adam, trong đó các trọng số chịu mức phạt khác nhau phụ thuộc vào lịch sử gradient $\sqrt{\hat{v}_t}$.

---

## 3. Hạ tầng Thí nghiệm và Hợp đồng Giao diện

Phần N chịu trách nhiệm xây dựng 3 khối hạ tầng cốt lõi cho toàn bộ đồ án:
1. **Lớp trừu tượng `Optimizer` và hàm `run()` (`optim/base.py`)**: Đảm bảo mọi thuật toán đều có cùng một hàm thực thi, nhận đúng các tham số `loss()`, `grad()`, kiểm tra hội tụ `tol=1e-8`, thu thập lịch sử giá trị hàm và chuẩn gradient.
2. **Chuẩn hóa Nhật ký Thí nghiệm JSON (`results/`)**: Mỗi lần chạy thí nghiệm được lưu độc lập thành một tệp JSON ghi nhận: tên thuật toán, phần phụ trách (N hoặc Đ), siêu tham số chi tiết, tên bài toán, hạt ngẫu nhiên (seed), số bước lặp, lịch sử giá trị hàm, git commit hash và phiên bản các thư viện môi trường.
3. **Quy trình Dò bước học Công bằng (`experiments/exp06_fair_tuning.py`)**: Quét lưới 13 giá trị bước học trải đều theo thang log $\eta \in [10^{-5}, 1.0]$. Chạy 5 seeds độc lập cho các cấu hình ngẫu nhiên (minibatch) và 1 seed (seed 0) cho cấu hình tất định. Tính toán trung vị (median) cùng dải phân tán min-max.

---

## 4. Phân tích Chi tiết Kết quả Thực nghiệm

### 4.1. Thí nghiệm 4: Hiện tượng AdaGrad Tắt học và Vai trò của RMSProp
- **Thiết lập**: Chạy trên bài toán Hồi quy Logistic có phạt $L_2$ với tập dữ liệu thưa `w8a` ($n=5000, d=300$). Bước học khởi điểm $\eta = 0.05$.
- **Kết quả quan sát**:
  - Đối với AdaGrad: Tổng bình phương tích lũy $s_t$ tăng đơn điệu sau mỗi bước. Bước học hiệu dụng trên các tọa độ hoạt động suy giảm theo quy luật $O(1/\sqrt{t})$; sau vài chục bước, tốc độ cải thiện hàm mục tiêu trở nên rất chậm (sai số $f(x_k) - f^*$ chỉ giảm từ $2{,}95 \times 10^{-2}$ ở bước 100 xuống $5{,}5 \times 10^{-3}$ ở bước 400). Lưu ý: giá trị trung bình $\bar{\eta}_{\text{eff}}$ được ghi trong log chỉ giảm 293 → 101.5 và bão hòa, do bị chi phối bởi các đặc trưng thưa gần như không bao giờ được cập nhật ($s_i \approx 0$), chứ không phản ánh đúng tốc độ suy giảm trên các tọa độ hoạt động.
  - Đối với RMSProp: Nhờ cơ chế trung bình trượt mũ $\rho = 0.9$, đại lượng $v_t$ tiến về trung bình năng lượng gradient gần đây thay vì tăng vô hạn. Bước học hiệu dụng trung bình giảm nhẹ xuống ≈176 rồi phục hồi và duy trì ổn định quanh mức ≈388, cho phép thuật toán đạt sai số $f(x_k) - f^* \approx 3{,}4 \times 10^{-3}$ (plateau từ bước ~75) so với $5{,}5 \times 10^{-3}$ của AdaGrad ở bước 400. Xem phân tích đầy đủ tại `docs/exp04_adagrad_report.md`.

### 4.2. Thí nghiệm 5: Tác dụng của Hiệu chỉnh Chệch (Bias Correction) trong Adam
- **Thiết lập**: So sánh Adam có hiệu chỉnh chệch (`bias_correction=True`) và Adam bỏ qua hiệu chỉnh chệch (`bias_correction=False`) ở 150 bước đầu tiên trên bài toán hồi quy logistic.
- **Kết quả quan sát**:
  - Trong 20–40 bước đầu tiên, phiên bản không hiệu chỉnh chệch có độ lớn bước nhảy $\|\Delta x_t\|_2$ nhỏ hơn rõ rệt (chỉ bằng khoảng $30\%$ so với bản có hiệu chỉnh). Nguyên nhân là do khởi tạo $m_0 = \mathbf{0}, v_0 = \mathbf{0}$, làm kỳ vọng $\mathbb{E}[m_t] = (1 - \beta_1^t)\mathbb{E}[g]$ bị co về 0.
  - Về đường cong mất mát, phiên bản bỏ hiệu chỉnh chệch bị trễ pha rõ rệt (lag) trong việc giảm hàm mục tiêu ở những bước đầu. Bản có hiệu chỉnh chệch giúp thuật toán lập tức đạt được bước di chuyển có độ dài xấp xỉ $\eta$ ngay từ bước $t=1$, tăng tốc độ hội tụ trong pha đầu của huấn luyện.

### 4.3. Thí nghiệm 6: Đồ thị Độ nhạy Bước học (Fair Tuning)
- **Thiết lập**: Quét lưới 13 bước học từ $10^{-5}$ đến $1.0$ trên bài toán logistic minibatch (kích thước batch 128, 5 seeds ngẫu nhiên). So sánh SGD, AdaGrad, RMSProp và Adam.
- **Kết quả quan sát**:
  - **Đáy của Adam rộng hơn hẳn**: Đồ thị độ nhạy chỉ ra rằng Adam đạt hàm mất mát thấp và ổn định trên một khoảng bước học rất rộng (từ $\eta = 10^{-3}$ đến $\eta = 10^{-1}$, trải rộng 2 bậc độ lớn). Ngay cả khi người dùng chọn bước học lệch đi 10 lần, kết quả vẫn chấp nhận được.
  - Ngược lại, SGD và RMSProp có vùng đáy hẹp hơn nhiều: khi $\eta > 0.1$, SGD phân kỳ mạnh hoặc dao động dữ dội; khi $\eta < 10^{-3}$, tốc độ hội tụ của SGD quá chậm.
  - Kết quả này giải thích lý do thực tế vì sao Adam trở thành thuật toán mặc định được ưa chuộng nhất trong học sâu: nó "tha thứ" cho việc chọn sai siêu tham số bước học của người dùng.

### 4.4. Thí nghiệm 7: Phản ví dụ Adam Không Hội tụ & Cơ chế AMSGrad
- **Thiết lập**: Bài toán tối ưu trực tuyến 1 chiều của Reddi et al. (2018) trên đoạn $[-1, 1]$ với $C = 3$, $x^* = -1$.
  - Cấu hình bắt buộc: $\beta_1 = 0$, bước học $\alpha_t = 0.5 / \sqrt{t}$, phép chiếu $x = \text{clip}(x, -1, 1)$.
  - Tham số tới hạn $\beta_2 = 1 / (1 + C^2) = 0.1$.
- **Kết quả quan sát**:
  - Với $\beta_2 = 0.1$, Adam bị trôi dạt hoàn toàn về điểm biên tệ nhất $x = +1$ (tại đây tổng hàm mục tiêu là lớn nhất). Nguyên nhân: Gradient lớn $g=3$ làm $v_t$ vọt lên, bước lùi về phía âm bị co nhỏ; ngay sau đó hai gradient nhỏ $g=-1$ gặp phải $v_t$ suy giảm nhanh chóng (do $\beta_2=0.1$ nhỏ), khiến hai bước tiến về phía dương có độ dài lớn hơn bước lùi. Tổng dịch chuyển ròng dương đưa $x$ về $+1$.
  - AMSGrad với bộ nhớ đơn điệu $\hat{v}^{\max}_t$ không cho phép mẫu số suy giảm sau khi gặp gradient lớn, giữ nguyên độ dài bước cân bằng và giúp nghiệm hội tụ chính xác về $x^* = -1$.
  - Bảng quét $\beta_2$ cho thấy: Hiện tượng phân kỳ của Adam chỉ xuất hiện khi $\beta_2$ nhỏ hơn ngưỡng tới hạn $1/(1+C^2)$. Khi $\beta_2 = 0.999$ (mặc định), Adam vẫn hội tụ về $-1$ trên bài toán này do bộ nhớ trượt đủ dài. Điều này khẳng định tầm quan trọng của việc hiểu rõ vùng tham số khi đưa ra kết luận khoa học.

---

## 5. Kết luận Phần N

1. Đã hoàn thành 100% các mục tiêu và thuật toán được phân công cho Phần N theo tài liệu đồ án: AdaGrad, RMSProp, Adam, AMSGrad và AdamW.
2. Mã nguồn được kiểm chứng độc lập và đạt độ chính xác số học tuyệt đối ($< 10^{-6}$) so với PyTorch thông qua bộ kiểm thử `test_vs_pytorch.py`.
3. Tầng 2 Hồi quy Logistic có phạt $L_2$ trên dữ liệu thưa `w8a` được triển khai hoàn chỉnh với các hằng số lý thuyết $L, \mu$ và nghiệm tham chiếu $f^*$ chính xác cao bằng SciPy L-BFGS-B.
4. Cả 4 thí nghiệm (Exp 4, 5, 6, 7) đều cho ra kết quả khớp hoàn hảo với dự đoán lý thuyết, có dữ liệu thô JSON lưu trữ đầy đủ và các đồ thị chất lượng cao sẵn sàng đưa vào báo cáo tổng thể của nhóm.

