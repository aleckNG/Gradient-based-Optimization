# Báo cáo Lý thuyết: Họ phương pháp Tối ưu Thích nghi (Phần N)

**Sinh viên thực hiện**: Nguyễn Đình Nam  
**MSSV**: 2412172  
**Học phần**: Cài đặt, khảo sát và so sánh thực nghiệm các thuật toán tối ưu dựa trên gradient trong học máy  

---

## 1. Bài tập lý thuyết 1: Chứng minh công thức hiệu chỉnh chệch (Bias Correction) trong Adam

### 1.1. Đặt bài toán
Trong thuật toán Adam (Kingma & Ba, 2015), moment bậc nhất $m_t$ và moment bậc hai thô $v_t$ được khởi tạo bằng $0$ tại thời điểm $t=0$:
$$m_0 = \mathbf{0}, \quad v_0 = \mathbf{0}$$
Quy tắc cập nhật trung bình trượt mũ (Exponential Moving Average - EMA) ở mỗi bước $t \ge 1$:
$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$$
$$v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$

### 1.2. Khai triển đệ quy
Xét moment bậc nhất $m_t$:
- Tại $t=1$:
  $$m_1 = \beta_1 m_0 + (1 - \beta_1) g_1 = (1 - \beta_1) g_1$$
- Tại $t=2$:
  $$m_2 = \beta_1 m_1 + (1 - \beta_1) g_2 = \beta_1 (1 - \beta_1) g_1 + (1 - \beta_1) g_2$$
- Tại $t=3$:
  $$m_3 = \beta_1^2 (1 - \beta_1) g_1 + \beta_1 (1 - \beta_1) g_2 + (1 - \beta_1) g_3$$

Bằng quy nạp toán học, tại bước $k$ bất kỳ:
$$m_k = (1 - \beta_1) \sum_{i=1}^k \beta_1^{k-i} g_i$$

### 1.3. Lấy kỳ vọng toán học
Lấy kỳ vọng hai vế:
$$\mathbb{E}[m_k] = \mathbb{E}\left[ (1 - \beta_1) \sum_{i=1}^k \beta_1^{k-i} g_i \right] = (1 - \beta_1) \sum_{i=1}^k \beta_1^{k-i} \mathbb{E}[g_i]$$

**Giả thiết gradient dừng (Stationary Gradient Assumption)**:  
Giả sử kỳ vọng phân phối của gradient không đổi qua các bước: $\mathbb{E}[g_i] = \mathbb{E}[g]$ với mọi $i \in \{1, \dots, k\}$. Khi đó:
$$\mathbb{E}[m_k] = \mathbb{E}[g] \cdot (1 - \beta_1) \sum_{i=1}^k \beta_1^{k-i}$$

Đổi biến chỉ số lấy tổng $j = k - i$. Khi $i$ chạy từ $1$ đến $k$, $j$ chạy từ $k-1$ về $0$:
$$\sum_{i=1}^k \beta_1^{k-i} = \sum_{j=0}^{k-1} \beta_1^j = 1 + \beta_1 + \beta_1^2 + \dots + \beta_1^{k-1}$$
Áp dụng công thức tổng cấp số nhân với $|\beta_1| < 1$:
$$\sum_{j=0}^{k-1} \beta_1^j = \frac{1 - \beta_1^k}{1 - \beta_1}$$

Thay lại vào biểu thức kỳ vọng:
$$\mathbb{E}[m_k] = \mathbb{E}[g] \cdot (1 - \beta_1) \cdot \frac{1 - \beta_1^k}{1 - \beta_1} = (1 - \beta_1^k) \mathbb{E}[g]$$

Chứng minh hoàn tất:
$$\boxed{\mathbb{E}[m_k] = (1 - \beta_1^k) \mathbb{E}[g]}$$

Tương tự đối với moment bậc hai $v_k$:
$$\boxed{\mathbb{E}[v_k] = (1 - \beta_2^k) \mathbb{E}[g^2]}$$

### 1.4. Ý nghĩa thực tiễn của công thức
- Khi khởi tạo bằng $0$, $m_k$ và $v_k$ bị chệch về phía vector $0$ do trọng số còn thiếu $\sum_{j=k}^\infty (1 - \beta_1) \beta_1^j = \beta_1^k$.
- Với $\beta_1 = 0.9$: ở bước $k=1$, $1 - \beta_1^1 = 0.1$, tức $\mathbb{E}[m_1]$ chỉ bằng **10%** giá trị thực của $\mathbb{E}[g]$.
- Với $\beta_2 = 0.999$: ở bước $k=1$, $1 - \beta_2^1 = 0.001$, tức $\mathbb{E}[v_1]$ chỉ bằng **0.1%** giá trị thực của $\mathbb{E}[g^2]$.
- Việc chia cho hệ số hiệu chỉnh:
  $$\hat{m}_k = \frac{m_k}{1 - \beta_1^k}, \quad \hat{v}_k = \frac{v_k}{1 - \beta_2^k}$$
  tạo ra các ước lượng không chệch: $\mathbb{E}[\hat{m}_k] = \mathbb{E}[g]$ và $\mathbb{E}[\hat{v}_k] = \mathbb{E}[g^2]$.
- Nhờ đó, trong những bước lặp đầu tiên, bước nhảy không bị co ngắn một cách bất thường, loại bỏ hoàn toàn hiện tượng trễ hội tụ (lags in convergence).

---

## 2. Phân tích toán học: AdamW vs Adam với Phạt $L_2$

### 2.1. Bản chất của phạt $L_2$ trong SGD
Xét bài toán tối ưu với số hạng điều chuẩn $L_2$:
$$\min_x f_{\text{reg}}(x) = f(x) + \frac{\lambda}{2} \|x\|_2^2 \implies \nabla f_{\text{reg}}(x) = \nabla f(x) + \lambda x$$
Quy tắc cập nhật của SGD:
$$x_t = x_{t-1} - \eta \nabla f_{\text{reg}}(x_{t-1}) = x_{t-1} - \eta (\nabla f(x_{t-1}) + \lambda x_{t-1}) = (1 - \eta \lambda) x_{t-1} - \eta \nabla f(x_{t-1})$$
Ta thấy việc cộng số hạng phạt $\frac{\lambda}{2}\|x\|^2$ vào hàm mục tiêu **hoàn toàn tương đương** với việc nhân tham số với hệ số suy giảm $(1 - \eta \lambda)$ trước khi cập nhật gradient (Weight Decay).

### 2.2. Sự sai lệch khi áp dụng phạt $L_2$ vào Adam chuẩn
Trong Adam chuẩn, khi áp dụng phạt $L_2$, gradient tổng hợp được nạp vào thuật toán là $\tilde{g}_t = g_t + \lambda x_{t-1}$.
Moment bậc hai tích lũy cả số hạng phạt:
$$v_t = \beta_2 v_{t-1} + (1 - \beta_2) (g_t + \lambda x_{t-1})^2$$
Khi đó, bước cập nhật cho từng tọa độ $i$ có dạng:
$$x_{t, i} \approx x_{t-1, i} - \frac{\eta}{\sqrt{\hat{v}_{t, i}} + \varepsilon} (\hat{m}_{t, i} + \lambda x_{t-1, i})$$
Số hạng phân rã trọng số hiệu dụng ở tọa độ $i$ bị chia cho $\sqrt{\hat{v}_{t, i}} + \varepsilon$:
$$\text{Pen}_{i} = \frac{\eta \lambda}{\sqrt{\hat{v}_{t, i}} + \varepsilon} x_{t-1, i}$$
- **Hệ quả tiêu cực**:
  - Tọa độ nào có gradient lớn trong lịch sử ($\hat{v}_{t, i}$ lớn) sẽ bị phạt ít hơn.
  - Tọa độ nào có gradient hiếm hoặc nhỏ ($\hat{v}_{t, i}$ nhỏ) lại bị phạt nặng hơn rất nhiều.
  - Điều này phá vỡ bản chất điều chuẩn đồng đều của $L_2$ regularization.

### 2.3. Giải pháp của AdamW (Decoupled Weight Decay)
Loshchilov & Hutter (2019) tách biệt hoàn toàn việc phân rã trọng số ra khỏi việc tính toán moment thích nghi:
$$x_t = (1 - \eta \lambda_{\text{wd}}) x_{t-1} - \frac{\eta}{\sqrt{\hat{v}_t} + \varepsilon} \hat{m}_t$$
Trong đó $\hat{m}_t, \hat{v}_t$ chỉ tích lũy gradient gốc $g_t = \nabla f(x_{t-1})$. Mọi tham số đều chịu cùng một tỷ lệ co $(1 - \eta \lambda_{\text{wd}})$, khôi phục lại tính đúng đắn của regularization cho mạng nơ-ron sâu.

---

## 3. Trả lời 4 Câu hỏi Bảo vệ Trọng tâm của Phần N

### Câu hỏi 3: Hiệu chỉnh chệch trong Adam sửa điều gì? Hãy viết $\mathbb{E}[m_k]$ theo $\mathbb{E}[g]$.
- **Trả lời**: Hiệu chỉnh chệch sửa sai số ước lượng do việc khởi tạo $m_0 = \mathbf{0}, v_0 = \mathbf{0}$. Trong những bước đầu, trung bình trượt mũ bị kéo lệch về 0.
- Công thức: $\mathbb{E}[m_k] = (1 - \beta_1^k) \mathbb{E}[g]$.
- Việc chia cho $(1 - \beta_1^k)$ và $(1 - \beta_2^k)$ giúp khôi phục ước lượng không chệch, tránh việc bước nhảy bị co lại quá bé ở các bước đầu.

### Câu hỏi 4: Vì sao AdaGrad tắt học còn RMSProp thì không?
- **Trả lời**:
  - AdaGrad tích lũy tổng bình phương gradient: $s_t = \sum_{i=1}^t g_i^2$. Do $g_i^2 \ge 0$, $s_t$ là dãy đơn điệu tăng không bị chặn. Khi $t \to \infty$, $s_t \to \infty$, dẫn đến mẫu số $\sqrt{s_t} + \varepsilon \to \infty$ và bước học hiệu dụng $\eta / (\sqrt{s_t} + \varepsilon) \to 0$. Thuật toán dừng cập nhật dù chưa tới cực trị.
  - RMSProp thay thế tổng tích lũy bằng trung bình trượt mũ: $v_t = \rho v_{t-1} + (1 - \rho) g_t^2$. Trọng số của các gradient quá khứ suy giảm theo hàm mũ $\rho^{t-i}$. Nếu gradient duy trì ở mức ổn định quanh $G$, $v_t \approx G^2$, giữ cho mẫu số hữu hạn và bước học hiệu dụng không bị triệt tiêu.

### Câu hỏi 5: Nhóm đã so sánh các thuật toán ở bước học nào, và vì sao chọn như vậy?
- **Trả lời**: Nhóm tuyệt đối không so sánh ở một bước học mặc định duy nhất, vì mỗi thuật toán có một dải bước học tối ưu hoàn toàn khác nhau (so sánh ở bước học chung chỉ phản ánh bước học đó tình cờ hợp với thuật toán nào, không phản ánh năng lực thuật toán).
- Nhóm áp dụng **Giao thức so sánh công bằng**: Quét từng thuật toán trên lưới 13 giá trị bước học log-scale từ $10^{-5}$ đến $1.0$, chạy 5 seed độc lập cho mỗi cấu hình lấy mẫu ngẫu nhiên (hoặc 1 seed cho tất định), ghi nhận trung vị và dải biến thiên min-max, sau đó dựng **Đồ thị độ nhạy bước học (Learning Rate Sensitivity Curve)**.

### Câu hỏi 6: Adam có bảo đảm hội tụ không? Nếu không, phản ví dụ trông như thế nào?
- **Trả lời**: Adam **không** luôn luôn hội tụ về cực tiểu toàn cục.
- Phản ví dụ của Reddi, Kale, Kumar (2018) là bài toán tối ưu trực tuyến 1 chiều trên miền $[-1, 1]$ với dãy hàm:
  $$f_t(x) = \begin{cases} C x & \text{khi } t \equiv 1 \pmod 3 \\ -x & \text{khi } t \equiv 2, 0 \pmod 3 \end{cases}$$
  với $C > 2$. Nghiệm đúng là $x^* = -1$.
- Khi chọn $\beta_1 = 0$, bước học $\alpha_t = \alpha / \sqrt{t}$, và $\beta_2 = 1 / (1 + C^2)$ (với $C=3 \Rightarrow \beta_2 = 0.1$):
  - Ở bước gradient lớn $g_t = 3$, $v_t$ tăng cao làm bước đi lùi bị chia nhỏ.
  - Ở hai bước gradient âm $g_t = -1$, do $\beta_2 = 0.1$ quá nhỏ, $v_t$ giảm nhanh về gần 1, khiến bước tiến về phía dương có độ dài lớn.
  - Tổng dịch chuyển ròng sau mỗi chu kỳ 3 bước là dương, khiến Adam bị đẩy trôi dạt về điểm tệ nhất $x = +1$.
  - AMSGrad sửa lỗi này bằng cách ép bộ nhớ đơn điệu $\hat{v}^{\max}_t = \max(\hat{v}^{\max}_{t-1}, v_t)$, không cho phép mẫu số suy giảm nhanh, giữ cho thuật toán hội tụ chính xác về $x^* = -1$.

