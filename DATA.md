# DATA.md: Thông tin về bộ dữ liệu thực nghiệm (Tầng 2)

Tệp này ghi nhận thông tin chi tiết về các bộ dữ liệu được sử dụng trong đồ án theo quy định tại Mục 4.1 và Mục 11.2 của tài liệu đặc tả đồ án.

---

## 1. Bộ dữ liệu thưa: `w8a` (Chính)
- **Nguồn tải chính thức**: [LIBSVM Data: Binary Classification - w8a](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/w8a)
- **Định dạng**: SVMLight / LIBSVM sparse text format
- **Số mẫu ($n$)**: 49,749 (tập huấn luyện chuẩn)
- **Số đặc trưng ($d$)**: 300
- **Số phần tử khác không trung bình mỗi mẫu**: ~11.6 nonzeros / mẫu
- **Độ thưa (Sparsity)**: ~96.1%
- **Nhãn mục tiêu**: $y \in \{-1, +1\}$
- **Mục đích sử dụng**: 
  - Khảo sát hành vi của các thuật toán thích nghi trên bài toán thực tế có độ lồi mạnh ($L_2$-regularized Logistic Regression).
  - Làm nổi bật ưu thế của **AdaGrad**: Do phần lớn tọa độ có tần suất xuất hiện rất thưa (gradient thường xuyên bằng 0), tổng bình phương tích lũy $s_t$ ở các tọa độ này tăng rất chậm, giúp bước học hiệu dụng $\eta / (\sqrt{s_t} + \varepsilon)$ duy trì ở mức cao và học nhanh trên các đặc trưng hiếm.

---

## 2. Bộ dữ liệu đối chứng phụ: `a9a` (Adult / Census Income)
- **Nguồn tải chính thức**: [LIBSVM Data: Binary Classification - a9a](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/a9a)
- **Định dạng**: SVMLight / LIBSVM sparse text format
- **Số mẫu ($n$)**: 32,561
- **Số đặc trưng ($d$)**: 123
- **Nhãn mục tiêu**: $y \in \{-1, +1\}$

---

## 3. Cách thức tải và xử lý dữ liệu
- Dữ liệu được tải tự động và nạp thông qua script `data/download_data.py` sử dụng hàm `sklearn.datasets.load_svmlight_file`.
- Ma trận $X$ được lưu trữ dưới dạng ma trận thưa `scipy.sparse.csr_matrix` để tối ưu bộ nhớ và thời gian nhân ma trận - vector $O(\text{nnz})$.
- Nhãn $y$ được ép kiểu về số thực `float64` nhận hai giá trị duy nhất $\{-1.0, 1.0\}$.
- Hằng số độ trơn $L = \frac{\lambda_{\max}(X^\top X)}{4n} + \lambda$ được tính bằng `scipy.sparse.linalg.svds`.
- Nghiệm chuẩn tham chiếu $f^*$ được tính bằng SciPy L-BFGS-B với ngưỡng dừng siêu chặt `gtol=1e-12`, `ftol=1e-18`.

