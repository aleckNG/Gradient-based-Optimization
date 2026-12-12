"""
================================================================================
BÀI TOÁN HỒI QUY LOGISTIC CÓ PHẠT L2 (TIER 2 - BÀI TOÁN TẦNG 2)
================================================================================
Sinh viên thực hiện: Nguyễn Đình Nam (MSSV 2412172) - Phần N
Đồ án: Cài đặt, khảo sát và so sánh thực nghiệm các thuật toán tối ưu dựa trên
       gradient trong học máy.

Mô tả bài toán:
Hồi quy Logistic có phạt L2 là bài toán lồi mạnh (strongly convex) và trơn (smooth):
    f(w) = (1 / n) * sum_{i=1}^n log(1 + exp(-y_i * x_i^T w)) + (lambda / 2) * ||w||_2^2
Trong đó:
    - X: ma trận mẫu dữ liệu kích thước (n, d), hỗ trợ cả dense NumPy array
         và sparse CSR matrix (SciPy).
    - y: vector nhãn nhị phân thuộc {-1, +1}^n.
    - lambda: hệ số điều chuẩn L2 (lambda > 0).

Mục đích trong đồ án (Mục 4 & Mục 8.2):
    1. Đóng vai trò cầu nối giữa lý thuyết thuần túy (Tầng 1) và bài toán thực tế.
    2. Các hằng số lý thuyết mu và L tính được chính xác từ dữ liệu.
    3. Hỗ trợ dữ liệu đặc trưng thưa (sparse) như w8a, rcv1 để làm nổi bật ưu thế
       thích nghi theo từng tọa độ của AdaGrad.
    4. Tìm nghiệm tham chiếu f* ở độ chính xác cực cao (gtol=1e-12, ftol=1e-18)
       bằng L-BFGS-B để vẽ đồ thị sai số log(f(w_k) - f*) không bị bẹt đáy.
================================================================================
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.optimize as opt


class LogisticRegressionProblem:
    """
    L2-regularized Logistic Regression problem (Tier 2).
    f(w) = (1/n) * sum_{i=1}^n log(1 + exp(-y_i * x_i^T w)) + (lambda / 2) * ||w||_2^2
    Labels y in {-1, +1}.
    Supports both dense NumPy arrays and SciPy sparse matrices (e.g. CSR).
    """

    def __init__(self, X, y, reg_lambda: float = 1e-3):
        """
        Khởi tạo bài toán với ma trận đặc trưng X và nhãn y.

        Tham số:
            X: np.ndarray hoặc sp.spmatrix (kích thước n_samples x n_features).
            y: vector nhãn (độ dài n_samples). Tự động ánh xạ về {-1.0, +1.0}.
            reg_lambda: hệ số phạt L2 (mặc định 1e-3).
        """
        self.n_samples, self.n_features = X.shape
        self.reg_lambda = float(reg_lambda)

        # Chuẩn hóa nhãn y: đảm bảo vector số thực 1D nhận giá trị trong {-1.0, +1.0}
        self.y = np.asarray(y, dtype=np.float64).flatten()
        if not np.all(np.isin(self.y, [-1.0, 1.0])):
            # Tự động chuyển đổi nhãn 0/1 thành -1/+1 nếu dữ liệu đầu vào dùng quy ước {0, 1}
            self.y = np.where(self.y > 0, 1.0, -1.0)

        self.X = X
        # Ghi nhận cờ ma trận thưa để áp dụng phép nhân ma trận thưa tối ưu O(nnz)
        self.is_sparse = sp.issparse(X)

        # Bộ nhớ đệm (cache) cho nghiệm tối ưu tham chiếu và các hằng số lý thuyết
        self._f_star = None
        self._w_star = None
        self._L = None
        # Với bài toán logistic có phạt L2, hàm mất mát gốc là lồi (convex),
        # cộng thêm số hạng (lambda / 2) * ||w||_2^2 làm cho bài toán trở nên lồi mạnh
        # với hằng số lồi mạnh đúng bằng lambda: mu = lambda.
        self._mu = self.reg_lambda

    @property
    def mu(self) -> float:
        """
        Hằng số lồi mạnh (Strong Convexity parameter):
        Do hàm log-loss lồi (Hessian >= 0), Hessian của toàn bộ hàm mục tiêu
        thỏa mãn: nabla^2 f(w) >= lambda * I.
        Do đó: mu = lambda.
        """
        return self._mu

    @property
    def L(self) -> float:
        """
        Hằng số Lipschitz gradient (Smoothness parameter):
        Tính chặn trên lý thuyết theo công thức Mục 8.2:
            L = lambda_max(X^T X) / (4n) + lambda
        """
        if self._L is None:
            self._compute_theoretical_constants()
        return self._L

    def _compute_theoretical_constants(self):
        """
        Tính toán hằng số độ trơn L:
            nabla^2 f(w) = (1/n) * X^T * D(w) * X + lambda * I
        Trong đó D(w) là ma trận đường chéo với phần tử D_ii = sigma(z_i) * (1 - sigma(z_i)).
        Vì 0 < sigma(z) < 1, giá trị lớn nhất của hàm bậc hai p * (1 - p) là 1/4 (tại p = 1/2).
        Do đó ma trận Hessian luôn bị chặn trên bởi:
            nabla^2 f(w) <= (1 / (4n)) * X^T X + lambda * I
        Suy ra:
            L = lambda_max(X^T X) / (4n) + lambda.
        """
        if self.is_sparse:
            # Đối với ma trận thưa kích thước lớn, việc tính trực tiếp X^T @ X sẽ làm bùng nổ
            # bộ nhớ (trở thành ma trận dày). Thay vào đó, ta sử dụng mối liên hệ giữa
            # trị riêng của X^T X và trị suy biến (singular value) của X:
            # lambda_max(X^T X) = (sigma_max(X))^2.
            # spla.svds tìm giá trị suy biến lớn nhất thông qua phép lặp Lanczos / Arnoldi.
            try:
                _, s, _ = spla.svds(self.X, k=1, which='LM')
                max_eigenval = float(s[0] ** 2)
            except Exception:
                # Nếu svds không hội tụ, sử dụng thuật toán lặp lũy thừa dự phòng
                max_eigenval = self._power_iteration_eigenval()
        else:
            # Đối với ma trận dày số chiều vừa phải (d <= 1000)
            if self.n_features <= 1000:
                gram = self.X.T @ self.X
                eigenvals = np.linalg.eigvalsh(gram)
                max_eigenval = float(eigenvals[-1])
            else:
                max_eigenval = self._power_iteration_eigenval()

        self._L = (max_eigenval / (4.0 * self.n_samples)) + self.reg_lambda

    def _power_iteration_eigenval(self, n_iter: int = 50) -> float:
        """
        Thuật toán lặp lũy thừa (Power Iteration) để xấp xỉ trị riêng lớn nhất của X^T X
        mà không cần tạo ma trận Gram:
            v_{k+1} = (X^T (X v_k)) / ||X^T (X v_k)||
        Độ phức tạp mỗi bước: O(nnz(X)).
        """
        rng = np.random.default_rng(42)
        v = rng.standard_normal(self.n_features)
        v /= np.linalg.norm(v)

        for _ in range(n_iter):
            # Tính toán hai lần nhân vector để tránh tạo ma trận X^T X
            if self.is_sparse:
                Xv = self.X.dot(v)
                v_next = self.X.T.dot(Xv)
            else:
                Xv = self.X @ v
                v_next = self.X.T @ Xv
            norm = np.linalg.norm(v_next)
            if norm == 0:
                return 1.0
            v = v_next / norm

        return float(norm)

    def loss(self, w: np.ndarray, batch_indices: np.ndarray = None, idx: np.ndarray = None) -> float:
        # `idx` is a short alias for `batch_indices` (used by some experiment scripts)
        if batch_indices is None:
            batch_indices = idx
        """
        Tính giá trị hàm mất mát f(w).

        Công thức:
            f(w) = (1/n) * sum_{i=1}^n log(1 + exp(-y_i * x_i^T w)) + (lambda / 2) * ||w||_2^2

        Ổn định số học:
            Đặt margin = y_i * (x_i^T w).
            Ta có: log(1 + exp(-margin)) được tính bằng `np.logaddexp(0.0, -margins)`.
            Hàm này tự động xử lý khi margin rất lớn (tránh tràn số exp) hoặc rất âm
            mà không làm mất độ chính xác.

        Hỗ trợ:
            Nếu batch_indices được cấp, chỉ tính toán mất mát trên minibatch đó.
        """
        w = np.asarray(w, dtype=np.float64).flatten()
        if batch_indices is None:
            X_sub = self.X
            y_sub = self.y
            n_sub = self.n_samples
        else:
            X_sub = self.X[batch_indices]
            y_sub = self.y[batch_indices]
            n_sub = len(batch_indices)

        # Tính tích vô hướng X @ w (áp dụng dot cho sparse CSR matrix)
        if self.is_sparse:
            z = X_sub.dot(w)
        else:
            z = X_sub @ w

        # margin_i = y_i * (x_i^T w)
        margins = y_sub * z

        # log(1 + exp(-margin)) = logaddexp(0, -margin)
        losses = np.logaddexp(0.0, -margins)
        data_loss = np.mean(losses)

        # Số hạng điều chuẩn L2: (lambda / 2) * ||w||_2^2
        reg_loss = 0.5 * self.reg_lambda * np.sum(w ** 2)

        return float(data_loss + reg_loss)

    def grad(self, w: np.ndarray, batch_indices: np.ndarray = None, idx: np.ndarray = None) -> np.ndarray:
        # `idx` is a short alias for `batch_indices` (used by some experiment scripts)
        if batch_indices is None:
            batch_indices = idx
        """
        Tính gradient chính xác nabla f(w).

        Đạo hàm giải tích:
            d/dw [log(1 + exp(-y_i * x_i^T w))]
                = (-y_i * x_i * exp(-y_i * x_i^T w)) / (1 + exp(-y_i * x_i^T w))
                = -y_i * x_i * (1 / (1 + exp(y_i * x_i^T w)))
                = -y_i * x_i * sigmoid(-y_i * x_i^T w)

            nabla f(w) = (1/n) * sum_{i=1}^n [-y_i * sigmoid(-y_i * x_i^T w) * x_i] + lambda * w
                       = (1/n) * X^T [ -y * sigmoid(-y * (X w)) ] + lambda * w

        Ổn định số học cho Sigmoid:
            Với u = -margin:
            - Nếu u >= 0: sigmoid(u) = exp(u) / (1 + exp(u))  [tránh tràn số exp(-u)]
            - Nếu u < 0:  sigmoid(u) = 1 / (1 + exp(-u))
        """
        w = np.asarray(w, dtype=np.float64).flatten()
        if batch_indices is None:
            X_sub = self.X
            y_sub = self.y
            n_sub = self.n_samples
        else:
            X_sub = self.X[batch_indices]
            y_sub = self.y[batch_indices]
            n_sub = len(batch_indices)

        if self.is_sparse:
            z = X_sub.dot(w)
        else:
            z = X_sub @ w

        margins = y_sub * z

        # Tính toán sigmoid(-margins) an toàn tuyệt đối về mặt số học
        probs = np.empty_like(margins)
        pos_mask = margins >= 0
        neg_mask = ~pos_mask
        # Khi margin >= 0: -margin <= 0 -> 1 / (1 + exp(margin))
        probs[pos_mask] = np.exp(-margins[pos_mask]) / (1.0 + np.exp(-margins[pos_mask]))
        # Khi margin < 0: -margin > 0 -> exp(-margin) / (1 + exp(-margin))
        probs[neg_mask] = 1.0 / (1.0 + np.exp(margins[neg_mask]))

        # Hệ số trọng số cho từng hàng mẫu: coeffs_i = -y_i * sigmoid(-y_i * x_i^T w) / n
        coeffs = -y_sub * probs / n_sub

        # Nhân với ma trận chuyển vị X^T để lấy tổng có trọng số của các vector đặc trưng
        if self.is_sparse:
            grad_data = X_sub.T.dot(coeffs)
            if sp.issparse(grad_data):
                grad_data = grad_data.toarray().flatten()
            else:
                grad_data = grad_data.flatten()
        else:
            grad_data = X_sub.T @ coeffs

        # Cộng thêm đạo hàm của số hạng điều chuẩn L2: lambda * w
        grad_full = grad_data + self.reg_lambda * w
        return grad_full

    def compute_optimal_reference(self, maxiter: int = 5000, gtol: float = 1e-12, ftol: float = 1e-18):
        """
        Tìm nghiệm tối ưu tham chiếu f* và w* với độ chính xác cực cao (Mục 8.2).

        Lý do kỹ thuật (Trích tài liệu đề tài):
            "Ngưỡng dừng phải chặt hơn mặc định rất nhiều: đặt gtol=1e-12 và ftol=1e-18,
             rồi kiểm tra lại ||nabla f|| tại nghiệm thu được. Với gtol mặc định (1e-5),
             f* lệch khoảng 1e-9 so với giá trị đúng, nên đường f(x_k) - f* sẽ bẹt ở mức 1e-9
             trong khi thuật toán vẫn đang hội tụ — đúng cái hiện tượng mà bước này sinh ra để tránh."

        Công cụ: SciPy L-BFGS-B (chỉ dùng làm thước đo chuẩn, không so sánh trong đồ án).
        """
        w0 = np.zeros(self.n_features, dtype=np.float64)

        # Hàm tính đồng thời loss và gradient cho bộ giải L-BFGS-B
        def fun_and_grad(w):
            f_val = self.loss(w)
            g_val = self.grad(w)
            return f_val, g_val

        res = opt.minimize(
            fun=fun_and_grad,
            x0=w0,
            method='L-BFGS-B',
            jac=True,
            options={'maxiter': maxiter, 'gtol': gtol, 'ftol': ftol}
        )

        self._w_star = res.x
        self._f_star = float(res.fun)
        grad_norm = float(np.linalg.norm(self.grad(self._w_star)))

        return {
            'w_star': self._w_star,
            'f_star': self._f_star,
            'grad_norm': grad_norm,
            'success': res.success,
            'nit': res.nit
        }

    @property
    def f_star(self) -> float:
        """
        Giá trị tối ưu tham chiếu f* (tính toán lười - lazy evaluation).
        Được gọi khi vẽ đồ thị độ nhạy hoặc đường cong log(f(w_k) - f*).
        """
        if self._f_star is None:
            res = self.compute_optimal_reference()
            self._f_star = res['f_star']
        return self._f_star
