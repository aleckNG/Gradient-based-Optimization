#!/usr/bin/env bash
set -e

echo "=========================================================="
echo "  TỐI ƯU HÓA DỰA TRÊN GRADIENT TRONG HỌC MÁY - PHẦN N     "
echo "  Sinh viên: Nguyễn Đình Nam (MSSV 2412172)               "
echo "=========================================================="

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON="${SCRIPT_DIR}/.venv/bin/python"
PYTEST="${SCRIPT_DIR}/.venv/bin/pytest"
export PYTHONPATH="${SCRIPT_DIR}"
export MPLCONFIGDIR="/tmp"

echo ""
echo "[1/4] Chạy bộ kiểm thử tự động (Unit Tests)..."
"$PYTEST" tests/ -v

echo ""
echo "[2/4] Kiểm tra dữ liệu thực nghiệm w8a..."
if [ ! -f "data/w8a" ]; then
    echo "Tải dữ liệu w8a..."
    "$PYTHON" data/download_data.py
fi

echo ""
echo "[3/4] Chạy các thí nghiệm của Phần N..."
echo "-> Chạy Thí nghiệm 4 (AdaGrad decay vs RMSProp)..."
"$PYTHON" experiments/exp04_adagrad_decay.py

echo "-> Chạy Thí nghiệm 5 (Adam bias correction)..."
"$PYTHON" experiments/exp05_adam_bias_correction.py

echo "-> Chạy Thí nghiệm 6 (Fair Tuning & LR Sensitivity)..."
"$PYTHON" experiments/exp06_fair_tuning.py

echo "-> Chạy Thí nghiệm 7 (Phản ví dụ Adam & AMSGrad)..."
"$PYTHON" experiments/exp07_adam_counterexample.py

echo ""
echo "[4/4] Kiểm tra các sản phẩm đầu ra..."
echo "Số tệp JSON nhật ký trong results/: $(ls -1 results/ | wc -l)"
echo "Các tệp đồ thị trong figures/:"
ls -lh figures/

echo ""
echo "=========================================================="
echo "  HOÀN THÀNH TOÀN BỘ QUY TRÌNH THỰC NGHIỆM THÀNH CÔNG!    "
echo "=========================================================="
