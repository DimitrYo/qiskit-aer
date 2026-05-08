#!/bin/bash
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

echo "--- Checking nvcc ---"
nvcc --version

echo "--- Setting up virtual environment ---"
python3 -m venv venv_wsl
source venv_wsl/bin/activate

echo "--- Installing build requirements ---"
pip install --upgrade pip
pip install setuptools wheel scikit-build cmake ninja pybind11 psutil distro packaging

echo "--- Installing qiskit requirements ---"
pip install -r requirements-dev.txt

echo "--- Building Qiskit Aer GPU ---"
export AER_THRUST_BACKEND="CUDA"
export QISKIT_AER_PACKAGE_NAME="qiskit-aer-gpu"
export AER_ENABLE_CUTENSORNET="1"
export DISABLE_CONAN="ON"

pip install -e . -v

echo "--- Running benchmark ---"
python tests_gpu_mps/benchmark_qaoa.py
