#!/bin/bash
# Налаштування шляхів CUDA
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

echo "--- Підготовка середовища WSL ---"
# Створення venv якщо його немає
if [ ! -d "venv_wsl" ]; then
    python3 -m venv venv_wsl
fi
source venv_wsl/bin/activate

# Встановлення необхідних інструментів (без зайвого виводу)
pip install -q --upgrade pip
pip install -q setuptools wheel scikit-build cmake ninja pybind11 psutil distro packaging gputil

# Встановлення залежностей Qiskit
pip install -q -r requirements-dev.txt

echo "--- Збірка Qiskit Aer GPU (cuTensorNet) ---"
# Налаштування параметрів збірки
export AER_THRUST_BACKEND="CUDA"
export QISKIT_AER_PACKAGE_NAME="qiskit-aer-gpu"
export AER_ENABLE_CUTENSORNET="1"
export DISABLE_CONAN="ON"

# Збірка "inplace" щоб бінарні файли були в локальній папці qiskit_aer/
# Це вирішує проблему ModuleNotFoundError при запуску з кореня
python3 setup.py build_ext --inplace -- -GNinja

# Остаточне встановлення у venv
pip install --no-build-isolation -e .

echo "--- Запуск тесту ---"
python3 tests_gpu_mps/benchmark_qaoa.py
