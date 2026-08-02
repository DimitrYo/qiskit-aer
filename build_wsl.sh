#!/bin/bash
# Налаштування шляхів CUDA
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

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

# Вказуємо CMake, де шукати бібліотеки Python (наш venv)
export AER_PYTHON_CUDA_ROOT="$PWD/venv_wsl"

# Примушуємо CMake ігнорувати Windows-шляхи Anaconda
export CMAKE_PREFIX_PATH="/usr"

# Збірка "inplace"
if python3 setup.py build_ext --inplace -- -GNinja -DCMAKE_FIND_ROOT_PATH="/usr" -DAER_PYTHON_CUDA_ROOT="$PWD/venv_wsl"; then
    echo "--- Збірка успішна! ---"
    exit 0
else
    echo "--- Помилка збірки! ---"
    exit 1
fi
