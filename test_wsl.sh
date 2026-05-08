#!/bin/bash
# Налаштування шляхів CUDA
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

echo "--- Активація середовища ---"
if [ ! -d "venv_wsl" ]; then
    echo "Помилка: venv_wsl не знайдено. Спочатку запустіть build_wsl.sh"
    exit 1
fi
source venv_wsl/bin/activate

echo "--- Встановлення бібліотеки у venv ---"
# Встановлення скомпільованої бібліотеки
if pip install --no-build-isolation -e .; then
    echo "Бібліотека успішно встановлена."
else
    echo "Помилка встановлення бібліотеки!"
    exit 1
fi

echo "--- Запуск тесту ---"
if python3 tests_gpu_mps/benchmark_qaoa.py; then
    echo "--- Тести пройдено успішно! ---"
    exit 0
else
    echo "--- Помилка виконання тестів! ---"
    exit 1
fi
