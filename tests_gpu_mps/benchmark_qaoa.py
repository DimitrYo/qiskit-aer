import time
import psutil
import os
import GPUtil
from qiskit import QuantumCircuit
from qiskit.circuit.library import QAOAAnsatz
from qiskit.quantum_info import SparsePauliOp
from qiskit_aer import AerSimulator

def get_vram_usage():
    try:
        gpus = GPUtil.getGPUs()
        if gpus:
            return gpus[0].memoryUsed
    except Exception:
        pass
    return 0

def benchmark_qaoa(num_qubits=20, reps=2):
    print(f"--- Benchmarking QAOA: {num_qubits} qubits, {reps} layers ---")
    
    # 1. Create a fully connected graph for QAOA
    cost_op = SparsePauliOp.from_list([
        (f"{'I'*i}Z{'I'*(j-i-1)}Z{'I'*(num_qubits-j-2)}", 1.0)
        for i in range(num_qubits) for j in range(i+1, num_qubits)
    ])
    qaoa = QAOAAnsatz(cost_operator=cost_op, reps=reps)
    qc = qaoa.bind_parameters([0.5] * qaoa.num_parameters)
    qc.measure_all()
    
    # 2. Configure simulators
    backends = {
        "CPU (LAPACK)": AerSimulator(method="matrix_product_state"),
        "GPU (cuTensorNet)": AerSimulator(
            method="matrix_product_state",
            device="GPU",
            mps_lapack=False,
            # max_bond_dimension=256 # Optional: test truncation
        )
    }
    
    # 3. Run and measure
    for name, backend in backends.items():
        print(f"\nRunning on {name}...")
        
        start_vram = get_vram_usage()
        start_time = time.time()
        
        try:
            result = backend.run(qc).result()
            exec_time = time.time() - start_time
            end_vram = get_vram_usage()
            
            print(f"Time-to-Solution: {exec_time:.2f} s")
            print(f"Estimated VRAM used: {end_vram - start_vram:.2f} MB")
            print(f"Success: {result.success}")
        except Exception as e:
            print(f"Failed on {name}: {e}")

if __name__ == "__main__":
    benchmark_qaoa(num_qubits=15, reps=1)
    benchmark_qaoa(num_qubits=20, reps=2)
    benchmark_qaoa(num_qubits=25, reps=3)
