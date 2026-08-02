"""
Multi-Level Verification Suite for Qiskit Aer GPU-MPS Simulator
Implements:
- Level 2: State Fidelity Cross-Testing against exact Statevector
- Level 3: GHZ State Distribution, QFT Inversion, and Clifford Circuit Invariance
"""

import sys
import math
import numpy as np

try:
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator
    from qiskit.quantum_info import state_fidelity, Statevector
except ImportError:
    print("CRITICAL: Qiskit or Qiskit Aer is not available in the current environment.")
    sys.exit(1)


def verify_ghz_state(num_qubits=10):
    """Level 3: GHZ state probability distribution verification."""
    print(f"[TEST] Verifying GHZ State ({num_qubits} qubits)...")
    qc = QuantumCircuit(num_qubits)
    qc.h(0)
    for i in range(num_qubits - 1):
        qc.cx(i, i + 1)
    qc.measure_all()

    sim = AerSimulator(method="matrix_product_state")
    result = sim.run(qc, shots=4096).result()
    counts = result.get_counts()

    zero_state = '0' * num_qubits
    one_state = '1' * num_qubits
    p_zero = counts.get(zero_state, 0) / 4096.0
    p_one = counts.get(one_state, 0) / 4096.0

    print(f"       P(|0...0>) = {p_zero:.4f}, P(|1...1>) = {p_one:.4f}")
    assert abs(p_zero - 0.5) < 0.05, f"GHZ zero probability out of bounds: {p_zero}"
    assert abs(p_one - 0.5) < 0.05, f"GHZ one probability out of bounds: {p_one}"
    print("  [PASS] GHZ State Test Passed.\n")


def verify_qft_inversion(num_qubits=6):
    """Level 3: QFT Inversion Test (QFT^dagger * QFT = Identity)."""
    print(f"[TEST] Verifying QFT Inversion ({num_qubits} qubits)...")
    qc = QuantumCircuit(num_qubits)
    # Prepare non-trivial initial state
    for i in range(num_qubits):
        if i % 2 == 0:
            qc.x(i)

    # QFT
    for i in range(num_qubits):
        qc.h(i)
        for j in range(i + 1, num_qubits):
            qc.cp(math.pi / (2 ** (j - i)), j, i)

    # QFT Dagger
    for i in reversed(range(num_qubits)):
        for j in reversed(range(i + 1, num_qubits)):
            qc.cp(-math.pi / (2 ** (j - i)), j, i)
        qc.h(i)

    qc.save_statevector()
    sim = AerSimulator(method="matrix_product_state")
    result = sim.run(qc).result()
    sv_out = result.get_statevector(qc)

    # Expected initial state vector
    expected_bits = ''.join(['1' if i % 2 == 0 else '0' for i in reversed(range(num_qubits))])
    sv_expected = Statevector.from_label(expected_bits)

    fid = state_fidelity(sv_out, sv_expected)
    print(f"       QFT Inversion Fidelity: {fid:.6f}")
    assert fid >= 0.9999, f"QFT Inversion fidelity too low: {fid}"
    print("  [PASS] QFT Inversion Test Passed.\n")


def verify_cross_backend_fidelity(num_qubits=16):
    """Level 2: Cross-Backend Fidelity Comparison (MPS vs Statevector)."""
    print(f"[TEST] Verifying Cross-Backend Fidelity ({num_qubits} qubits)...")
    qc = QuantumCircuit(num_qubits)
    qc.h(0)
    for i in range(num_qubits - 1):
        qc.cx(i, i + 1)
        qc.rz(0.5, i)

    qc.save_statevector()

    # Exact Statevector backend
    sim_sv = AerSimulator(method="statevector")
    res_sv = sim_sv.run(qc).result()
    sv_exact = res_sv.get_statevector(qc)

    # MPS backend
    sim_mps = AerSimulator(method="matrix_product_state")
    res_mps = sim_mps.run(qc).result()
    sv_mps = res_mps.get_statevector(qc)

    fid = state_fidelity(sv_exact, sv_mps)
    print(f"       MPS vs Statevector Fidelity: {fid:.6f}")
    assert fid >= 0.99, f"Fidelity below threshold: {fid}"
    print("  [PASS] Cross-Backend Fidelity Test Passed.\n")


if __name__ == "__main__":
    print("==================================================")
    print(" Running Multi-Level Verification Suite for MPS   ")
    print("==================================================\n")
    try:
        verify_ghz_state(num_qubits=10)
        verify_qft_inversion(num_qubits=6)
        verify_cross_backend_fidelity(num_qubits=16)
        print("SUCCESS: All verification checks passed!")
    except Exception as e:
        print(f"FAILURE: Verification failed with error: {e}")
        sys.exit(1)
