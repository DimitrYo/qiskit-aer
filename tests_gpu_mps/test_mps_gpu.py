import unittest
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit.quantum_info import Statevector

class TestGPUMPS(unittest.TestCase):
    def setUp(self):
        self.backend_cpu = AerSimulator(method="matrix_product_state")
        self.backend_gpu = AerSimulator(method="matrix_product_state", device="GPU")

    def test_correctness_random_circuit(self):
        """Перевіряє, що результати симуляції на GPU збігаються з CPU для невеликої схеми."""
        from qiskit.circuit.random import random_circuit
        
        # Створюємо випадкову квантову схему
        qc = random_circuit(num_qubits=8, depth=10, measure=False, seed=42)
        qc.save_statevector()

        res_cpu = self.backend_cpu.run(qc).result()
        res_gpu = self.backend_gpu.run(qc).result()

        self.assertTrue(res_cpu.success, "CPU simulation failed")
        self.assertTrue(res_gpu.success, "GPU simulation failed")

        sv_cpu = res_cpu.get_statevector()
        sv_gpu = res_gpu.get_statevector()

        # Statevectors should be almost exactly the same
        fidelity = sv_cpu.probabilities_dict()
        fidelity_gpu = sv_gpu.probabilities_dict()
        
        # We can just check that statevectors are equivalent
        self.assertTrue(sv_cpu.equiv(sv_gpu, atol=1e-8), "Statevectors do not match between CPU and GPU")

    def test_truncation_fidelity(self):
        """
        Перевіряє поведінку симулятора при заданні max_bond_dimension.
        Схема генерує високу заплутаність.
        """
        from qiskit.circuit.random import random_circuit
        
        # Схема, яка сильно заплутує кубіти і вимагає великого bond dimension
        qc = random_circuit(num_qubits=12, depth=15, measure=False, seed=100)
        qc.save_statevector()

        # 1. Exact simulation (no truncation)
        res_exact = self.backend_gpu.run(qc).result()
        sv_exact = res_exact.get_statevector()

        # 2. Truncated simulation
        backend_trunc = AerSimulator(
            method="matrix_product_state", 
            device="GPU",
            matrix_product_state_max_bond_dimension=16
        )
        res_trunc = backend_trunc.run(qc).result()
        sv_trunc = res_trunc.get_statevector()

        # 3. Check fidelity is less than 1.0 (truncation occurred) but greater than 0
        from qiskit.quantum_info import state_fidelity
        fid = state_fidelity(sv_exact, sv_trunc)
        
        # It should not be exactly 1.0 because we forced a small bond dimension
        self.assertTrue(fid < 0.9999, f"Fidelity is too high ({fid}), truncation might not have occurred.")
        self.assertTrue(fid > 0.1, f"Fidelity is too low ({fid}), simulation might be completely broken.")
        print(f"\nTruncation Fidelity (max_bond_dimension=16): {fid:.4f}")

if __name__ == '__main__':
    unittest.main()
