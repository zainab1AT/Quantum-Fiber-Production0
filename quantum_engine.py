"""
Quantum Engine for Cellulose Fiber Optimization
================================================
Implements QAOA, Grover's Algorithm, and VQE for optimizing
cellulose-based yarn production parameters from olive pomace (jift).

Uses Qiskit for circuit construction/visualization when available,
with pure-numpy statevector fallback for guaranteed operation.

12-qubit encoding:  4 parameters × 3 qubits each = 4,096 candidate states.

Author:  Quantum & AI Competition Team — 2026
"""

import numpy as np
from scipy.optimize import minimize
from typing import Dict, List, Optional, Tuple
import time
import json

# ---------------------------------------------------------------------------
# Qiskit availability (optional — everything works without it)
# ---------------------------------------------------------------------------
try:
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    QISKIT_AVAILABLE = True
except ImportError:
    QISKIT_AVAILABLE = False

# ---------------------------------------------------------------------------
# Parameter encoding  (12 qubits)
# ---------------------------------------------------------------------------
# Each parameter is discretized into 8 levels → 3 qubits each.
# 4 key parameters → 12 qubits → 2^12 = 4,096 candidate states.

CELLULOSE_LEVELS   = [25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0, 60.0]   # Cellulose content (%)
TEMPERATURE_LEVELS = [55.0, 65.0, 75.0, 85.0, 95.0, 105.0, 115.0, 125.0] # Processing temp (°C)
NAOH_LEVELS        = [3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]          # NaOH concentration (%)
COTTON_LEVELS      = [10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0]   # Cotton blend (%)

# Fixed parameters (not qubit-encoded)
TENSION_DEFAULT = 2.5     # Spinning tension (N)
TIME_DEFAULT    = 120.0   # Processing time (min)

# Number of qubits per parameter
BITS_PER_PARAM = 3


class FiberQuantumEngine:
    """
    Quantum computing engine for fiber parameter optimization.

    Encodes 4 key discrete process parameters into 12 qubits:
      q0 -q2  → cellulose content level  (8 levels)
      q3 -q5  → temperature level        (8 levels)
      q6 -q8  → NaOH concentration level (8 levels)
      q9 -q11 → cotton blend level       (8 levels)

    Search space: 8 × 8 × 8 × 8 = 4,096 candidate states.

    Provides:
      - QAOA (Quantum Approximate Optimization Algorithm)
      - Grover's Algorithm (feasibility search)
      - VQE  (Variational Quantum Eigensolver for molecular modelling)
    """

    def __init__(self, n_qubits: int = 12):
        self.n_qubits = n_qubits
        self.dim = 2 ** n_qubits
        self._cost_landscape: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Parameter encoding / decoding
    # ------------------------------------------------------------------

    def _decode_state(self, state_idx: int) -> Dict[str, float]:
        """Decode a computational basis state index into physical parameters.

        12-bit binary:
          bits[0:3]  → cellulose level (0-7)
          bits[3:6]  → temperature level (0-7)
          bits[6:9]  → NaOH level (0-7)
          bits[9:12] → cotton level (0-7)
        """
        bits = format(state_idx, f'0{self.n_qubits}b')
        cel_idx  = min(int(bits[0:3], 2), len(CELLULOSE_LEVELS) - 1)
        tmp_idx  = min(int(bits[3:6], 2), len(TEMPERATURE_LEVELS) - 1)
        nao_idx  = min(int(bits[6:9], 2), len(NAOH_LEVELS) - 1)
        cot_idx  = min(int(bits[9:12], 2), len(COTTON_LEVELS) - 1)
        return {
            'cellulose_pct':  CELLULOSE_LEVELS[cel_idx],
            'temperature_c':  TEMPERATURE_LEVELS[tmp_idx],
            'naoh_pct':       NAOH_LEVELS[nao_idx],
            'cotton_pct':     COTTON_LEVELS[cot_idx],
            'tension_n':      TENSION_DEFAULT,
            'time_min':       TIME_DEFAULT,
        }

    # ------------------------------------------------------------------
    # Physics-based quality model
    # ------------------------------------------------------------------

    def _fiber_properties(self, p: Dict[str, float]) -> Dict[str, float]:
        """Compute realistic fiber properties from process parameters.

        Now includes cotton % as a qubit-encoded variable, which
        significantly affects strength, softness, and cost.
        """
        cel    = p['cellulose_pct']
        temp   = p['temperature_c']
        naoh   = p['naoh_pct']
        cotton = p['cotton_pct']

        # Tensile strength (MPa): peaks near cel≈50%, temp≈95°C, naoh≈7%, cotton≈30%
        strength = (
            42.0
            * np.exp(-0.0018 * (cel - 50) ** 2)
            * np.exp(-0.0006 * (temp - 95) ** 2)
            * np.exp(-0.012  * (naoh - 7) ** 2)
            * np.exp(-0.0008 * (cotton - 30) ** 2)
        )

        # Elongation at break (%): favours lower cellulose, moderate temp, higher cotton
        elongation = (
            20.0
            * np.exp(-0.0010 * (cel - 38) ** 2)
            * np.exp(-0.0004 * (temp - 85) ** 2)
            * max(0.3, 1.0 - 0.02 * naoh)
            * (1.0 + 0.005 * (cotton - 25))
        )

        # Uniformity index (0-1): tighter at controlled conditions, improved by cotton
        uniformity = (
            0.92
            * np.exp(-0.0002 * (temp - 82) ** 2)
            * np.exp(-0.005  * (naoh - 6.5) ** 2)
            * np.exp(-0.0005 * (cel - 45) ** 2)
            * (1.0 + 0.002 * (cotton - 20))
        )
        uniformity = float(np.clip(uniformity, 0.40, 0.98))

        # Processing cost ($/kg): realistic local production costs (cotton adds cost)
        cost = 1.0 + 0.01 * temp + 0.08 * naoh + 0.008 * cel + 0.012 * cotton

        return {
            'tensile_strength_mpa': round(float(strength), 2),
            'elongation_pct':       round(float(elongation), 2),
            'uniformity_index':     round(float(uniformity), 4),
            'cost_per_kg':          round(float(cost), 2),
        }

    def _quality_score(self, p: Dict[str, float]) -> float:
        """Composite quality metric (higher is better)."""
        pr = self._fiber_properties(p)
        return float(
            0.35 * pr['tensile_strength_mpa']
            + 0.20 * pr['elongation_pct']
            + 15.0 * pr['uniformity_index']
            - 2.5  * pr['cost_per_kg']
        )

    def _compute_cost_landscape(self) -> np.ndarray:
        """Precompute quality scores for all 2^n basis states."""
        if self._cost_landscape is not None:
            return self._cost_landscape
        costs = np.zeros(self.dim)
        for i in range(self.dim):
            costs[i] = self._quality_score(self._decode_state(i))
        self._cost_landscape = costs
        return costs

    # ==================================================================
    #  QAOA  —  Quantum Approximate Optimization Algorithm
    # ==================================================================

    def _apply_rx(self, state: np.ndarray, qubit: int, angle: float) -> np.ndarray:
        """Apply RX(angle) to *qubit* in statevector *state*."""
        n = self.n_qubits
        cos_h = np.cos(angle / 2.0)
        sin_h = np.sin(angle / 2.0)
        new = np.copy(state)
        for i in range(len(state)):
            j = i ^ (1 << (n - 1 - qubit))
            if i < j:
                a, b = state[i], state[j]
                new[i] = cos_h * a - 1j * sin_h * b
                new[j] = -1j * sin_h * a + cos_h * b
        return new

    def _qaoa_statevector(
        self, gammas: np.ndarray, betas: np.ndarray, costs: np.ndarray
    ) -> np.ndarray:
        """Build QAOA state |γ,β⟩ = ∏[e^{-iβB} e^{-iγC}] |+⟩^n."""
        state = np.ones(self.dim, dtype=complex) / np.sqrt(self.dim)
        for gamma, beta in zip(gammas, betas):
            # Cost layer: e^{-iγ C}  (diagonal in comp. basis)
            state *= np.exp(-1j * gamma * costs)
            # Mixer layer: ∏_q Rx_q(2β)
            for q in range(self.n_qubits):
                state = self._apply_rx(state, q, 2.0 * beta)
        return state

    def _qaoa_circuit_text(self, p_layers: int, gammas=None, betas=None) -> str:
        """Return a human-readable QAOA circuit diagram."""
        if QISKIT_AVAILABLE:
            try:
                qc = QuantumCircuit(self.n_qubits, self.n_qubits)
                qc.h(range(self.n_qubits))
                for layer in range(p_layers):
                    qc.barrier(label=f'C(γ{layer+1})')
                    for i in range(self.n_qubits):
                        qc.rz(gammas[layer] if gammas is not None else 0.5, i)
                    for i in range(0, self.n_qubits - 1):
                        qc.cx(i, i + 1)
                    qc.barrier(label=f'M(β{layer+1})')
                    for i in range(self.n_qubits):
                        qc.rx(betas[layer] if betas is not None else 0.5, i)
                qc.measure(range(self.n_qubits), range(self.n_qubits))
                return str(qc.draw(output='text'))
            except Exception:
                pass
        # Fallback text diagram
        lines = []
        for q in range(self.n_qubits):
            line = f'q{q}: ──H──'
            for l in range(p_layers):
                line += f'Rz(γ{l+1})──●──Rx(β{l+1})──'
            line += 'M'
            lines.append(line)
        return '\n'.join(lines)

    def run_qaoa(self, p_layers: int = 2, max_iter: int = 80) -> Dict:
        """
        Run full QAOA optimisation loop.

        Returns top-5 candidates, convergence history, circuit diagram,
        and comparison with classical brute-force.
        """
        t0 = time.time()
        costs = self._compute_cost_landscape()

        # Normalize for stable optimization
        c_min, c_max = float(np.min(costs)), float(np.max(costs))
        c_range = c_max - c_min if c_max != c_min else 1.0
        norm = (costs - c_min) / c_range

        convergence: List[float] = []

        def objective(params):
            g = params[:p_layers]
            b = params[p_layers:]
            sv = self._qaoa_statevector(g, b, norm)
            probs = np.abs(sv) ** 2
            exp_val = -float(np.dot(probs, costs))   # maximise quality
            convergence.append(float(-exp_val))
            return exp_val

        # Multi-start for robustness
        best = None
        for _ in range(5):
            x0 = np.random.uniform(0, 2 * np.pi, 2 * p_layers)
            res = minimize(objective, x0, method='COBYLA',
                           options={'maxiter': max_iter})
            if best is None or res.fun < best.fun:
                best = res

        opt_g = best.x[:p_layers]
        opt_b = best.x[p_layers:]
        final_sv = self._qaoa_statevector(opt_g, opt_b, norm)
        probs = np.abs(final_sv) ** 2

        # Top 5 candidates
        top_idx = np.argsort(probs)[::-1][:5]
        candidates = []
        for idx in top_idx:
            p = self._decode_state(int(idx))
            candidates.append({
                'state_index':  int(idx),
                'binary':       format(int(idx), f'0{self.n_qubits}b'),
                'probability':  round(float(probs[idx]), 6),
                'parameters':   p,
                'properties':   self._fiber_properties(p),
                'quality_score': round(self._quality_score(p), 3),
            })

        # Classical brute-force comparison
        classical_best = int(np.argmax(costs))
        classical_params = self._decode_state(classical_best)

        elapsed = round(time.time() - t0, 3)

        return {
            'algorithm':           'QAOA',
            'n_qubits':            self.n_qubits,
            'p_layers':            p_layers,
            'search_space_size':   self.dim,
            'optimization_time_s': elapsed,
            'optimal_gammas':      opt_g.tolist(),
            'optimal_betas':       opt_b.tolist(),
            'top_candidates':      candidates,
            'convergence':         convergence[-60:],
            'circuit_diagram':     self._qaoa_circuit_text(p_layers, opt_g, opt_b),
            'classical_best': {
                'state_index':   classical_best,
                'parameters':    classical_params,
                'properties':    self._fiber_properties(classical_params),
                'quality_score': round(float(costs[classical_best]), 3),
                'evaluations':   self.dim,
            },
            'quantum_found_optimal': candidates[0]['state_index'] == classical_best,
            'qiskit_available':      QISKIT_AVAILABLE,
        }

    # ==================================================================
    #  Grover's Algorithm  —  feasibility search
    # ==================================================================

    def run_grover(
        self,
        min_strength:   float = 30.0,
        min_elongation: float = 8.0,
        max_cost:       float = 12.0,
    ) -> Dict:
        """
        Run Grover's algorithm to find parameter sets satisfying
        quality / cost constraints.

        Oracle marks states where:
          strength ≥ min_strength  AND
          elongation ≥ min_elongation  AND
          cost ≤ max_cost
        """
        t0 = time.time()

        # Build oracle mask
        feasible = np.zeros(self.dim, dtype=bool)
        all_props: List[Dict] = []
        for i in range(self.dim):
            p = self._decode_state(i)
            pr = self._fiber_properties(p)
            all_props.append(pr)
            if (pr['tensile_strength_mpa'] >= min_strength
                    and pr['elongation_pct'] >= min_elongation
                    and pr['cost_per_kg'] <= max_cost):
                feasible[i] = True

        n_feasible = int(np.sum(feasible))

        if n_feasible == 0:
            return {
                'algorithm':      'Grover',
                'error':          'No feasible solutions for these constraints. Try relaxing them.',
                'constraints':    {'min_strength': min_strength,
                                   'min_elongation': min_elongation,
                                   'max_cost': max_cost},
                'total_states':   self.dim,
                'feasible_count': 0,
            }

        # Optimal number of Grover iterations
        n_iter = max(1, int(np.pi / 4.0 * np.sqrt(self.dim / n_feasible)))

        # Run Grover
        state = np.ones(self.dim, dtype=complex) / np.sqrt(self.dim)
        oracle_sign = np.where(feasible, -1.0, 1.0)
        iter_probs: List[float] = []

        for _ in range(n_iter):
            # Oracle
            state = state * oracle_sign
            # Diffusion  (2|s⟩⟨s| − I)
            mean_amp = np.mean(state)
            state = 2.0 * mean_amp - state
            # Track
            probs_tmp = np.abs(state) ** 2
            iter_probs.append(round(float(np.sum(probs_tmp[feasible])), 4))

        probs = np.abs(state) ** 2

        # Collect feasible candidates, ranked by measurement probability
        f_idx = np.where(feasible)[0]
        ranked = sorted(f_idx, key=lambda i: probs[i], reverse=True)

        candidates = []
        for idx in ranked[:5]:
            p = self._decode_state(int(idx))
            candidates.append({
                'state_index':  int(idx),
                'binary':       format(int(idx), f'0{self.n_qubits}b'),
                'probability':  round(float(probs[idx]), 6),
                'parameters':   p,
                'properties':   self._fiber_properties(p),
                'quality_score': round(self._quality_score(p), 3),
            })

        elapsed = round(time.time() - t0, 3)

        return {
            'algorithm':             'Grover',
            'n_qubits':              self.n_qubits,
            'constraints':           {'min_strength': min_strength,
                                      'min_elongation': min_elongation,
                                      'max_cost': max_cost},
            'total_states':          self.dim,
            'feasible_count':        n_feasible,
            'grover_iterations':     n_iter,
            'classical_evaluations': self.dim,
            'quantum_speedup':       f'O(√{self.dim}) ≈ {int(np.sqrt(self.dim))} vs O({self.dim})',
            'feasible_probability':  round(float(np.sum(probs[feasible])), 4),
            'iteration_probabilities': iter_probs,
            'top_candidates':        candidates,
            'optimization_time_s':   elapsed,
            'probability_distribution': [round(float(p), 6) for p in probs],
        }

    # ==================================================================
    #  VQE  —  Variational Quantum Eigensolver  (molecular modelling)
    # ==================================================================

    @staticmethod
    def _ry(theta: float) -> np.ndarray:
        c, s = np.cos(theta / 2.0), np.sin(theta / 2.0)
        return np.array([[c, -s], [s, c]], dtype=complex)

    def _vqe_ansatz(self, theta: np.ndarray) -> np.ndarray:
        """
        Hardware-efficient ansatz on 2 qubits:
          RY(θ₀)⊗RY(θ₁) → CNOT → RY(θ₂)⊗RY(θ₃)
        Returns the statevector (4,).
        """
        state = np.array([1, 0, 0, 0], dtype=complex)  # |00⟩
        # Layer 1
        state = np.kron(self._ry(theta[0]), self._ry(theta[1])) @ state
        # CNOT
        CNOT = np.array([[1,0,0,0],[0,1,0,0],[0,0,0,1],[0,0,1,0]], dtype=complex)
        state = CNOT @ state
        # Layer 2
        state = np.kron(self._ry(theta[2]), self._ry(theta[3])) @ state
        return state

    def run_vqe(
        self,
        coupling_J:   float = 1.0,
        field_h1:     float = 0.5,
        field_h2:     float = 0.3,
        transverse_g: float = 0.2,
        max_iter:     int   = 200,
    ) -> Dict:
        """
        Run VQE for a 2-qubit molecular-interaction Hamiltonian:

          H = −J·Z₁Z₂ + h₁·Z₁ + h₂·Z₂ + g·X₁X₂

        Models the cellulose-cotton bonding interaction.
        Returns ground-state energy, bond-strength estimate, convergence.
        """
        t0 = time.time()

        I2 = np.eye(2, dtype=complex)
        Z  = np.diag([1.0, -1.0]).astype(complex)
        X  = np.array([[0, 1], [1, 0]], dtype=complex)

        H = (
            -coupling_J   * np.kron(Z, Z)
            + field_h1    * np.kron(Z, I2)
            + field_h2    * np.kron(I2, Z)
            + transverse_g * np.kron(X, X)
        )

        # Exact spectrum for reference
        eigenvalues = np.sort(np.linalg.eigvalsh(H))
        exact_E0 = float(eigenvalues[0])

        # VQE optimization
        convergence: List[float] = []

        def energy(theta):
            sv = self._vqe_ansatz(theta)
            E = float(np.real(sv.conj() @ H @ sv))
            convergence.append(E)
            return E

        # Multi-start
        best = None
        for _ in range(8):
            x0 = np.random.uniform(0, 2 * np.pi, 4)
            res = minimize(energy, x0, method='COBYLA',
                           options={'maxiter': max_iter})
            if best is None or res.fun < best.fun:
                best = res

        vqe_E = float(best.fun)
        error = abs(vqe_E - exact_E0)
        accuracy = round((1.0 - error / max(abs(exact_E0), 1e-9)) * 100.0, 4)

        # Bond strength interpretation (scale to eV-like units)
        bond_strength = round(-vqe_E * 15.7, 3)

        # VQE circuit diagram
        circuit = self._vqe_circuit_text(best.x)

        elapsed = round(time.time() - t0, 3)

        return {
            'algorithm':            'VQE',
            'hamiltonian': {
                'expression':    f'H = −{coupling_J}·Z₁Z₂ + {field_h1}·Z₁ + {field_h2}·Z₂ + {transverse_g}·X₁X₂',
                'coupling_J':    coupling_J,
                'field_h1':      field_h1,
                'field_h2':      field_h2,
                'transverse_g':  transverse_g,
            },
            'vqe_ground_energy':    round(vqe_E, 6),
            'exact_ground_energy':  round(exact_E0, 6),
            'energy_error':         round(error, 8),
            'accuracy_pct':         accuracy,
            'optimal_params':       best.x.tolist(),
            'convergence':          convergence[-100:],
            'bond_strength_ev':     bond_strength,
            'stability':            'Strong' if bond_strength > 15 else ('Moderate' if bond_strength > 8 else 'Weak'),
            'eigenvalue_spectrum':  [round(float(e), 6) for e in eigenvalues],
            'circuit_diagram':      circuit,
            'optimization_time_s':  elapsed,
            'qiskit_available':     QISKIT_AVAILABLE,
        }

    def _vqe_circuit_text(self, theta: np.ndarray) -> str:
        """Human-readable VQE circuit."""
        if QISKIT_AVAILABLE:
            try:
                qc = QuantumCircuit(2, 2)
                qc.ry(float(theta[0]), 0)
                qc.ry(float(theta[1]), 1)
                qc.cx(0, 1)
                qc.ry(float(theta[2]), 0)
                qc.ry(float(theta[3]), 1)
                qc.measure([0, 1], [0, 1])
                return str(qc.draw(output='text'))
            except Exception:
                pass
        t = [round(float(v), 3) for v in theta]
        return (
            f'q0: ──RY({t[0]})──●──RY({t[2]})──M\n'
            f'                  │\n'
            f'q1: ──RY({t[1]})──X──RY({t[3]})──M'
        )

    # ==================================================================
    #  Full landscape (for frontend visualization)
    # ==================================================================

    def get_landscape(self) -> List[Dict]:
        """Return the full parameter landscape sorted by quality."""
        costs = self._compute_cost_landscape()
        landscape = []
        for i in range(self.dim):
            p = self._decode_state(i)
            landscape.append({
                'state_index':  i,
                'binary':       format(i, f'0{self.n_qubits}b'),
                'parameters':   p,
                'properties':   self._fiber_properties(p),
                'quality_score': round(float(costs[i]), 3),
            })
        return sorted(landscape, key=lambda x: x['quality_score'], reverse=True)

    # ==================================================================
    #  Health / info
    # ==================================================================

    def info(self) -> Dict:
        return {
            'n_qubits':          self.n_qubits,
            'search_space':      self.dim,
            'qiskit_available':  QISKIT_AVAILABLE,
            'param_encoding': {
                'q0_q2':  {'name': 'cellulose_pct',  'levels': CELLULOSE_LEVELS,   'bits': '0-2'},
                'q3_q5':  {'name': 'temperature_c',  'levels': TEMPERATURE_LEVELS, 'bits': '3-5'},
                'q6_q8':  {'name': 'naoh_pct',       'levels': NAOH_LEVELS,        'bits': '6-8'},
                'q9_q11': {'name': 'cotton_pct',     'levels': COTTON_LEVELS,      'bits': '9-11'},
            },
            'algorithms': ['QAOA', 'Grover', 'VQE'],
        }

