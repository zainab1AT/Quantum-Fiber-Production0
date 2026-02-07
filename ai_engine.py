"""
AI Engine for Cellulose Fiber Quality Prediction
=================================================
Trains ML surrogate models on experimental/synthetic data to predict
fiber properties from process parameters.

Provides:
  - Synthetic dataset generation (physics-based)
  - Random Forest ensemble training
  - Prediction with uncertainty quantification
  - Active learning suggestions (next experiment)
  - Feature importance analysis

Author:  Quantum & AI Competition Team — 2026
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
import time

# scikit-learn is required
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error


# ---------------------------------------------------------------------------
# Feature / target names
# ---------------------------------------------------------------------------
FEATURE_NAMES = [
    'cellulose_pct',   # Cellulose content (%)
    'cotton_pct',      # Cotton blend ratio (%)
    'temperature_c',   # Processing temperature (°C)
    'naoh_pct',        # NaOH concentration (%)
    'tension_n',       # Spinning tension (N)
    'time_min',        # Processing time (min)
]

TARGET_NAMES = [
    'tensile_strength_mpa',   # Tensile strength (MPa)
    'elongation_pct',         # Elongation at break (%)
    'uniformity_index',       # Uniformity index (0-1)
    'cost_per_kg',            # Production cost ($/kg)
]


class FiberAIEngine:
    """
    AI surrogate model for cellulose fiber quality prediction.

    Workflow:
      1. generate_data() — create physics-based synthetic dataset
      2. train()          — fit Random Forest ensemble
      3. predict()        — predict properties + uncertainty
      4. suggest_next()   — active learning (highest uncertainty)
    """

    def __init__(self):
        self.models: Dict[str, RandomForestRegressor] = {}
        self.scaler: Optional[StandardScaler] = None
        self.X: Optional[np.ndarray] = None
        self.y: Optional[np.ndarray] = None
        self.scores: Dict[str, Dict] = {}
        self._trained = False

    # ------------------------------------------------------------------
    # Synthetic data generation (physics-inspired)
    # ------------------------------------------------------------------

    def generate_data(self, n_samples: int = 800, seed: int = 42) -> Dict:
        """
        Generate realistic synthetic fibre data.

        The relationships model:
          - Strength peaks near cel≈50%, temp≈92°C, naoh≈7.5%
          - Elongation favours lower cellulose, higher cotton, moderate temp
          - Uniformity improves with controlled temp and NaOH
          - Cost scales with temperature, chemical usage, cellulose processing
        """
        rng = np.random.RandomState(seed)

        cel    = rng.uniform(20, 70, n_samples)
        cotton = rng.uniform(10, 50, n_samples)
        temp   = rng.uniform(50, 130, n_samples)
        naoh   = rng.uniform(2, 12, n_samples)
        tens   = rng.uniform(0.5, 5.0, n_samples)
        t_min  = rng.uniform(30, 240, n_samples)

        # ----- Targets -----

        # Tensile strength (MPa): 10–65
        strength = (
            35.0
            * np.exp(-0.0012 * (cel - 48) ** 2)
            * np.exp(-0.0008 * (temp - 92) ** 2)
            * np.exp(-0.008  * (naoh - 7.5) ** 2)
            * (1.0 + 0.003 * tens)
            * np.clip(1.0 - np.exp(-0.02 * t_min), 0.5, 1.0)
            + rng.normal(0, 1.8, n_samples)
        )
        strength = np.clip(strength, 8, 65)

        # Elongation at break (%): 2–30
        elongation = (
            18.0
            * np.exp(-0.0008 * (cel - 35) ** 2)
            * np.exp(-0.0004 * (temp - 85) ** 2)
            * (1.0 + 0.008 * cotton)
            * np.exp(-0.04 * tens)
            + rng.normal(0, 1.2, n_samples)
        )
        elongation = np.clip(elongation, 2, 30)

        # Uniformity index: 0.4–0.99
        uniformity = (
            0.85
            * np.exp(-0.0003 * (temp - 80) ** 2)
            * np.exp(-0.004  * (naoh - 6.5) ** 2)
            * (1.0 + 0.008 * tens)
            * np.clip(1.0 - np.exp(-0.015 * t_min), 0.6, 1.0)
            + rng.normal(0, 0.025, n_samples)
        )
        uniformity = np.clip(uniformity, 0.4, 0.99)

        # Processing cost ($/kg): realistic for Palestine / local production
        # Jift (pomace) is nearly free; main costs are chemicals, energy, labor
        cost = (
            0.8
            + 0.008 * temp      # energy cost scales with temperature
            + 0.06  * naoh      # chemical cost (NaOH)
            + 0.005 * cel       # more cellulose = more purification
            + 0.0005 * t_min    # longer processing = more energy
            + rng.normal(0, 0.15, n_samples)
        )
        cost = np.clip(cost, 0.8, 5.0)

        self.X = np.column_stack([cel, cotton, temp, naoh, tens, t_min])
        self.y = np.column_stack([strength, elongation, uniformity, cost])

        return {
            'n_samples':     n_samples,
            'feature_names': FEATURE_NAMES,
            'target_names':  TARGET_NAMES,
            'feature_ranges': {
                'cellulose_pct':  [20, 70],
                'cotton_pct':     [10, 50],
                'temperature_c':  [50, 130],
                'naoh_pct':       [2, 12],
                'tension_n':      [0.5, 5.0],
                'time_min':       [30, 240],
            },
            'target_stats': {
                name: {
                    'mean':  round(float(np.mean(self.y[:, i])), 3),
                    'std':   round(float(np.std(self.y[:, i])), 3),
                    'min':   round(float(np.min(self.y[:, i])), 3),
                    'max':   round(float(np.max(self.y[:, i])), 3),
                }
                for i, name in enumerate(TARGET_NAMES)
            },
        }

    # ------------------------------------------------------------------
    # Model training
    # ------------------------------------------------------------------

    def train(self) -> Dict:
        """
        Train Random Forest models for each target variable.
        Returns cross-validated R² scores.
        """
        t0 = time.time()

        if self.X is None:
            self.generate_data()

        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(self.X)

        self.models = {}
        self.scores = {}

        for i, name in enumerate(TARGET_NAMES):
            model = RandomForestRegressor(
                n_estimators=120,
                max_depth=12,
                min_samples_leaf=4,
                random_state=42,
                n_jobs=-1,
            )
            model.fit(X_scaled, self.y[:, i])

            # Cross-validated metrics
            cv_r2 = cross_val_score(model, X_scaled, self.y[:, i], cv=5, scoring='r2')
            y_pred = model.predict(X_scaled)
            mae = mean_absolute_error(self.y[:, i], y_pred)

            self.models[name] = model
            self.scores[name] = {
                'r2_cv_mean': round(float(np.mean(cv_r2)), 4),
                'r2_cv_std':  round(float(np.std(cv_r2)), 4),
                'mae_train':  round(float(mae), 4),
            }

        # Feature importance (averaged across targets)
        importances = np.zeros(len(FEATURE_NAMES))
        for name, model in self.models.items():
            importances += model.feature_importances_
        importances /= len(self.models)

        self._trained = True
        elapsed = round(time.time() - t0, 3)

        return {
            'training_time_s':   elapsed,
            'n_samples':         self.X.shape[0],
            'model_type':        'RandomForestRegressor',
            'n_estimators':      120,
            'scores':            self.scores,
            'feature_importance': {
                FEATURE_NAMES[j]: round(float(importances[j]), 4)
                for j in range(len(FEATURE_NAMES))
            },
        }

    # ------------------------------------------------------------------
    # Prediction with uncertainty
    # ------------------------------------------------------------------

    def predict(self, params: Dict[str, float]) -> Dict:
        """
        Predict fibre properties with uncertainty (from RF tree variance).

        params: dict with keys matching FEATURE_NAMES
        """
        if not self._trained:
            raise RuntimeError('Model not trained. Call train() first.')

        x = np.array([
            params.get('cellulose_pct', 50),
            params.get('cotton_pct', 30),
            params.get('temperature_c', 90),
            params.get('naoh_pct', 7),
            params.get('tension_n', 2.5),
            params.get('time_min', 120),
        ]).reshape(1, -1)

        x_scaled = self.scaler.transform(x)

        predictions = {}
        for name, model in self.models.items():
            # Individual tree predictions for uncertainty
            tree_preds = np.array([
                tree.predict(x_scaled)[0] for tree in model.estimators_
            ])
            predictions[name] = {
                'value':    round(float(np.mean(tree_preds)), 3),
                'std':      round(float(np.std(tree_preds)), 4),
                'ci_lower': round(float(np.percentile(tree_preds, 5)), 3),
                'ci_upper': round(float(np.percentile(tree_preds, 95)), 3),
            }

        # Composite quality score
        p = predictions
        quality = (
            0.35 * p['tensile_strength_mpa']['value']
            + 0.20 * p['elongation_pct']['value']
            + 15.0 * p['uniformity_index']['value']
            - 2.5  * p['cost_per_kg']['value']
        )

        # Total uncertainty
        total_std = sum(v['std'] for v in predictions.values())

        return {
            'input_params':  params,
            'predictions':   predictions,
            'quality_score': round(float(quality), 3),
            'total_uncertainty': round(float(total_std), 4),
            'confidence': 'High' if total_std < 2.0 else ('Medium' if total_std < 4.0 else 'Low'),
        }

    # ------------------------------------------------------------------
    # Batch prediction (for quantum candidates)
    # ------------------------------------------------------------------

    def predict_batch(self, candidates: List[Dict]) -> List[Dict]:
        """Predict properties for a list of parameter dicts."""
        results = []
        for c in candidates:
            params = c.get('parameters', c)
            pred = self.predict(params)
            results.append({
                **c,
                'ai_predictions': pred['predictions'],
                'ai_quality':     pred['quality_score'],
                'ai_confidence':  pred['confidence'],
            })
        return results

    # ------------------------------------------------------------------
    # Active learning: suggest next experiment
    # ------------------------------------------------------------------

    def suggest_next(self, n_candidates: int = 200, seed: int = None) -> Dict:
        """
        Active learning: suggest the experiment with highest uncertainty.

        Generates random candidate points, scores each by total
        prediction uncertainty, and returns the most uncertain one.
        """
        if not self._trained:
            raise RuntimeError('Model not trained. Call train() first.')

        rng = np.random.RandomState(seed)

        candidates = np.column_stack([
            rng.uniform(20, 70, n_candidates),    # cellulose
            rng.uniform(10, 50, n_candidates),    # cotton
            rng.uniform(50, 130, n_candidates),   # temp
            rng.uniform(2, 12, n_candidates),     # naoh
            rng.uniform(0.5, 5.0, n_candidates),  # tension
            rng.uniform(30, 240, n_candidates),   # time
        ])

        uncertainties = []
        for i in range(n_candidates):
            params = {FEATURE_NAMES[j]: float(candidates[i, j])
                      for j in range(len(FEATURE_NAMES))}
            pred = self.predict(params)
            uncertainties.append(pred['total_uncertainty'])

        best_idx = int(np.argmax(uncertainties))
        best_params = {
            FEATURE_NAMES[j]: round(float(candidates[best_idx, j]), 2)
            for j in range(len(FEATURE_NAMES))
        }

        pred = self.predict(best_params)

        return {
            'suggested_params': best_params,
            'uncertainty':      round(float(uncertainties[best_idx]), 4),
            'predictions':      pred['predictions'],
            'quality_score':    pred['quality_score'],
            'confidence':       pred['confidence'],
            'reason':           'Highest model uncertainty — most informative next experiment.',
            'candidates_evaluated': n_candidates,
        }

    # ------------------------------------------------------------------
    # Hybrid: rank quantum candidates with AI
    # ------------------------------------------------------------------

    def rank_quantum_candidates(self, quantum_result: Dict) -> Dict:
        """
        Take quantum optimizer output, rank candidates using AI predictions.
        This is the core of the hybrid quantum-AI loop.
        """
        if not self._trained:
            raise RuntimeError('Model not trained. Call train() first.')

        candidates = quantum_result.get('top_candidates', [])
        if not candidates:
            return {'error': 'No candidates provided'}

        ranked = []
        for c in candidates:
            params = c['parameters']
            ai = self.predict(params)
            ranked.append({
                'state_index':     c.get('state_index'),
                'binary':          c.get('binary'),
                'q_probability':   c.get('probability'),
                'q_quality':       c.get('quality_score'),
                'parameters':      params,
                'ai_predictions':  ai['predictions'],
                'ai_quality':      ai['quality_score'],
                'ai_confidence':   ai['confidence'],
                'ai_uncertainty':  ai['total_uncertainty'],
                # Combined score: weighted average of quantum + AI quality
                'hybrid_score':    round(
                    0.4 * c.get('quality_score', 0)
                    + 0.6 * ai['quality_score'], 3
                ),
            })

        # Sort by hybrid score (best first)
        ranked.sort(key=lambda x: x['hybrid_score'], reverse=True)

        return {
            'algorithm':       quantum_result.get('algorithm', '?') + ' + AI',
            'ranked_candidates': ranked,
            'best_recommendation': ranked[0] if ranked else None,
            'recommendation':  (
                f"Recommend lab validation of top candidate: "
                f"cellulose={ranked[0]['parameters']['cellulose_pct']}%, "
                f"temp={ranked[0]['parameters']['temperature_c']}°C, "
                f"NaOH={ranked[0]['parameters']['naoh_pct']}%"
            ) if ranked else 'No recommendation',
        }

    # ------------------------------------------------------------------
    # Info / health
    # ------------------------------------------------------------------

    def info(self) -> Dict:
        return {
            'trained':         self._trained,
            'n_samples':       self.X.shape[0] if self.X is not None else 0,
            'feature_names':   FEATURE_NAMES,
            'target_names':    TARGET_NAMES,
            'model_scores':    self.scores if self._trained else {},
        }

