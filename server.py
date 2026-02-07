"""
Quantum & AI Fiber Optimization — API Server
=============================================
FastAPI backend that orchestrates the quantum engine, AI engine,
and serves the frontend dashboard.

Run:
  cd hackathon/system
  pip install -r requirements.txt
  python server.py

Then open  http://localhost:8000  in your browser.

Author:  Quantum & AI Competition Team — 2026
"""

import os
import sys
import time
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from quantum_engine import FiberQuantumEngine
from ai_engine import FiberAIEngine

# -----------------------------------------------------------------------
# Engines (initialized at startup)
# -----------------------------------------------------------------------
quantum = FiberQuantumEngine(n_qubits=12)
ai = FiberAIEngine()

# -----------------------------------------------------------------------
# Lifespan (startup / shutdown)
# -----------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    # --- Startup ---
    print("=" * 58)
    print("  Quantum & AI Fiber Optimization System")
    print("  Initializing engines...")
    print("=" * 58)

    print("  -> Generating synthetic fiber dataset...")
    data_info = ai.generate_data(n_samples=800)
    print(f"     OK: {data_info['n_samples']} samples generated")

    print("  -> Training AI surrogate model...")
    train_info = ai.train()
    for name, sc in train_info['scores'].items():
        print(f"     OK: {name}: R2={sc['r2_cv_mean']:.4f} +/- {sc['r2_cv_std']:.4f}")

    print("  -> Precomputing quantum cost landscape...")
    quantum._compute_cost_landscape()
    print(f"     OK: {quantum.dim} states computed")

    print()
    print("  * System ready at http://localhost:8000")
    print()

    yield  # app runs

    # --- Shutdown ---
    print("  Shutting down...")

# -----------------------------------------------------------------------
# App setup
# -----------------------------------------------------------------------

app = FastAPI(
    title="Quantum & AI Fiber Optimization System",
    description="Optimize cellulose-based yarn from agricultural waste using quantum algorithms and AI.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------------------------------------------------
# Request models
# -----------------------------------------------------------------------

class QAOARequest(BaseModel):
    p_layers: int = Field(default=2, ge=1, le=5, description="Number of QAOA layers")
    max_iter: int = Field(default=80, ge=10, le=500, description="Max optimizer iterations")

class GroverRequest(BaseModel):
    min_strength: float   = Field(default=30.0, ge=0, description="Min tensile strength (MPa)")
    min_elongation: float = Field(default=8.0,  ge=0, description="Min elongation (%)")
    max_cost: float       = Field(default=4.0,  ge=0, description="Max cost ($/kg)")

class VQERequest(BaseModel):
    coupling_J: float   = Field(default=1.0,  description="Coupling constant J")
    field_h1: float     = Field(default=0.5,  description="Local field h1")
    field_h2: float     = Field(default=0.3,  description="Local field h2")
    transverse_g: float = Field(default=0.2,  description="Transverse coupling g")
    max_iter: int       = Field(default=200, ge=10, le=1000)

class PredictRequest(BaseModel):
    cellulose_pct: float  = Field(default=50.0, ge=10, le=80)
    cotton_pct: float     = Field(default=30.0, ge=5,  le=60)
    temperature_c: float  = Field(default=90.0, ge=40, le=140)
    naoh_pct: float       = Field(default=7.0,  ge=1,  le=15)
    tension_n: float      = Field(default=2.5,  ge=0.1, le=8)
    time_min: float       = Field(default=120.0, ge=10, le=360)

class HybridRequest(BaseModel):
    p_layers: int = Field(default=2, ge=1, le=5)
    max_iter: int = Field(default=80, ge=10, le=500)


class ScenarioRequest(BaseModel):
    yarn_type: str = Field(default="medium", description="fine | medium | coarse")
    tensile_target: str = Field(default="medium", description="low | medium | high")
    softness: str = Field(default="medium", description="low | medium | high")
    spinning_method: str = Field(default="ring", description="ring | rotor | airjet | unknown")
    jift_ratio: float = Field(default=55, ge=0, le=80, description="Jift cellulose ratio 0-80%")
    budget_per_kg: float = Field(default=4.0, ge=1, le=12, description="Budget per kg USD")
    bleaching_allowed: bool = Field(default=True, description="Allow bleaching")


# -----------------------------------------------------------------------
# Scenario generation (smart rules + AI prediction)
# -----------------------------------------------------------------------

def _build_scenario(req: ScenarioRequest, mode: str) -> dict:
    """
    Build one scenario (quality | cost | sustainable) from user inputs.
    Applies smart rules based on yarn type, spinning method, softness, etc.
    """
    user_jift = req.jift_ratio

    # ── Spinning method limits ──
    max_jift = {"ring": 55, "rotor": 75, "airjet": 50, "unknown": 55}
    spin_limit = max_jift.get(req.spinning_method, 55)

    # ── Yarn-type adjustments ──
    yarn_jift_delta = {"fine": -12, "medium": 0, "coarse": 8}
    yarn_cotton_delta = {"fine": 10, "medium": 0, "coarse": -5}
    draw_ratio = {"fine": "1:28", "medium": "1:24", "coarse": "1:20"}

    # ── Softness adjustments ──
    soft_jift_delta = {"high": -10, "medium": 0, "low": 5}
    soft_cotton_delta = {"high": 10, "medium": 0, "low": -5}

    # ── Tensile adjustments ──
    tens_naoh_delta = {"high": 1.5, "medium": 0, "low": -1.0}
    tens_time_delta = {"high": 30, "medium": 0, "low": -20}

    # ── Mode-specific base parameters ──
    if mode == "quality":
        jift = min(user_jift - 15, spin_limit)
        cotton = 45
        secondary = "Viscose"
        temp = 92
        naoh = 6.5
        tension = 2.8
        proc_time = 180
        bleach = req.bleaching_allowed
        label = "Best Yarn Quality"
        color = "blue"
    elif mode == "cost":
        jift = min(user_jift + 12, spin_limit + 8)
        cotton = 10
        secondary = "Recycled Paper"
        temp = 85
        naoh = 4.0
        tension = 2.0
        proc_time = 120
        bleach = False
        label = "Lowest Cost"
        color = "green"
    else:  # sustainable
        jift = min(user_jift, spin_limit)
        cotton = 15
        secondary = "Wheat Straw"
        temp = 88
        naoh = 5.0
        tension = 2.4
        proc_time = 150
        bleach = False
        label = "Most Sustainable"
        color = "amber"

    # ── Apply yarn-type delta ──
    jift += yarn_jift_delta.get(req.yarn_type, 0)
    cotton += yarn_cotton_delta.get(req.yarn_type, 0)

    # ── Apply softness delta ──
    jift += soft_jift_delta.get(req.softness, 0)
    cotton += soft_cotton_delta.get(req.softness, 0)

    # ── Apply tensile delta ──
    naoh += tens_naoh_delta.get(req.tensile_target, 0)
    proc_time += tens_time_delta.get(req.tensile_target, 0)

    # ── Apply spinning method delta ──
    if req.spinning_method == "rotor":
        jift = min(jift + 5, 78)
        tension = max(tension - 0.3, 0.5)
    elif req.spinning_method == "airjet":
        jift = min(jift - 3, 48)

    # ── Clamp values ──
    jift = max(15, min(jift, 78))
    cotton = max(10, min(cotton, 55))
    secondary_pct = max(0, 100 - jift - cotton)
    naoh = max(2.5, min(naoh, 11))
    tension = max(0.5, min(tension, 5.0))
    proc_time = max(60, min(proc_time, 240))
    temp = max(55, min(temp, 125))

    # Normalize blend to 100%
    total = jift + cotton + secondary_pct
    if total > 0:
        jift = round(jift / total * 100, 1)
        cotton = round(cotton / total * 100, 1)
        secondary_pct = round(100 - jift - cotton, 1)

    # ── AI prediction ──
    pred = ai.predict({
        "cellulose_pct": min(jift, 70),  # clamp to AI model range
        "cotton_pct": max(cotton, 10),
        "temperature_c": temp,
        "naoh_pct": naoh,
        "tension_n": tension,
        "time_min": proc_time,
    })

    preds = pred["predictions"]
    strength_val = preds["tensile_strength_mpa"]["value"]
    elong_val = preds["elongation_pct"]["value"]
    unif_val = preds["uniformity_index"]["value"]
    cost_val = preds["cost_per_kg"]["value"]

    # ── Convert strength to cN/tex (approx) ──
    tenacity = round(strength_val * 0.88, 1)
    cv_pct = round((1 - unif_val) * 25, 1)

    # ── Spinnability estimate ──
    if unif_val > 0.8 and strength_val > 25:
        spinnability = "High"
    elif unif_val > 0.65 and strength_val > 18:
        spinnability = "Medium"
    else:
        spinnability = "Low"

    # ── Sustainability score ──
    sus_score = round(jift * 0.5 + (0 if bleach else 15) + (10 if secondary in ("Wheat Straw", "Palm Fiber") else 0) - naoh * 2, 1)
    sus_score = max(0, min(sus_score, 100))

    # ── Processing steps ──
    steps = [
        {"step": 1, "name": "Washing & drying raw pomace", "detail": f"{temp - 30}°C, 4h"},
        {"step": 2, "name": "Alkaline delignification", "detail": f"NaOH {naoh}%, {temp}°C, {round(proc_time / 60, 1)}h"},
    ]
    if bleach:
        steps.append({"step": 3, "name": "H₂O₂ bleaching", "detail": "2%, pH 11, 1.5h"})
    steps.append({"step": len(steps) + 1, "name": "Combing & blending", "detail": f"Jift + {secondary} + Cotton"})
    steps.append({
        "step": len(steps) + 1,
        "name": f"{req.spinning_method.capitalize()} spinning",
        "detail": f"Draw {draw_ratio.get(req.yarn_type, '1:24')}, tension {tension}N",
    })

    # ── Risks ──
    risks = []
    if jift > 60:
        risks.append({
            "risk": "Short fiber length may cause yarn breakage",
            "mitigation": "Increase combing passes or blend with longer cotton fibers",
        })
    if jift > 50 and req.spinning_method == "ring":
        risks.append({
            "risk": "Ring spinning less tolerant of short jift fibers",
            "mitigation": "Consider switching to Rotor, or reduce jift ratio to <50%",
        })
    if not bleach:
        risks.append({
            "risk": "Natural color variation in unbleached fiber",
            "mitigation": "Market as eco/natural-dyed product; suitable for eco-certification",
        })
    if cotton < 20 and req.softness == "high":
        risks.append({
            "risk": "Low cotton content may not meet softness target",
            "mitigation": "Add viscose (5-10%) or increase cotton to 25%+",
        })
    if cost_val > req.budget_per_kg:
        risks.append({
            "risk": f"Predicted cost ${cost_val}/kg exceeds budget ${req.budget_per_kg}/kg",
            "mitigation": "Reduce processing temperature or NaOH concentration",
        })
    if not risks:
        risks.append({
            "risk": "No significant risks identified",
            "mitigation": "Proceed with lab validation",
        })

    # ── Estimated yarn selling price ──
    # Processing cost + raw materials (jift ~free) + labor + 40% profit margin
    raw_material_cost = 0.3   # jift is nearly free, small cost for cotton/secondary
    labor_cost = 0.5          # local labor in Palestine
    yarn_price = round((cost_val + raw_material_cost + labor_cost) * 1.4, 2)

    # ── Quality score (0-100) ──
    quality_score = round(
        min(100, max(0,
            strength_val * 1.2
            + elong_val * 0.8
            + unif_val * 30
            - cost_val * 4.0
            + sus_score * 0.3
        )), 0
    )

    return {
        "mode": mode,
        "label": label,
        "color": color,
        "blend": {
            "jift_pct": jift,
            "cotton_pct": cotton,
            "secondary_fiber": secondary,
            "secondary_pct": secondary_pct,
        },
        "processing": {
            "steps": steps,
            "temperature_c": temp,
            "naoh_pct": naoh,
            "tension_n": tension,
            "time_min": proc_time,
            "bleaching": bleach,
            "spinning_method": req.spinning_method,
            "draw_ratio": draw_ratio.get(req.yarn_type, "1:24"),
        },
        "predictions": {
            "tensile_strength_mpa": strength_val,
            "tenacity_cn_tex": tenacity,
            "elongation_pct": elong_val,
            "uniformity_cv_pct": cv_pct,
            "spinnability": spinnability,
            "cost_per_kg": cost_val,
            "yarn_price_per_kg": yarn_price,
            "sustainability_score": sus_score,
        },
        "quality_score": quality_score,
        "risks": risks,
        "confidence": pred["confidence"],
    }


# -----------------------------------------------------------------------
# API endpoints
# -----------------------------------------------------------------------

@app.get("/api/health")
async def health():
    """System health check."""
    return {
        "status": "ok",
        "quantum": quantum.info(),
        "ai": ai.info(),
    }

# ---------- Quantum endpoints ----------

@app.post("/api/quantum/qaoa")
async def run_qaoa(req: QAOARequest):
    """Run QAOA optimization for fiber parameters."""
    try:
        result = quantum.run_qaoa(p_layers=req.p_layers, max_iter=req.max_iter)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/quantum/grover")
async def run_grover(req: GroverRequest):
    """Run Grover's algorithm for feasibility search."""
    try:
        result = quantum.run_grover(
            min_strength=req.min_strength,
            min_elongation=req.min_elongation,
            max_cost=req.max_cost,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/quantum/vqe")
async def run_vqe(req: VQERequest):
    """Run VQE for molecular interaction simulation."""
    try:
        result = quantum.run_vqe(
            coupling_J=req.coupling_J,
            field_h1=req.field_h1,
            field_h2=req.field_h2,
            transverse_g=req.transverse_g,
            max_iter=req.max_iter,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/quantum/landscape")
async def get_landscape():
    """Return the full parameter landscape (all 64 states)."""
    return {"landscape": quantum.get_landscape()}


# ---------- AI endpoints ----------

@app.post("/api/ai/predict")
async def ai_predict(req: PredictRequest):
    """Predict fiber properties from process parameters."""
    try:
        result = ai.predict({
            'cellulose_pct':  req.cellulose_pct,
            'cotton_pct':     req.cotton_pct,
            'temperature_c':  req.temperature_c,
            'naoh_pct':       req.naoh_pct,
            'tension_n':      req.tension_n,
            'time_min':       req.time_min,
        })
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/ai/suggest")
async def ai_suggest():
    """Active learning: suggest the next most informative experiment."""
    try:
        return ai.suggest_next()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/ai/info")
async def ai_info():
    """Return AI model information."""
    return ai.info()


# ---------- Hybrid endpoints ----------

@app.post("/api/hybrid/optimize")
async def hybrid_optimize(req: HybridRequest):
    """
    Full hybrid loop:
      1. Run QAOA to find quantum candidates
      2. Score candidates with AI surrogate
      3. Rank by hybrid score (quantum + AI)
      4. Suggest lab validation
    """
    try:
        # Step 1: Quantum optimization
        qaoa_result = quantum.run_qaoa(
            p_layers=req.p_layers,
            max_iter=req.max_iter,
        )

        # Step 2+3: AI ranking
        hybrid_result = ai.rank_quantum_candidates(qaoa_result)

        # Step 4: Include quantum details
        return {
            'quantum_phase':  qaoa_result,
            'ai_ranking':     hybrid_result,
            'pipeline': [
                {'step': 1, 'name': 'Quantum Optimization (QAOA)',
                 'status': 'complete', 'time_s': qaoa_result['optimization_time_s']},
                {'step': 2, 'name': 'AI Prediction + Uncertainty',
                 'status': 'complete'},
                {'step': 3, 'name': 'Hybrid Ranking',
                 'status': 'complete'},
                {'step': 4, 'name': 'Lab Validation',
                 'status': 'pending',
                 'recommendation': hybrid_result.get('recommendation', '')},
            ],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/scenarios")
async def generate_scenarios(req: ScenarioRequest):
    """Generate 3 yarn production scenarios: best quality, lowest cost, most sustainable."""
    try:
        scenarios = [
            _build_scenario(req, "quality"),
            _build_scenario(req, "cost"),
            _build_scenario(req, "sustainable"),
        ]
        # Also run a quick quantum search for the best parameters
        alt_sources = [
            {"name": "Recycled Cotton", "note": "Good for softness, widely available"},
            {"name": "Wheat Straw", "note": "Local, low cost, moderate fiber length"},
            {"name": "Recycled Paper", "note": "Very cheap, needs heavy processing"},
            {"name": "Palm Fiber", "note": "Strong, coarse, good for heavy yarn"},
            {"name": "Banana Fiber", "note": "Silky texture, good for fine yarn"},
        ]
        return {
            "user_inputs": req.dict(),
            "scenarios": scenarios,
            "alternative_sources": alt_sources,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/hybrid/grover-ai")
async def hybrid_grover_ai(req: GroverRequest):
    """Grover feasibility search + AI ranking."""
    try:
        grover_result = quantum.run_grover(
            min_strength=req.min_strength,
            min_elongation=req.min_elongation,
            max_cost=req.max_cost,
        )
        if 'error' in grover_result:
            return grover_result

        hybrid_result = ai.rank_quantum_candidates(grover_result)
        return {
            'quantum_phase': grover_result,
            'ai_ranking':    hybrid_result,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# -----------------------------------------------------------------------
# Static files (dashboard)
# -----------------------------------------------------------------------

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

# Serve static assets
if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

@app.get("/")
async def root():
    """Serve the dashboard."""
    index = os.path.join(STATIC_DIR, "index.html")
    if os.path.isfile(index):
        return FileResponse(index)
    return {"message": "Dashboard not found. Place index.html in static/"}

# -----------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "server:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )

