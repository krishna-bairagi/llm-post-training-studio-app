"""FastAPI entrypoint for PostTrain Lab — GRPO/DPO Alignment, LoRA/QLoRA & Quantization Studio."""

from typing import Dict

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .alignment import ALIGNMENT_PRESETS, simulate_alignment
from .lora_planner import ALL_TARGET_MODULES, MODEL_CATALOG, plan_lora_training
from .models import (
    AlignmentSimulateRequest,
    AlignmentSimulateResponse,
    LoraPlanRequest,
    LoraPlanResponse,
    ModelsCatalogResponse,
    QuantAnalyzeRequest,
    QuantAnalyzeResponse,
)
from .quant_lab import QUANT_SCHEMES_META, analyze_quantization

app = FastAPI(
    title="PostTrain Lab — Interactive GRPO/DPO Alignment, LoRA/QLoRA & Quantization Studio",
    version="1.0.0",
    description=(
        "Full-stack LLM Post-Training engineering studio with exact GRPO (RLVR) / DPO / SimPO "
        "alignment mathematics, LoRA/QLoRA GPU VRAM & TRL recipe planner, and pure-Python "
        "INT8/INT4 group-wise weight quantization & SQNR laboratory."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check() -> Dict[str, str]:
    return {
        "status": "ok",
        "service": "posttrain-lab-studio",
        "version": "1.0.0",
    }


@app.get("/api/models", response_model=ModelsCatalogResponse)
def list_models_and_presets() -> ModelsCatalogResponse:
    return ModelsCatalogResponse(
        models=MODEL_CATALOG,
        alignment_presets=ALIGNMENT_PRESETS,
        target_modules=ALL_TARGET_MODULES,
        quant_schemes=QUANT_SCHEMES_META,
    )


@app.post("/api/alignment/simulate", response_model=AlignmentSimulateResponse)
def post_alignment_simulate(payload: AlignmentSimulateRequest) -> AlignmentSimulateResponse:
    try:
        return simulate_alignment(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/lora/plan", response_model=LoraPlanResponse)
def post_lora_plan(payload: LoraPlanRequest) -> LoraPlanResponse:
    try:
        return plan_lora_training(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/quantize/analyze", response_model=QuantAnalyzeResponse)
def post_quantize_analyze(payload: QuantAnalyzeRequest) -> QuantAnalyzeResponse:
    try:
        return analyze_quantization(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
