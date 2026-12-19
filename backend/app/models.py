"""Pydantic schemas for PostTrain Lab — GRPO/DPO Alignment, LoRA/QLoRA & Quantization Studio."""

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field


AlgorithmType = Literal["grpo", "dpo", "simpo"]
PrecisionMode = Literal["full_bf16", "lora_bf16", "qlora_nf4"]
OptimizerType = Literal["adamw_fp32", "paged_adamw_8bit"]
TargetModule = Literal[
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]
QuantScheme = Literal[
    "fp16",
    "int8_per_tensor",
    "int8_per_channel",
    "int4_g128",
    "int4_g32",
]
QuantMode = Literal["symmetric", "asymmetric"]


# ---------------------------------------------------------------------------
# Catalog & Presets
# ---------------------------------------------------------------------------
class ModelSpec(BaseModel):
    id: str
    name: str
    family: str
    total_params_b: float
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int
    context_window: int
    notes: str


class AlignmentPreset(BaseModel):
    id: str
    label: str
    badge: str
    description: str
    algorithm: AlgorithmType
    beta: float
    clip_epsilon: float
    group_size: int
    learning_rate: float
    simpo_gamma: float
    prompt_example: str


class ModelsCatalogResponse(BaseModel):
    models: List[ModelSpec]
    alignment_presets: List[AlignmentPreset]
    target_modules: List[TargetModule]
    quant_schemes: List[Dict[str, str]]


# ---------------------------------------------------------------------------
# 1. GRPO / DPO / SimPO Alignment Simulator
# ---------------------------------------------------------------------------
class CompletionInput(BaseModel):
    label: str = Field(..., min_length=1, max_length=64)
    summary: str = Field(..., min_length=1, max_length=240)
    reward: float = Field(..., ge=-5.0, le=5.0)
    logp_policy: float = Field(..., ge=-500.0, le=0.0)
    logp_old: float = Field(..., ge=-500.0, le=0.0)
    logp_ref: float = Field(..., ge=-500.0, le=0.0)
    num_tokens: int = Field(..., ge=4, le=8192)


class AlignmentSimulateRequest(BaseModel):
    algorithm: AlgorithmType = "grpo"
    preset_id: Optional[str] = "math_rlvr"
    beta: float = Field(0.04, ge=0.0, le=5.0)
    clip_epsilon: float = Field(0.2, ge=0.02, le=0.8)
    group_size: int = Field(8, ge=2, le=16)
    learning_rate: float = Field(1e-6, ge=1e-8, le=5e-4)
    simpo_gamma: float = Field(0.5, ge=0.0, le=5.0)
    seed: int = Field(42, ge=1, le=999999)
    custom_completions: Optional[List[CompletionInput]] = None


class CompletionBreakdown(BaseModel):
    index: int
    label: str
    summary: str
    reward: float
    num_tokens: int
    logp_policy: float
    logp_old: float
    logp_ref: float
    advantage: float
    ratio: float
    clipped_ratio: float
    unclipped_obj: float
    clipped_obj: float
    surrogate_obj: float
    kl_k3: float
    was_clipped: bool
    role_tag: str


class PreferencePairBreakdown(BaseModel):
    pair_index: int
    chosen_label: str
    rejected_label: str
    chosen_tokens: int
    rejected_tokens: int
    chosen_implicit_reward: float
    rejected_implicit_reward: float
    reward_margin: float
    pair_loss: float
    grad_weight: float
    preference_correct: bool


class TrainingCurvePoint(BaseModel):
    step: int
    mean_reward: float
    kl_divergence: float
    policy_entropy: float
    clip_fraction: float
    loss: float
    zero_std_group_ratio: float


class AlignmentDiagnostics(BaseModel):
    health_status: Literal["healthy", "warning", "collapse"]
    headline: str
    findings: List[str]
    recommendations: List[str]


class AlignmentSimulateResponse(BaseModel):
    algorithm: AlgorithmType
    preset_id: str
    prompt_example: str
    formula_latex: str
    step_metrics: Dict[str, float]
    completions: List[CompletionBreakdown]
    preference_pairs: List[PreferencePairBreakdown]
    training_curve: List[TrainingCurvePoint]
    diagnostics: AlignmentDiagnostics


# ---------------------------------------------------------------------------
# 2. LoRA / QLoRA VRAM & Trainable Parameter Planner
# ---------------------------------------------------------------------------
class LoraPlanRequest(BaseModel):
    model_id: str = "qwen3-8b"
    precision_mode: PrecisionMode = "qlora_nf4"
    double_quant: bool = True
    rank: int = Field(16, ge=1, le=256)
    alpha: int = Field(32, ge=1, le=512)
    lora_dropout: float = Field(0.05, ge=0.0, le=0.5)
    target_modules: List[TargetModule] = Field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    optimizer: OptimizerType = "paged_adamw_8bit"
    seq_len: int = Field(2048, ge=128, le=32768)
    micro_batch_size: int = Field(2, ge=1, le=64)
    grad_accum_steps: int = Field(8, ge=1, le=128)
    gradient_checkpointing: bool = True
    training_stage: Literal["sft", "grpo", "dpo"] = "grpo"


class ModuleParamBreakdown(BaseModel):
    module: str
    d_in: int
    d_out: int
    params_per_layer: int
    total_params: int


class MemoryBreakdown(BaseModel):
    base_weights_gb: float
    lora_adapters_gb: float
    gradients_gb: float
    optimizer_states_gb: float
    activations_gb: float
    cuda_overhead_gb: float
    total_vram_gb: float


class GpuFitEntry(BaseModel):
    gpu_name: str
    vram_gb: int
    utilization_pct: float
    headroom_gb: float
    fits: bool
    status: Literal["optimal", "tight", "oom"]
    est_tokens_per_sec: int
    est_cost_per_hr_usd: float


class LoraPlanResponse(BaseModel):
    model: ModelSpec
    precision_mode: PrecisionMode
    total_params: int
    trainable_params: int
    trainable_pct: float
    effective_batch_tokens: int
    adapter_checkpoint_mb: float
    module_breakdown: List[ModuleParamBreakdown]
    memory: MemoryBreakdown
    comparison_totals_gb: Dict[str, float]
    gpu_fit: List[GpuFitEntry]
    recommended_gpu: str
    trl_python_snippet: str
    yaml_recipe: str


# ---------------------------------------------------------------------------
# 3. INT8 / INT4 Weight Quantization & SQNR Lab
# ---------------------------------------------------------------------------
class QuantAnalyzeRequest(BaseModel):
    scheme: QuantScheme = "int4_g128"
    quant_mode: QuantMode = "symmetric"
    enable_outliers: bool = True
    outlier_magnitude: float = Field(9.5, ge=2.0, le=20.0)
    model_id: str = "qwen3-8b"
    context_len: int = Field(4096, ge=512, le=32768)
    seed: int = Field(42, ge=1, le=999999)


class ErrorBucket(BaseModel):
    range_label: str
    count: int
    pct: float


class ChannelOutlierMetric(BaseModel):
    channel: int
    is_outlier: bool
    max_abs_weight: float
    sqnr_db: float
    max_error: float


class QuantSchemeResult(BaseModel):
    scheme: QuantScheme
    label: str
    bits_per_weight: float
    compression_ratio: float
    sqnr_db: float
    cosine_similarity: float
    rmse: float
    max_abs_error: float
    weight_memory_gb: float
    kv_cache_gb: float
    total_serving_gb: float
    est_decode_speedup: float
    quality_grade: Literal["lossless", "near-lossless", "good", "degraded"]


class QuantAnalyzeResponse(BaseModel):
    selected_scheme: QuantScheme
    quant_mode: QuantMode
    enable_outliers: bool
    outlier_magnitude: float
    model_name: str
    matrix_shape: List[int]
    selected_metrics: QuantSchemeResult
    error_histogram: List[ErrorBucket]
    channel_diagnostics: List[ChannelOutlierMetric]
    comparison_table: List[QuantSchemeResult]
    engineering_notes: List[str]
