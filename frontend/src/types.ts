export type AlgorithmType = "grpo" | "dpo" | "simpo";
export type PrecisionMode = "full_bf16" | "lora_bf16" | "qlora_nf4";
export type OptimizerType = "adamw_fp32" | "paged_adamw_8bit";
export type TargetModule =
  | "q_proj"
  | "k_proj"
  | "v_proj"
  | "o_proj"
  | "gate_proj"
  | "up_proj"
  | "down_proj";
export type QuantScheme =
  | "fp16"
  | "int8_per_tensor"
  | "int8_per_channel"
  | "int4_g128"
  | "int4_g32";
export type QuantMode = "symmetric" | "asymmetric";

export interface ModelSpec {
  id: string;
  name: string;
  family: string;
  total_params_b: number;
  hidden_size: number;
  intermediate_size: number;
  num_layers: number;
  num_heads: number;
  num_kv_heads: number;
  head_dim: number;
  vocab_size: number;
  context_window: number;
  notes: string;
}

export interface AlignmentPreset {
  id: string;
  label: string;
  badge: string;
  description: string;
  algorithm: AlgorithmType;
  beta: number;
  clip_epsilon: number;
  group_size: number;
  learning_rate: number;
  simpo_gamma: number;
  prompt_example: string;
}

export interface ModelsCatalogResponse {
  models: ModelSpec[];
  alignment_presets: AlignmentPreset[];
  target_modules: TargetModule[];
  quant_schemes: Array<{ id: string; label: string; bits: string }>;
}

export interface AlignmentSimulateRequest {
  algorithm: AlgorithmType;
  preset_id?: string;
  beta: number;
  clip_epsilon: number;
  group_size: number;
  learning_rate: number;
  simpo_gamma: number;
  seed: number;
}

export interface CompletionBreakdown {
  index: number;
  label: string;
  summary: string;
  reward: number;
  num_tokens: number;
  logp_policy: number;
  logp_old: number;
  logp_ref: number;
  advantage: number;
  ratio: number;
  clipped_ratio: number;
  unclipped_obj: number;
  clipped_obj: number;
  surrogate_obj: number;
  kl_k3: number;
  was_clipped: boolean;
  role_tag: string;
}

export interface PreferencePairBreakdown {
  pair_index: number;
  chosen_label: string;
  rejected_label: string;
  chosen_tokens: number;
  rejected_tokens: number;
  chosen_implicit_reward: number;
  rejected_implicit_reward: number;
  reward_margin: number;
  pair_loss: number;
  grad_weight: number;
  preference_correct: boolean;
}

export interface TrainingCurvePoint {
  step: number;
  mean_reward: number;
  kl_divergence: number;
  policy_entropy: number;
  clip_fraction: number;
  loss: number;
  zero_std_group_ratio: number;
}

export interface AlignmentDiagnostics {
  health_status: "healthy" | "warning" | "collapse";
  headline: string;
  findings: string[];
  recommendations: string[];
}

export interface AlignmentSimulateResponse {
  algorithm: AlgorithmType;
  preset_id: string;
  prompt_example: string;
  formula_latex: string;
  step_metrics: Record<string, number>;
  completions: CompletionBreakdown[];
  preference_pairs: PreferencePairBreakdown[];
  training_curve: TrainingCurvePoint[];
  diagnostics: AlignmentDiagnostics;
}

export interface LoraPlanRequest {
  model_id: string;
  precision_mode: PrecisionMode;
  double_quant: boolean;
  rank: number;
  alpha: number;
  lora_dropout: number;
  target_modules: TargetModule[];
  optimizer: OptimizerType;
  seq_len: number;
  micro_batch_size: number;
  grad_accum_steps: number;
  gradient_checkpointing: boolean;
  training_stage: "sft" | "grpo" | "dpo";
}

export interface ModuleParamBreakdown {
  module: string;
  d_in: number;
  d_out: number;
  params_per_layer: number;
  total_params: number;
}

export interface MemoryBreakdown {
  base_weights_gb: number;
  lora_adapters_gb: number;
  gradients_gb: number;
  optimizer_states_gb: number;
  activations_gb: number;
  cuda_overhead_gb: number;
  total_vram_gb: number;
}

export interface GpuFitEntry {
  gpu_name: string;
  vram_gb: number;
  utilization_pct: number;
  headroom_gb: number;
  fits: boolean;
  status: "optimal" | "tight" | "oom";
  est_tokens_per_sec: number;
  est_cost_per_hr_usd: number;
}

export interface LoraPlanResponse {
  model: ModelSpec;
  precision_mode: PrecisionMode;
  total_params: number;
  trainable_params: number;
  trainable_pct: number;
  effective_batch_tokens: number;
  adapter_checkpoint_mb: number;
  module_breakdown: ModuleParamBreakdown[];
  memory: MemoryBreakdown;
  comparison_totals_gb: Record<string, number>;
  gpu_fit: GpuFitEntry[];
  recommended_gpu: string;
  trl_python_snippet: string;
  yaml_recipe: string;
}

export interface QuantAnalyzeRequest {
  scheme: QuantScheme;
  quant_mode: QuantMode;
  enable_outliers: boolean;
  outlier_magnitude: number;
  model_id: string;
  context_len: number;
  seed: number;
}

export interface ErrorBucket {
  range_label: string;
  count: number;
  pct: number;
}

export interface ChannelOutlierMetric {
  channel: number;
  is_outlier: boolean;
  max_abs_weight: number;
  sqnr_db: number;
  max_error: number;
}

export interface QuantSchemeResult {
  scheme: QuantScheme;
  label: string;
  bits_per_weight: number;
  compression_ratio: number;
  sqnr_db: number;
  cosine_similarity: number;
  rmse: number;
  max_abs_error: number;
  weight_memory_gb: number;
  kv_cache_gb: number;
  total_serving_gb: number;
  est_decode_speedup: number;
  quality_grade: "lossless" | "near-lossless" | "good" | "degraded";
}

export interface QuantAnalyzeResponse {
  selected_scheme: QuantScheme;
  quant_mode: QuantMode;
  enable_outliers: boolean;
  outlier_magnitude: number;
  model_name: string;
  matrix_shape: number[];
  selected_metrics: QuantSchemeResult;
  error_histogram: ErrorBucket[];
  channel_diagnostics: ChannelOutlierMetric[];
  comparison_table: QuantSchemeResult[];
  engineering_notes: string[];
}
