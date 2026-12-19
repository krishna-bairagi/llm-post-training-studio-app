"""Exact LoRA / QLoRA trainable parameter calculator, GPU VRAM estimator & TRL/PEFT recipe generator."""

import math
from typing import Dict, List, Tuple

from .models import (
    GpuFitEntry,
    LoraPlanRequest,
    LoraPlanResponse,
    MemoryBreakdown,
    ModelSpec,
    ModuleParamBreakdown,
    PrecisionMode,
    TargetModule,
)

GIB = 1024 ** 3

ALL_TARGET_MODULES: List[TargetModule] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

MODEL_CATALOG: List[ModelSpec] = [
    ModelSpec(
        id="qwen3-8b",
        name="Qwen3-8B",
        family="Qwen3",
        total_params_b=8.19,
        hidden_size=4096,
        intermediate_size=12288,
        num_layers=36,
        num_heads=32,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=151936,
        context_window=32768,
        notes="Strong reasoning & coding 8B dense backbone with GQA (4:1) — ideal for single-GPU GRPO.",
    ),
    ModelSpec(
        id="llama-3.1-8b",
        name="Llama-3.1-8B",
        family="Llama 3.1",
        total_params_b=8.03,
        hidden_size=4096,
        intermediate_size=14336,
        num_layers=32,
        num_heads=32,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=128256,
        context_window=131072,
        notes="Industry standard 8B open-weight dense transformer with SwiGLU FFN and 128K RoPE context.",
    ),
    ModelSpec(
        id="deepseek-r1-distill-14b",
        name="DeepSeek-R1-Distill-14B",
        family="DeepSeek-R1",
        total_params_b=14.77,
        hidden_size=5120,
        intermediate_size=13824,
        num_layers=48,
        num_heads=40,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=152064,
        context_window=131072,
        notes="Distilled reasoning backbone tailored for verifiable RL (GRPO) math and code post-training.",
    ),
    ModelSpec(
        id="mistral-small-24b",
        name="Mistral-Small-24B",
        family="Mistral",
        total_params_b=23.57,
        hidden_size=5120,
        intermediate_size=32768,
        num_layers=40,
        num_heads=32,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=131072,
        context_window=32768,
        notes="High-throughput 24B model with wide SwiGLU MLP — QLoRA fits comfortably on a single 24–48GB GPU.",
    ),
    ModelSpec(
        id="qwen2.5-32b",
        name="Qwen2.5-32B",
        family="Qwen2.5",
        total_params_b=32.76,
        hidden_size=5120,
        intermediate_size=27648,
        num_layers=64,
        num_heads=40,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=152064,
        context_window=131072,
        notes="Flagship mid-size reasoning/coding model; NF4 QLoRA brings training onto a single 48GB L40S or 80GB A100.",
    ),
    ModelSpec(
        id="llama-3.3-70b",
        name="Llama-3.3-70B",
        family="Llama 3.3",
        total_params_b=70.55,
        hidden_size=8192,
        intermediate_size=28672,
        num_layers=80,
        num_heads=64,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=128256,
        context_window=131072,
        notes="Frontier 70B dense architecture; NF4 QLoRA fits on a single 80GB H100 while Full FT demands 4x–8x H100.",
    ),
]

MODEL_BY_ID: Dict[str, ModelSpec] = {m.id: m for m in MODEL_CATALOG}

GPU_PROFILES = [
    {"name": "RTX 4090 (24 GB)", "vram_gb": 24, "tflops": 165.0, "cost_hr": 0.45},
    {"name": "L40S (48 GB)", "vram_gb": 48, "tflops": 366.0, "cost_hr": 1.15},
    {"name": "A100 SXM (80 GB)", "vram_gb": 80, "tflops": 312.0, "cost_hr": 1.85},
    {"name": "H100 SXM (80 GB)", "vram_gb": 80, "tflops": 989.0, "cost_hr": 3.20},
    {"name": "2x H100 SXM (160 GB)", "vram_gb": 160, "tflops": 1820.0, "cost_hr": 6.40},
    {"name": "4x H100 SXM (320 GB)", "vram_gb": 320, "tflops": 3450.0, "cost_hr": 12.80},
    {"name": "8x H100 SXM (640 GB)", "vram_gb": 640, "tflops": 6600.0, "cost_hr": 25.60},
]


def _module_dims(model: ModelSpec, module: TargetModule) -> Tuple[int, int]:
    h = model.hidden_size
    i = model.intermediate_size
    q_out = model.num_heads * model.head_dim
    kv_out = model.num_kv_heads * model.head_dim

    dims: Dict[TargetModule, Tuple[int, int]] = {
        "q_proj": (h, q_out),
        "k_proj": (h, kv_out),
        "v_proj": (h, kv_out),
        "o_proj": (q_out, h),
        "gate_proj": (h, i),
        "up_proj": (h, i),
        "down_proj": (i, h),
    }
    return dims[module]


def compute_lora_module_breakdown(
    model: ModelSpec,
    rank: int,
    target_modules: List[TargetModule],
) -> List[ModuleParamBreakdown]:
    seen = set()
    ordered_modules: List[TargetModule] = []
    for mod in target_modules:
        if mod not in seen:
            seen.add(mod)
            ordered_modules.append(mod)

    rows: List[ModuleParamBreakdown] = []
    for mod in ordered_modules:
        d_in, d_out = _module_dims(model, mod)
        # Exact PEFT LoRA parameter count: A (r x d_in) + B (d_out x r) = r * (d_in + d_out)
        per_layer = rank * (d_in + d_out)
        total = per_layer * model.num_layers
        rows.append(
            ModuleParamBreakdown(
                module=mod,
                d_in=d_in,
                d_out=d_out,
                params_per_layer=per_layer,
                total_params=total,
            )
        )
    return rows


def _estimate_memory(
    model: ModelSpec,
    precision_mode: PrecisionMode,
    double_quant: bool,
    trainable_lora_params: int,
    optimizer: str,
    seq_len: int,
    micro_batch_size: int,
    gradient_checkpointing: bool,
    training_stage: str,
) -> MemoryBreakdown:
    total_params = int(model.total_params_b * 1_000_000_000)

    if precision_mode == "full_bf16":
        base_bytes = total_params * 2.0
        lora_bytes = 0.0
        grad_bytes = total_params * 2.0
        # Mixed-precision AdamW keeps FP32 master weights (4B) + m/v states (8B for FP32 AdamW, 2B for 8-bit)
        opt_bytes_per_param = 12.0 if optimizer == "adamw_fp32" else 6.0
        opt_bytes = total_params * opt_bytes_per_param
    elif precision_mode == "lora_bf16":
        base_bytes = total_params * 2.0
        lora_bytes = trainable_lora_params * 2.0
        grad_bytes = trainable_lora_params * 2.0
        opt_bytes_per_param = 8.0 if optimizer == "adamw_fp32" else 2.0
        opt_bytes = trainable_lora_params * opt_bytes_per_param
    else:
        # NF4 QLoRA: 0.5 bytes/param + quantization constant overhead (0.032 B w/ double quant, 0.0625 B w/o)
        # Embedding & lm_head remain in BF16 (~2 * vocab_size * hidden_size * 2 bytes, tied/untied approx 1.5x)
        embed_params = int(model.vocab_size * model.hidden_size * 1.5)
        quantized_params = max(0, total_params - embed_params)
        nf4_bpp = 0.532 if double_quant else 0.5625
        base_bytes = quantized_params * nf4_bpp + embed_params * 2.0
        lora_bytes = trainable_lora_params * 2.0
        grad_bytes = trainable_lora_params * 2.0
        opt_bytes_per_param = 8.0 if optimizer == "adamw_fp32" else 2.0
        opt_bytes = trainable_lora_params * opt_bytes_per_param

    # Activation memory (FlashAttention-2 assumed, so attention is O(S) not O(S^2))
    # Per layer without checkpointing: ~10 * B * S * H * 2 bytes (residual, QKV, MLP gate/up/down)
    # With gradient checkpointing: store layer input checkpoints (~1.8x single layer + sqrt(L) buffer)
    tokens_in_batch = micro_batch_size * seq_len
    if gradient_checkpointing:
        effective_layers = max(2.0, math.sqrt(model.num_layers) * 1.15)
    else:
        effective_layers = float(model.num_layers)

    stage_multiplier = 1.0
    if training_stage == "dpo":
        # Chosen + rejected forward pass (with adapter-disabled ref pass)
        stage_multiplier = 1.45
    elif training_stage == "grpo":
        # Rollout log-prob pass + mini-batch policy gradient
        stage_multiplier = 1.30

    # Logits tensor (B * S * vocab * 2 bytes, chunked cross-entropy keeps peak ~0.35x)
    logits_bytes = tokens_in_batch * model.vocab_size * 2.0 * 0.35
    layer_act_bytes = tokens_in_batch * model.hidden_size * 10.0 * 2.0 * effective_layers
    act_bytes = (layer_act_bytes + logits_bytes) * stage_multiplier
    if precision_mode == "qlora_nf4":
        # Small dequantization workspace buffer per active block
        act_bytes += model.hidden_size * model.intermediate_size * 2.0 * 3.0

    # CUDA kernels, allocator fragmentation, and NCCL buffer
    cuda_overhead_gb = 1.15 if total_params < 20_000_000_000 else 1.85

    base_gb = base_bytes / GIB
    lora_gb = lora_bytes / GIB
    grad_gb = grad_bytes / GIB
    opt_gb = opt_bytes / GIB
    act_gb = act_bytes / GIB
    total_gb = base_gb + lora_gb + grad_gb + opt_gb + act_gb + cuda_overhead_gb

    return MemoryBreakdown(
        base_weights_gb=round(base_gb, 2),
        lora_adapters_gb=round(lora_gb, 3),
        gradients_gb=round(grad_gb, 3),
        optimizer_states_gb=round(opt_gb, 3),
        activations_gb=round(act_gb, 2),
        cuda_overhead_gb=round(cuda_overhead_gb, 2),
        total_vram_gb=round(total_gb, 2),
    )


def _generate_recipes(req: LoraPlanRequest, model: ModelSpec) -> Tuple[str, str]:
    hf_repo_map = {
        "qwen3-8b": "Qwen/Qwen3-8B",
        "llama-3.1-8b": "meta-llama/Llama-3.1-8B-Instruct",
        "deepseek-r1-distill-14b": "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
        "mistral-small-24b": "mistralai/Mistral-Small-24B-Instruct-2501",
        "qwen2.5-32b": "Qwen/Qwen2.5-32B-Instruct",
        "llama-3.3-70b": "meta-llama/Llama-3.3-70B-Instruct",
    }
    repo_id = hf_repo_map.get(model.id, model.name)
    optim_name = "paged_adamw_8bit" if req.optimizer == "paged_adamw_8bit" else "adamw_torch_fused"
    trainer_cls = {
        "sft": "SFTConfig",
        "grpo": "GRPOConfig",
        "dpo": "DPOConfig",
    }[req.training_stage]

    mods_py = ", ".join(f'"{m}"' for m in req.target_modules)
    bnb_block = ""
    if req.precision_mode == "qlora_nf4":
        bnb_block = (
            "bnb_config = BitsAndBytesConfig(\n"
            "    load_in_4bit=True,\n"
            '    bnb_4bit_quant_type="nf4",\n'
            "    bnb_4bit_compute_dtype=torch.bfloat16,\n"
            f"    bnb_4bit_use_double_quant={req.double_quant},\n"
            ")\n\n"
        )

    peft_block = ""
    if req.precision_mode != "full_bf16":
        peft_block = (
            "peft_config = LoraConfig(\n"
            f"    r={req.rank},\n"
            f"    lora_alpha={req.alpha},\n"
            f"    lora_dropout={req.lora_dropout},\n"
            '    bias="none",\n'
            '    task_type="CAUSAL_LM",\n'
            f"    target_modules=[{mods_py}],\n"
            ")\n\n"
        )

    python_snippet = (
        "import torch\n"
        "from peft import LoraConfig\n"
        "from transformers import BitsAndBytesConfig\n"
        f"from trl import {trainer_cls}\n\n"
        f'MODEL_ID = "{repo_id}"\n\n'
        f"{bnb_block}"
        f"{peft_block}"
        f"training_args = {trainer_cls}(\n"
        f'    output_dir="./outputs/{model.id}-{req.training_stage}-{req.precision_mode}",\n'
        "    bf16=True,\n"
        f"    per_device_train_batch_size={req.micro_batch_size},\n"
        f"    gradient_accumulation_steps={req.grad_accum_steps},\n"
        f"    gradient_checkpointing={req.gradient_checkpointing},\n"
        f'    optim="{optim_name}",\n'
        f"    max_length={req.seq_len},\n"
        "    learning_rate=1e-6 if 'grpo' == '"
        + req.training_stage
        + "' else 2e-5,\n"
        "    logging_steps=5,\n"
        ")"
    )

    mods_yaml = "\n".join(f"  - {m}" for m in req.target_modules)
    yaml_recipe = (
        f"model_name_or_path: {repo_id}\n"
        f"training_stage: {req.training_stage}\n"
        f"precision_mode: {req.precision_mode}\n"
        "torch_dtype: bfloat16\n"
        f"load_in_4bit: {str(req.precision_mode == 'qlora_nf4').lower()}\n"
        f"bnb_4bit_use_double_quant: {str(req.double_quant and req.precision_mode == 'qlora_nf4').lower()}\n"
        f"use_peft: {str(req.precision_mode != 'full_bf16').lower()}\n"
        f"lora_r: {req.rank}\n"
        f"lora_alpha: {req.alpha}\n"
        f"lora_dropout: {req.lora_dropout}\n"
        "lora_target_modules:\n"
        f"{mods_yaml}\n"
        f"per_device_train_batch_size: {req.micro_batch_size}\n"
        f"gradient_accumulation_steps: {req.grad_accum_steps}\n"
        f"gradient_checkpointing: {str(req.gradient_checkpointing).lower()}\n"
        f"max_seq_length: {req.seq_len}\n"
        f"optim: {optim_name}\n"
    )
    return python_snippet, yaml_recipe


def plan_lora_training(req: LoraPlanRequest) -> LoraPlanResponse:
    if req.model_id not in MODEL_BY_ID:
        raise ValueError(f"Unknown model_id '{req.model_id}'. Available: {', '.join(MODEL_BY_ID.keys())}")
    if not req.target_modules:
        raise ValueError("At least one target_module must be selected.")

    model = MODEL_BY_ID[req.model_id]
    total_params = int(model.total_params_b * 1_000_000_000)

    module_breakdown = compute_lora_module_breakdown(model, req.rank, req.target_modules)
    lora_trainable_params = sum(row.total_params for row in module_breakdown)
    trainable_params = total_params if req.precision_mode == "full_bf16" else lora_trainable_params
    trainable_pct = (trainable_params / total_params) * 100.0

    memory = _estimate_memory(
        model=model,
        precision_mode=req.precision_mode,
        double_quant=req.double_quant,
        trainable_lora_params=lora_trainable_params,
        optimizer=req.optimizer,
        seq_len=req.seq_len,
        micro_batch_size=req.micro_batch_size,
        gradient_checkpointing=req.gradient_checkpointing,
        training_stage=req.training_stage,
    )

    # Always compute all three precision modes for apples-to-apples comparison
    comparison_totals: Dict[str, float] = {}
    for mode in ("qlora_nf4", "lora_bf16", "full_bf16"):
        mem_mode = _estimate_memory(
            model=model,
            precision_mode=mode,  # type: ignore[arg-type]
            double_quant=req.double_quant,
            trainable_lora_params=lora_trainable_params,
            optimizer=req.optimizer,
            seq_len=req.seq_len,
            micro_batch_size=req.micro_batch_size,
            gradient_checkpointing=req.gradient_checkpointing,
            training_stage=req.training_stage,
        )
        comparison_totals[mode] = mem_mode.total_vram_gb

    # GPU fit evaluation & throughput estimate (6N FLOPs/token for Full FT, ~4.2N for LoRA, ~3.4N + dequant overhead for QLoRA)
    flops_per_token_factor = {
        "full_bf16": 6.0,
        "lora_bf16": 4.4,
        "qlora_nf4": 5.2,
    }[req.precision_mode]
    ckpt_penalty = 1.28 if req.gradient_checkpointing else 1.0
    flops_per_token = flops_per_token_factor * total_params * ckpt_penalty

    gpu_fit: List[GpuFitEntry] = []
    recommended_gpu = "8x H100 SXM (640 GB) or Multi-Node FSDP"
    picked = False

    for gpu in GPU_PROFILES:
        vram_cap = int(gpu["vram_gb"])
        util_pct = (memory.total_vram_gb / vram_cap) * 100.0
        headroom = vram_cap - memory.total_vram_gb
        fits = memory.total_vram_gb <= vram_cap * 0.96
        if not fits:
            status = "oom"
        elif util_pct > 84.0:
            status = "tight"
        else:
            status = "optimal"

        # Realistic MFU (~38% on single GPU, slightly lower on QLoRA due to dequant)
        mfu = 0.31 if req.precision_mode == "qlora_nf4" else 0.40
        achieved_flops = float(gpu["tflops"]) * 1e12 * mfu
        est_tps = int(max(60.0, achieved_flops / max(flops_per_token, 1.0)))

        if fits and not picked:
            recommended_gpu = str(gpu["name"])
            picked = True

        gpu_fit.append(
            GpuFitEntry(
                gpu_name=str(gpu["name"]),
                vram_gb=vram_cap,
                utilization_pct=round(util_pct, 1),
                headroom_gb=round(headroom, 2),
                fits=fits,
                status=status,  # type: ignore[arg-type]
                est_tokens_per_sec=est_tps,
                est_cost_per_hr_usd=float(gpu["cost_hr"]),
            )
        )

    adapter_checkpoint_mb = (
        round((trainable_params * 2.0) / (1024 ** 2), 2)
        if req.precision_mode != "full_bf16"
        else round((total_params * 2.0) / (1024 ** 2), 1)
    )
    effective_batch_tokens = req.micro_batch_size * req.grad_accum_steps * req.seq_len
    trl_snippet, yaml_recipe = _generate_recipes(req, model)

    return LoraPlanResponse(
        model=model,
        precision_mode=req.precision_mode,
        total_params=total_params,
        trainable_params=trainable_params,
        trainable_pct=round(trainable_pct, 4),
        effective_batch_tokens=effective_batch_tokens,
        adapter_checkpoint_mb=adapter_checkpoint_mb,
        module_breakdown=module_breakdown,
        memory=memory,
        comparison_totals_gb=comparison_totals,
        gpu_fit=gpu_fit,
        recommended_gpu=recommended_gpu,
        trl_python_snippet=trl_snippet,
        yaml_recipe=yaml_recipe,
    )
