"""Pure-Python INT8 / INT4 weight quantization & SQNR analysis lab with LLM outlier channel simulation."""

import math
import random
from typing import Dict, List, Tuple

from .lora_planner import MODEL_BY_ID
from .models import (
    ChannelOutlierMetric,
    ErrorBucket,
    QuantAnalyzeRequest,
    QuantAnalyzeResponse,
    QuantMode,
    QuantScheme,
    QuantSchemeResult,
)

NUM_OUT_CHANNELS = 64
NUM_IN_FEATURES = 128

QUANT_SCHEMES_META: List[Dict[str, str]] = [
    {"id": "fp16", "label": "FP16 Baseline", "bits": "16.0"},
    {"id": "int8_per_tensor", "label": "INT8 Per-Tensor", "bits": "8.0"},
    {"id": "int8_per_channel", "label": "INT8 Per-Channel", "bits": "8.03"},
    {"id": "int4_g128", "label": "INT4 Group-128", "bits": "4.13"},
    {"id": "int4_g32", "label": "INT4 Group-32", "bits": "4.50"},
]


def _generate_llm_weight_matrix(
    enable_outliers: bool,
    outlier_magnitude: float,
    seed: int,
) -> Tuple[List[List[float]], List[int]]:
    """Generates a realistic heavy-tailed LLM linear projection weight matrix (64 x 128)."""
    rng = random.Random(seed)
    outlier_channels = [7, 37] if enable_outliers else []
    outlier_set = set(outlier_channels)

    matrix: List[List[float]] = []
    for ch in range(NUM_OUT_CHANNELS):
        # Slightly varied per-channel std around 0.032 (typical transformer linear projection)
        ch_std = 0.026 + 0.014 * ((ch * 7) % 11) / 10.0
        row: List[float] = []
        is_outlier = ch in outlier_set
        for col in range(NUM_IN_FEATURES):
            # Realistic transformer weight core + slight heavy tail
            u = rng.random()
            val = rng.gauss(0.0, ch_std * (1.55 if u < 0.04 else 1.0))
            if is_outlier and col % 16 == 3:
                # Sparse LLM.int8() / SmoothQuant salient spikes (~0.25% of tensor)
                # Dramatically inflates global per-tensor max_abs while staying isolated to 2 channels
                sign = 1.0 if val >= 0.0 else -1.0
                val = sign * ch_std * outlier_magnitude * (0.9 + 0.25 * rng.random())
            row.append(val)
        matrix.append(row)
    return matrix, outlier_channels


def _quantize_fp16_approx(val: float) -> float:
    """Simulates IEEE-754 float16 mantissa rounding (10-bit significand)."""
    if val == 0.0:
        return 0.0
    exp = math.floor(math.log2(abs(val)))
    step = (2.0 ** exp) / 1024.0
    return round(val / step) * step


def _quantize_block(values: List[float], bits: int, mode: QuantMode) -> List[float]:
    if not values:
        return []
    if mode == "symmetric":
        qmax = (1 << (bits - 1)) - 1
        max_abs = max(abs(v) for v in values)
        if max_abs < 1e-12:
            return [0.0] * len(values)
        scale = max_abs / qmax
        inv_scale = 1.0 / scale
        out: List[float] = []
        for v in values:
            q = max(-qmax, min(qmax, round(v * inv_scale)))
            out.append(q * scale)
        return out
    else:
        qmax = (1 << bits) - 1
        vmin = min(values)
        vmax = max(values)
        span = vmax - vmin
        if span < 1e-12:
            return [vmin] * len(values)
        scale = span / qmax
        inv_scale = 1.0 / scale
        zp = round(-vmin * inv_scale)
        zp = max(0, min(qmax, zp))
        out = []
        for v in values:
            q = max(0, min(qmax, round(v * inv_scale) + zp))
            out.append((q - zp) * scale)
        return out


def _quantize_matrix(
    matrix: List[List[float]],
    scheme: QuantScheme,
    mode: QuantMode,
) -> List[List[float]]:
    if scheme == "fp16":
        return [[_quantize_fp16_approx(v) for v in row] for row in matrix]

    if scheme == "int8_per_tensor":
        flat = [v for row in matrix for v in row]
        q_flat = _quantize_block(flat, bits=8, mode=mode)
        return [
            q_flat[r * NUM_IN_FEATURES : (r + 1) * NUM_IN_FEATURES]
            for r in range(NUM_OUT_CHANNELS)
        ]

    if scheme == "int8_per_channel":
        return [_quantize_block(row, bits=8, mode=mode) for row in matrix]

    group_size = 128 if scheme == "int4_g128" else 32
    quantized: List[List[float]] = []
    for row in matrix:
        q_row: List[float] = []
        for start in range(0, len(row), group_size):
            chunk = row[start : start + group_size]
            q_row.extend(_quantize_block(chunk, bits=4, mode=mode))
        quantized.append(q_row)
    return quantized


def _compute_metrics(
    orig: List[List[float]],
    quant: List[List[float]],
    scheme: QuantScheme,
    mode: QuantMode,
    model_id: str,
    context_len: int,
) -> Tuple[QuantSchemeResult, List[float]]:
    signal_power = 0.0
    noise_power = 0.0
    dot_prod = 0.0
    norm_q = 0.0
    max_abs_err = 0.0
    abs_errors: List[float] = []

    for r in range(len(orig)):
        o_row = orig[r]
        q_row = quant[r]
        for c in range(len(o_row)):
            w = o_row[c]
            wq = q_row[c]
            err = abs(w - wq)
            abs_errors.append(err)
            if err > max_abs_err:
                max_abs_err = err
            signal_power += w * w
            noise_power += err * err
            dot_prod += w * wq
            norm_q += wq * wq

    total_n = len(orig) * len(orig[0])
    rmse = math.sqrt(noise_power / max(total_n, 1))
    sqnr_db = 10.0 * math.log10((signal_power + 1e-15) / (noise_power + 1e-15))
    denom = math.sqrt(signal_power) * math.sqrt(norm_q)
    cosine_sim = dot_prod / denom if denom > 1e-15 else 1.0

    # Effective bits per weight including scale / zero-point metadata overhead
    asym_extra = 1.0 if mode == "asymmetric" else 0.0
    scheme_specs: Dict[QuantScheme, Tuple[str, float, float]] = {
        "fp16": ("FP16 Baseline", 16.0, 1.00),
        "int8_per_tensor": ("INT8 Per-Tensor", 8.0, 1.72),
        "int8_per_channel": ("INT8 Per-Channel", 8.0 + (16.0 + 8.0 * asym_extra) / 4096.0, 1.68),
        "int4_g128": ("INT4 Group-128", 4.0 + (16.0 + 4.0 * asym_extra) / 128.0, 2.75),
        "int4_g32": ("INT4 Group-32", 4.0 + (16.0 + 4.0 * asym_extra) / 32.0, 2.48),
    }
    label, bpw, est_speedup = scheme_specs[scheme]
    compression_ratio = 16.0 / bpw

    model = MODEL_BY_ID.get(model_id, next(iter(MODEL_BY_ID.values())))
    total_params = model.total_params_b * 1e9
    weight_mem_gb = (total_params * (bpw / 8.0)) / (1024 ** 3)
    # KV cache at FP16 for batch=1 across context_len: 2 (K+V) * layers * kv_heads * head_dim * context * 2 bytes
    kv_cache_bytes = 2 * model.num_layers * model.num_kv_heads * model.head_dim * context_len * 2
    kv_cache_gb = kv_cache_bytes / (1024 ** 3)
    total_serving_gb = weight_mem_gb + kv_cache_gb

    if sqnr_db >= 45.0:
        grade = "lossless"
    elif sqnr_db >= 26.0:
        grade = "near-lossless"
    elif sqnr_db >= 19.5:
        grade = "good"
    else:
        grade = "degraded"

    res = QuantSchemeResult(
        scheme=scheme,
        label=label,
        bits_per_weight=round(bpw, 3),
        compression_ratio=round(compression_ratio, 2),
        sqnr_db=round(sqnr_db, 2),
        cosine_similarity=round(min(1.0, cosine_sim), 6),
        rmse=round(rmse, 6),
        max_abs_error=round(max_abs_err, 6),
        weight_memory_gb=round(weight_mem_gb, 2),
        kv_cache_gb=round(kv_cache_gb, 2),
        total_serving_gb=round(total_serving_gb, 2),
        est_decode_speedup=round(est_speedup, 2),
        quality_grade=grade,  # type: ignore[arg-type]
    )
    return res, abs_errors


def _build_error_histogram(abs_errors: List[float], num_bins: int = 10) -> List[ErrorBucket]:
    max_e = max(abs_errors) if abs_errors else 1e-6
    max_e = max(max_e, 1e-7)
    step = max_e / num_bins
    counts = [0] * num_bins
    for e in abs_errors:
        idx = min(num_bins - 1, int(e / step))
        counts[idx] += 1

    total = max(len(abs_errors), 1)
    buckets: List[ErrorBucket] = []
    for i in range(num_bins):
        lo = i * step
        hi = (i + 1) * step
        buckets.append(
            ErrorBucket(
                range_label=f"{lo:.4f}–{hi:.4f}",
                count=counts[i],
                pct=round((counts[i] / total) * 100.0, 2),
            )
        )
    return buckets


def _build_channel_diagnostics(
    orig: List[List[float]],
    quant: List[List[float]],
    outlier_channels: List[int],
) -> List[ChannelOutlierMetric]:
    outlier_set = set(outlier_channels)
    picked_channels = list(outlier_channels)
    for c in (0, 8, 24, 32, 48, 60):
        if c not in outlier_set and len(picked_channels) < 6:
            picked_channels.append(c)

    diagnostics: List[ChannelOutlierMetric] = []
    for ch in sorted(picked_channels[:6]):
        o_row = orig[ch]
        q_row = quant[ch]
        sig = sum(w * w for w in o_row)
        noise = sum((w - wq) ** 2 for w, wq in zip(o_row, q_row))
        sqnr = 10.0 * math.log10((sig + 1e-15) / (noise + 1e-15))
        max_w = max(abs(w) for w in o_row)
        max_err = max(abs(w - wq) for w, wq in zip(o_row, q_row))
        diagnostics.append(
            ChannelOutlierMetric(
                channel=ch,
                is_outlier=ch in outlier_set,
                max_abs_weight=round(max_w, 4),
                sqnr_db=round(sqnr, 2),
                max_error=round(max_err, 5),
            )
        )
    return diagnostics


def analyze_quantization(req: QuantAnalyzeRequest) -> QuantAnalyzeResponse:
    if req.model_id not in MODEL_BY_ID:
        raise ValueError(f"Unknown model_id '{req.model_id}'.")
    model = MODEL_BY_ID[req.model_id]

    orig_matrix, outlier_channels = _generate_llm_weight_matrix(
        enable_outliers=req.enable_outliers,
        outlier_magnitude=req.outlier_magnitude,
        seed=req.seed,
    )

    all_schemes: List[QuantScheme] = [
        "fp16",
        "int8_per_tensor",
        "int8_per_channel",
        "int4_g128",
        "int4_g32",
    ]
    comparison: List[QuantSchemeResult] = []
    selected_result = None
    selected_errors: List[float] = []
    selected_quant_matrix: List[List[float]] = []

    for scheme in all_schemes:
        q_mat = _quantize_matrix(orig_matrix, scheme=scheme, mode=req.quant_mode)
        metrics, abs_errors = _compute_metrics(
            orig=orig_matrix,
            quant=q_mat,
            scheme=scheme,
            mode=req.quant_mode,
            model_id=req.model_id,
            context_len=req.context_len,
        )
        comparison.append(metrics)
        if scheme == req.scheme:
            selected_result = metrics
            selected_errors = abs_errors
            selected_quant_matrix = q_mat

    assert selected_result is not None
    error_histogram = _build_error_histogram(selected_errors, num_bins=10)
    channel_diagnostics = _build_channel_diagnostics(
        orig_matrix, selected_quant_matrix, outlier_channels
    )

    by_scheme = {item.scheme: item for item in comparison}
    notes: List[str] = []
    if req.enable_outliers:
        gain = by_scheme["int8_per_channel"].sqnr_db - by_scheme["int8_per_tensor"].sqnr_db
        notes.append(
            f"Outlier stress active ({req.outlier_magnitude:.1f}x spikes on channels {outlier_channels}): "
            f"Per-channel INT8 recovers +{gain:.1f} dB SQNR over per-tensor INT8 by isolating outlier scaling factors."
        )
    else:
        notes.append(
            "Outlier channels disabled: weights follow a near-Gaussian distribution where per-tensor and per-channel INT8 remain close."
        )

    g32_gain = by_scheme["int4_g32"].sqnr_db - by_scheme["int4_g128"].sqnr_db
    notes.append(
        f"INT4 group-32 improves SQNR by +{g32_gain:.2f} dB over group-128 at a cost of "
        f"+{by_scheme['int4_g32'].bits_per_weight - by_scheme['int4_g128'].bits_per_weight:.2f} bits/weight metadata overhead."
    )
    notes.append(
        f"For {model.name} at {req.context_len:,} context tokens, {selected_result.label} reduces total serving VRAM "
        f"from {by_scheme['fp16'].total_serving_gb:.2f} GiB (FP16) to {selected_result.total_serving_gb:.2f} GiB "
        f"({selected_result.compression_ratio:.2f}x weight compression, ~{selected_result.est_decode_speedup:.2f}x ONNX/vLLM memory-bound decode speedup)."
    )

    return QuantAnalyzeResponse(
        selected_scheme=req.scheme,
        quant_mode=req.quant_mode,
        enable_outliers=req.enable_outliers,
        outlier_magnitude=req.outlier_magnitude,
        model_name=model.name,
        matrix_shape=[NUM_OUT_CHANNELS, NUM_IN_FEATURES],
        selected_metrics=selected_result,
        error_histogram=error_histogram,
        channel_diagnostics=channel_diagnostics,
        comparison_table=comparison,
        engineering_notes=notes,
    )
