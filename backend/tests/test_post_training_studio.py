"""Comprehensive pytest suite for PostTrain Lab backend math, API endpoints, and Vercel entrypoint."""

import math
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.alignment import simulate_alignment
from app.lora_planner import MODEL_BY_ID, compute_lora_module_breakdown, plan_lora_training
from app.main import app
from app.models import (
    AlignmentSimulateRequest,
    CompletionInput,
    LoraPlanRequest,
    QuantAnalyzeRequest,
)
from app.quant_lab import analyze_quantization

client = TestClient(app)


# ---------------------------------------------------------------------------
# 1. Alignment Simulator (GRPO / DPO / SimPO) Exact Math Tests
# ---------------------------------------------------------------------------
def test_grpo_group_relative_advantages_sum_to_zero_and_unit_std():
    completions = [
        CompletionInput(
            label="R1", summary="Correct", reward=1.0, logp_policy=-40.0, logp_old=-40.1, logp_ref=-40.2, num_tokens=100
        ),
        CompletionInput(
            label="R2", summary="Partial", reward=0.5, logp_policy=-45.0, logp_old=-45.0, logp_ref=-45.1, num_tokens=100
        ),
        CompletionInput(
            label="R3", summary="Wrong", reward=0.0, logp_policy=-50.0, logp_old=-49.8, logp_ref=-49.7, num_tokens=100
        ),
        CompletionInput(
            label="R4", summary="Correct", reward=1.0, logp_policy=-38.0, logp_old=-38.05, logp_ref=-38.1, num_tokens=100
        ),
    ]
    res = simulate_alignment(
        AlignmentSimulateRequest(
            algorithm="grpo",
            beta=0.04,
            clip_epsilon=0.2,
            custom_completions=completions,
        )
    )
    advs = [c.advantage for c in res.completions]
    assert abs(sum(advs)) < 1e-3
    std_adv = math.sqrt(sum(a * a for a in advs) / len(advs))
    assert abs(std_adv - 1.0) < 1e-3


def test_grpo_zero_std_group_detected_and_zeroes_advantages():
    identical = [
        CompletionInput(
            label=f"R{i}", summary="All passed", reward=1.0, logp_policy=-30.0, logp_old=-30.0, logp_ref=-30.1, num_tokens=80
        )
        for i in range(4)
    ]
    res = simulate_alignment(
        AlignmentSimulateRequest(algorithm="grpo", beta=0.05, custom_completions=identical)
    )
    assert res.step_metrics["zero_std_group"] == 1.0
    assert all(c.advantage == 0.0 for c in res.completions)
    assert any("zero reward variance" in f.lower() for f in res.diagnostics.findings)


def test_grpo_ppo_clipping_and_non_negative_schulman_kl():
    # Force ratio = exp(0.5) ~= 1.6487 > 1 + 0.2 for positive advantage -> must clip
    completions = [
        CompletionInput(
            label="ClipHigh", summary="High ratio", reward=1.0, logp_policy=-20.0, logp_old=-20.5, logp_ref=-20.8, num_tokens=60
        ),
        CompletionInput(
            label="Low", summary="Low reward", reward=0.0, logp_policy=-25.0, logp_old=-24.5, logp_ref=-24.2, num_tokens=60
        ),
    ]
    res = simulate_alignment(
        AlignmentSimulateRequest(algorithm="grpo", beta=0.05, clip_epsilon=0.2, custom_completions=completions)
    )
    c0, c1 = res.completions
    assert c0.was_clipped is True
    assert abs(c0.clipped_ratio - 1.2) < 1e-4
    assert c0.surrogate_obj <= c0.unclipped_obj + 1e-6
    assert c1.was_clipped is True
    assert abs(c1.clipped_ratio - 0.8) < 1e-4
    # Schulman k3 KL is strictly >= 0
    assert all(c.kl_k3 >= 0.0 for c in res.completions)
    expected_kl0 = math.exp(-0.8) - (-0.8) - 1.0
    assert abs(c0.kl_k3 - expected_kl0) < 1e-4


def test_dpo_exact_loss_and_gradient_weight():
    completions = [
        CompletionInput(
            label="Chosen", summary="Good", reward=1.0, logp_policy=-30.0, logp_old=-30.0, logp_ref=-34.0, num_tokens=100
        ),
        CompletionInput(
            label="Rejected", summary="Bad", reward=0.0, logp_policy=-42.0, logp_old=-42.0, logp_ref=-40.0, num_tokens=100
        ),
    ]
    beta = 0.1
    res = simulate_alignment(
        AlignmentSimulateRequest(algorithm="dpo", beta=beta, custom_completions=completions)
    )
    # delta_w = -30 - (-34) = +4; delta_l = -42 - (-40) = -2; margin = 0.1 * (4 - (-2)) = 0.6
    expected_margin = 0.6
    expected_loss = math.log1p(math.exp(-expected_margin))
    expected_grad_w = 1.0 / (1.0 + math.exp(expected_margin))
    pair = res.preference_pairs[0]
    assert abs(pair.reward_margin - expected_margin) < 1e-4
    assert abs(pair.pair_loss - expected_loss) < 1e-4
    assert abs(pair.grad_weight - expected_grad_w) < 1e-4
    assert pair.preference_correct is True


def test_simpo_length_normalized_margin_math():
    completions = [
        CompletionInput(
            label="ShortGood", summary="Concise", reward=1.0, logp_policy=-40.0, logp_old=-40.0, logp_ref=-45.0, num_tokens=100
        ),
        CompletionInput(
            label="LongBad", summary="Verbose", reward=0.0, logp_policy=-240.0, logp_old=-240.0, logp_ref=-240.0, num_tokens=300
        ),
    ]
    beta = 2.0
    gamma = 0.5
    res = simulate_alignment(
        AlignmentSimulateRequest(
            algorithm="simpo", beta=beta, simpo_gamma=gamma, custom_completions=completions
        )
    )
    # avg_w = -0.4, avg_l = -0.8 -> margin = 2.0 * (-0.4 - (-0.8)) - 0.5 = 0.3
    expected_margin = 0.3
    expected_loss = math.log1p(math.exp(-expected_margin))
    pair = res.preference_pairs[0]
    assert abs(pair.reward_margin - expected_margin) < 1e-4
    assert abs(pair.pair_loss - expected_loss) < 1e-4
    assert res.step_metrics["primary_loss"] == pytest.approx(expected_loss, abs=1e-4)


def test_overopt_collapse_preset_triggers_collapse_diagnostics():
    res = simulate_alignment(
        AlignmentSimulateRequest(
            algorithm="grpo",
            preset_id="overopt_collapse",
            beta=0.002,
            clip_epsilon=0.35,
            group_size=8,
            learning_rate=8e-6,
        )
    )
    assert len(res.training_curve) == 30
    assert res.diagnostics.health_status == "collapse"
    assert res.training_curve[-1].kl_divergence > 1.0
    assert res.training_curve[-1].policy_entropy < 0.25


def test_math_rlvr_preset_remains_healthy_across_30_steps():
    res = simulate_alignment(
        AlignmentSimulateRequest(
            algorithm="grpo",
            preset_id="math_rlvr",
            beta=0.04,
            clip_epsilon=0.2,
            group_size=8,
            learning_rate=1e-6,
        )
    )
    assert len(res.training_curve) == 30
    assert res.diagnostics.health_status == "healthy"
    assert res.training_curve[-1].mean_reward > res.training_curve[0].mean_reward


# ---------------------------------------------------------------------------
# 2. LoRA / QLoRA Parameter Count & VRAM Monotonicity Tests
# ---------------------------------------------------------------------------
def test_lora_exact_trainable_parameter_formula():
    model = MODEL_BY_ID["llama-3.1-8b"]
    rank = 16
    rows = compute_lora_module_breakdown(model, rank=rank, target_modules=["q_proj", "v_proj"])
    # q_proj: H=4096, out=32*128=4096 -> 16 * (4096 + 4096) * 32 layers = 4,194,304
    # v_proj: H=4096, out=8*128=1024  -> 16 * (4096 + 1024) * 32 layers = 2,621,440
    by_mod = {r.module: r for r in rows}
    assert by_mod["q_proj"].total_params == 16 * (4096 + 4096) * 32
    assert by_mod["v_proj"].total_params == 16 * (4096 + 1024) * 32


@pytest.mark.parametrize("model_id", ["qwen3-8b", "deepseek-r1-distill-14b", "qwen2.5-32b", "llama-3.3-70b"])
def test_vram_strict_monotonicity_qlora_lt_lora_lt_full(model_id: str):
    qlora = plan_lora_training(LoraPlanRequest(model_id=model_id, precision_mode="qlora_nf4", rank=16))
    lora = plan_lora_training(LoraPlanRequest(model_id=model_id, precision_mode="lora_bf16", rank=16))
    full = plan_lora_training(LoraPlanRequest(model_id=model_id, precision_mode="full_bf16", rank=16))

    assert qlora.memory.total_vram_gb < lora.memory.total_vram_gb < full.memory.total_vram_gb
    assert qlora.trainable_params == lora.trainable_params
    assert full.trainable_pct == pytest.approx(100.0, abs=1e-3)
    assert qlora.trainable_pct < 2.0


def test_gradient_checkpointing_reduces_activation_memory():
    no_ckpt = plan_lora_training(
        LoraPlanRequest(model_id="qwen3-8b", precision_mode="qlora_nf4", seq_len=4096, gradient_checkpointing=False)
    )
    with_ckpt = plan_lora_training(
        LoraPlanRequest(model_id="qwen3-8b", precision_mode="qlora_nf4", seq_len=4096, gradient_checkpointing=True)
    )
    assert with_ckpt.memory.activations_gb < no_ckpt.memory.activations_gb * 0.5


def test_double_quant_saves_base_weight_vram_and_generates_trl_recipe():
    dq_on = plan_lora_training(LoraPlanRequest(model_id="llama-3.3-70b", precision_mode="qlora_nf4", double_quant=True))
    dq_off = plan_lora_training(LoraPlanRequest(model_id="llama-3.3-70b", precision_mode="qlora_nf4", double_quant=False))
    assert dq_on.memory.base_weights_gb < dq_off.memory.base_weights_gb
    assert "BitsAndBytesConfig" in dq_on.trl_python_snippet
    assert "LoraConfig" in dq_on.trl_python_snippet
    assert "bnb_4bit_use_double_quant: true" in dq_on.yaml_recipe


def test_invalid_model_id_raises_value_error():
    with pytest.raises(ValueError, match="Unknown model_id"):
        plan_lora_training(LoraPlanRequest(model_id="nonexistent-999b"))


# ---------------------------------------------------------------------------
# 3. INT8 / INT4 Weight Quantization & SQNR Lab Tests
# ---------------------------------------------------------------------------
def test_quantization_per_channel_beats_per_tensor_under_outliers():
    res = analyze_quantization(
        QuantAnalyzeRequest(
            scheme="int8_per_channel",
            quant_mode="symmetric",
            enable_outliers=True,
            outlier_magnitude=10.0,
            seed=42,
        )
    )
    by_scheme = {row.scheme: row for row in res.comparison_table}
    assert by_scheme["fp16"].sqnr_db > by_scheme["int8_per_channel"].sqnr_db
    assert by_scheme["int8_per_channel"].sqnr_db > by_scheme["int8_per_tensor"].sqnr_db + 6.0
    assert by_scheme["int4_g32"].sqnr_db > by_scheme["int4_g128"].sqnr_db
    assert by_scheme["int4_g128"].compression_ratio > 3.5


def test_quantization_disabling_outliers_improves_int8_per_tensor_sqnr():
    with_out = analyze_quantization(
        QuantAnalyzeRequest(scheme="int8_per_tensor", enable_outliers=True, outlier_magnitude=12.0, seed=7)
    )
    no_out = analyze_quantization(
        QuantAnalyzeRequest(scheme="int8_per_tensor", enable_outliers=False, outlier_magnitude=12.0, seed=7)
    )
    assert no_out.selected_metrics.sqnr_db > with_out.selected_metrics.sqnr_db + 5.0
    assert no_out.selected_metrics.cosine_similarity >= with_out.selected_metrics.cosine_similarity


def test_quantization_error_histogram_and_channel_diagnostics_complete():
    res = analyze_quantization(
        QuantAnalyzeRequest(scheme="int4_g128", quant_mode="asymmetric", enable_outliers=True, model_id="qwen2.5-32b")
    )
    assert res.matrix_shape == [64, 128]
    assert len(res.error_histogram) == 10
    assert sum(b.count for b in res.error_histogram) == 64 * 128
    assert any(ch.is_outlier for ch in res.channel_diagnostics)
    assert len(res.comparison_table) == 5


# ---------------------------------------------------------------------------
# 4. FastAPI Endpoints & Vercel Entrypoint Tests
# ---------------------------------------------------------------------------
def test_api_health_endpoint():
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["service"] == "posttrain-lab-studio"


def test_api_models_catalog_endpoint():
    resp = client.get("/api/models")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["models"]) == 6
    assert len(body["alignment_presets"]) == 5
    assert len(body["quant_schemes"]) == 5


def test_api_alignment_simulate_endpoint_all_algorithms():
    for algo in ("grpo", "dpo", "simpo"):
        resp = client.post(
            "/api/alignment/simulate",
            json={"algorithm": algo, "beta": 0.08, "group_size": 6},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["algorithm"] == algo
        assert len(body["training_curve"]) == 30
        assert len(body["completions"]) == 6


def test_api_lora_plan_endpoint_and_400_on_bad_model():
    ok = client.post(
        "/api/lora/plan",
        json={"model_id": "qwen3-8b", "precision_mode": "qlora_nf4", "rank": 32, "alpha": 64},
    )
    assert ok.status_code == 200
    assert ok.json()["recommended_gpu"] == "RTX 4090 (24 GB)"

    bad = client.post("/api/lora/plan", json={"model_id": "invalid-model"})
    assert bad.status_code == 400


def test_api_quantize_analyze_endpoint():
    resp = client.post(
        "/api/quantize/analyze",
        json={"scheme": "int4_g32", "quant_mode": "symmetric", "enable_outliers": True, "model_id": "llama-3.1-8b"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["selected_scheme"] == "int4_g32"
    assert body["selected_metrics"]["sqnr_db"] > 18.0


def test_vercel_api_index_entrypoint():
    from api.index import app as vercel_app

    v_client = TestClient(vercel_app)
    health = v_client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    dist_index = ROOT_DIR / "frontend" / "dist" / "index.html"
    if dist_index.is_file():
        root = v_client.get("/")
        assert root.status_code == 200
        assert "PostTrain Lab" in root.text
