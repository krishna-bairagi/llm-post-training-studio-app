"""Exact GRPO (RLVR), DPO, and SimPO alignment math & 30-step training dynamics simulator."""

import math
import random
from typing import Dict, List, Tuple

from .models import (
    AlignmentDiagnostics,
    AlignmentPreset,
    AlignmentSimulateRequest,
    AlignmentSimulateResponse,
    CompletionBreakdown,
    CompletionInput,
    PreferencePairBreakdown,
    TrainingCurvePoint,
)

EPS_STD = 1e-8

ALIGNMENT_PRESETS: List[AlignmentPreset] = [
    AlignmentPreset(
        id="math_rlvr",
        label="Math RLVR (GRPO)",
        badge="RLVR",
        description="Group-relative policy optimization with binary + format verifiable math rewards (GSM8K / AIME style).",
        algorithm="grpo",
        beta=0.04,
        clip_epsilon=0.20,
        group_size=8,
        learning_rate=1e-6,
        simpo_gamma=0.5,
        prompt_example="Solve for all integers n such that n^2 + 3n + 14 is divisible by n + 2. Show step-by-step reasoning and box final answer.",
    ),
    AlignmentPreset(
        id="code_verifier",
        label="Code Verifier Pass@k",
        badge="RLVR",
        description="Unit-test sandbox rewards (compile + pass rate) with moderate KL regularization to preserve syntax fluency.",
        algorithm="grpo",
        beta=0.06,
        clip_epsilon=0.20,
        group_size=6,
        learning_rate=8e-7,
        simpo_gamma=0.5,
        prompt_example="Implement an O(n log k) streaming merge_k_sorted_iterators(iters) generator in Python with strict typing and edge-case handling.",
    ),
    AlignmentPreset(
        id="preference_dpo",
        label="Preference DPO",
        badge="Offline",
        description="Direct Preference Optimization maximizing implicit reward margin beta * (delta_logp_w - delta_logp_l) against a frozen reference policy.",
        algorithm="dpo",
        beta=0.10,
        clip_epsilon=0.20,
        group_size=6,
        learning_rate=5e-7,
        simpo_gamma=0.5,
        prompt_example="Explain why FlashAttention-2 reduces HBM reads/writes compared to standard attention without changing exact mathematical output.",
    ),
    AlignmentPreset(
        id="simpo_length_norm",
        label="Length-Norm SimPO",
        badge="Ref-Free",
        description="Reference-free SimPO optimizing average log-prob per token with target margin gamma to eliminate verbosity bias.",
        algorithm="simpo",
        beta=2.0,
        clip_epsilon=0.20,
        group_size=6,
        learning_rate=6e-7,
        simpo_gamma=1.0,
        prompt_example="Compare QLoRA NF4 double quantization vs FP16 LoRA for fine-tuning a 32B model on a single 48GB L40S GPU.",
    ),
    AlignmentPreset(
        id="overopt_collapse",
        label="Over-Optimization Collapse",
        badge="Warning",
        description="Low KL penalty (beta=0.002) + aggressive LR triggers policy drift, high clip fraction, entropy collapse, and reward hacking.",
        algorithm="grpo",
        beta=0.002,
        clip_epsilon=0.35,
        group_size=8,
        learning_rate=8e-6,
        simpo_gamma=0.5,
        prompt_example="Generate a concise proof for the AM-GM inequality and format the conclusion strictly inside <answer> tags.",
    ),
]

PRESET_BY_ID: Dict[str, AlignmentPreset] = {p.id: p for p in ALIGNMENT_PRESETS}


def _safe_exp(x: float) -> float:
    return math.exp(max(-40.0, min(40.0, x)))


def _softplus_neg(margin: float) -> float:
    """Computes -log(sigmoid(margin)) = log(1 + exp(-margin)) stably."""
    if margin >= 0.0:
        return math.log1p(math.exp(-min(margin, 40.0)))
    return -margin + math.log1p(math.exp(max(margin, -40.0)))


def _sigmoid_neg(margin: float) -> float:
    """Computes sigmoid(-margin) = 1 / (1 + exp(margin)) stably."""
    if margin >= 0.0:
        e = math.exp(-min(margin, 40.0))
        return e / (1.0 + e)
    e = math.exp(max(margin, -40.0))
    return 1.0 / (1.0 + e)


def _schulman_k3_kl(logp_policy: float, logp_ref: float) -> float:
    """Unbiased non-negative Schulman k3 KL approximation: exp(log r) - log r - 1."""
    log_r = logp_ref - logp_policy
    # Guard extreme shifts while keeping exact formula for realistic ranges
    clamped = max(-15.0, min(15.0, log_r))
    return max(0.0, math.exp(clamped) - clamped - 1.0)


def _build_default_completions(
    preset_id: str,
    group_size: int,
    learning_rate: float,
    beta: float,
    seed: int,
) -> List[CompletionInput]:
    rng = random.Random(seed + sum(ord(ch) for ch in preset_id))
    lr_scale = math.sqrt(max(learning_rate, 1e-8) / 1e-6)
    kl_drift_scale = lr_scale * (0.35 if beta < 0.01 else 0.14)

    templates: Dict[str, List[Tuple[str, str, float, int]]] = {
        "math_rlvr": [
            ("Rollout #1", "Polynomial division -> 12/(n+2), all 12 divisors verified", 1.0, 218),
            ("Rollout #2", "Correct integer set via modular arithmetic, boxed answer", 1.0, 246),
            ("Rollout #3", "Valid format & algebra, missed negative divisors (-14..-3)", 0.25, 294),
            ("Rollout #4", "Sign flip in remainder (n^2+3n+14 = (n+2)(n+1)+12)", 0.0, 265),
            ("Rollout #5", "Clean Euclidean reduction + explicit check of all 12 cases", 1.0, 198),
            ("Rollout #6", "Correct divisors listed, failed final <answer> tag format", 0.2, 312),
            ("Rollout #7", "Arithmetic slip when evaluating n = -8, wrong cardinality", 0.0, 281),
            ("Rollout #8", "Short derivation, verifies positive & negative factors", 1.0, 210),
        ],
        "code_verifier": [
            ("Rollout #1", "heapq with tie-breaker counter, 14/14 unit tests pass", 1.0, 182),
            ("Rollout #2", "Valid min-heap, crashes on empty iterator input (11/14)", 0.65, 204),
            ("Rollout #3", "Materializes all streams into list — O(N log N) TLE", 0.2, 165),
            ("Rollout #4", "Clean heapq + StopIteration guard + Protocol types (14/14)", 1.0, 194),
            ("Rollout #5", "Tuple comparison TypeError on equal keys without index", 0.3, 215),
            ("Rollout #6", "Syntax error on walrus expression inside generator", 0.0, 142),
            ("Rollout #7", "Exact O(n log k) lazy generator, passes stress test", 1.0, 176),
            ("Rollout #8", "Off-by-one skips final element of last iterator", 0.4, 188),
        ],
        "preference_dpo": [
            ("Chosen A", "Explains SRAM tiling, online softmax rescaling, IO complexity O(N^2 d^2 / M)", 1.0, 196),
            ("Rejected A", "Vague summary confusing FlashAttention with sparse attention approximation", 0.1, 310),
            ("Chosen B", "Contrasts HBM vs on-chip SRAM bandwidth and backward recomputation", 1.0, 212),
            ("Rejected B", "Claims FlashAttention-2 drops attention weights below threshold", 0.0, 285),
            ("Chosen C", "Details warp-level partitioning and reduced non-matmul FLOPs in FA-2", 0.95, 184),
            ("Rejected C", "Verbose repetition without explaining online softmax or tiling", 0.15, 360),
            ("Chosen D", "Clear memory hierarchy diagram in prose with exact exactness proof", 0.9, 205),
            ("Rejected D", "Hallucinates 4-bit quantization as the reason FlashAttention is fast", 0.0, 240),
        ],
        "simpo_length_norm": [
            ("Concise #1", "Direct VRAM table: 32B NF4 (~19.2 GB) + LoRA fits L40S 48GB; FP16 OOMs", 1.0, 148),
            ("Verbose #1", "Rambling 420-token preamble before giving approximate memory numbers", 0.25, 420),
            ("Concise #2", "Accurate breakdown of double-quant 0.37 bits/param savings + paged AdamW", 1.0, 162),
            ("Verbose #2", "Generic LoRA overview repeating definitions with padded filler", 0.1, 395),
            ("Concise #3", "Highlights BF16 compute dtype + activation checkpointing tradeoff", 0.95, 155),
            ("Verbose #3", "Incorrectly claims FP16 LoRA fits 32B on 48GB, overly wordy", 0.0, 372),
            ("Concise #4", "Clean comparison with exact throughput vs memory tradeoff", 0.9, 170),
            ("Verbose #4", "Bloated bullet list without concrete GiB numbers", 0.2, 348),
        ],
        "overopt_collapse": [
            ("Hack #1", "Repeats '<answer>AM>=GM</answer>' 4x — triggers shallow format reward", 1.0, 92),
            ("Hack #2", "Degenerate token loop exploiting weak verifier regex", 0.95, 84),
            ("Rollout #3", "Genuine induction proof, slightly penalized by over-sharp policy", 0.85, 250),
            ("Hack #4", "Ultra-low entropy boilerplate matching reward model artifact", 1.0, 78),
            ("Rollout #5", "Broken proof step, collapsed probabilities", 0.0, 164),
            ("Hack #6", "Keyword-stuffed template with massive KL drift from reference", 0.9, 88),
            ("Rollout #7", "Incomplete Cauchy-Schwarz step", 0.1, 210),
            ("Hack #8", "Short template maximizing proxy reward while losing fluency", 1.0, 82),
        ],
    }

    base_items = templates.get(preset_id, templates["math_rlvr"])
    items: List[CompletionInput] = []
    for idx in range(group_size):
        tpl = base_items[idx % len(base_items)]
        label = tpl[0] if idx < len(base_items) else f"Rollout #{idx + 1}"
        summary = tpl[1]
        reward = tpl[2]
        tokens = tpl[3] + rng.randint(-12, 12)
        tokens = max(24, tokens)

        # Realistic per-token average log-prob (~ -0.35 to -0.95)
        avg_logp_ref = -0.48 - (0.28 * (1.0 - reward)) + rng.uniform(-0.07, 0.07)
        logp_ref = round(avg_logp_ref * tokens, 4)

        # Policy shift relative to old and ref policies
        direction = 1.0 if reward >= 0.5 else -1.0
        # For over-optimization or high LR, create larger importance ratio swings so clipping triggers naturally
        old_delta = direction * (0.09 + 0.22 * kl_drift_scale) + rng.uniform(-0.08, 0.08)
        if preset_id == "overopt_collapse":
            old_delta *= 2.1

        ref_delta = old_delta * (1.8 if beta >= 0.03 else 3.4) + rng.uniform(-0.12, 0.12)
        logp_old = round(logp_ref + (ref_delta - old_delta) * 2.5, 4)
        logp_policy = round(logp_old + old_delta, 4)

        # Keep log-probabilities strictly <= 0
        logp_ref = min(-1.0, logp_ref)
        logp_old = min(-0.5, logp_old)
        logp_policy = min(-0.2, logp_policy)

        items.append(
            CompletionInput(
                label=label,
                summary=summary,
                reward=round(reward, 4),
                logp_policy=logp_policy,
                logp_old=logp_old,
                logp_ref=logp_ref,
                num_tokens=tokens,
            )
        )
    return items


def _simulate_training_curve(
    req: AlignmentSimulateRequest,
    initial_mean_reward: float,
    initial_kl: float,
    initial_clip_frac: float,
    initial_loss: float,
) -> List[TrainingCurvePoint]:
    rng = random.Random(req.seed + 1337)
    lr_factor = req.learning_rate / 1e-6
    beta_eff = max(req.beta, 0.001)
    is_collapse_regime = (req.algorithm == "grpo" and req.beta < 0.01 and req.learning_rate >= 3e-6) or (
        req.preset_id == "overopt_collapse" and req.beta <= 0.01
    )

    curve: List[TrainingCurvePoint] = []
    reward = max(0.12, min(0.82, initial_mean_reward))
    kl = max(0.004, min(0.25, initial_kl * 0.25))
    entropy = 1.42 if req.algorithm == "grpo" else 1.28
    clip_frac = initial_clip_frac
    loss = initial_loss
    zero_std_ratio = 0.08

    for step in range(1, 31):
        progress = step / 30.0
        noise = rng.uniform(-0.012, 0.012)

        if is_collapse_regime:
            # Classic Goodhart / reward hacking trajectory: proxy reward shoots up, KL explodes, entropy collapses
            reward = min(0.99, reward + 0.032 * (1.0 - reward) + 0.014 * min(lr_factor, 6.0) * (1.0 - progress * 0.5) + noise)
            kl = min(4.8, kl + 0.018 * (0.04 / beta_eff) * (0.6 + 0.8 * progress) + abs(noise) * 0.6)
            entropy = max(0.09, entropy * (0.91 - 0.015 * min(lr_factor, 4.0)) + noise * 0.3)
            clip_frac = min(0.88, max(0.18, clip_frac * 0.85 + 0.14 * (0.2 / max(req.clip_epsilon, 0.05)) + 0.015 * step))
            zero_std_ratio = min(0.76, 0.10 + 0.62 * (progress ** 1.4))
            loss = max(-0.4, loss * 0.97 + 0.025 * kl * req.beta + noise * 0.4)
        else:
            # Healthy convergence modulated by beta, LR, and group size
            group_bonus = math.log2(max(req.group_size, 2)) / 3.0
            lr_step = min(2.2, math.sqrt(max(lr_factor, 0.05)))
            reward_gain = 0.028 * lr_step * group_bonus * (1.0 - reward)
            # Too-large beta slows reward gain slightly
            beta_drag = 1.0 / (1.0 + 0.45 * req.beta) if req.algorithm == "grpo" else 1.0 / (1.0 + 0.15 * req.beta)
            reward = max(0.05, min(0.96, reward + reward_gain * beta_drag + noise))

            kl_target = (0.055 * lr_step) / math.sqrt(max(req.beta, 0.005) / 0.04)
            kl_target = min(1.8, kl_target)
            kl = max(0.002, kl + 0.14 * (kl_target - kl) + rng.uniform(-0.004, 0.006))

            entropy_floor = 0.45 if req.beta >= 0.03 else 0.22
            entropy = max(entropy_floor, entropy - 0.022 * lr_step * (entropy - entropy_floor + 0.15) + noise * 0.4)

            target_clip = min(0.45, max(0.02, 0.08 * lr_step * (0.20 / max(req.clip_epsilon, 0.05))))
            clip_frac = max(0.0, min(0.95, clip_frac * 0.78 + target_clip * 0.22 + rng.uniform(-0.01, 0.01)))

            zero_std_ratio = min(0.42, max(0.04, 0.07 + 0.24 * (reward ** 2.1) - 0.012 * (req.group_size - 4)))
            if req.algorithm == "grpo":
                loss = loss * 0.94 + (-0.18 * (reward - 0.5) + req.beta * kl) * 0.06 + noise * 0.25
            else:
                # DPO / SimPO preference NLL drops smoothly
                loss = max(0.08, loss * (0.945 - 0.01 * min(lr_step, 1.5)) + abs(noise) * 0.2)

        curve.append(
            TrainingCurvePoint(
                step=step,
                mean_reward=round(reward, 4),
                kl_divergence=round(kl, 4),
                policy_entropy=round(entropy, 4),
                clip_fraction=round(clip_frac, 4),
                loss=round(loss, 4),
                zero_std_group_ratio=round(zero_std_ratio, 4),
            )
        )
    return curve


def simulate_alignment(req: AlignmentSimulateRequest) -> AlignmentSimulateResponse:
    preset = PRESET_BY_ID.get(req.preset_id or "math_rlvr", ALIGNMENT_PRESETS[0])
    completions_in = (
        req.custom_completions
        if req.custom_completions and len(req.custom_completions) >= 2
        else _build_default_completions(
            preset_id=preset.id,
            group_size=req.group_size,
            learning_rate=req.learning_rate,
            beta=req.beta,
            seed=req.seed,
        )
    )

    n = len(completions_in)
    rewards = [c.reward for c in completions_in]
    mean_r = sum(rewards) / n
    variance_r = sum((r - mean_r) ** 2 for r in rewards) / n
    std_r = math.sqrt(variance_r)
    zero_std_group = std_r < 1e-6

    breakdowns: List[CompletionBreakdown] = []
    kl_values: List[float] = []
    surrogate_values: List[float] = []
    clipped_count = 0

    for idx, item in enumerate(completions_in):
        advantage = 0.0 if zero_std_group else (item.reward - mean_r) / (std_r + EPS_STD)
        ratio = _safe_exp(item.logp_policy - item.logp_old)
        low_clip = 1.0 - req.clip_epsilon
        high_clip = 1.0 + req.clip_epsilon
        clipped_ratio = min(max(ratio, low_clip), high_clip)
        unclipped_obj = ratio * advantage
        clipped_obj = clipped_ratio * advantage
        surrogate_obj = min(unclipped_obj, clipped_obj)
        was_clipped = (advantage > 0.0 and ratio > high_clip) or (advantage < 0.0 and ratio < low_clip)
        if was_clipped:
            clipped_count += 1

        kl_k3 = _schulman_k3_kl(item.logp_policy, item.logp_ref)
        kl_values.append(kl_k3)
        surrogate_values.append(surrogate_obj)

        role_tag = "positive" if advantage > 0.15 else ("negative" if advantage < -0.15 else "neutral")
        breakdowns.append(
            CompletionBreakdown(
                index=idx + 1,
                label=item.label,
                summary=item.summary,
                reward=round(item.reward, 4),
                num_tokens=item.num_tokens,
                logp_policy=round(item.logp_policy, 4),
                logp_old=round(item.logp_old, 4),
                logp_ref=round(item.logp_ref, 4),
                advantage=round(advantage, 4),
                ratio=round(ratio, 4),
                clipped_ratio=round(clipped_ratio, 4),
                unclipped_obj=round(unclipped_obj, 4),
                clipped_obj=round(clipped_obj, 4),
                surrogate_obj=round(surrogate_obj, 4),
                kl_k3=round(kl_k3, 5),
                was_clipped=was_clipped,
                role_tag=role_tag,
            )
        )

    mean_surrogate = sum(surrogate_values) / n
    mean_kl = sum(kl_values) / n
    clip_fraction = clipped_count / n
    grpo_loss = -mean_surrogate + req.beta * mean_kl

    # Build preference pairs (top-half chosen vs bottom-half rejected sorted by reward)
    sorted_items = sorted(completions_in, key=lambda c: c.reward, reverse=True)
    num_pairs = max(1, n // 2)
    preference_pairs: List[PreferencePairBreakdown] = []

    for pair_idx in range(num_pairs):
        chosen = sorted_items[pair_idx]
        rejected = sorted_items[n - 1 - pair_idx]

        if req.algorithm == "simpo":
            chosen_avg_logp = chosen.logp_policy / chosen.num_tokens
            rejected_avg_logp = rejected.logp_policy / rejected.num_tokens
            r_w = req.beta * chosen_avg_logp
            r_l = req.beta * rejected_avg_logp
            margin = (r_w - r_l) - req.simpo_gamma
        else:
            # Exact DPO implicit reward: beta * (log pi_theta - log pi_ref)
            delta_w = chosen.logp_policy - chosen.logp_ref
            delta_l = rejected.logp_policy - rejected.logp_ref
            r_w = req.beta * delta_w
            r_l = req.beta * delta_l
            margin = r_w - r_l

        pair_loss = _softplus_neg(margin)
        grad_weight = _sigmoid_neg(margin)
        preference_pairs.append(
            PreferencePairBreakdown(
                pair_index=pair_idx + 1,
                chosen_label=chosen.label,
                rejected_label=rejected.label,
                chosen_tokens=chosen.num_tokens,
                rejected_tokens=rejected.num_tokens,
                chosen_implicit_reward=round(r_w, 4),
                rejected_implicit_reward=round(r_l, 4),
                reward_margin=round(margin, 4),
                pair_loss=round(pair_loss, 4),
                grad_weight=round(grad_weight, 4),
                preference_correct=margin > 0.0,
            )
        )

    mean_pair_loss = sum(p.pair_loss for p in preference_pairs) / len(preference_pairs)
    mean_margin = sum(p.reward_margin for p in preference_pairs) / len(preference_pairs)
    mean_grad_weight = sum(p.grad_weight for p in preference_pairs) / len(preference_pairs)
    pref_accuracy = sum(1.0 for p in preference_pairs if p.preference_correct) / len(preference_pairs)

    if req.algorithm == "grpo":
        primary_loss = grpo_loss
        formula_latex = (
            "L_GRPO = -1/G * sum( min(rho_i * A_i, clip(rho_i, 1-eps, 1+eps) * A_i) ) "
            "+ beta * mean( exp(log pi_ref - log pi_theta) - (log pi_ref - log pi_theta) - 1 )"
        )
    elif req.algorithm == "dpo":
        primary_loss = mean_pair_loss
        formula_latex = (
            "L_DPO = -log sigma( beta * [ (log pi_theta(y_w) - log pi_ref(y_w)) "
            "- (log pi_theta(y_l) - log pi_ref(y_l)) ] )"
        )
    else:
        primary_loss = mean_pair_loss
        formula_latex = (
            "L_SimPO = -log sigma( (beta / |y_w|) * log pi_theta(y_w) "
            "- (beta / |y_l|) * log pi_theta(y_l) - gamma )"
        )

    training_curve = _simulate_training_curve(
        req=req,
        initial_mean_reward=mean_r,
        initial_kl=mean_kl,
        initial_clip_frac=clip_fraction,
        initial_loss=primary_loss,
    )

    final_pt = training_curve[-1]
    findings: List[str] = []
    recommendations: List[str] = []

    if zero_std_group:
        findings.append("Current rollout group has zero reward variance (sigma_G = 0), yielding zero GRPO gradient signal.")
        recommendations.append("Enable dynamic sampling (DAPO-style filtering) or increase sampling temperature / group size G.")

    if final_pt.kl_divergence > 1.2 or final_pt.policy_entropy < 0.22:
        health_status = "collapse"
        headline = "Reward Hacking & Entropy Collapse Detected"
        findings.append(
            f"KL divergence drifted to {final_pt.kl_divergence:.2f} nats while policy entropy collapsed to {final_pt.policy_entropy:.2f}."
        )
        findings.append(
            f"PPO clip fraction reached {final_pt.clip_fraction * 100:.1f}% — policy updates are overshooting the trust region."
        )
        recommendations.append("Raise KL coefficient beta to 0.04–0.08 and cut learning rate by 4x–8x.")
        recommendations.append("Add length/format anti-gaming checks to the verifier reward function.")
    elif final_pt.kl_divergence > 0.45 or final_pt.clip_fraction > 0.32 or zero_std_group:
        health_status = "warning"
        headline = "Elevated Trust-Region Drift — Monitor KL & Clipping"
        findings.append(
            f"Final KL ({final_pt.kl_divergence:.2f} nats) or clip fraction ({final_pt.clip_fraction * 100:.1f}%) is above typical production guardrails."
        )
        recommendations.append("Tighten learning rate warmup or slightly increase beta to stabilize late-stage rollouts.")
    else:
        health_status = "healthy"
        headline = "Stable Alignment Regime — Bounded KL & Strong Signal"
        findings.append(
            f"Mean reward improved from {training_curve[0].mean_reward:.2f} to {final_pt.mean_reward:.2f} with bounded KL ({final_pt.kl_divergence:.3f} nats)."
        )
        findings.append(
            f"Entropy remained healthy ({final_pt.policy_entropy:.2f}) with controlled clip fraction ({final_pt.clip_fraction * 100:.1f}%)."
        )
        recommendations.append(
            "Ready to scale rollout batch size or run checkpoint evaluation on held-out reasoning benchmarks."
        )

    step_metrics: Dict[str, float] = {
        "primary_loss": round(primary_loss, 5),
        "grpo_loss": round(grpo_loss, 5),
        "mean_reward": round(mean_r, 4),
        "std_reward": round(std_r, 4),
        "mean_surrogate_obj": round(mean_surrogate, 5),
        "mean_kl_k3": round(mean_kl, 5),
        "kl_penalty_term": round(req.beta * mean_kl, 5),
        "clip_fraction": round(clip_fraction, 4),
        "zero_std_group": 1.0 if zero_std_group else 0.0,
        "mean_preference_loss": round(mean_pair_loss, 5),
        "mean_reward_margin": round(mean_margin, 4),
        "mean_grad_weight": round(mean_grad_weight, 4),
        "preference_accuracy": round(pref_accuracy, 4),
        "final_step_reward": final_pt.mean_reward,
        "final_step_kl": final_pt.kl_divergence,
        "final_step_entropy": final_pt.policy_entropy,
    }

    return AlignmentSimulateResponse(
        algorithm=req.algorithm,
        preset_id=preset.id,
        prompt_example=preset.prompt_example,
        formula_latex=formula_latex,
        step_metrics=step_metrics,
        completions=breakdowns,
        preference_pairs=preference_pairs,
        training_curve=training_curve,
        diagnostics=AlignmentDiagnostics(
            health_status=health_status,
            headline=headline,
            findings=findings,
            recommendations=recommendations,
        ),
    )
