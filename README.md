# PostTrain Lab — Interactive GRPO/DPO Alignment, LoRA/QLoRA & Quantization Studio

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Vercel-10b981?style=for-the-badge&logo=vercel)](https://llm-post-training-studio-app.vercel.app)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com)
[![React + TypeScript](https://img.shields.io/badge/React%2018-TypeScript%20%2B%20Vite-6366f1?style=for-the-badge&logo=react)](https://vitejs.dev)

An interactive full-stack LLM Post-Training engineering studio for exploring **GRPO (RLVR) / DPO / SimPO alignment dynamics**, **LoRA / QLoRA GPU VRAM & parameter planning**, and **INT8 / INT4 group-wise weight quantization (SQNR & outlier sensitivity)** — powered by a lightweight pure-Python FastAPI math engine and a React + TypeScript ML research interface.

## Key Capabilities

### 1. GRPO / DPO / SimPO Alignment Simulator (`/api/alignment/simulate`)
- **GRPO (RLVR)**: Exact group-relative standardized advantages $A_i = (r_i - \mu_G)/(\sigma_G + \epsilon)$, PPO clipped surrogate objective $\min(\rho_i A_i, \text{clip}(\rho_i, 1-\epsilon, 1+\epsilon) A_i)$, unbiased non-negative Schulman $k_3$ KL divergence $\exp(\log \pi_{\text{ref}} - \log \pi_\theta) - (\log \pi_{\text{ref}} - \log \pi_\theta) - 1$, zero-variance group detection, and active clip diagnostics.
- **DPO & SimPO**: Exact closed-form preference losses $-\log \sigma(\beta(\Delta \log \pi_w - \Delta \log \pi_l))$ and length-normalized reference-free SimPO margin loss $-\log \sigma(\frac{\beta}{|y_w|} \log \pi_w - \frac{\beta}{|y_l|} \log \pi_l - \gamma)$, implicit reward margin, and gradient weight $\sigma(-\text{margin})$.
- **30-Step Training Dynamics**: Interactive multi-metric SVG trajectory tracking reward progression, KL drift, policy entropy, clip fraction, and zero-$\sigma$ rollout ratios across 5 presets including **Math RLVR**, **Code Verifier**, **Preference DPO**, **Length-Norm SimPO**, and **Over-Optimization Collapse**.

### 2. LoRA / QLoRA GPU VRAM & Parameter Planner (`/api/lora/plan`)
- **6 Open-Weight Architectures**: `Qwen3-8B`, `Llama-3.1-8B`, `DeepSeek-R1-Distill-14B`, `Mistral-Small-24B`, `Qwen2.5-32B`, and `Llama-3.3-70B`.
- **Exact PEFT Parameter Sizing**: Per-module $r \cdot (d_{\text{in}} + d_{\text{out}}) \times L$ across `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`.
- **Full Memory Anatomy**: Stacked GPU VRAM breakdown (base weights, LoRA adapters, gradients, Paged AdamW 8-bit vs FP32 optimizer states, FlashAttention-2 activations with gradient checkpointing, CUDA overhead), precision mode comparison (`NF4 QLoRA < BF16 LoRA < Full BF16 FT`), GPU fit matrix (`RTX 4090 24GB` to `8x H100 640GB`), and one-click copyable **TRL / PEFT Python & YAML recipes**.

### 3. INT8 / INT4 Weight Quantization & SQNR Lab (`/api/quantize/analyze`)
- **Real Pure-Python Quantization Engine**: Evaluates `FP16`, `INT8 Per-Tensor`, `INT8 Per-Channel`, `INT4 Group-128`, and `INT4 Group-32` (symmetric and asymmetric zero-point) on a realistic heavy-tailed LLM weight matrix (`64 x 128`) with toggleable **LLM.int8() / SmoothQuant outlier channels**.
- **Exact Metrics**: Computes SQNR (dB), cosine similarity, RMSE, max absolute error, 10-bin error distribution histogram, per-channel outlier diagnostics, serving VRAM (weights + GQA KV-cache), and estimated ONNX Runtime / vLLM memory-bandwidth decode speedup.

## Architecture

```text
llm-post-training-studio-app/
├── api/index.py                  # Vercel serverless FastAPI + SPA mount
├── backend/
│   ├── app/
│   │   ├── alignment.py          # GRPO, DPO, SimPO exact math + 30-step simulator
│   │   ├── lora_planner.py       # Architecture catalog, LoRA VRAM planner & TRL codegen
│   │   ├── quant_lab.py          # Pure-Python INT8/INT4 group-wise quantization & SQNR
│   │   ├── models.py             # Pydantic v2 request/response contracts
│   │   └── main.py               # FastAPI endpoints
│   └── tests/
│       └── test_post_training_studio.py  # 24 pytest unit & API tests
├── frontend/                     # React 18 + TypeScript + Vite SPA
├── vercel.json                   # Vercel build + static SPA bundling
└── requirements.txt              # Zero-torch lightweight serverless deps
```

## Local Development

```bash
# Backend
pip install -r backend/requirements.txt
uvicorn backend.app.main:app --reload --port 8000

# Frontend
cd frontend
npm install
npm run dev

# Test Suite
pytest -v
```

## Author

Built by **Krishna Bairagi**.
