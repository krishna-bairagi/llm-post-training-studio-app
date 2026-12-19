import React, { useEffect, useState } from "react";
import { Check, Copy, Cpu, HardDrive, Layers, Terminal } from "lucide-react";
import { planLora } from "../api";
import type {
  LoraPlanResponse,
  ModelSpec,
  OptimizerType,
  PrecisionMode,
  TargetModule,
} from "../types";

interface LoraPlannerProps {
  models: ModelSpec[];
  allTargetModules: TargetModule[];
}

function formatParams(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return String(n);
}

export const LoraPlanner: React.FC<LoraPlannerProps> = ({ models, allTargetModules }) => {
  const [modelId, setModelId] = useState<string>("qwen3-8b");
  const [precisionMode, setPrecisionMode] = useState<PrecisionMode>("qlora_nf4");
  const [doubleQuant, setDoubleQuant] = useState<boolean>(true);
  const [rank, setRank] = useState<number>(16);
  const [alpha, setAlpha] = useState<number>(32);
  const [targetModules, setTargetModules] = useState<TargetModule[]>([
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
  ]);
  const [optimizer, setOptimizer] = useState<OptimizerType>("paged_adamw_8bit");
  const [seqLen, setSeqLen] = useState<number>(2048);
  const [microBatchSize, setMicroBatchSize] = useState<number>(2);
  const [gradAccum, setGradAccum] = useState<number>(8);
  const [gradCheckpointing, setGradCheckpointing] = useState<boolean>(true);
  const [trainingStage, setTrainingStage] = useState<"sft" | "grpo" | "dpo">("grpo");

  const [plan, setPlan] = useState<LoraPlanResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [recipeTab, setRecipeTab] = useState<"python" | "yaml">("python");
  const [copied, setCopied] = useState<boolean>(false);

  useEffect(() => {
    let active = true;
    const timer = window.setTimeout(async () => {
      setLoading(true);
      setError(null);
      try {
        const res = await planLora({
          model_id: modelId,
          precision_mode: precisionMode,
          double_quant: doubleQuant,
          rank,
          alpha,
          lora_dropout: 0.05,
          target_modules: targetModules,
          optimizer,
          seq_len: seqLen,
          micro_batch_size: microBatchSize,
          grad_accum_steps: gradAccum,
          gradient_checkpointing: gradCheckpointing,
          training_stage: trainingStage,
        });
        if (active) setPlan(res);
      } catch (err) {
        if (active) {
          setError(err instanceof Error ? err.message : "Failed to compute LoRA plan");
        }
      } finally {
        if (active) setLoading(false);
      }
    }, 80);

    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, [
    modelId,
    precisionMode,
    doubleQuant,
    rank,
    alpha,
    targetModules,
    optimizer,
    seqLen,
    microBatchSize,
    gradAccum,
    gradCheckpointing,
    trainingStage,
  ]);

  const toggleModule = (mod: TargetModule) => {
    setTargetModules((prev) => {
      if (prev.includes(mod)) {
        if (prev.length === 1) return prev; // keep at least one
        return prev.filter((m) => m !== mod);
      }
      return [...prev, mod];
    });
  };

  const handleCopyRecipe = async () => {
    if (!plan) return;
    const text = recipeTab === "python" ? plan.trl_python_snippet : plan.yaml_recipe;
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  const mem = plan?.memory;
  const totalVram = mem ? Math.max(mem.total_vram_gb, 0.01) : 1;
  const segments = mem
    ? [
        { key: "base", label: "Base Weights", gb: mem.base_weights_gb, cls: "seg-indigo" },
        { key: "lora", label: "LoRA Adapters", gb: mem.lora_adapters_gb, cls: "seg-emerald" },
        { key: "grad", label: "Gradients", gb: mem.gradients_gb, cls: "seg-cyan" },
        { key: "opt", label: "Optimizer States", gb: mem.optimizer_states_gb, cls: "seg-violet" },
        { key: "act", label: "Activations", gb: mem.activations_gb, cls: "seg-amber" },
        { key: "cuda", label: "CUDA Buffer", gb: mem.cuda_overhead_gb, cls: "seg-slate" },
      ]
    : [];

  const maxCompareGb = plan
    ? Math.max(
        plan.comparison_totals_gb.full_bf16 ?? 1,
        plan.comparison_totals_gb.lora_bf16 ?? 1,
        plan.comparison_totals_gb.qlora_nf4 ?? 1
      )
    : 1;

  return (
    <div className="lab-stack">
      <div className="grid-sidebar">
        {/* Left Config Panel */}
        <section className="panel controls-panel">
          <div className="section-head">
            <div className="section-title-group">
              <Cpu size={16} className="icon-indigo" />
              <h2>Architecture &amp; PEFT Setup</h2>
            </div>
            {loading && <span className="mini-spinner mono">sizing...</span>}
          </div>

          <div className="field-group">
            <label htmlFor="model-select" className="field-label">
              Open-Weight Backbone
            </label>
            <select
              id="model-select"
              className="select-input"
              value={modelId}
              onChange={(e) => setModelId(e.target.value)}
            >
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} ({m.total_params_b}B &middot; {m.num_layers}L &middot; H={m.hidden_size})
                </option>
              ))}
            </select>
            {plan && <p className="field-note">{plan.model.notes}</p>}
          </div>

          <div className="field-group">
            <label className="field-label">Precision &amp; Fine-Tuning Mode</label>
            <div className="segmented-control">
              {(
                [
                  { id: "qlora_nf4", label: "NF4 QLoRA" },
                  { id: "lora_bf16", label: "BF16 LoRA" },
                  { id: "full_bf16", label: "Full BF16" },
                ] as Array<{ id: PrecisionMode; label: string }>
              ).map((m) => (
                <button
                  key={m.id}
                  type="button"
                  className={`seg-btn ${precisionMode === m.id ? "seg-btn-active" : ""}`}
                  onClick={() => setPrecisionMode(m.id)}
                >
                  {m.label}
                </button>
              ))}
            </div>
          </div>

          <div className="two-col-compact">
            <div className="field-group">
              <label htmlFor="stage-select" className="field-label">
                Post-Train Stage
              </label>
              <select
                id="stage-select"
                className="select-input"
                value={trainingStage}
                onChange={(e) => setTrainingStage(e.target.value as "sft" | "grpo" | "dpo")}
              >
                <option value="grpo">GRPO (RLVR)</option>
                <option value="dpo">DPO Preference</option>
                <option value="sft">Supervised SFT</option>
              </select>
            </div>
            <div className="field-group">
              <label htmlFor="optim-select" className="field-label">
                Optimizer
              </label>
              <select
                id="optim-select"
                className="select-input"
                value={optimizer}
                onChange={(e) => setOptimizer(e.target.value as OptimizerType)}
              >
                <option value="paged_adamw_8bit">Paged AdamW 8-bit</option>
                <option value="adamw_fp32">AdamW FP32</option>
              </select>
            </div>
          </div>

          <div className="slider-field">
            <div className="slider-head">
              <label htmlFor="rank-slider">LoRA Rank (r) &amp; Alpha (&alpha;)</label>
              <span className="mono val-pill">
                r={rank} / &alpha;={alpha}
              </span>
            </div>
            <input
              id="rank-slider"
              type="range"
              min={4}
              max={128}
              step={4}
              value={rank}
              onChange={(e) => {
                const nextR = parseInt(e.target.value, 10);
                setRank(nextR);
                setAlpha(nextR * 2);
              }}
            />
          </div>

          <div className="slider-field">
            <div className="slider-head">
              <label htmlFor="seq-slider">Sequence Length</label>
              <span className="mono val-pill">{seqLen.toLocaleString()} tok</span>
            </div>
            <input
              id="seq-slider"
              type="range"
              min={512}
              max={16384}
              step={512}
              value={seqLen}
              onChange={(e) => setSeqLen(parseInt(e.target.value, 10))}
            />
          </div>

          <div className="two-col-compact">
            <div className="slider-field">
              <div className="slider-head">
                <label htmlFor="mbs-slider">Micro-Batch</label>
                <span className="mono val-pill">{microBatchSize}</span>
              </div>
              <input
                id="mbs-slider"
                type="range"
                min={1}
                max={16}
                step={1}
                value={microBatchSize}
                onChange={(e) => setMicroBatchSize(parseInt(e.target.value, 10))}
              />
            </div>
            <div className="slider-field">
              <div className="slider-head">
                <label htmlFor="accum-slider">Grad Accum</label>
                <span className="mono val-pill">{gradAccum}x</span>
              </div>
              <input
                id="accum-slider"
                type="range"
                min={1}
                max={32}
                step={1}
                value={gradAccum}
                onChange={(e) => setGradAccum(parseInt(e.target.value, 10))}
              />
            </div>
          </div>

          <div className="toggle-list">
            <label className="toggle-row">
              <input
                type="checkbox"
                checked={gradCheckpointing}
                onChange={(e) => setGradCheckpointing(e.target.checked)}
              />
              <span>Gradient Checkpointing (~75% activation savings)</span>
            </label>
            {precisionMode === "qlora_nf4" && (
              <label className="toggle-row">
                <input
                  type="checkbox"
                  checked={doubleQuant}
                  onChange={(e) => setDoubleQuant(e.target.checked)}
                />
                <span>NF4 Double Quantization (saves ~0.37 bits/param)</span>
              </label>
            )}
          </div>

          <div className="field-group">
            <div className="slider-head">
              <label className="field-label">Target Linear Modules</label>
              <div className="mini-actions">
                <button
                  type="button"
                  className="text-link mono"
                  onClick={() => setTargetModules(["q_proj", "k_proj", "v_proj", "o_proj"])}
                >
                  Attn-only
                </button>
                <button
                  type="button"
                  className="text-link mono"
                  onClick={() => setTargetModules([...allTargetModules])}
                >
                  All-Linear
                </button>
              </div>
            </div>
            <div className="chip-row">
              {allTargetModules.map((mod) => {
                const on = targetModules.includes(mod);
                return (
                  <button
                    key={mod}
                    type="button"
                    className={`module-chip mono ${on ? "module-chip-active" : ""}`}
                    onClick={() => toggleModule(mod)}
                  >
                    {mod}
                  </button>
                );
              })}
            </div>
          </div>
        </section>

        {/* Right Column: KPIs, Stacked VRAM Bar, Mode Comparison & GPU Matrix */}
        <div className="right-stack">
          {error && <div className="error-banner">{error}</div>}

          {plan && mem && (
            <>
              <div className="kpi-grid kpi-grid-4">
                <div className="kpi-card">
                  <span className="kpi-label">Peak GPU VRAM</span>
                  <strong className="kpi-val mono text-indigo">{mem.total_vram_gb.toFixed(2)} GiB</strong>
                  <span className="kpi-sub mono">Base: {mem.base_weights_gb.toFixed(2)} GiB</span>
                </div>
                <div className="kpi-card">
                  <span className="kpi-label">Trainable Params</span>
                  <strong className="kpi-val mono text-emerald">
                    {formatParams(plan.trainable_params)}
                  </strong>
                  <span className="kpi-sub mono">
                    {plan.trainable_pct.toFixed(3)}% of {plan.model.total_params_b}B
                  </span>
                </div>
                <div className="kpi-card">
                  <span className="kpi-label">Recommended GPU</span>
                  <strong className="kpi-val kpi-val-sm">{plan.recommended_gpu}</strong>
                  <span className="kpi-sub mono">
                    Adapter ckpt: {plan.adapter_checkpoint_mb.toFixed(1)} MB
                  </span>
                </div>
                <div className="kpi-card">
                  <span className="kpi-label">Effective Batch</span>
                  <strong className="kpi-val mono text-violet">
                    {(plan.effective_batch_tokens / 1024).toFixed(1)}K tok
                  </strong>
                  <span className="kpi-sub mono">
                    {microBatchSize} &times; {gradAccum} &times; {seqLen}
                  </span>
                </div>
              </div>

              {/* Stacked GPU VRAM Breakdown */}
              <section className="panel">
                <div className="section-head">
                  <div className="section-title-group">
                    <HardDrive size={16} className="icon-emerald" />
                    <h2>Peak GPU VRAM Anatomy ({mem.total_vram_gb.toFixed(2)} GiB)</h2>
                  </div>
                  <span className="pill-subtle mono">
                    {precisionMode.toUpperCase()} &middot; FlashAttention-2
                  </span>
                </div>

                <div className="stacked-bar" aria-label="GPU VRAM Breakdown">
                  {segments.map((s) => {
                    const pct = (s.gb / totalVram) * 100;
                    if (pct < 0.35) return null;
                    return (
                      <div
                        key={s.key}
                        className={`stacked-seg ${s.cls}`}
                        style={{ width: `${pct}%` }}
                        title={`${s.label}: ${s.gb.toFixed(2)} GiB (${pct.toFixed(1)}%)`}
                      />
                    );
                  })}
                </div>

                <div className="vram-legend-grid">
                  {segments.map((s) => (
                    <div key={s.key} className="vram-legend-item">
                      <span className={`swatch ${s.cls}`} />
                      <span className="vram-name">{s.label}</span>
                      <span className="mono vram-gb">{s.gb.toFixed(2)} GiB</span>
                    </div>
                  ))}
                </div>

                {/* Precision Comparison Strip */}
                <div className="mode-compare">
                  <div className="compare-title">Same Hyperparameters Across Precision Modes</div>
                  {(
                    [
                      { id: "qlora_nf4", label: "NF4 QLoRA", cls: "fill-emerald" },
                      { id: "lora_bf16", label: "BF16 LoRA", cls: "fill-indigo" },
                      { id: "full_bf16", label: "Full BF16 FT", cls: "fill-rose" },
                    ] as const
                  ).map((row) => {
                    const gb = plan.comparison_totals_gb[row.id] ?? 0;
                    const w = Math.max(4, (gb / maxCompareGb) * 100);
                    return (
                      <div key={row.id} className="compare-bar-row">
                        <span className="compare-label mono">{row.label}</span>
                        <div className="compare-track">
                          <div className={`compare-fill ${row.cls}`} style={{ width: `${w}%` }} />
                        </div>
                        <span className="compare-val mono">{gb.toFixed(1)} GiB</span>
                      </div>
                    );
                  })}
                </div>
              </section>

              {/* GPU Fit Matrix */}
              <section className="panel">
                <div className="section-head">
                  <div className="section-title-group">
                    <Layers size={16} className="icon-violet" />
                    <h2>Hardware Fit &amp; Throughput Matrix</h2>
                  </div>
                </div>
                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Accelerator</th>
                        <th>Utilization</th>
                        <th>Headroom</th>
                        <th>Status</th>
                        <th>Est. Tok/s</th>
                        <th>Est. $/hr</th>
                      </tr>
                    </thead>
                    <tbody>
                      {plan.gpu_fit.map((gpu) => (
                        <tr key={gpu.gpu_name}>
                          <td className="mono">{gpu.gpu_name}</td>
                          <td>
                            <div className="util-cell">
                              <div className="util-track">
                                <div
                                  className={`util-fill util-${gpu.status}`}
                                  style={{ width: `${Math.min(100, gpu.utilization_pct)}%` }}
                                />
                              </div>
                              <span className="mono">{gpu.utilization_pct.toFixed(0)}%</span>
                            </div>
                          </td>
                          <td className={`mono ${gpu.headroom_gb >= 0 ? "text-emerald" : "text-rose"}`}>
                            {gpu.headroom_gb >= 0 ? "+" : ""}
                            {gpu.headroom_gb.toFixed(1)} GiB
                          </td>
                          <td>
                            <span className={`badge-mini mono badge-fit-${gpu.status}`}>
                              {gpu.status.toUpperCase()}
                            </span>
                          </td>
                          <td className="mono">
                            {gpu.fits ? gpu.est_tokens_per_sec.toLocaleString() : "—"}
                          </td>
                          <td className="mono">${gpu.est_cost_per_hr_usd.toFixed(2)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>
            </>
          )}
        </div>
      </div>

      {/* Bottom Row: Module Parameter Breakdown + Copyable TRL/PEFT Recipe */}
      {plan && (
        <div className="two-col-equal">
          <section className="panel">
            <div className="section-head">
              <h2>Exact LoRA Parameter Breakdown</h2>
              <span className="pill-subtle mono">
                r &middot; (d_in + d_out) &times; {plan.model.num_layers}L
              </span>
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Module</th>
                    <th>Shape (d_in &rarr; d_out)</th>
                    <th>Params / Layer</th>
                    <th>Total Adapter Params</th>
                  </tr>
                </thead>
                <tbody>
                  {plan.module_breakdown.map((row) => (
                    <tr key={row.module}>
                      <td className="mono text-indigo">{row.module}</td>
                      <td className="mono">
                        {row.d_in.toLocaleString()} &rarr; {row.d_out.toLocaleString()}
                      </td>
                      <td className="mono">{row.params_per_layer.toLocaleString()}</td>
                      <td className="mono text-emerald">{row.total_params.toLocaleString()}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <section className="panel">
            <div className="section-head">
              <div className="section-title-group">
                <Terminal size={16} className="icon-emerald" />
                <h2>Ready-to-Run TRL / PEFT Recipe</h2>
              </div>
              <div className="recipe-actions">
                <div className="mini-seg">
                  <button
                    type="button"
                    className={`mini-seg-btn ${recipeTab === "python" ? "active" : ""}`}
                    onClick={() => setRecipeTab("python")}
                  >
                    Python
                  </button>
                  <button
                    type="button"
                    className={`mini-seg-btn ${recipeTab === "yaml" ? "active" : ""}`}
                    onClick={() => setRecipeTab("yaml")}
                  >
                    YAML
                  </button>
                </div>
                <button type="button" className="btn-primary-sm" onClick={handleCopyRecipe}>
                  {copied ? <Check size={14} /> : <Copy size={14} />}
                  {copied ? "Copied" : "Copy"}
                </button>
              </div>
            </div>
            <pre className="code-block mono">
              <code>{recipeTab === "python" ? plan.trl_python_snippet : plan.yaml_recipe}</code>
            </pre>
          </section>
        </div>
      )}
    </div>
  );
};
