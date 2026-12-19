import React, { useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Flame,
  RefreshCw,
  Sliders,
  Sparkles,
} from "lucide-react";
import { simulateAlignment } from "../api";
import type {
  AlgorithmType,
  AlignmentPreset,
  AlignmentSimulateResponse,
  TrainingCurvePoint,
} from "../types";

interface AlignmentLabProps {
  presets: AlignmentPreset[];
}

function buildPolyline(
  points: TrainingCurvePoint[],
  accessor: (p: TrainingCurvePoint) => number,
  minVal: number,
  maxVal: number,
  width: number,
  height: number,
  padX: number,
  padY: number
): string {
  if (!points.length) return "";
  const usableW = width - padX * 2;
  const usableH = height - padY * 2;
  const span = Math.max(maxVal - minVal, 1e-6);
  return points
    .map((pt, idx) => {
      const x = padX + (idx / Math.max(points.length - 1, 1)) * usableW;
      const norm = Math.max(0, Math.min(1, (accessor(pt) - minVal) / span));
      const y = height - padY - norm * usableH;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
}

export const AlignmentLab: React.FC<AlignmentLabProps> = ({ presets }) => {
  const [presetId, setPresetId] = useState<string>("math_rlvr");
  const [algorithm, setAlgorithm] = useState<AlgorithmType>("grpo");
  const [beta, setBeta] = useState<number>(0.04);
  const [clipEpsilon, setClipEpsilon] = useState<number>(0.2);
  const [groupSize, setGroupSize] = useState<number>(8);
  const [learningRateExp, setLearningRateExp] = useState<number>(-6.0); // 1e-6
  const [simpoGamma, setSimpoGamma] = useState<number>(0.5);
  const [seed, setSeed] = useState<number>(42);

  const [result, setResult] = useState<AlignmentSimulateResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [hoveredStep, setHoveredStep] = useState<number | null>(null);

  const learningRate = Number(Math.pow(10, learningRateExp).toExponential(2));

  useEffect(() => {
    let active = true;
    const timer = window.setTimeout(async () => {
      setLoading(true);
      setError(null);
      try {
        const data = await simulateAlignment({
          algorithm,
          preset_id: presetId,
          beta,
          clip_epsilon: clipEpsilon,
          group_size: groupSize,
          learning_rate: learningRate,
          simpo_gamma: simpoGamma,
          seed,
        });
        if (active) {
          setResult(data);
        }
      } catch (err) {
        if (active) {
          setError(err instanceof Error ? err.message : "Failed to run alignment simulation");
        }
      } finally {
        if (active) setLoading(false);
      }
    }, 90);

    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, [algorithm, presetId, beta, clipEpsilon, groupSize, learningRate, simpoGamma, seed]);

  const applyPreset = (preset: AlignmentPreset) => {
    setPresetId(preset.id);
    setAlgorithm(preset.algorithm);
    setBeta(preset.beta);
    setClipEpsilon(preset.clip_epsilon);
    setGroupSize(preset.group_size);
    setLearningRateExp(Number(Math.log10(Math.max(preset.learning_rate, 1e-8)).toFixed(2)));
    setSimpoGamma(preset.simpo_gamma);
  };

  const curve = result?.training_curve ?? [];
  const maxKl = Math.max(0.5, ...curve.map((p) => p.kl_divergence));
  const chartW = 680;
  const chartH = 240;
  const padX = 44;
  const padY = 24;

  const rewardPoly = buildPolyline(curve, (p) => p.mean_reward, 0, 1, chartW, chartH, padX, padY);
  const klPoly = buildPolyline(curve, (p) => p.kl_divergence, 0, maxKl, chartW, chartH, padX, padY);
  const entropyPoly = buildPolyline(curve, (p) => p.policy_entropy, 0, 1.6, chartW, chartH, padX, padY);

  const activePoint =
    hoveredStep !== null && curve[hoveredStep - 1]
      ? curve[hoveredStep - 1]
      : curve[curve.length - 1] ?? null;

  const health = result?.diagnostics.health_status ?? "healthy";

  return (
    <div className="lab-stack">
      {/* Preset Bar */}
      <section className="panel preset-strip">
        <div className="section-head">
          <div className="section-title-group">
            <Sparkles size={16} className="icon-indigo" />
            <h2>Post-Training Alignment Presets</h2>
          </div>
          <button
            type="button"
            className="btn-subtle"
            onClick={() => setSeed((s) => (s % 900) + 17)}
            title="Resample synthetic rollouts"
          >
            <RefreshCw size={14} />
            Resample Rollouts (Seed {seed})
          </button>
        </div>
        <div className="chip-row">
          {presets.map((p) => (
            <button
              key={p.id}
              type="button"
              className={`preset-chip ${presetId === p.id ? "preset-chip-active" : ""} ${
                p.id === "overopt_collapse" ? "preset-chip-danger" : ""
              }`}
              onClick={() => applyPreset(p)}
            >
              <span className="chip-label">{p.label}</span>
              <span className="chip-badge mono">{p.badge}</span>
            </button>
          ))}
        </div>
        {result && (
          <div className="prompt-preview">
            <span className="prompt-tag mono">PROMPT</span>
            <p>{result.prompt_example}</p>
          </div>
        )}
      </section>

      {/* Main Split: Controls + Diagnostics/Chart */}
      <div className="grid-sidebar">
        {/* Controls */}
        <section className="panel controls-panel">
          <div className="section-head">
            <div className="section-title-group">
              <Sliders size={16} className="icon-violet" />
              <h2>Objective &amp; Hyperparameters</h2>
            </div>
            {loading && <span className="mini-spinner mono">computing...</span>}
          </div>

          <div className="field-group">
            <label className="field-label">Alignment Objective</label>
            <div className="segmented-control">
              {(
                [
                  { id: "grpo", label: "GRPO (RLVR)" },
                  { id: "dpo", label: "DPO" },
                  { id: "simpo", label: "SimPO" },
                ] as Array<{ id: AlgorithmType; label: string }>
              ).map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  className={`seg-btn ${algorithm === opt.id ? "seg-btn-active" : ""}`}
                  onClick={() => setAlgorithm(opt.id)}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          <div className="slider-field">
            <div className="slider-head">
              <label htmlFor="beta-slider">KL / Margin Coefficient (&beta;)</label>
              <span className="mono val-pill">{beta.toFixed(3)}</span>
            </div>
            <input
              id="beta-slider"
              type="range"
              min={0.001}
              max={algorithm === "simpo" ? 3.0 : 0.5}
              step={algorithm === "simpo" ? 0.05 : 0.002}
              value={Math.min(beta, algorithm === "simpo" ? 3.0 : 0.5)}
              onChange={(e) => setBeta(parseFloat(e.target.value))}
            />
            <div className="slider-hints mono">
              <span>0.001 (hack risk)</span>
              <span>{algorithm === "simpo" ? "3.00" : "0.50 (conservative)"}</span>
            </div>
          </div>

          <div className="slider-field">
            <div className="slider-head">
              <label htmlFor="clip-slider">PPO Clip Range (&epsilon;)</label>
              <span className="mono val-pill">&plusmn;{clipEpsilon.toFixed(2)}</span>
            </div>
            <input
              id="clip-slider"
              type="range"
              min={0.05}
              max={0.5}
              step={0.01}
              value={clipEpsilon}
              onChange={(e) => setClipEpsilon(parseFloat(e.target.value))}
            />
            <div className="slider-hints mono">
              <span>[{(1 - clipEpsilon).toFixed(2)}, {(1 + clipEpsilon).toFixed(2)}]</span>
              <span>trust region</span>
            </div>
          </div>

          <div className="slider-field">
            <div className="slider-head">
              <label htmlFor="group-slider">Rollout Group Size (G)</label>
              <span className="mono val-pill">G = {groupSize}</span>
            </div>
            <input
              id="group-slider"
              type="range"
              min={2}
              max={12}
              step={2}
              value={groupSize}
              onChange={(e) => setGroupSize(parseInt(e.target.value, 10))}
            />
            <div className="slider-hints mono">
              <span>2 rollouts</span>
              <span>12 rollouts / prompt</span>
            </div>
          </div>

          <div className="slider-field">
            <div className="slider-head">
              <label htmlFor="lr-slider">Policy Learning Rate (&eta;)</label>
              <span className="mono val-pill">{learningRate.toExponential(1)}</span>
            </div>
            <input
              id="lr-slider"
              type="range"
              min={-7.0}
              max={-4.8}
              step={0.1}
              value={learningRateExp}
              onChange={(e) => setLearningRateExp(parseFloat(e.target.value))}
            />
            <div className="slider-hints mono">
              <span>1e-7 (stable)</span>
              <span>1.6e-5 (aggressive)</span>
            </div>
          </div>

          {algorithm === "simpo" && (
            <div className="slider-field">
              <div className="slider-head">
                <label htmlFor="gamma-slider">SimPO Target Margin (&gamma;)</label>
                <span className="mono val-pill">{simpoGamma.toFixed(2)}</span>
              </div>
              <input
                id="gamma-slider"
                type="range"
                min={0.0}
                max={2.5}
                step={0.05}
                value={simpoGamma}
                onChange={(e) => setSimpoGamma(parseFloat(e.target.value))}
              />
            </div>
          )}

          {result && (
            <div className={`health-card health-${health}`}>
              <div className="health-head">
                {health === "healthy" ? (
                  <CheckCircle2 size={16} />
                ) : health === "collapse" ? (
                  <Flame size={16} />
                ) : (
                  <AlertTriangle size={16} />
                )}
                <strong>{result.diagnostics.headline}</strong>
              </div>
              <ul className="diag-list">
                {result.diagnostics.findings.map((f, i) => (
                  <li key={i}>{f}</li>
                ))}
              </ul>
              <div className="diag-rec">
                <span className="mono">ACTION:</span> {result.diagnostics.recommendations[0]}
              </div>
            </div>
          )}
        </section>

        {/* Right Column: KPIs, Formula, 30-Step Curve */}
        <div className="right-stack">
          {error && <div className="error-banner">{error}</div>}

          {result && (
            <>
              <div className="kpi-grid kpi-grid-4">
                <div className="kpi-card">
                  <span className="kpi-label">
                    {algorithm.toUpperCase()} Step Loss
                  </span>
                  <strong className="kpi-val mono">
                    {result.step_metrics.primary_loss.toFixed(4)}
                  </strong>
                  <span className="kpi-sub mono">
                    KL penalty: {result.step_metrics.kl_penalty_term.toFixed(4)}
                  </span>
                </div>
                <div className="kpi-card">
                  <span className="kpi-label">Group Mean Reward</span>
                  <strong className="kpi-val mono text-emerald">
                    {result.step_metrics.mean_reward.toFixed(3)}
                  </strong>
                  <span className="kpi-sub mono">
                    &sigma;_G = {result.step_metrics.std_reward.toFixed(3)}
                  </span>
                </div>
                <div className="kpi-card">
                  <span className="kpi-label">Schulman k3 KL</span>
                  <strong
                    className={`kpi-val mono ${
                      result.step_metrics.final_step_kl > 1.0 ? "text-rose" : "text-indigo"
                    }`}
                  >
                    {result.step_metrics.mean_kl_k3.toFixed(4)}
                  </strong>
                  <span className="kpi-sub mono">
                    Step-30 KL: {result.step_metrics.final_step_kl.toFixed(3)} nats
                  </span>
                </div>
                <div className="kpi-card">
                  <span className="kpi-label">
                    {algorithm === "grpo" ? "PPO Clip Fraction" : "Implicit Margin"}
                  </span>
                  <strong className="kpi-val mono text-violet">
                    {algorithm === "grpo"
                      ? `${(result.step_metrics.clip_fraction * 100).toFixed(1)}%`
                      : `${result.step_metrics.mean_reward_margin >= 0 ? "+" : ""}${result.step_metrics.mean_reward_margin.toFixed(3)}`}
                  </strong>
                  <span className="kpi-sub mono">
                    {algorithm === "grpo"
                      ? `Final entropy: ${result.step_metrics.final_step_entropy.toFixed(2)}`
                      : `Grad weight: ${result.step_metrics.mean_grad_weight.toFixed(3)}`}
                  </span>
                </div>
              </div>

              <section className="panel formula-bar">
                <span className="formula-tag mono">EXACT OBJECTIVE</span>
                <code className="mono">{result.formula_latex}</code>
              </section>

              {/* 30-Step Training Dynamics SVG Chart */}
              <section className="panel chart-panel">
                <div className="section-head">
                  <div className="section-title-group">
                    <Activity size={16} className="icon-emerald" />
                    <h2>30-Step Training Dynamics (Reward, KL Drift &amp; Entropy)</h2>
                  </div>
                  <div className="legend-row">
                    <span className="legend-item">
                      <span className="dot dot-emerald" /> Reward (0–1)
                    </span>
                    <span className="legend-item">
                      <span className="dot dot-rose" /> KL Drift (0–{maxKl.toFixed(2)})
                    </span>
                    <span className="legend-item">
                      <span className="dot dot-cyan" /> Entropy (0–1.6)
                    </span>
                  </div>
                </div>

                {activePoint && (
                  <div className="step-telemetry-bar mono">
                    <span>Step {activePoint.step}/30</span>
                    <span className="text-emerald">Reward: {activePoint.mean_reward.toFixed(3)}</span>
                    <span className="text-rose">KL: {activePoint.kl_divergence.toFixed(3)}</span>
                    <span className="text-cyan">Entropy: {activePoint.policy_entropy.toFixed(2)}</span>
                    <span className="text-violet">Clip: {(activePoint.clip_fraction * 100).toFixed(1)}%</span>
                    <span>Zero-&sigma; Groups: {(activePoint.zero_std_group_ratio * 100).toFixed(1)}%</span>
                  </div>
                )}

                <div className="svg-chart-wrap">
                  <svg
                    viewBox={`0 0 ${chartW} ${chartH}`}
                    className="curve-svg"
                    role="img"
                    aria-label="30-step alignment training curve showing reward, KL divergence, and entropy"
                  >
                    {/* Grid lines */}
                    {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
                      const y = chartH - padY - frac * (chartH - padY * 2);
                      return (
                        <g key={frac}>
                          <line
                            x1={padX}
                            y1={y}
                            x2={chartW - padX}
                            y2={y}
                            stroke="rgba(148, 163, 184, 0.14)"
                            strokeDasharray="3 4"
                          />
                          <text
                            x={padX - 8}
                            y={y + 4}
                            textAnchor="end"
                            fill="#64748b"
                            fontSize="10"
                            fontFamily="JetBrains Mono, monospace"
                          >
                            {frac.toFixed(2)}
                          </text>
                        </g>
                      );
                    })}

                    {/* X-axis ticks */}
                    {[1, 5, 10, 15, 20, 25, 30].map((st) => {
                      const x = padX + ((st - 1) / 29) * (chartW - padX * 2);
                      return (
                        <text
                          key={st}
                          x={x}
                          y={chartH - 6}
                          textAnchor="middle"
                          fill="#64748b"
                          fontSize="10"
                          fontFamily="JetBrains Mono, monospace"
                        >
                          S{st}
                        </text>
                      );
                    })}

                    {/* Curves */}
                    <polyline
                      fill="none"
                      stroke="#10b981"
                      strokeWidth="2.6"
                      strokeLinejoin="round"
                      points={rewardPoly}
                    />
                    <polyline
                      fill="none"
                      stroke="#f43f5e"
                      strokeWidth="2.4"
                      strokeLinejoin="round"
                      points={klPoly}
                    />
                    <polyline
                      fill="none"
                      stroke="#06b6d4"
                      strokeWidth="2.0"
                      strokeDasharray="5 3"
                      strokeLinejoin="round"
                      points={entropyPoly}
                    />

                    {/* Interactive step columns */}
                    {curve.map((pt, idx) => {
                      const x = padX + (idx / Math.max(curve.length - 1, 1)) * (chartW - padX * 2);
                      const yR = chartH - padY - pt.mean_reward * (chartH - padY * 2);
                      const isSel = hoveredStep === pt.step;
                      return (
                        <g
                          key={pt.step}
                          onMouseEnter={() => setHoveredStep(pt.step)}
                          onMouseLeave={() => setHoveredStep(null)}
                          style={{ cursor: "pointer" }}
                        >
                          <rect
                            x={x - 10}
                            y={padY}
                            width={20}
                            height={chartH - padY * 2}
                            fill="transparent"
                          />
                          {isSel && (
                            <line
                              x1={x}
                              y1={padY}
                              x2={x}
                              y2={chartH - padY}
                              stroke="rgba(129, 140, 248, 0.55)"
                              strokeWidth="1.2"
                            />
                          )}
                          <circle
                            cx={x}
                            cy={yR}
                            r={isSel ? 4.5 : 2.2}
                            fill="#10b981"
                          />
                        </g>
                      );
                    })}
                  </svg>
                </div>
              </section>
            </>
          )}
        </div>
      </div>

      {/* Per-Completion GRPO Breakdown + Preference Pairs */}
      {result && (
        <div className="two-col-equal">
          <section className="panel">
            <div className="section-head">
              <div className="section-title-group">
                <h2>Group Rollout Advantage &amp; Clipping Breakdown (G = {result.completions.length})</h2>
              </div>
              <span className="pill-subtle mono">A_i = (r_i - &mu;_G) / (&sigma;_G + &epsilon;)</span>
            </div>
            <div className="rollout-list">
              {result.completions.map((c) => {
                const advWidth = Math.min(100, Math.abs(c.advantage) * 45);
                return (
                  <article key={c.index} className="rollout-card">
                    <div className="rollout-top">
                      <div className="rollout-title-row">
                        <strong className="mono">{c.label}</strong>
                        <span className={`badge-mini mono badge-${c.role_tag}`}>
                          A = {c.advantage >= 0 ? "+" : ""}
                          {c.advantage.toFixed(3)}
                        </span>
                        {c.was_clipped && (
                          <span className="badge-mini mono badge-clipped">CLIPPED</span>
                        )}
                      </div>
                      <span className="mono rollout-reward">
                        r = {c.reward.toFixed(2)} &middot; {c.num_tokens} tok
                      </span>
                    </div>
                    <p className="rollout-summary">{c.summary}</p>
                    <div className="adv-bar-track">
                      <div
                        className={`adv-bar-fill ${c.advantage >= 0 ? "fill-emerald" : "fill-rose"}`}
                        style={{ width: `${advWidth}%` }}
                      />
                    </div>
                    <div className="rollout-meta mono">
                      <span>&rho; = {c.ratio.toFixed(3)}</span>
                      <span>clip(&rho;) = {c.clipped_ratio.toFixed(3)}</span>
                      <span>J = {c.surrogate_obj.toFixed(3)}</span>
                      <span>KL_k3 = {c.kl_k3.toFixed(4)}</span>
                    </div>
                  </article>
                );
              })}
            </div>
          </section>

          <section className="panel">
            <div className="section-head">
              <div className="section-title-group">
                <h2>
                  {algorithm === "simpo"
                    ? "SimPO Length-Normalized Preference Pairs"
                    : "DPO Implicit Reward Margin Pairs"}
                </h2>
              </div>
              <span className="pill-subtle mono">
                Pref Acc: {(result.step_metrics.preference_accuracy * 100).toFixed(0)}%
              </span>
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Pair (Chosen vs Rejected)</th>
                    <th>r&#770;_w</th>
                    <th>r&#770;_l</th>
                    <th>Margin</th>
                    <th>Loss</th>
                    <th>&sigma;(-m)</th>
                  </tr>
                </thead>
                <tbody>
                  {result.preference_pairs.map((p) => (
                    <tr key={p.pair_index}>
                      <td>
                        <div className="pair-cell">
                          <span className="text-emerald mono">{p.chosen_label}</span>
                          <span className="muted-sep">vs</span>
                          <span className="text-rose mono">{p.rejected_label}</span>
                        </div>
                        <div className="pair-sub mono">
                          {p.chosen_tokens} tok vs {p.rejected_tokens} tok
                        </div>
                      </td>
                      <td className="mono">{p.chosen_implicit_reward.toFixed(3)}</td>
                      <td className="mono">{p.rejected_implicit_reward.toFixed(3)}</td>
                      <td className={`mono ${p.reward_margin > 0 ? "text-emerald" : "text-rose"}`}>
                        {p.reward_margin >= 0 ? "+" : ""}
                        {p.reward_margin.toFixed(3)}
                      </td>
                      <td className="mono">{p.pair_loss.toFixed(4)}</td>
                      <td className="mono">{p.grad_weight.toFixed(3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="info-callout">
              <strong>Why &sigma;(-margin) matters:</strong> In both DPO and SimPO, the gradient
              weight &sigma;(-m) automatically scales up updates when the policy ranks the rejected
              completion higher than the chosen one, and decays smoothly once margin &gt; 0.
            </div>
          </section>
        </div>
      )}
    </div>
  );
};
