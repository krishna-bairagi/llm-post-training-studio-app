import React, { useEffect, useState } from "react";
import { AlertCircle, BarChart3, Gauge, Layers, Zap } from "lucide-react";
import { analyzeQuantization } from "../api";
import type {
  ModelSpec,
  QuantAnalyzeResponse,
  QuantMode,
  QuantScheme,
} from "../types";

interface QuantLabProps {
  models: ModelSpec[];
}

const SCHEMES: Array<{ id: QuantScheme; label: string; tag: string }> = [
  { id: "fp16", label: "FP16 Baseline", tag: "16b" },
  { id: "int8_per_tensor", label: "INT8 Per-Tensor", tag: "8b" },
  { id: "int8_per_channel", label: "INT8 Per-Channel", tag: "8b" },
  { id: "int4_g128", label: "INT4 Group-128", tag: "4.1b" },
  { id: "int4_g32", label: "INT4 Group-32", tag: "4.5b" },
];

export const QuantLab: React.FC<QuantLabProps> = ({ models }) => {
  const [scheme, setScheme] = useState<QuantScheme>("int4_g128");
  const [quantMode, setQuantMode] = useState<QuantMode>("symmetric");
  const [enableOutliers, setEnableOutliers] = useState<boolean>(true);
  const [outlierMagnitude, setOutlierMagnitude] = useState<number>(10.0);
  const [modelId, setModelId] = useState<string>("qwen3-8b");
  const [contextLen, setContextLen] = useState<number>(4096);

  const [result, setResult] = useState<QuantAnalyzeResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    const timer = window.setTimeout(async () => {
      setLoading(true);
      setError(null);
      try {
        const res = await analyzeQuantization({
          scheme,
          quant_mode: quantMode,
          enable_outliers: enableOutliers,
          outlier_magnitude: outlierMagnitude,
          model_id: modelId,
          context_len: contextLen,
          seed: 42,
        });
        if (active) setResult(res);
      } catch (err) {
        if (active) {
          setError(err instanceof Error ? err.message : "Quantization analysis failed");
        }
      } finally {
        if (active) setLoading(false);
      }
    }, 80);

    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, [scheme, quantMode, enableOutliers, outlierMagnitude, modelId, contextLen]);

  const sel = result?.selected_metrics;
  const maxHistPct = Math.max(1, ...(result?.error_histogram.map((b) => b.pct) ?? [1]));

  return (
    <div className="lab-stack">
      {/* Scheme Selector Strip */}
      <section className="panel preset-strip">
        <div className="section-head">
          <div className="section-title-group">
            <Zap size={16} className="icon-emerald" />
            <h2>Weight Quantization Scheme &amp; Outlier Stress</h2>
          </div>
          {loading && <span className="mini-spinner mono">quantizing 8,192 weights...</span>}
        </div>

        <div className="chip-row">
          {SCHEMES.map((s) => (
            <button
              key={s.id}
              type="button"
              className={`preset-chip ${scheme === s.id ? "preset-chip-active" : ""}`}
              onClick={() => setScheme(s.id)}
            >
              <span className="chip-label">{s.label}</span>
              <span className="chip-badge mono">{s.tag}</span>
            </button>
          ))}
        </div>

        <div className="quant-controls-grid">
          <div className="field-group">
            <label className="field-label">Zero-Point Mode</label>
            <div className="segmented-control">
              <button
                type="button"
                className={`seg-btn ${quantMode === "symmetric" ? "seg-btn-active" : ""}`}
                onClick={() => setQuantMode("symmetric")}
              >
                Symmetric
              </button>
              <button
                type="button"
                className={`seg-btn ${quantMode === "asymmetric" ? "seg-btn-active" : ""}`}
                onClick={() => setQuantMode("asymmetric")}
              >
                Asymmetric
              </button>
            </div>
          </div>

          <div className="field-group">
            <label htmlFor="quant-model-select" className="field-label">
              Serving Footprint Model
            </label>
            <select
              id="quant-model-select"
              className="select-input"
              value={modelId}
              onChange={(e) => setModelId(e.target.value)}
            >
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} ({m.total_params_b}B)
                </option>
              ))}
            </select>
          </div>

          <div className="slider-field">
            <div className="slider-head">
              <label htmlFor="ctx-slider">Serving Context (KV Cache)</label>
              <span className="mono val-pill">{contextLen.toLocaleString()} tok</span>
            </div>
            <input
              id="ctx-slider"
              type="range"
              min={1024}
              max={32768}
              step={1024}
              value={contextLen}
              onChange={(e) => setContextLen(parseInt(e.target.value, 10))}
            />
          </div>

          <div className="outlier-box">
            <label className="toggle-row">
              <input
                type="checkbox"
                checked={enableOutliers}
                onChange={(e) => setEnableOutliers(e.target.checked)}
              />
              <span>Inject LLM Outlier Channels (Ch #7, #37)</span>
            </label>
            {enableOutliers && (
              <div className="slider-field" style={{ marginTop: 6 }}>
                <div className="slider-head">
                  <label htmlFor="out-mag">Spike Magnitude</label>
                  <span className="mono val-pill">{outlierMagnitude.toFixed(1)}&times; &sigma;</span>
                </div>
                <input
                  id="out-mag"
                  type="range"
                  min={3.0}
                  max={18.0}
                  step={0.5}
                  value={outlierMagnitude}
                  onChange={(e) => setOutlierMagnitude(parseFloat(e.target.value))}
                />
              </div>
            )}
          </div>
        </div>
      </section>

      {error && <div className="error-banner">{error}</div>}

      {result && sel && (
        <>
          {/* KPI Strip */}
          <div className="kpi-grid kpi-grid-5">
            <div className="kpi-card">
              <span className="kpi-label">SQNR (Signal-to-Quant-Noise)</span>
              <strong
                className={`kpi-val mono ${
                  sel.sqnr_db >= 26
                    ? "text-emerald"
                    : sel.sqnr_db >= 19.5
                      ? "text-indigo"
                      : "text-rose"
                }`}
              >
                {sel.sqnr_db.toFixed(2)} dB
              </strong>
              <span className={`badge-mini mono badge-grade-${sel.quality_grade}`}>
                {sel.quality_grade.toUpperCase()}
              </span>
            </div>
            <div className="kpi-card">
              <span className="kpi-label">Cosine Similarity</span>
              <strong className="kpi-val mono text-indigo">
                {sel.cosine_similarity.toFixed(5)}
              </strong>
              <span className="kpi-sub mono">Max |err|: {sel.max_abs_error.toFixed(5)}</span>
            </div>
            <div className="kpi-card">
              <span className="kpi-label">Weight Compression</span>
              <strong className="kpi-val mono text-violet">{sel.compression_ratio.toFixed(2)}&times;</strong>
              <span className="kpi-sub mono">{sel.bits_per_weight.toFixed(2)} eff. bits/param</span>
            </div>
            <div className="kpi-card">
              <span className="kpi-label">Serving Footprint</span>
              <strong className="kpi-val mono">{sel.total_serving_gb.toFixed(2)} GiB</strong>
              <span className="kpi-sub mono">
                {sel.weight_memory_gb.toFixed(1)}W + {sel.kv_cache_gb.toFixed(2)} KV
              </span>
            </div>
            <div className="kpi-card">
              <span className="kpi-label">ONNX / vLLM Speedup</span>
              <strong className="kpi-val mono text-emerald">
                {sel.est_decode_speedup.toFixed(2)}&times;
              </strong>
              <span className="kpi-sub mono">Memory-BW roof estimate</span>
            </div>
          </div>

          {/* Histogram + Outlier Channel Diagnostics */}
          <div className="two-col-equal">
            <section className="panel">
              <div className="section-head">
                <div className="section-title-group">
                  <BarChart3 size={16} className="icon-indigo" />
                  <h2>
                    Quantization Error Distribution |W &minus; W&#770;| ({result.matrix_shape[0]}&times;
                    {result.matrix_shape[1]})
                  </h2>
                </div>
                <span className="pill-subtle mono">RMSE: {sel.rmse.toFixed(5)}</span>
              </div>

              <div className="hist-chart">
                {result.error_histogram.map((b, idx) => {
                  const hPct = Math.max(4, (b.pct / maxHistPct) * 100);
                  return (
                    <div key={idx} className="hist-col">
                      <span className="hist-pct mono">{b.pct.toFixed(0)}%</span>
                      <div className="hist-bar-wrap">
                        <div className="hist-bar" style={{ height: `${hPct}%` }} />
                      </div>
                      <span className="hist-lbl mono">B{idx + 1}</span>
                    </div>
                  );
                })}
              </div>
              <div className="hist-range-note mono">
                Bin 1: {result.error_histogram[0]?.range_label} &rarr; Bin 10:{" "}
                {result.error_histogram[result.error_histogram.length - 1]?.range_label}
              </div>
            </section>

            <section className="panel">
              <div className="section-head">
                <div className="section-title-group">
                  <Gauge size={16} className="icon-violet" />
                  <h2>Per-Channel Outlier Sensitivity</h2>
                </div>
                <span className="pill-subtle mono">{sel.label}</span>
              </div>
              <div className="channel-list">
                {result.channel_diagnostics.map((ch) => {
                  const sqnrPct = Math.max(6, Math.min(100, (ch.sqnr_db / 55) * 100));
                  return (
                    <div key={ch.channel} className="channel-row">
                      <div className="channel-top">
                        <span className="mono">
                          Channel #{ch.channel}{" "}
                          {ch.is_outlier && (
                            <span className="badge-mini mono badge-clipped">OUTLIER</span>
                          )}
                        </span>
                        <span className="mono">
                          SQNR: <strong>{ch.sqnr_db.toFixed(1)} dB</strong> &middot; max|W| ={" "}
                          {ch.max_abs_weight.toFixed(3)}
                        </span>
                      </div>
                      <div className="compare-track">
                        <div
                          className={`compare-fill ${
                            ch.is_outlier ? "fill-amber" : "fill-emerald"
                          }`}
                          style={{ width: `${sqnrPct}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </section>
          </div>

          {/* 5-Scheme Side-by-Side Comparison Table */}
          <section className="panel">
            <div className="section-head">
              <div className="section-title-group">
                <Layers size={16} className="icon-emerald" />
                <h2>Side-by-Side Comparison Across All 5 Quantization Schemes</h2>
              </div>
              <span className="pill-subtle mono">Click any row to inspect</span>
            </div>
            <div className="table-wrap">
              <table className="data-table interactive-table">
                <thead>
                  <tr>
                    <th>Scheme</th>
                    <th>Eff. Bits</th>
                    <th>Compression</th>
                    <th>SQNR (dB)</th>
                    <th>Cosine Sim</th>
                    <th>Max |Err|</th>
                    <th>Serving GiB</th>
                    <th>Speedup</th>
                    <th>Grade</th>
                  </tr>
                </thead>
                <tbody>
                  {result.comparison_table.map((row) => {
                    const isSelected = row.scheme === scheme;
                    return (
                      <tr
                        key={row.scheme}
                        className={isSelected ? "row-selected" : ""}
                        onClick={() => setScheme(row.scheme)}
                      >
                        <td className="mono">
                          <strong>{row.label}</strong>
                        </td>
                        <td className="mono">{row.bits_per_weight.toFixed(2)}</td>
                        <td className="mono">{row.compression_ratio.toFixed(2)}&times;</td>
                        <td className="mono text-emerald">{row.sqnr_db.toFixed(2)} dB</td>
                        <td className="mono">{row.cosine_similarity.toFixed(5)}</td>
                        <td className="mono">{row.max_abs_error.toFixed(5)}</td>
                        <td className="mono">{row.total_serving_gb.toFixed(2)} GiB</td>
                        <td className="mono text-indigo">{row.est_decode_speedup.toFixed(2)}&times;</td>
                        <td>
                          <span className={`badge-mini mono badge-grade-${row.quality_grade}`}>
                            {row.quality_grade.toUpperCase()}
                          </span>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            <div className="notes-grid">
              {result.engineering_notes.map((note, idx) => (
                <div key={idx} className="note-item">
                  <AlertCircle size={15} className="icon-indigo" style={{ flexShrink: 0 }} />
                  <span>{note}</span>
                </div>
              ))}
            </div>
          </section>
        </>
      )}
    </div>
  );
};
