import React, { useEffect, useState } from "react";
import { Activity, BrainCircuit, Cpu, Zap } from "lucide-react";
import { fetchCatalog, fetchHealth } from "./api";
import { AlignmentLab } from "./components/AlignmentLab";
import { LoraPlanner } from "./components/LoraPlanner";
import { QuantLab } from "./components/QuantLab";
import type { ModelsCatalogResponse } from "./types";

type ActiveTab = "alignment" | "lora" | "quant";

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<ActiveTab>("alignment");
  const [apiOnline, setApiOnline] = useState<boolean>(false);
  const [catalog, setCatalog] = useState<ModelsCatalogResponse | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    Promise.all([fetchHealth(), fetchCatalog()])
      .then(([health, cat]) => {
        if (!active) return;
        setApiOnline(health.status === "ok");
        setCatalog(cat);
      })
      .catch((err) => {
        if (!active) return;
        setApiOnline(false);
        setLoadError(err instanceof Error ? err.message : "Failed to initialize PostTrain Lab API");
      });
    return () => {
      active = false;
    };
  }, []);

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-left">
          <div className="brand-mark" aria-hidden="true">
            <BrainCircuit size={22} />
          </div>
          <div className="brand-copy">
            <div className="brand-title-row">
              <h1>PostTrain Lab</h1>
              <span className="version-pill mono">GRPO &middot; LoRA &middot; INT4</span>
            </div>
            <p className="brand-subtitle">
              Interactive LLM Alignment (GRPO / DPO / SimPO), LoRA / QLoRA GPU Planner &amp;
              INT8/INT4 Quantization Studio
            </p>
          </div>
        </div>

        <div className="topbar-right">
          <div className={`status-badge ${apiOnline ? "status-online" : ""}`}>
            <span className="status-dot" />
            <span className="mono">{apiOnline ? "FastAPI Math Engine Online" : "Connecting..."}</span>
          </div>
        </div>
      </header>

      <nav className="tabs-bar" aria-label="PostTrain Lab Workspaces">
        <button
          type="button"
          className={`tab-btn ${activeTab === "alignment" ? "tab-btn-active" : ""}`}
          onClick={() => setActiveTab("alignment")}
        >
          <Activity size={16} />
          <span>GRPO / DPO Alignment Lab</span>
        </button>
        <button
          type="button"
          className={`tab-btn ${activeTab === "lora" ? "tab-btn-active" : ""}`}
          onClick={() => setActiveTab("lora")}
        >
          <Cpu size={16} />
          <span>LoRA / QLoRA GPU Planner</span>
        </button>
        <button
          type="button"
          className={`tab-btn ${activeTab === "quant" ? "tab-btn-active" : ""}`}
          onClick={() => setActiveTab("quant")}
        >
          <Zap size={16} />
          <span>INT8 / INT4 Quantization Lab</span>
        </button>
      </nav>

      {loadError && <div className="error-banner">{loadError}</div>}

      <main className="main-workspace">
        {!catalog ? (
          <div className="panel loading-shell mono">Initializing PostTrain Lab models &amp; presets...</div>
        ) : activeTab === "alignment" ? (
          <AlignmentLab presets={catalog.alignment_presets} />
        ) : activeTab === "lora" ? (
          <LoraPlanner models={catalog.models} allTargetModules={catalog.target_modules} />
        ) : (
          <QuantLab models={catalog.models} />
        )}
      </main>

      <footer className="app-footer">
        <span className="mono">
          PostTrain Lab &mdash; Exact Schulman k3 KL, PEFT Parameter Sizing &amp; Pure-Python INT4/INT8 SQNR
        </span>
        <span className="mono">Built by Krishna Bairagi</span>
      </footer>
    </div>
  );
};

export default App;
