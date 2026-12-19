import type {
  AlignmentSimulateRequest,
  AlignmentSimulateResponse,
  LoraPlanRequest,
  LoraPlanResponse,
  ModelsCatalogResponse,
  QuantAnalyzeRequest,
  QuantAnalyzeResponse,
} from "./types";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const body = (await response.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
    } catch {
      // ignore non-JSON error body
    }
    throw new Error(detail);
  }
  return (await response.json()) as T;
}

export async function fetchHealth(): Promise<{ status: string; service: string; version: string }> {
  return requestJson("/api/health");
}

export async function fetchCatalog(): Promise<ModelsCatalogResponse> {
  return requestJson("/api/models");
}

export async function simulateAlignment(
  payload: AlignmentSimulateRequest
): Promise<AlignmentSimulateResponse> {
  return requestJson("/api/alignment/simulate", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function planLora(payload: LoraPlanRequest): Promise<LoraPlanResponse> {
  return requestJson("/api/lora/plan", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function analyzeQuantization(
  payload: QuantAnalyzeRequest
): Promise<QuantAnalyzeResponse> {
  return requestJson("/api/quantize/analyze", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}
