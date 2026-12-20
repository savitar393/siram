import type {
  HealthResponse,
  QueryRequest,
  QueryResponse,
  SampleQueryItem,
  TraceSummaryItem,
} from "@/types/api";

const API_BASE = import.meta.env.VITE_API_BASE ?? "";

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    ...init,
  });
  if (!response.ok) {
    let detail = `Permintaan gagal (HTTP ${response.status}).`;
    try {
      const payload = (await response.json()) as { detail?: string };
      if (payload.detail) {
        detail = payload.detail;
      }
    } catch {
      // Gunakan pesan default bila respons bukan JSON.
    }
    throw new Error(detail);
  }
  return (await response.json()) as T;
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/v1/health");
}

export function fetchExamples(): Promise<SampleQueryItem[]> {
  return requestJson<SampleQueryItem[]>("/v1/examples");
}

export function submitQuery(payload: QueryRequest): Promise<QueryResponse> {
  return requestJson<QueryResponse>("/v1/query", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function fetchRecentTraces(limit = 15): Promise<TraceSummaryItem[]> {
  return requestJson<TraceSummaryItem[]>(`/v1/traces?limit=${limit}`);
}

export function fetchTrace(traceId: string): Promise<QueryResponse> {
  return requestJson<QueryResponse>(`/v1/traces/${encodeURIComponent(traceId)}`);
}
