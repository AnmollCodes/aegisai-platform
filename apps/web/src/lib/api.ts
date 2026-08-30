export interface DependencyDetail {
  status: "ok" | "error" | "unknown";
  detail?: string | null;
}

export interface ReadinessResponse {
  status: "ok" | "degraded";
  timestamp: string;
  service: string;
  dependencies: Record<string, DependencyDetail>;
  request_id: string;
}

export interface LivenessResponse {
  status: "ok";
  timestamp: string;
  service: string;
  version: string;
  environment: "development" | "staging" | "production";
}

export interface IngestDocumentRequest {
  title: string;
  content: string;
  source_type?: string;
  metadata?: Record<string, unknown>;
  chunk_size?: number;
  chunk_overlap?: number;
}

export interface IngestResult {
  document_id: string;
  title: string;
  content_hash: string;
  total_chunks: number;
  total_tokens: number;
  is_duplicate: boolean;
  created_at: string;
}

export interface Citation {
  citation_index: number;
  chunk_id: string;
  document_id: string;
  document_title: string;
  quote_snippet: string;
  relevance_score: number;
}

export interface ScoredChunk {
  chunk_id: string;
  document_id: string;
  document_title: string;
  chunk_index: number;
  content: string;
  vector_score?: number | null;
  fts_score?: number | null;
  rrf_score?: number | null;
  rerank_score?: number | null;
  final_score: number;
  metadata: Record<string, unknown>;
}

export interface RAGQueryRequest {
  query: string;
  prompt_version?: string;
  retrieval_config?: string;
  model?: string;
  top_k?: number;
  allow_fallback?: boolean;
}

export interface RAGResponse {
  answer: string;
  query: string;
  citations: Citation[];
  retrieved_chunks: ScoredChunk[];
  model: string;
  actual_model: string;
  prompt_version: string;
  retrieval_config: string;
  tokens_used: number;
  cost_usd?: number | null;
  latency_ms: number;
  is_grounded: boolean;
  fallback_used: boolean;
  timestamp: string;
}

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export async function fetchHealth(): Promise<{ data?: LivenessResponse; error?: string }> {
  try {
    const res = await fetch(`${API_BASE}/health`, {
      cache: "no-store",
      headers: { Accept: "application/json" },
    });
    if (!res.ok) {
      return { error: `HTTP ${res.status}: ${res.statusText}` };
    }
    const data = (await res.json()) as LivenessResponse;
    return { data };
  } catch (err: unknown) {
    const message = err instanceof Error ? err.message : "Failed to connect to API";
    return { error: message };
  }
}

export async function fetchReadiness(): Promise<{ data?: ReadinessResponse; error?: string; statusCode?: number }> {
  try {
    const res = await fetch(`${API_BASE}/ready`, {
      cache: "no-store",
      headers: { Accept: "application/json" },
    });
    const data = (await res.json()) as ReadinessResponse;
    return { data, statusCode: res.status };
  } catch (err: unknown) {
    const message = err instanceof Error ? err.message : "Failed to connect to API";
    return { error: message };
  }
}

export async function ingestDocument(
  req: IngestDocumentRequest,
  tenantId = "web-console-tenant"
): Promise<{ data?: IngestResult; error?: string }> {
  try {
    const res = await fetch(`${API_BASE}/api/v1/rag/documents`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Tenant-ID": tenantId,
      },
      body: JSON.stringify(req),
    });
    if (!res.ok) {
      const errJson = await res.json().catch(() => ({}));
      return { error: errJson.detail || `HTTP ${res.status}` };
    }
    const data = (await res.json()) as IngestResult;
    return { data };
  } catch (err: unknown) {
    return { error: err instanceof Error ? err.message : "Failed to ingest document" };
  }
}

export async function queryRAG(
  req: RAGQueryRequest,
  tenantId = "web-console-tenant"
): Promise<{ data?: RAGResponse; error?: string }> {
  try {
    const res = await fetch(`${API_BASE}/api/v1/rag/query`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Tenant-ID": tenantId,
      },
      body: JSON.stringify(req),
    });
    if (!res.ok) {
      const errJson = await res.json().catch(() => ({}));
      return { error: errJson.detail || `HTTP ${res.status}` };
    }
    const data = (await res.json()) as RAGResponse;
    return { data };
  } catch (err: unknown) {
    return { error: err instanceof Error ? err.message : "Failed to execute query" };
  }
}
