// =============================================================================
// AegisAI — Shared API Contracts (TypeScript)
// Used by the Next.js web app and any other TypeScript consumers.
// =============================================================================

// ─── Health / Liveness ───────────────────────────────────────────────────────

export interface LivenessResponse {
  status: "ok";
  timestamp: string;
  service: string;
  version: string;
  environment: "development" | "staging" | "production";
}

// ─── Readiness ────────────────────────────────────────────────────────────────

export type DependencyStatus = "ok" | "error" | "unknown";

export interface DependencyDetail {
  status: DependencyStatus;
  detail?: string | null;
}

export interface ReadinessResponse {
  status: "ok" | "degraded";
  timestamp: string;
  service: string;
  dependencies: Record<string, DependencyDetail>;
  request_id: string;
}

// ─── Error Model ──────────────────────────────────────────────────────────────

export interface ErrorDetail {
  code: string;
  message: string;
  request_id: string;
  details?: Record<string, unknown>;
}

export interface ErrorResponse {
  error: ErrorDetail;
}

// ─── Error Codes (mirrors Python ErrorCode class) ────────────────────────────

export const ErrorCode = {
  BAD_REQUEST: "BAD_REQUEST",
  VALIDATION_ERROR: "VALIDATION_ERROR",
  UNAUTHORIZED: "UNAUTHORIZED",
  FORBIDDEN: "FORBIDDEN",
  NOT_FOUND: "NOT_FOUND",
  CONFLICT: "CONFLICT",
  RATE_LIMITED: "RATE_LIMITED",
  INTERNAL_ERROR: "INTERNAL_SERVER_ERROR",
  SERVICE_UNAVAILABLE: "SERVICE_UNAVAILABLE",
  MODEL_ERROR: "MODEL_ERROR",
  GUARDRAIL_VIOLATION: "GUARDRAIL_VIOLATION",
} as const;

export type ErrorCodeType = (typeof ErrorCode)[keyof typeof ErrorCode];

// ─── API Response wrapper ─────────────────────────────────────────────────────

export type ApiResult<T> =
  | { ok: true; data: T }
  | { ok: false; error: ErrorDetail };
