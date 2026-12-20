/**
 * HTTP client for the FastAPI bridge server REST endpoints.
 */

import type {
  ArtifactPreview,
  BrowseResponse,
  CreateRunRequest,
  CreateRunResponse,
  PlanKind,
  ReuseMode,
  RunArtifact,
  RunMemoryPreview,
  RunSummary,
} from "./types";

export interface RunStateResponse {
  run_id: string;
  name?: string | null;
  summary?: string | null;
  timestamp?: string | null;
  is_template?: boolean;
  study_tag?: string | null;
  reference_run_id?: string | null;
  reference_run_ids?: string[];
  reference_run_name?: string | null;
  reference_run_names?: Record<string, string>;
  reuse_mode?: ReuseMode;
  plan_kind?: PlanKind;
  privacy_notice?: string | null;
  phase: string;
  state?: {
    user_directive?: string;
    data_path?: string;
    raw_metadata?: string;
    analysis_plan?: string;
    plan_kind?: PlanKind;
    privacy_notice?: string | null;
    plan_approved?: boolean;
    executed_code_blocks?: Array<{
      code: string;
      logs: string;
      error: boolean;
    }>;
    generated_plots?: string[];
    critic_feedback?: string;
    is_approved?: boolean;
    error_count?: number;
  };
  memory?: unknown;
  /** True when the run was interrupted by a backend crash (e.g. OOM). */
  interrupted?: boolean;
  plan_rejected?: boolean;
  cancelled?: boolean;
  failure_reason?: string | null;
  error?: string | null;
}

/**
 * Resolve the backend API base URL.
 * Uses NEXT_PUBLIC_API_URL when explicitly set ("/" or "same-origin" selects
 * same-origin relative paths for reverse proxies / Cloud IAP); otherwise derives
 * the current browser hostname on port 8000 for LAN/remote deployments.
 */
export function getApiUrl(): string {
  const configured = process.env.NEXT_PUBLIC_API_URL?.trim();
  if (configured) {
    if (configured === "/" || configured.toLowerCase() === "same-origin") {
      return "";
    }
    return configured.replace(/\/+$/, "");
  }
  if (typeof window !== "undefined") {
    const { protocol, hostname } = window.location;
    return `${protocol}//${hostname}:8000`;
  }
  return "http://localhost:8000";
}

async function fetchJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${getApiUrl()}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...init?.headers,
    },
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(body.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

/** Browse the data/ directory on the server. */
export async function browseData(): Promise<BrowseResponse> {
  return fetchJson<BrowseResponse>("/api/data/browse");
}

export interface ListRunsParams {
  q?: string;
  status?: string;
  approved_only?: boolean;
  templates_only?: boolean;
  study_tag?: string;
}

/** List or search past completed and active runs. */
export async function listRuns(params?: ListRunsParams): Promise<RunSummary[]> {
  const qs = new URLSearchParams();
  if (params?.q?.trim()) qs.set("q", params.q.trim());
  if (params?.status) qs.set("status", params.status);
  if (params?.approved_only) qs.set("approved_only", "true");
  if (params?.templates_only) qs.set("templates_only", "true");
  if (params?.study_tag?.trim()) qs.set("study_tag", params.study_tag.trim());
  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  const data = await fetchJson<{ runs: RunSummary[] }>(`/api/runs${suffix}`);
  return data.runs;
}

/** Create a new analysis run. */
export async function createRun(
  req: CreateRunRequest
): Promise<CreateRunResponse> {
  return fetchJson<CreateRunResponse>("/api/runs", {
    method: "POST",
    body: JSON.stringify(req),
  });
}

export interface RunReportResponse {
  report: string;
  primary_report: string;
  audit_details: string;
}

/** Get a completed run's structured report markdown. */
export async function getRunReport(
  runId: string
): Promise<RunReportResponse> {
  const data = await fetchJson<{
    report: string;
    primary_report?: string;
    audit_details?: string;
  }>(`/api/runs/${encodeURIComponent(runId)}/report`);
  return {
    report: data.report,
    primary_report: data.primary_report ?? data.report,
    audit_details: data.audit_details ?? "",
  };
}

/** Submit an HITL plan decision over REST (reliable fallback when WebSocket is reconnecting). */
export async function submitHitlDecision(
  runId: string,
  decision: "approve" | "reject",
  feedback?: string
): Promise<{ status: string; run_id: string; decision: string }> {
  return fetchJson(`/api/runs/${encodeURIComponent(runId)}/hitl`, {
    method: "POST",
    body: JSON.stringify({
      decision,
      feedback: feedback?.trim() || undefined,
    }),
  });
}

/** Cancel the active run. */
export async function cancelRun(runId: string): Promise<void> {
  await fetchJson(`/api/runs/${encodeURIComponent(runId)}/cancel`, {
    method: "POST",
  });
}

/** Permanently delete a past run. */
export async function deleteRun(
  runId: string,
  adminKey?: string
): Promise<{ status: string; run_id: string }> {
  return fetchJson(`/api/runs/${encodeURIComponent(runId)}`, {
    method: "DELETE",
    headers: adminKey ? { "X-Admin-Key": adminKey } : undefined,
  });
}

/** Rename, tag, and/or update template status for an existing run. */
export async function updateRunMetadata(
  runId: string,
  payload: { name?: string | null; is_template?: boolean; study_tag?: string | null }
): Promise<{
  run_id: string;
  name: string | null;
  is_template: boolean;
  study_tag: string | null;
}> {
  return fetchJson(`/api/runs/${encodeURIComponent(runId)}`, {
    method: "PATCH",
    body: JSON.stringify(payload),
  });
}

/** Rename an existing run (pass null or empty string to clear). */
export async function renameRun(
  runId: string,
  name: string | null
): Promise<{ run_id: string; name: string | null }> {
  return updateRunMetadata(runId, { name });
}

/** Fetch compact methodology & artifact preview metadata for a run. */
export async function getRunMemory(runId: string): Promise<RunMemoryPreview> {
  return fetchJson<RunMemoryPreview>(`/api/runs/${encodeURIComponent(runId)}/memory`);
}

/** Generate or regenerate a short summary for a completed run. */
export async function regenerateRunSummary(
  runId: string
): Promise<{ run_id: string; summary: string }> {
  return fetchJson(`/api/runs/${encodeURIComponent(runId)}/summary`, {
    method: "POST",
  });
}

/** Fetch lightweight auth config (whether deleting runs requires an admin key). */
export async function getAuthConfig(): Promise<{
  delete_requires_admin_key: boolean;
}> {
  return fetchJson("/api/config/auth");
}

/** Get the WebSocket URL for streaming a run (optionally resuming after `lastSeq`). */
export function getStreamUrl(runId: string, lastSeq?: number): string {
  const apiUrl = getApiUrl();
  let wsBase: string;
  if (!apiUrl) {
    if (typeof window !== "undefined") {
      const wsProto = window.location.protocol === "https:" ? "wss:" : "ws:";
      wsBase = `${wsProto}//${window.location.host}`;
    } else {
      wsBase = "ws://localhost:8000";
    }
  } else {
    wsBase = apiUrl.replace(/^http/, "ws");
  }
  const base = `${wsBase}/api/runs/${encodeURIComponent(runId)}/stream`;
  if (typeof lastSeq === "number" && lastSeq > 0) {
    return `${base}?last_seq=${encodeURIComponent(String(lastSeq))}`;
  }
  return base;
}

/** Get the URL for a plot image. */
export function getPlotUrl(runId: string, filename: string): string {
  return `${getApiUrl()}/api/runs/${encodeURIComponent(runId)}/plots/${encodeURIComponent(filename)}`;
}

/** List all downloadable output artifacts saved for a run. */
export async function listRunArtifacts(runId: string): Promise<RunArtifact[]> {
  const data = await fetchJson<{ run_id: string; artifacts: RunArtifact[] }>(
    `/api/runs/${encodeURIComponent(runId)}/artifacts`
  );
  return data.artifacts || [];
}

/** Fetch an inline preview (text or CSV/TSV table rows) for an artifact. */
export async function getArtifactPreview(
  runId: string,
  artifactPath: string
): Promise<ArtifactPreview> {
  const encodedPath = artifactPath
    .split("/")
    .map((seg) => encodeURIComponent(seg))
    .join("/");
  return fetchJson<ArtifactPreview>(
    `/api/runs/${encodeURIComponent(runId)}/artifacts/${encodedPath}?preview=true`
  );
}

/** Build the attachment download URL for a run artifact. */
export function getArtifactDownloadUrl(
  runId: string,
  artifactPath: string
): string {
  const encodedPath = artifactPath
    .split("/")
    .map((seg) => encodeURIComponent(seg))
    .join("/");
  return `${getApiUrl()}/api/runs/${encodeURIComponent(runId)}/artifacts/${encodedPath}`;
}

/** Get the active or completed state of a run. */
export async function getRunState(runId: string): Promise<RunStateResponse> {
  return fetchJson<RunStateResponse>(
    `/api/runs/${encodeURIComponent(runId)}/state`
  );
}
