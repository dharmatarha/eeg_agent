/**
 * Wire protocol types for communication between the Next.js frontend
 * and the FastAPI bridge server.
 */

// ---------------------------------------------------------------------------
// Server → Client events (sent over WebSocket)
// ---------------------------------------------------------------------------

export type PlanKind = "plan_ready" | "needs_clarification";

export type ServerEvent =
  | { type: "status"; phase: RunPhase; message: string; seq?: number }
  | { type: "plan_ready"; plan: string; plan_kind?: PlanKind; seq?: number }
  | { type: "hitl_required"; plan: string; plan_kind?: PlanKind; seq?: number }
  | { type: "privacy_notice"; message: string; redacted_fields?: string[]; seq?: number }
  | {
      type: "code_block";
      index: number;
      code: string;
      logs: string;
      error: boolean;
      seq?: number;
    }
  | { type: "plot"; index: number; base64: string; seq?: number }
  | {
      type: "critic_verdict";
      approved: boolean;
      feedback: string;
      attempt?: number;
      seq?: number;
    }
  | {
      type: "completed";
      thread_id: string;
      summary?: string | null;
      is_approved?: boolean | null;
      data_path?: string;
      directive?: string;
      timestamp?: string;
      artifacts?: {
        report?: string;
        pipeline?: string;
        plots?: string[];
      };
      seq?: number;
    }
  | { type: "rejected"; thread_id: string; message: string; seq?: number }
  | {
      type: "cancelled";
      thread_id: string;
      message: string;
      summary?: string | null;
      timestamp?: string;
      seq?: number;
    }
  | {
      type: "error";
      message: string;
      code?: string;
      summary?: string | null;
      timestamp?: string;
      seq?: number;
    };

// ---------------------------------------------------------------------------
// Client → Server commands (sent over WebSocket)
// ---------------------------------------------------------------------------

export type ClientCommand =
  | {
      type: "hitl_response";
      decision: "approve" | "reject";
      feedback?: string;
    }
  | { type: "cancel" };

// ---------------------------------------------------------------------------
// Run phases
// ---------------------------------------------------------------------------

export type RunPhase =
  | "ingest"
  | "planner"
  | "awaiting_hitl"
  | "queued"
  | "executor"
  | "critic"
  | "finalizing"
  | "completed"
  | "failed";

export type ArtifactCategory =
  | "table"
  | "code"
  | "report"
  | "plot"
  | "eeg_derivative"
  | "other";

export interface RunArtifact {
  path: string;
  name: string;
  size_bytes: number;
  content_type: string;
  category: ArtifactCategory;
  modified_at?: string | null;
}

export interface ArtifactPreview {
  path: string;
  name: string;
  content_type: string;
  size_bytes: number;
  truncated: boolean;
  text: string;
  columns?: string[];
  rows?: string[][];
}

// ---------------------------------------------------------------------------
// REST API types
// ---------------------------------------------------------------------------

export interface FileTreeNode {
  name: string;
  path: string;
  type: "file" | "directory";
  size?: number;
  is_bids?: boolean;
  children?: FileTreeNode[];
}

export interface BrowseResponse {
  data_dir: string;
  tree: FileTreeNode[];
}

export type ReuseMode =
  | "adapt_to_dataset"
  | "strict_replicate"
  | "followup_derivatives";

export interface MethodologySummary {
  schema_version?: number;
  paradigm?: string | null;
  preprocessing?: {
    resample_hz?: number | null;
    bandpass_hz?: Array<number | null> | null;
    fir_design?: string | null;
    notch_hz?: number[] | null;
    reference?: string | string[] | null;
    montage?: string | null;
    bad_channels_handling?: string | null;
    ica?: {
      enabled?: boolean;
      method?: string | null;
      n_components?: number | null;
    };
  };
  epoching?: {
    mode?: string | null;
    duration_sec?: number | null;
    tmin_sec?: number | null;
    tmax_sec?: number | null;
  };
  spectral?: {
    method?: string | null;
    fmin_hz?: number | null;
    fmax_hz?: number | null;
    n_fft?: number | null;
  };
  connectivity?: {
    method?: string | null;
    mode?: string | null;
    fmin_hz?: number | null;
    fmax_hz?: number | null;
    faverage?: boolean | null;
  };
  source_space?: {
    enabled?: boolean;
    template?: string | null;
    inverse_method?: string | null;
  };
  libraries?: string[];
  notes?: string | null;
}

export interface RunMemoryPreview {
  run_id: string;
  name?: string | null;
  timestamp?: string | null;
  data_path?: string | null;
  status?: string;
  is_approved?: boolean | null;
  is_template?: boolean;
  study_tag?: string | null;
  summary?: string | null;
  directive?: string | null;
  reuse_mode?: ReuseMode;
  reference_run_id?: string | null;
  reference_run_ids?: string[];
  methodology?: MethodologySummary | null;
  artifacts?: {
    report?: string | null;
    pipeline_script?: string | null;
    plots?: string[];
  } | null;
}

export interface RunSummary {
  run_id: string;
  timestamp: string;
  directive: string;
  status: string;
  is_approved: boolean | null;
  data_path?: string;
  name?: string | null;
  summary?: string | null;
  reference_run_id?: string | null;
  reference_run_ids?: string[];
  is_template?: boolean;
  study_tag?: string | null;
}

export interface CreateRunRequest {
  data_path: string;
  directive: string;
  reference_run_id?: string;
  reference_run_ids?: string[];
  name?: string;
  reuse_mode?: ReuseMode;
  study_tag?: string;
}

export interface CreateRunResponse {
  run_id: string;
  data_path: string;
  container_data_path: string;
  is_bids: boolean;
  name?: string | null;
  study_tag?: string | null;
  reuse_mode?: ReuseMode;
  reference_run_id?: string | null;
  reference_run_ids?: string[];
}

// ---------------------------------------------------------------------------
// Internal UI message types (our "external store" format)
// ---------------------------------------------------------------------------

export interface EegMessage {
  id: string;
  role: "user" | "assistant";
  type: ServerEvent["type"] | "user_submission";
  content: string;
  metadata?: Record<string, unknown>;
  timestamp: Date;
}
