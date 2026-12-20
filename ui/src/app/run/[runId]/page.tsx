"use client";

/**
 * Session page — drives a single analysis run.
 *
 * Connects to the WebSocket stream on mount, renders the assistant-ui
 * Thread with domain-specific components, and shows run status.
 */

import { useEffect, useCallback, useState } from "react";
import { useParams, useRouter } from "next/navigation";
import Link from "next/link";
import { EegRuntimeProvider, useEegSession } from "@/providers/eeg-runtime";
import { EegThread } from "@/components/eeg-thread";
import { RunHistory } from "@/components/run-history";
import { ReportViewer } from "@/components/report-viewer";
import { RunSummaryCard } from "@/components/run-summary-card";
import { ArtifactsPanel } from "@/components/artifacts-panel";
import {
  deleteRun,
  getArtifactDownloadUrl,
  getAuthConfig,
  renameRun,
} from "@/lib/api";
import { CodeTrace } from "@/components/code-trace";
import { PlotGallery } from "@/components/plot-gallery";
import {
  MessageSquare,
  Terminal,
  Image as ImageIcon,
  FileText,
  FolderOpen,
  Download,
  Lock,
  Sparkles,
  Pencil,
  Check,
  X,
  Trash2,
  ShieldAlert,
} from "lucide-react";

// Phase badge styling
const phaseBadge: Record<string, { label: string; color: string }> = {
  ingest: {
    label: "Ingesting Metadata",
    color: "bg-indigo-500/20 text-indigo-400 animate-pulse",
  },
  planner: { label: "Planning", color: "bg-blue-500/20 text-blue-400" },
  awaiting_hitl: {
    label: "Awaiting Review",
    color: "bg-amber-500/20 text-amber-400 animate-pulse",
  },
  queued: {
    label: "Queued",
    color: "bg-amber-500/15 text-amber-300 animate-pulse",
  },
  executor: { label: "Executing", color: "bg-purple-500/20 text-purple-400" },
  critic: { label: "Reviewing", color: "bg-cyan-500/20 text-cyan-400" },
  finalizing: {
    label: "Finalizing",
    color: "bg-teal-500/20 text-teal-400 animate-pulse",
  },
  completed: {
    label: "Completed",
    color: "bg-emerald-500/20 text-emerald-400",
  },
  failed: { label: "Failed", color: "bg-red-500/20 text-red-400" },
};

function SessionContent() {
  const params = useParams();
  const router = useRouter();
  const routeRunId = params.runId as string;
  const {
    runId: sessionRunId,
    connect,
    phase,
    planRejected,
    cancel,
    codeBlocks,
    plots,
    messages,
    runName,
    runSummary,
    runDataPath,
    runApproved,
    runTimestamp,
    isTemplate,
    referenceRunId,
    referenceRunIds,
    referenceRunName,
    referenceRunNames,
    reuseMode,
    privacyNotice,
    dismissPrivacyNotice,
    setRunName,
    setRunSummary,
    setIsTemplate,
  } = useEegSession();
  const effectiveRunId = sessionRunId || routeRunId;
  const [activeTab, setActiveTab] = useState<
    "summary" | "chat" | "code" | "plots" | "files" | "report"
  >("chat");
  const [sidebarRefreshKey, setSidebarRefreshKey] = useState(0);
  const [isEditingName, setIsEditingName] = useState(false);
  const [draftName, setDraftName] = useState("");
  const [nameError, setNameError] = useState<string | null>(null);
  const [showDeleteConfirm, setShowDeleteConfirm] = useState(false);
  const [requiresAdminKey, setRequiresAdminKey] = useState(false);
  const [adminKey, setAdminKey] = useState("");
  const [deleteError, setDeleteError] = useState<string | null>(null);

  const lastStatusMessage = [...messages]
    .reverse()
    .find((m) => m.type === "status" && (!m.metadata?.phase || m.metadata.phase === phase));
  const firstDirective = messages.find((m) => m.type === "user_submission")?.content;

  // Connect on mount
  useEffect(() => {
    if (routeRunId) {
      connect(routeRunId);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [routeRunId]);

  useEffect(() => {
    getAuthConfig()
      .then((cfg) => setRequiresAdminKey(cfg.delete_requires_admin_key))
      .catch(() => {});
  }, []);

  // Refresh sidebar on phase transitions or when summary arrives
  /* eslint-disable react-hooks/set-state-in-effect */
  useEffect(() => {
    if (phase || runSummary) {
      setSidebarRefreshKey((k) => k + 1);
    }
  }, [phase, runSummary]);

  // Auto-switch tabs based on phase transitions
  useEffect(() => {
    if (phase === "completed" || (phase === "failed" && !planRejected)) {
      setActiveTab("summary");
    } else if (phase === "failed" && planRejected) {
      setActiveTab("chat");
    } else if (phase === "executor") {
      setActiveTab("code");
    } else if (phase === "critic") {
      setActiveTab("plots");
    } else if (phase === "awaiting_hitl" || phase === "planner" || phase === "ingest") {
      setActiveTab("chat");
    }
  }, [phase, planRejected]);
  /* eslint-enable react-hooks/set-state-in-effect */

  const handleCancel = useCallback(() => {
    cancel();
  }, [cancel]);

  const handleSaveName = async () => {
    setNameError(null);
    try {
      const res = await renameRun(effectiveRunId, draftName.trim() || null);
      setRunName(res.name);
      setIsEditingName(false);
      setSidebarRefreshKey((k) => k + 1);
    } catch (e) {
      setNameError(e instanceof Error ? e.message : "Failed to rename run");
    }
  };

  const handleDelete = async () => {
    setDeleteError(null);
    try {
      await deleteRun(effectiveRunId, adminKey || undefined);
      setShowDeleteConfirm(false);
      router.push("/");
    } catch (e) {
      setDeleteError(e instanceof Error ? e.message : "Failed to delete run");
    }
  };

  const badge = phase ? phaseBadge[phase] : null;
  const isFinished = phase === "completed" || phase === "failed";

  return (
    <div className="min-h-screen flex">
      {/* Sidebar */}
      <aside className="w-64 border-r border-white/5 bg-slate-900/50 flex flex-col">
        <div className="p-4 border-b border-white/5">
          <Link
            href="/"
            className="text-sm text-indigo-400 hover:text-indigo-300 transition-colors flex items-center gap-1"
          >
            ← New Analysis
          </Link>
        </div>
        <div className="flex-1 overflow-y-auto">
          <RunHistory refreshKey={sidebarRefreshKey} />
        </div>
      </aside>

      {/* Main content */}
      <div className="flex-1 flex flex-col h-screen overflow-hidden bg-slate-950">
        {/* Header */}
        <header className="border-b border-white/5 bg-slate-900/30 px-6 py-3 flex items-center gap-4 shrink-0">
          <div className="flex items-center gap-3 flex-1 min-w-0">
            {isEditingName ? (
              <div className="flex items-center gap-2 min-w-0">
                <input
                  type="text"
                  value={draftName}
                  onChange={(e) => setDraftName(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") handleSaveName();
                    if (e.key === "Escape") setIsEditingName(false);
                  }}
                  placeholder="Enter run name..."
                  autoFocus
                  className="bg-slate-800 border border-indigo-500/40 rounded px-2.5 py-1 text-xs text-slate-100 outline-none w-56"
                />
                <button
                  type="button"
                  onClick={handleSaveName}
                  className="p-1 rounded bg-indigo-500/20 text-indigo-300 hover:bg-indigo-500/30 cursor-pointer"
                  aria-label="Save run name"
                >
                  <Check className="w-3.5 h-3.5" />
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setIsEditingName(false);
                    setNameError(null);
                  }}
                  className="p-1 rounded bg-white/5 text-slate-400 hover:bg-white/10 cursor-pointer"
                  aria-label="Cancel rename"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
                {nameError && (
                  <span className="text-xs text-red-400">{nameError}</span>
                )}
              </div>
            ) : (
              <div className="flex items-center gap-2 min-w-0">
                <h1 className="text-sm font-semibold text-slate-200 truncate">
                  <span className="text-slate-500">Run:</span>{" "}
                  {runName ? (
                    <>
                      <span className="text-indigo-300">{runName}</span>{" "}
                      <code className="font-mono text-xs text-slate-500">
                        ({effectiveRunId})
                      </code>
                    </>
                  ) : (
                    <code className="font-mono text-indigo-400">{effectiveRunId}</code>
                  )}
                </h1>
                <button
                  type="button"
                  onClick={() => {
                    setDraftName(runName || "");
                    setNameError(null);
                    setIsEditingName(true);
                  }}
                  title="Rename run"
                  aria-label="Rename run"
                  className="p-1 rounded text-slate-500 hover:text-indigo-300 hover:bg-white/5 transition-colors cursor-pointer"
                >
                  <Pencil className="w-3.5 h-3.5" />
                </button>
              </div>
            )}
            {badge && (
              <span
                className={`text-xs font-medium px-2.5 py-1 rounded-full shrink-0 ${badge.color}`}
              >
                {badge.label}
              </span>
            )}
          </div>
          {!isFinished ? (
            <button
              onClick={handleCancel}
              className="text-xs px-3 py-1.5 rounded-lg bg-red-600/20 text-red-400 hover:bg-red-600/30 border border-red-500/30 transition-all font-medium cursor-pointer"
            >
              Cancel
            </button>
          ) : (
            <button
              type="button"
              onClick={() => {
                setDeleteError(null);
                setShowDeleteConfirm(true);
              }}
              className="flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-lg bg-red-600/10 text-red-400 hover:bg-red-600/20 border border-red-500/20 transition-all font-medium cursor-pointer"
            >
              <Trash2 className="w-3.5 h-3.5" />
              Delete
            </button>
          )}
        </header>

        {showDeleteConfirm && (
          <div className="border-b border-red-500/20 bg-red-950/30 px-6 py-3 flex flex-wrap items-center justify-between gap-3 text-xs">
            <span className="text-red-200">
              Permanently delete <strong>{runName || effectiveRunId}</strong> and all its artifacts?
            </span>
            <div className="flex items-center gap-2">
              {requiresAdminKey && (
                <input
                  type="password"
                  value={adminKey}
                  onChange={(e) => setAdminKey(e.target.value)}
                  placeholder="Admin API key"
                  className="bg-slate-900 border border-red-500/30 rounded px-2.5 py-1 text-xs text-slate-200 outline-none"
                />
              )}
              {deleteError && (
                <span className="text-red-400">{deleteError}</span>
              )}
              <button
                type="button"
                onClick={() => setShowDeleteConfirm(false)}
                className="px-2.5 py-1 rounded bg-white/5 hover:bg-white/10 text-slate-300 cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={handleDelete}
                className="px-3 py-1 rounded bg-red-600 hover:bg-red-500 text-white font-medium cursor-pointer"
              >
                Confirm Delete
              </button>
            </div>
          </div>
        )}

        {privacyNotice && (
          <div className="border-b border-amber-500/25 bg-amber-950/35 px-6 py-2.5 flex items-start justify-between gap-3 text-xs text-amber-200">
            <div className="flex items-start gap-2 min-w-0">
              <ShieldAlert className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
              <span>{privacyNotice}</span>
            </div>
            <button
              type="button"
              onClick={dismissPrivacyNotice}
              aria-label="Dismiss privacy notice"
              className="p-0.5 rounded hover:bg-white/10 text-amber-300 shrink-0 cursor-pointer"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        )}

        {/* Tab Navigation */}
        <div className="border-b border-white/5 bg-slate-900/10 px-4 lg:px-6 py-2 flex items-center gap-2 shrink-0">
          <nav className="flex space-x-1 overflow-x-auto" aria-label="Tabs">
            {/* Summary Tab (shown for finished past runs) */}
            {isFinished && (
              <button
                onClick={() => setActiveTab("summary")}
                className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold uppercase tracking-wider transition-all duration-200 border whitespace-nowrap focus:outline-none focus-visible:ring-1 focus-visible:ring-indigo-400/50 cursor-pointer ${
                  activeTab === "summary"
                    ? "bg-indigo-500/15 text-indigo-300 border-indigo-500/30 shadow-[0_0_12px_rgba(99,102,241,0.15)]"
                    : "text-slate-400 hover:text-slate-200 hover:bg-slate-800/40 border-transparent"
                }`}
              >
                <Sparkles className="w-4 h-4" />
                Summary
              </button>
            )}

            {/* Chat Tab */}
            <button
              onClick={() => setActiveTab("chat")}
              className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold uppercase tracking-wider transition-all duration-200 border whitespace-nowrap focus:outline-none focus-visible:ring-1 focus-visible:ring-indigo-400/50 cursor-pointer ${
                activeTab === "chat"
                  ? "bg-indigo-500/10 text-indigo-400 border-indigo-500/20 shadow-[0_0_12px_rgba(99,102,241,0.15)]"
                  : "text-slate-400 hover:text-slate-200 hover:bg-slate-800/40 border-transparent"
              }`}
            >
              <MessageSquare className="w-4 h-4" />
              Chat & Planning
              {phase === "awaiting_hitl" && (
                <span className="w-1.5 h-1.5 rounded-full bg-amber-500 animate-pulse" />
              )}
            </button>

            {/* Code Execution Tab */}
            <button
              onClick={() => setActiveTab("code")}
              className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold uppercase tracking-wider transition-all duration-200 border whitespace-nowrap focus:outline-none focus-visible:ring-1 focus-visible:ring-indigo-400/50 cursor-pointer ${
                activeTab === "code"
                  ? "bg-purple-500/10 text-purple-400 border-purple-500/20 shadow-[0_0_12px_rgba(168,85,247,0.15)]"
                  : "text-slate-400 hover:text-slate-200 hover:bg-slate-800/40 border-transparent"
              }`}
            >
              <Terminal className="w-4 h-4" />
              Code Execution
              {codeBlocks.length > 0 && (
                <span className={`text-[10px] px-1.5 py-0.5 rounded font-mono font-bold leading-none ${
                  codeBlocks.some(b => b.metadata?.error)
                    ? !isFinished
                      ? "bg-red-500/20 text-red-400 border border-red-500/30 animate-pulse"
                      : phase === "completed"
                        ? "bg-amber-500/20 text-amber-300 border border-amber-500/30"
                        : "bg-red-500/20 text-red-400 border border-red-500/30"
                    : "bg-purple-500/20 text-purple-400 border border-purple-500/10"
                }`}>
                  {codeBlocks.length}
                </span>
              )}
            </button>

            {/* Generated Plots Tab */}
            <button
              onClick={() => setActiveTab("plots")}
              className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold uppercase tracking-wider transition-all duration-200 border whitespace-nowrap focus:outline-none focus-visible:ring-1 focus-visible:ring-indigo-400/50 cursor-pointer ${
                activeTab === "plots"
                  ? "bg-emerald-500/10 text-emerald-400 border-emerald-500/20 shadow-[0_0_12px_rgba(16,185,129,0.15)]"
                  : "text-slate-400 hover:text-slate-200 hover:bg-slate-800/40 border-transparent"
              }`}
            >
              <ImageIcon className="w-4 h-4" />
              Generated Plots
              {plots.length > 0 && (
                <span className="text-[10px] bg-emerald-500/20 text-emerald-400 border border-emerald-500/10 px-1.5 py-0.5 rounded font-mono font-bold leading-none">
                  {plots.length}
                </span>
              )}
            </button>

            {/* Files Tab */}
            <button
              onClick={() => setActiveTab("files")}
              className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold uppercase tracking-wider transition-all duration-200 border whitespace-nowrap focus:outline-none focus-visible:ring-1 focus-visible:ring-indigo-400/50 cursor-pointer ${
                activeTab === "files"
                  ? "bg-sky-500/10 text-sky-400 border-sky-500/20 shadow-[0_0_12px_rgba(14,165,233,0.15)]"
                  : "text-slate-400 hover:text-slate-200 hover:bg-slate-800/40 border-transparent"
              }`}
            >
              <FolderOpen className="w-4 h-4" />
              Files
            </button>

            {/* Final Report Tab */}
            <button
              onClick={() => {
                if (phase === "completed") {
                  setActiveTab("report");
                }
              }}
              disabled={phase !== "completed"}
              className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold uppercase tracking-wider transition-all duration-200 border whitespace-nowrap focus:outline-none focus-visible:ring-1 focus-visible:ring-indigo-400/50 ${
                phase !== "completed"
                  ? "text-slate-600 cursor-not-allowed border-transparent opacity-50"
                  : activeTab === "report"
                    ? "bg-cyan-500/10 text-cyan-400 border-cyan-500/20 shadow-[0_0_12px_rgba(6,182,212,0.15)] cursor-pointer"
                    : "text-slate-400 hover:text-slate-200 hover:bg-slate-800/40 border-transparent cursor-pointer"
              }`}
              title={phase !== "completed" ? "Available when the analysis finishes" : undefined}
            >
              {phase !== "completed" ? (
                <Lock className="w-4 h-4 text-slate-600" />
              ) : (
                <FileText className="w-4 h-4" />
              )}
              Final Report
            </button>
          </nav>
        </div>

        {/* Tab Content */}
        <div className="flex-1 overflow-hidden relative">
          {activeTab === "summary" && isFinished && (
            <div className="h-full overflow-y-auto p-6 max-w-4xl mx-auto">
              <RunSummaryCard
                runId={effectiveRunId}
                runName={runName}
                summary={runSummary}
                phase={phase === "failed" ? "failed" : "completed"}
                dataPath={runDataPath}
                directive={firstDirective}
                isApproved={runApproved}
                timestamp={runTimestamp}
                codeCount={codeBlocks.filter((b) => !b.metadata?.error).length}
                plotCount={plots.length}
                isTemplate={isTemplate}
                referenceRunId={referenceRunId}
                referenceRunIds={referenceRunIds}
                referenceRunName={referenceRunName}
                referenceRunNames={referenceRunNames}
                reuseMode={reuseMode}
                onSummaryUpdated={(newSummary) => setRunSummary(newSummary)}
                onTemplateUpdated={(nextTpl) => {
                  setIsTemplate(nextTpl);
                  setSidebarRefreshKey((k) => k + 1);
                }}
                onSelectTab={setActiveTab}
              />
            </div>
          )}

          {activeTab === "chat" && (
            <div className="h-full flex flex-col max-w-4xl mx-auto px-4 py-6">
              <div className="flex-1 overflow-hidden rounded-xl border border-white/5 bg-slate-900/20 backdrop-blur-sm shadow-xl flex flex-col">
                <EegThread />
              </div>
            </div>
          )}

          {activeTab === "code" && (
            <div className="h-full overflow-y-auto p-6 space-y-4 max-w-5xl mx-auto">
              {codeBlocks.length > 0 && isFinished && (
                <div className="flex flex-wrap items-center justify-end gap-2">
                  <a
                    href={getArtifactDownloadUrl(effectiveRunId, "analysis_pipeline.py")}
                    download="analysis_pipeline.py"
                    className="flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-lg bg-white/5 hover:bg-white/10 text-slate-200 border border-white/10 transition-colors"
                  >
                    <Download className="w-3.5 h-3.5" />
                    Download .py
                  </a>
                  <a
                    href={getArtifactDownloadUrl(effectiveRunId, "analysis_notebook.ipynb")}
                    download="analysis_notebook.ipynb"
                    className="flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-lg bg-white/5 hover:bg-white/10 text-slate-200 border border-white/10 transition-colors"
                  >
                    <Download className="w-3.5 h-3.5" />
                    Download .ipynb
                  </a>
                </div>
              )}
              {codeBlocks.length === 0 ? (
                <div className="flex flex-col items-center justify-center h-64 text-slate-500 text-sm space-y-3">
                  <div
                    className={`h-8 w-8 rounded-full border border-dashed border-slate-600 flex items-center justify-center ${
                      isFinished ? "" : "animate-pulse"
                    }`}
                  >
                    <Terminal className="w-4 h-4 text-slate-500" />
                  </div>
                  <p>
                    {isFinished
                      ? "No code was executed for this run."
                      : "Waiting for code execution to start..."}
                  </p>
                </div>
              ) : (
                codeBlocks.map((block) => (
                  <CodeTrace
                    key={block.id}
                    code={block.metadata?.code as string}
                    logs={block.metadata?.logs as string}
                    error={block.metadata?.error as boolean}
                    index={block.metadata?.index as number}
                  />
                ))
              )}

              {phase === "executor" && lastStatusMessage && (
                <div className="flex items-center gap-3 p-4 rounded-xl border border-purple-500/20 bg-purple-500/5 text-purple-300 font-mono text-xs animate-pulse">
                  <div className="w-2 h-2 rounded-full bg-purple-500 animate-ping shrink-0" />
                  <span>{lastStatusMessage.content}</span>
                </div>
              )}
            </div>
          )}

          {activeTab === "plots" && (
            <div className="h-full overflow-y-auto p-6 max-w-7xl mx-auto">
              {plots.length === 0 ? (
                <div className="flex flex-col items-center justify-center h-64 text-slate-500 text-sm space-y-3">
                  <span className="text-3xl">📊</span>
                  <p>
                    {isFinished
                      ? "No plots were generated for this run."
                      : "No plots generated yet..."}
                  </p>
                </div>
              ) : (
                <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
                  {plots.map((plot) => (
                    <PlotGallery
                      key={plot.id}
                      base64={plot.metadata?.base64 as string}
                      index={plot.metadata?.index as number}
                    />
                  ))}
                </div>
              )}

              {phase === "critic" && lastStatusMessage && (
                <div className="mt-6 flex items-center gap-3 p-4 rounded-xl border border-cyan-500/20 bg-cyan-500/5 text-cyan-300 font-mono text-xs animate-pulse">
                  <div className="w-2 h-2 rounded-full bg-cyan-500 animate-ping shrink-0" />
                  <span>{lastStatusMessage.content}</span>
                </div>
              )}
            </div>
          )}

          {activeTab === "files" && (
            <div className="h-full overflow-y-auto p-6 max-w-5xl mx-auto">
              <ArtifactsPanel key={effectiveRunId} runId={effectiveRunId} />
            </div>
          )}

          {activeTab === "report" && (
            <div className="h-full overflow-y-auto p-6 max-w-4xl mx-auto">
              <ReportViewer key={effectiveRunId} runId={effectiveRunId} />
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

export default function RunPage() {
  return (
    <EegRuntimeProvider>
      <SessionContent />
    </EegRuntimeProvider>
  );
}
