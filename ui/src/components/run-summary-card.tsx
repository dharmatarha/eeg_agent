"use client";

/**
 * RunSummaryCard — Displays the concise auto-generated summary and key metadata
 * as the landing view for past completed/failed runs.
 */

import { useState } from "react";
import Link from "next/link";
import {
  Sparkles,
  FileText,
  Image as ImageIcon,
  Terminal,
  GitBranch,
  RefreshCw,
  Pin,
  FolderOpen,
  Download,
  Zap,
} from "lucide-react";
import {
  getArtifactDownloadUrl,
  regenerateRunSummary,
  updateRunMetadata,
} from "@/lib/api";
import type { ReuseMode } from "@/lib/types";

interface RunSummaryCardProps {
  runId: string;
  runName: string | null;
  summary: string | null;
  phase: "completed" | "failed";
  dataPath: string | null;
  directive?: string;
  isApproved: boolean | null;
  timestamp: string | null;
  codeCount: number;
  plotCount: number;
  isTemplate?: boolean;
  referenceRunId?: string | null;
  referenceRunIds?: string[];
  referenceRunName?: string | null;
  referenceRunNames?: Record<string, string>;
  reuseMode?: ReuseMode;
  onSummaryUpdated: (summary: string) => void;
  onTemplateUpdated?: (isTemplate: boolean) => void;
  onSelectTab: (tab: "summary" | "chat" | "code" | "plots" | "files" | "report") => void;
}

export function RunSummaryCard({
  runId,
  runName,
  summary,
  phase,
  dataPath,
  directive,
  isApproved,
  timestamp,
  codeCount,
  plotCount,
  isTemplate = false,
  referenceRunId = null,
  referenceRunIds = [],
  referenceRunName = null,
  referenceRunNames = {},
  reuseMode = "adapt_to_dataset",
  onSummaryUpdated,
  onTemplateUpdated,
  onSelectTab,
}: RunSummaryCardProps) {
  const [regenerating, setRegenerating] = useState(false);
  const [togglingTemplate, setTogglingTemplate] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleToggleTemplate = async () => {
    setTogglingTemplate(true);
    setError(null);
    try {
      const res = await updateRunMetadata(runId, { is_template: !isTemplate });
      onTemplateUpdated?.(res.is_template);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to update template status");
    } finally {
      setTogglingTemplate(false);
    }
  };

  const handleRegenerate = async () => {
    setRegenerating(true);
    setError(null);
    try {
      const res = await regenerateRunSummary(runId);
      onSummaryUpdated(res.summary);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to regenerate summary");
    } finally {
      setRegenerating(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="rounded-xl border border-white/10 bg-slate-900/60 backdrop-blur overflow-hidden shadow-xl">
        <div className="px-6 py-4 bg-gradient-to-r from-indigo-600/20 via-purple-600/15 to-cyan-600/15 border-b border-white/10 flex items-center justify-between gap-4">
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <Sparkles className="w-4 h-4 text-indigo-400 shrink-0" />
              <h2 className="text-base font-semibold text-slate-100 truncate">
                {runName || runId}
              </h2>
              {phase === "completed" ? (
                <span
                  title={
                    isApproved
                      ? "Automated VLM & static EEG linter verification — always review methods, code, and outputs before publication."
                      : "Automated QA flagged issues that warrant researcher review."
                  }
                  className={`text-[11px] font-medium px-2 py-0.5 rounded-full border ${
                    isApproved
                      ? "bg-emerald-500/15 text-emerald-300 border-emerald-500/30"
                      : "bg-amber-500/15 text-amber-300 border-amber-500/30"
                  }`}
                >
                  {isApproved ? "Automated QA Passed" : "Completed (Needs Review)"}
                </span>
              ) : (
                <span className="text-[11px] font-medium px-2 py-0.5 rounded-full border bg-red-500/15 text-red-300 border-red-500/30">
                  Failed / Interrupted
                </span>
              )}
            </div>
            {runName && (
              <p className="text-xs font-mono text-slate-400 mt-1">{runId}</p>
            )}
          </div>

          {phase === "completed" && (
            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={handleToggleTemplate}
                disabled={togglingTemplate}
                className={`flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-lg border transition-colors disabled:opacity-50 cursor-pointer ${
                  isTemplate
                    ? "bg-amber-500/20 text-amber-200 border-amber-500/40 hover:bg-amber-500/30"
                    : "bg-white/5 hover:bg-white/10 text-slate-300 border-white/10"
                }`}
              >
                <Pin className="w-3.5 h-3.5" />
                {isTemplate ? "Pinned Template" : "Pin as Template"}
              </button>
              <button
                type="button"
                onClick={handleRegenerate}
                disabled={regenerating}
                className="flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-lg bg-white/5 hover:bg-white/10 text-slate-300 border border-white/10 transition-colors disabled:opacity-50 cursor-pointer shrink-0"
              >
                <RefreshCw
                  className={`w-3.5 h-3.5 ${regenerating ? "animate-spin" : ""}`}
                />
                {regenerating ? "Generating..." : "Regenerate Summary"}
              </button>
            </div>
          )}
        </div>

        <div className="p-6 space-y-5">
          <div>
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">
              Run Summary
            </h3>
            <p className="text-sm text-slate-200 leading-relaxed bg-slate-950/50 border border-white/5 rounded-lg p-4">
              {summary || "No summary recorded for this run."}
            </p>
            {error && (
              <p className="text-xs text-red-400 mt-2">{error}</p>
            )}
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
            <div className="rounded-lg border border-white/5 bg-slate-950/40 p-3">
              <div className="text-slate-500 mb-1">Dataset</div>
              <div className="font-mono text-slate-300 truncate" title={dataPath || undefined}>
                {dataPath || "N/A"}
              </div>
            </div>
            <div className="rounded-lg border border-white/5 bg-slate-950/40 p-3">
              <div className="text-slate-500 mb-1">Timestamp</div>
              <div className="text-slate-300">
                {timestamp ? new Date(timestamp).toLocaleString() : "N/A"}
              </div>
            </div>
            <div className="rounded-lg border border-white/5 bg-slate-950/40 p-3">
              <div className="text-slate-500 mb-1">Artifacts</div>
              <div className="text-slate-300">
                {codeCount} code block(s) • {plotCount} plot(s)
              </div>
            </div>
          </div>

          {(referenceRunIds.length > 0 || referenceRunId) && (() => {
            const orderedRefs = referenceRunIds.length > 0
              ? referenceRunIds
              : referenceRunId
                ? [referenceRunId]
                : [];
            return (
              <div className="rounded-lg border border-indigo-500/20 bg-indigo-500/10 px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs">
                <div className="flex flex-wrap items-center gap-1.5 min-w-0">
                  <GitBranch className="w-3.5 h-3.5 text-indigo-300 shrink-0" />
                  <span className="text-slate-400">Derived from:</span>
                  {orderedRefs.map((refId, idx) => {
                    const label =
                      referenceRunNames[refId] ||
                      (refId === referenceRunId ? referenceRunName : null) ||
                      refId;
                    return (
                      <span key={refId} className="inline-flex items-center gap-1 min-w-0">
                        <Link
                          href={`/run/${encodeURIComponent(refId)}`}
                          className="font-medium text-indigo-300 hover:text-indigo-200 underline underline-offset-2 truncate max-w-[220px]"
                        >
                          {label}
                        </Link>
                        {idx < orderedRefs.length - 1 && (
                          <span className="text-slate-500">,</span>
                        )}
                      </span>
                    );
                  })}
                </div>
                <span className="text-[10px] font-mono uppercase tracking-wider px-2 py-0.5 rounded bg-indigo-500/20 text-indigo-200 border border-indigo-500/30">
                  {reuseMode === "strict_replicate"
                    ? "Strict Replication"
                    : reuseMode === "followup_derivatives"
                      ? "Follow-Up Derivatives"
                      : "Adapted"}
                </span>
              </div>
            );
          })()}

          {directive && (
            <div>
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-1.5">
                Original Directive
              </h3>
              <p className="text-xs text-slate-300 bg-slate-950/30 border border-white/5 rounded-lg p-3 whitespace-pre-wrap">
                {directive}
              </p>
            </div>
          )}

          <div className="pt-2 border-t border-white/5 flex flex-wrap items-center gap-2.5">
            {phase === "completed" && (
              <button
                type="button"
                onClick={() => onSelectTab("report")}
                className="flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-medium bg-cyan-500/15 text-cyan-300 border border-cyan-500/25 hover:bg-cyan-500/25 transition-colors cursor-pointer"
              >
                <FileText className="w-3.5 h-3.5" />
                View Full Report
              </button>
            )}
            <button
              type="button"
              onClick={() => onSelectTab("plots")}
              className="flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-medium bg-emerald-500/10 text-emerald-300 border border-emerald-500/20 hover:bg-emerald-500/20 transition-colors cursor-pointer"
            >
              <ImageIcon className="w-3.5 h-3.5" />
              View Plots ({plotCount})
            </button>
            <button
              type="button"
              onClick={() => onSelectTab("code")}
              className="flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-medium bg-purple-500/10 text-purple-300 border border-purple-500/20 hover:bg-purple-500/20 transition-colors cursor-pointer"
            >
              <Terminal className="w-3.5 h-3.5" />
              View Code ({codeCount})
            </button>
            <button
              type="button"
              onClick={() => onSelectTab("files")}
              className="flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-medium bg-sky-500/10 text-sky-300 border border-sky-500/20 hover:bg-sky-500/20 transition-colors cursor-pointer"
            >
              <FolderOpen className="w-3.5 h-3.5" />
              View All Files
            </button>
            {codeCount > 0 && (
              <>
                <a
                  href={getArtifactDownloadUrl(runId, "analysis_pipeline.py")}
                  download="analysis_pipeline.py"
                  className="flex items-center gap-1.5 px-3 py-2 rounded-lg text-xs font-medium bg-white/5 hover:bg-white/10 text-slate-300 border border-white/10 transition-colors"
                >
                  <Download className="w-3.5 h-3.5" />
                  .py
                </a>
                <a
                  href={getArtifactDownloadUrl(runId, "analysis_notebook.ipynb")}
                  download="analysis_notebook.ipynb"
                  className="flex items-center gap-1.5 px-3 py-2 rounded-lg text-xs font-medium bg-white/5 hover:bg-white/10 text-slate-300 border border-white/10 transition-colors"
                >
                  <Download className="w-3.5 h-3.5" />
                  .ipynb
                </a>
              </>
            )}
            {phase === "completed" && (
              <div className="ml-auto flex flex-wrap items-center gap-2">
                <Link
                  href={`/?ref=${encodeURIComponent(runId)}&mode=followup_derivatives`}
                  className="flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-medium bg-amber-500/15 text-amber-200 border border-amber-500/30 hover:bg-amber-500/25 transition-colors"
                >
                  <Zap className="w-3.5 h-3.5" />
                  Follow-Up / Refine
                </Link>
                <Link
                  href={`/?ref=${encodeURIComponent(runId)}`}
                  className="flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-medium bg-indigo-500/15 text-indigo-300 border border-indigo-500/25 hover:bg-indigo-500/25 transition-colors"
                >
                  <GitBranch className="w-3.5 h-3.5" />
                  Use as Reference Run
                </Link>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
