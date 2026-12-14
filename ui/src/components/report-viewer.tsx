"use client";

/**
 * ReportViewer — Renders the primary final report separately from the
 * detailed audit & provenance appendix (collapsed by default).
 */

import { useEffect, useMemo, useState } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import { ChevronDown, ChevronRight, Download, FileCheck2, ShieldAlert } from "lucide-react";
import { getPlotUrl, getRunReport, type RunReportResponse } from "@/lib/api";

interface ReportViewerProps {
  runId: string;
}

export function ReportViewer({ runId }: ReportViewerProps) {
  const [reportData, setReportData] = useState<RunReportResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [auditExpanded, setAuditExpanded] = useState(false);

  useEffect(() => {
    let cancelled = false;
    getRunReport(runId)
      .then((data) => {
        if (cancelled) return;
        setError(null);
        setReportData(data);
      })
      .catch((e) => {
        if (cancelled) return;
        setError(e instanceof Error ? e.message : String(e));
      })
      .finally(() => {
        if (!cancelled) {
          setLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [runId]);

  const markdownComponents = useMemo<Components>(
    () => ({
      img: ({ src, alt, ...props }) => {
        const srcStr = typeof src === "string" ? src : "";
        const resolvedSrc =
          srcStr &&
          !srcStr.startsWith("http://") &&
          !srcStr.startsWith("https://") &&
          !srcStr.startsWith("data:") &&
          !srcStr.startsWith("/")
            ? getPlotUrl(runId, srcStr)
            : srcStr;
        return (
          // eslint-disable-next-line @next/next/no-img-element
          <img
            src={resolvedSrc}
            alt={alt || "Generated plot"}
            className="rounded-lg border border-white/10 max-w-full h-auto my-4"
            {...props}
          />
        );
      },
    }),
    [runId]
  );

  const handleDownload = () => {
    if (!reportData?.report) return;
    const blob = new Blob([reportData.report], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${runId}_final_report.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  if (loading) {
    return (
      <div className="flex items-center justify-center py-12">
        <div className="animate-spin rounded-full h-8 w-8 border-2 border-indigo-400 border-t-transparent" />
      </div>
    );
  }

  if (error) {
    return (
      <div className="bg-red-500/10 border border-red-500/30 rounded-lg px-4 py-3 text-sm text-red-400">
        Failed to load report: {error}
      </div>
    );
  }

  const primaryReport = reportData?.primary_report || "";
  const auditDetails = reportData?.audit_details || "";

  return (
    <div className="space-y-6">
      {/* Primary Final Report */}
      <div className="rounded-xl border border-white/10 bg-slate-800/60 backdrop-blur overflow-hidden shadow-xl">
        <div className="px-5 py-3 bg-gradient-to-r from-indigo-600/20 to-purple-600/20 border-b border-white/10 flex items-center justify-between gap-3">
          <h3 className="text-sm font-semibold text-indigo-300 flex items-center gap-2">
            <FileCheck2 className="w-4 h-4" />
            Final Report
          </h3>
          <button
            type="button"
            onClick={handleDownload}
            className="flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-lg bg-white/5 hover:bg-white/10 text-slate-300 border border-white/10 transition-colors cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" />
            Download .md
          </button>
        </div>
        <div className="px-6 py-5 prose prose-invert prose-sm prose-slate max-w-none">
          <ReactMarkdown
            remarkPlugins={[remarkGfm, remarkMath]}
            rehypePlugins={[rehypeKatex]}
            components={markdownComponents}
          >
            {primaryReport}
          </ReactMarkdown>
        </div>
      </div>

      {/* Detailed Audit & Provenance Appendix (collapsed by default) */}
      {auditDetails && (
        <div className="rounded-xl border border-white/10 bg-slate-900/60 backdrop-blur overflow-hidden">
          <button
            type="button"
            onClick={() => setAuditExpanded((prev) => !prev)}
            aria-expanded={auditExpanded}
            className="w-full px-5 py-3.5 flex items-center justify-between gap-3 text-left hover:bg-white/5 transition-colors cursor-pointer"
          >
            <div className="min-w-0">
              <div className="text-sm font-semibold text-slate-300 flex items-center gap-2">
                <ShieldAlert className="w-4 h-4 text-slate-400 shrink-0" />
                Detailed Audit &amp; Provenance
              </div>
              <p className="text-xs text-slate-500 mt-0.5">
                Original directive, raw metadata, full analysis plan, retrieved RAG chunks, and code execution trace
              </p>
            </div>
            {auditExpanded ? (
              <ChevronDown className="w-4 h-4 text-slate-400 shrink-0" />
            ) : (
              <ChevronRight className="w-4 h-4 text-slate-400 shrink-0" />
            )}
          </button>

          {auditExpanded && (
            <div className="px-6 py-5 border-t border-white/10 prose prose-invert prose-sm prose-slate max-w-none">
              <ReactMarkdown
                remarkPlugins={[remarkGfm, remarkMath]}
                rehypePlugins={[rehypeKatex]}
                components={markdownComponents}
              >
                {auditDetails}
              </ReactMarkdown>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
