"use client";

/**
 * ArtifactsPanel — Categorized browser for downloadable run outputs
 * (.csv, .tsv, .py, .ipynb, .fif, .npz, reports, plots) with inline
 * table/text previews.
 */

import { useEffect, useState } from "react";
import {
  Download,
  Eye,
  FileCode2,
  FileSpreadsheet,
  FileText,
  FolderOpen,
  Image as ImageIcon,
  Database,
  File as FileIcon,
  RefreshCw,
  X,
} from "lucide-react";
import {
  getArtifactDownloadUrl,
  getArtifactPreview,
  listRunArtifacts,
} from "@/lib/api";
import type { ArtifactCategory, ArtifactPreview, RunArtifact } from "@/lib/types";

interface ArtifactsPanelProps {
  runId: string;
}

const CATEGORY_ORDER: ArtifactCategory[] = [
  "table",
  "code",
  "report",
  "eeg_derivative",
  "plot",
  "other",
];

const CATEGORY_META: Record<
  ArtifactCategory,
  { label: string; icon: typeof FileIcon }
> = {
  table: { label: "Tables & Statistics", icon: FileSpreadsheet },
  code: { label: "Code & Notebooks", icon: FileCode2 },
  report: { label: "Reports & Metadata", icon: FileText },
  eeg_derivative: { label: "EEG Derivatives", icon: Database },
  plot: { label: "Plots & Figures", icon: ImageIcon },
  other: { label: "Other Files", icon: FileIcon },
};

const PREVIEWABLE_EXTS = new Set([
  ".csv",
  ".tsv",
  ".txt",
  ".md",
  ".json",
  ".py",
  ".ipynb",
]);

function isPreviewable(name: string): boolean {
  const lower = name.toLowerCase();
  const dot = lower.lastIndexOf(".");
  if (dot < 0) return false;
  return PREVIEWABLE_EXTS.has(lower.slice(dot));
}

function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return "—";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

export function ArtifactsPanel({ runId }: ArtifactsPanelProps) {
  const [artifacts, setArtifacts] = useState<RunArtifact[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [preview, setPreview] = useState<ArtifactPreview | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [activePreviewPath, setActivePreviewPath] = useState<string | null>(null);

  const loadArtifacts = async () => {
    setLoading(true);
    setError(null);
    try {
      const items = await listRunArtifacts(runId);
      setArtifacts(items);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load artifacts");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (!runId) return;
    let cancelled = false;
    listRunArtifacts(runId)
      .then((items) => {
        if (!cancelled) {
          setArtifacts(items);
          setError(null);
        }
      })
      .catch((e) => {
        if (!cancelled) {
          setError(e instanceof Error ? e.message : "Failed to load artifacts");
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [runId]);

  const handlePreview = async (artifact: RunArtifact) => {
    if (activePreviewPath === artifact.path && preview) {
      setPreview(null);
      setActivePreviewPath(null);
      return;
    }
    setActivePreviewPath(artifact.path);
    setPreviewLoading(true);
    setPreviewError(null);
    setPreview(null);
    try {
      const data = await getArtifactPreview(runId, artifact.path);
      setPreview(data);
    } catch (e) {
      setPreviewError(e instanceof Error ? e.message : "Failed to preview file");
    } finally {
      setPreviewLoading(false);
    }
  };

  const grouped = CATEGORY_ORDER.map((category) => ({
    category,
    items: artifacts.filter((a) => a.category === category),
  })).filter((g) => g.items.length > 0);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <FolderOpen className="w-4 h-4 text-sky-400" />
          <h2 className="text-sm font-semibold text-slate-200">
            Run Files & Exportable Artifacts
          </h2>
          <span className="text-xs font-mono text-slate-500">
            ({artifacts.length})
          </span>
        </div>
        <button
          type="button"
          onClick={() => void loadArtifacts()}
          disabled={loading}
          className="flex items-center gap-1.5 text-xs px-2.5 py-1.5 rounded-lg bg-white/5 hover:bg-white/10 text-slate-300 border border-white/10 disabled:opacity-50 cursor-pointer"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
          Refresh
        </button>
      </div>

      {error && (
        <div className="rounded-lg border border-red-500/30 bg-red-500/10 px-4 py-3 text-xs text-red-300">
          {error}
        </div>
      )}

      {loading && artifacts.length === 0 ? (
        <div className="flex items-center justify-center h-48 text-slate-400 text-sm">
          <div className="animate-spin rounded-full h-5 w-5 border-2 border-sky-400 border-t-transparent mr-3" />
          Loading run artifacts...
        </div>
      ) : artifacts.length === 0 ? (
        <div className="flex flex-col items-center justify-center h-48 rounded-xl border border-white/10 bg-slate-900/40 text-slate-500 text-sm space-y-2">
          <FolderOpen className="w-6 h-6 text-slate-600" />
          <p>No files have been saved for this run yet.</p>
        </div>
      ) : (
        <div className="space-y-5">
          {grouped.map(({ category, items }) => {
            const meta = CATEGORY_META[category];
            const Icon = meta.icon;
            return (
              <section
                key={category}
                className="rounded-xl border border-white/10 bg-slate-900/50 overflow-hidden"
              >
                <div className="px-4 py-2.5 border-b border-white/10 bg-slate-800/40 flex items-center justify-between">
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300 flex items-center gap-2">
                    <Icon className="w-3.5 h-3.5 text-sky-400" />
                    {meta.label}
                  </h3>
                  <span className="text-[10px] font-mono text-slate-500">
                    {items.length} file{items.length === 1 ? "" : "s"}
                  </span>
                </div>
                <ul className="divide-y divide-white/5">
                  {items.map((item) => {
                    const dlUrl = getArtifactDownloadUrl(runId, item.path);
                    const canPreview = isPreviewable(item.name);
                    const isSelected = activePreviewPath === item.path;
                    return (
                      <li
                        key={item.path}
                        className={`px-4 py-2.5 flex flex-wrap items-center justify-between gap-3 text-xs transition-colors ${
                          isSelected ? "bg-sky-500/10" : "hover:bg-white/[0.03]"
                        }`}
                      >
                        <div className="min-w-0 flex-1">
                          <div className="font-mono text-slate-200 truncate" title={item.path}>
                            {item.path}
                          </div>
                          <div className="text-[11px] text-slate-500">
                            {formatBytes(item.size_bytes)}
                            {item.modified_at
                              ? ` • ${new Date(item.modified_at).toLocaleString()}`
                              : ""}
                          </div>
                        </div>
                        <div className="flex items-center gap-2 shrink-0">
                          {canPreview && (
                            <button
                              type="button"
                              onClick={() => void handlePreview(item)}
                              className="flex items-center gap-1 px-2.5 py-1 rounded-md bg-white/5 hover:bg-white/10 text-slate-300 border border-white/10 cursor-pointer"
                            >
                              <Eye className="w-3 h-3" />
                              {isSelected ? "Hide" : "Preview"}
                            </button>
                          )}
                          <a
                            href={dlUrl}
                            download={item.name}
                            className="flex items-center gap-1 px-2.5 py-1 rounded-md bg-sky-500/15 hover:bg-sky-500/25 text-sky-200 border border-sky-500/30"
                          >
                            <Download className="w-3 h-3" />
                            Download
                          </a>
                        </div>
                      </li>
                    );
                  })}
                </ul>
              </section>
            );
          })}
        </div>
      )}

      {activePreviewPath && (
        <div className="rounded-xl border border-sky-500/30 bg-slate-950/80 overflow-hidden">
          <div className="px-4 py-2.5 border-b border-white/10 bg-slate-900/80 flex items-center justify-between gap-2">
            <div className="text-xs font-mono text-sky-300 truncate">
              Preview: {activePreviewPath}
              {preview?.truncated && (
                <span className="ml-2 text-[10px] text-amber-300">
                  (first 64 KB of {formatBytes(preview.size_bytes)})
                </span>
              )}
            </div>
            <button
              type="button"
              onClick={() => {
                setPreview(null);
                setActivePreviewPath(null);
                setPreviewError(null);
              }}
              aria-label="Close preview"
              className="p-1 rounded hover:bg-white/10 text-slate-400 hover:text-slate-200 cursor-pointer"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
          <div className="p-4 max-h-96 overflow-auto">
            {previewLoading ? (
              <div className="text-xs text-slate-400">Loading preview...</div>
            ) : previewError ? (
              <div className="text-xs text-red-400">{previewError}</div>
            ) : preview?.columns && preview.columns.length > 0 ? (
              <table className="w-full text-left text-[11px] font-mono border-collapse">
                <thead>
                  <tr className="border-b border-white/10 text-slate-300">
                    {preview.columns.map((col, idx) => (
                      <th
                        key={idx}
                        className="px-2 py-1.5 whitespace-nowrap font-semibold bg-slate-900/70 sticky top-0"
                      >
                        {col}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/5 text-slate-400">
                  {(preview.rows || []).map((row, rIdx) => (
                    <tr key={rIdx} className="hover:bg-white/[0.03]">
                      {row.map((cell, cIdx) => (
                        <td key={cIdx} className="px-2 py-1 whitespace-nowrap">
                          {cell}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : (
              <pre className="text-xs font-mono text-slate-300 whitespace-pre-wrap break-words">
                {preview?.text || ""}
              </pre>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
