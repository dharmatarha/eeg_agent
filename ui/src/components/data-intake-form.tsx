"use client";

/**
 * DataIntakeForm — Landing page form for configuring a new analysis run.
 *
 * Features:
 * - Interactive file tree browser (from GET /api/data/browse)
 * - Directive text area with drag-and-drop file support
 * - Reference run selector dropdown
 * - Submit button with concurrency guard
 */

import { useCallback, useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { Search, X } from "lucide-react";
import { browseData, createRun, listRuns } from "@/lib/api";
import type { FileTreeNode, RunSummary } from "@/lib/types";

// ---------------------------------------------------------------------------
// File tree sub-component
// ---------------------------------------------------------------------------

function FileNode({
  node,
  depth,
  selectedPath,
  onSelect,
}: {
  node: FileTreeNode;
  depth: number;
  selectedPath: string | null;
  onSelect: (path: string) => void;
}) {
  const [expanded, setExpanded] = useState(depth < 1);
  const isDir = node.type === "directory";
  const isSelected = selectedPath === node.path;

  const lowerName = node.name.toLowerCase();
  const icon = isDir
    ? expanded
      ? "📂"
      : "📁"
    : lowerName.endsWith(".fif")
      ? "🧠"
      : lowerName.endsWith(".set")
        ? "📊"
        : "📄";

  return (
    <div>
      <button
        type="button"
        onClick={() => {
          if (isDir) setExpanded(!expanded);
          onSelect(node.path);
        }}
        className={`
          w-full text-left flex items-center gap-2 px-3 py-1.5 rounded-md text-sm
          transition-colors duration-150
          ${isSelected ? "bg-indigo-500/20 text-indigo-300 ring-1 ring-indigo-500/40" : "text-slate-300 hover:bg-white/5"}
        `}
        style={{ paddingLeft: `${depth * 16 + 12}px` }}
      >
        <span className="flex-shrink-0">{icon}</span>
        <span className="truncate font-medium">{node.name}</span>
        {node.is_bids && (
          <span className="ml-auto text-[10px] font-bold px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-400 uppercase tracking-wider">
            BIDS
          </span>
        )}
        {!isDir && node.size != null && (
          <span className="ml-auto text-xs text-slate-500">
            {(node.size / 1024).toFixed(0)} KB
          </span>
        )}
      </button>
      {isDir && expanded && node.children && (
        <div>
          {node.children.map((child) => (
            <FileNode
              key={child.path}
              node={child}
              depth={depth + 1}
              selectedPath={selectedPath}
              onSelect={onSelect}
            />
          ))}
          {node.children.length === 0 && (
            <p
              className="text-xs text-slate-500 italic"
              style={{ paddingLeft: `${(depth + 1) * 16 + 12}px` }}
            >
              (empty)
            </p>
          )}
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Main form component
// ---------------------------------------------------------------------------

export function DataIntakeForm() {
  const router = useRouter();

  const [tree, setTree] = useState<FileTreeNode[]>([]);
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [loading, setLoading] = useState(true);

  const [selectedPath, setSelectedPath] = useState<string | null>(null);
  const [runName, setRunName] = useState("");
  const [directive, setDirective] = useState("");
  const [referenceRun, setReferenceRun] = useState("");
  const [refQuery, setRefQuery] = useState("");
  const [searchResults, setSearchResults] = useState<RunSummary[] | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Fetch data tree and completed runs on mount
  useEffect(() => {
    async function load() {
      const params = new URLSearchParams(window.location.search);
      const refParam = params.get("ref");
      try {
        const [browseResult, runList] = await Promise.all([
          browseData(),
          listRuns({ status: "completed" }),
        ]);
        setTree(browseResult.tree);
        setRuns(runList);
        if (refParam) {
          setReferenceRun(refParam);
        }
      } catch (e) {
        setError(`Failed to connect to server: ${e}`);
      } finally {
        setLoading(false);
      }
    }
    load();
  }, []);

  // Debounced backend search for reference runs
  useEffect(() => {
    const trimmed = refQuery.trim();
    if (!trimmed) {
      return;
    }
    let cancelled = false;
    const timer = setTimeout(() => {
      listRuns({ q: trimmed, status: "completed" })
        .then((res) => {
          if (!cancelled) {
            setSearchResults(res);
          }
        })
        .catch(() => {});
    }, 200);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [refQuery]);

  const displayedRefRuns = refQuery.trim() ? (searchResults ?? runs) : runs;

  // Drag-and-drop directive file
  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    const file = e.dataTransfer.files[0];
    const lowerFile = file?.name.toLowerCase() ?? "";
    if (file && (lowerFile.endsWith(".txt") || lowerFile.endsWith(".md"))) {
      const reader = new FileReader();
      reader.onload = () => {
        setDirective(reader.result as string);
      };
      reader.readAsText(file);
    }
  }, []);

  // Submit handler
  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedPath || !directive.trim()) return;

    setSubmitting(true);
    setError(null);

    try {
      const result = await createRun({
        data_path: selectedPath,
        directive: directive.trim(),
        reference_run_id: referenceRun || undefined,
        name: runName.trim() || undefined,
      });
      router.push(`/run/${result.run_id}`);
    } catch (e) {
      setError(
        e instanceof Error ? e.message : "Failed to create run"
      );
      setSubmitting(false);
    }
  };

  return (
    <form onSubmit={handleSubmit} className="space-y-6">
      {/* --- Data Path Browser --- */}
      <div>
        <label className="block text-sm font-semibold text-slate-300 mb-2">
          📁 Select EEG Data
        </label>
        <div className="bg-slate-800/50 rounded-lg border border-white/10 max-h-72 overflow-y-auto p-2">
          {loading ? (
            <div className="flex items-center justify-center py-8">
              <div className="animate-spin rounded-full h-6 w-6 border-2 border-indigo-400 border-t-transparent" />
            </div>
          ) : tree.length === 0 ? (
            <p className="text-sm text-slate-500 text-center py-8">
              No EEG files found in data/ directory.
            </p>
          ) : (
            tree.map((node) => (
              <FileNode
                key={node.path}
                node={node}
                depth={0}
                selectedPath={selectedPath}
                onSelect={setSelectedPath}
              />
            ))
          )}
        </div>
        {selectedPath && (
          <p className="mt-1.5 text-xs text-indigo-400">
            Selected: <code className="font-mono">{selectedPath}</code>
          </p>
        )}
      </div>

      {/* --- Directive --- */}
      <div>
        <label
          htmlFor="directive"
          className="block text-sm font-semibold text-slate-300 mb-2"
        >
          📝 Analysis Directive
        </label>
        <textarea
          id="directive"
          value={directive}
          onChange={(e) => setDirective(e.target.value)}
          onDrop={handleDrop}
          onDragOver={(e) => e.preventDefault()}
          placeholder="Describe your analysis goals, e.g. 'Perform ERP analysis on auditory oddball data, focusing on the N400 component...'"
          rows={4}
          className="w-full bg-slate-800/50 border border-white/10 rounded-lg px-4 py-3 text-sm text-slate-200 placeholder-slate-500 focus:ring-2 focus:ring-indigo-500/50 focus:border-indigo-500/50 outline-none transition-all resize-y"
        />
        <p className="mt-1 text-xs text-slate-500">
          Drag & drop a .txt or .md file, or type directly
        </p>
      </div>

      {/* --- Optional Run Name --- */}
      <div>
        <label
          htmlFor="run-name"
          className="block text-sm font-semibold text-slate-300 mb-2"
        >
          🏷️ Run Name{" "}
          <span className="font-normal text-slate-500">(optional)</span>
        </label>
        <input
          id="run-name"
          type="text"
          value={runName}
          onChange={(e) => setRunName(e.target.value)}
          placeholder="e.g., ds004408-sensor-bsc-v1"
          className="w-full bg-slate-800/50 border border-white/10 rounded-lg px-4 py-2.5 text-sm text-slate-200 placeholder-slate-500 focus:ring-2 focus:ring-indigo-500/50 focus:border-indigo-500/50 outline-none"
        />
      </div>

      {/* --- Searchable Reference Run Picker --- */}
      <div>
        <label
          htmlFor="reference-run-search"
          className="block text-sm font-semibold text-slate-300 mb-2"
        >
          🔗 Reference Run{" "}
          <span className="font-normal text-slate-500">(optional)</span>
        </label>

        {referenceRun && (
          <div className="mb-2 flex items-center justify-between gap-2 px-3 py-2 rounded-lg bg-indigo-500/15 border border-indigo-500/30 text-xs text-indigo-200">
            <span className="truncate">
              Selected:{" "}
              <strong>
                {runs.find((r) => r.run_id === referenceRun)?.name || referenceRun}
              </strong>{" "}
              {runs.find((r) => r.run_id === referenceRun)?.name && (
                <code className="font-mono text-indigo-300/80">
                  ({referenceRun})
                </code>
              )}
            </span>
            <button
              type="button"
              onClick={() => setReferenceRun("")}
              className="text-indigo-300 hover:text-white p-0.5 cursor-pointer"
              aria-label="Clear reference run"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        )}

        <div className="relative mb-2">
          <Search className="w-3.5 h-3.5 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            id="reference-run-search"
            type="text"
            value={refQuery}
            onChange={(e) => setRefQuery(e.target.value)}
            placeholder="Search completed runs by name, ID, dataset, or summary..."
            className="w-full bg-slate-800/50 border border-white/10 rounded-lg pl-9 pr-3 py-2 text-xs text-slate-200 placeholder-slate-500 focus:ring-2 focus:ring-indigo-500/50 focus:border-indigo-500/50 outline-none"
          />
        </div>

        <div className="bg-slate-800/40 rounded-lg border border-white/10 max-h-44 overflow-y-auto divide-y divide-white/5">
          {displayedRefRuns.length === 0 ? (
            <p className="text-xs text-slate-500 text-center py-4">
              No matching completed runs.
            </p>
          ) : (
            displayedRefRuns.map((run) => {
              const isSelected = referenceRun === run.run_id;
              return (
                <button
                  key={run.run_id}
                  type="button"
                  onClick={() =>
                    setReferenceRun(isSelected ? "" : run.run_id)
                  }
                  className={`w-full text-left px-3 py-2 transition-colors cursor-pointer ${
                    isSelected
                      ? "bg-indigo-500/20 text-indigo-200"
                      : "hover:bg-white/5 text-slate-300"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 text-xs">
                    <span className="font-medium truncate">
                      {run.name || run.run_id}
                    </span>
                    <span className="text-[11px] text-slate-400 shrink-0">
                      {run.is_approved ? "✅" : ""}
                    </span>
                  </div>
                  {run.name && (
                    <div className="text-[10px] font-mono text-slate-500 truncate">
                      {run.run_id}
                    </div>
                  )}
                  <p className="text-[11px] text-slate-400 truncate mt-0.5">
                    {run.summary || run.directive}
                  </p>
                </button>
              );
            })
          )}
        </div>
      </div>

      {/* --- Error Display --- */}
      {error && (
        <div className="bg-red-500/10 border border-red-500/30 rounded-lg px-4 py-3 text-sm text-red-400">
          {error}
        </div>
      )}

      {/* --- Submit --- */}
      <button
        type="submit"
        disabled={!selectedPath || !directive.trim() || submitting}
        className={`
          w-full py-3 px-6 rounded-lg text-sm font-semibold transition-all duration-200
          ${
            !selectedPath || !directive.trim() || submitting
              ? "bg-slate-700 text-slate-500 cursor-not-allowed"
              : "bg-gradient-to-r from-indigo-600 to-purple-600 text-white hover:from-indigo-500 hover:to-purple-500 shadow-lg shadow-indigo-500/25 hover:shadow-indigo-500/40"
          }
        `}
      >
        {submitting ? (
          <span className="flex items-center justify-center gap-2">
            <span className="animate-spin rounded-full h-4 w-4 border-2 border-white border-t-transparent" />
            Starting analysis...
          </span>
        ) : (
          "🚀 Start Analysis"
        )}
      </button>
    </form>
  );
}
