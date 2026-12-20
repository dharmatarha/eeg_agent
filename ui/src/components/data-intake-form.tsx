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

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import Link from "next/link";
import { Pin, Search, Sparkles, X } from "lucide-react";
import { browseData, createRun, getRunMemory, listRuns } from "@/lib/api";
import type { FileTreeNode, ReuseMode, RunMemoryPreview, RunSummary } from "@/lib/types";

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

function buildMethodologyPills(mem: RunMemoryPreview | null): string[] {
  const m = mem?.methodology;
  if (!m) return [];
  const pills: string[] = [];
  if (m.paradigm) pills.push(m.paradigm);
  const bp = m.preprocessing?.bandpass_hz;
  if (Array.isArray(bp) && (bp[0] != null || bp[1] != null)) {
    pills.push(`Filter ${bp[0] ?? 0}–${bp[1] ?? "∞"} Hz`);
  }
  if (m.preprocessing?.reference) {
    pills.push(
      `Ref: ${Array.isArray(m.preprocessing.reference) ? m.preprocessing.reference.join(",") : m.preprocessing.reference}`
    );
  }
  if (m.preprocessing?.montage) pills.push(m.preprocessing.montage);
  if (m.spectral?.method) {
    const band =
      m.spectral.fmin_hz != null && m.spectral.fmax_hz != null
        ? ` (${m.spectral.fmin_hz}–${m.spectral.fmax_hz} Hz)`
        : "";
    pills.push(`PSD: ${m.spectral.method}${band}`);
  }
  if (m.connectivity?.method) {
    const band =
      m.connectivity.fmin_hz != null && m.connectivity.fmax_hz != null
        ? ` (${m.connectivity.fmin_hz}–${m.connectivity.fmax_hz} Hz)`
        : "";
    pills.push(`Conn: ${m.connectivity.method}${band}`);
  }
  if (m.source_space?.enabled) {
    pills.push(`Source: ${m.source_space.template || "enabled"}`);
  }
  return pills;
}

export function DataIntakeForm() {
  const router = useRouter();
  const directiveRef = useRef<HTMLTextAreaElement | null>(null);

  const [tree, setTree] = useState<FileTreeNode[]>([]);
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [loading, setLoading] = useState(true);

  const [selectedPath, setSelectedPath] = useState<string | null>(null);
  const [runName, setRunName] = useState("");
  const [studyTag, setStudyTag] = useState("");
  const [directive, setDirective] = useState("");
  const [referenceRuns, setReferenceRuns] = useState<string[]>([]);
  const [reuseMode, setReuseMode] = useState<ReuseMode>("adapt_to_dataset");
  const [refPreviewState, setRefPreviewState] = useState<{
    runId: string;
    data: RunMemoryPreview | null;
  } | null>(null);
  const [refQuery, setRefQuery] = useState("");
  const [templatesOnly, setTemplatesOnly] = useState(false);
  const [searchState, setSearchState] = useState<{
    key: string;
    runs: RunSummary[];
  } | null>(null);
  const [mentionRange, setMentionRange] = useState<{ start: number; end: number; query: string } | null>(null);
  const [remoteMentionState, setRemoteMentionState] = useState<{
    query: string;
    runs: RunSummary[];
  } | null>(null);
  const [mentionIdx, setMentionIdx] = useState(0);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Fetch data tree and completed runs on mount
  useEffect(() => {
    async function load() {
      const params = new URLSearchParams(window.location.search);
      const refParam = params.get("ref");
      const modeParam = params.get("mode");
      if (
        modeParam === "followup_derivatives" ||
        modeParam === "strict_replicate" ||
        modeParam === "adapt_to_dataset"
      ) {
        setReuseMode(modeParam);
      }
      try {
        const [browseResult, runList] = await Promise.all([
          browseData(),
          listRuns({ status: "completed" }),
        ]);
        setTree(browseResult.tree);
        setRuns(runList);
        if (refParam) {
          const matchedRef = runList.find(
            (r) =>
              r.run_id === refParam ||
              (r.name && r.name.toLowerCase() === refParam.toLowerCase())
          );
          setReferenceRuns([matchedRef ? matchedRef.run_id : refParam]);
        }
      } catch (e) {
        setError(`Failed to connect to server: ${e}`);
      } finally {
        setLoading(false);
      }
    }
    load();
  }, []);

  // Load preview metadata for primary selected reference run
  const primaryReferenceId = referenceRuns[0] || "";
  useEffect(() => {
    if (!primaryReferenceId) return;
    let cancelled = false;
    getRunMemory(primaryReferenceId)
      .then((mem) => {
        if (!cancelled) {
          setRefPreviewState({ runId: primaryReferenceId, data: mem });
        }
      })
      .catch(() => {
        if (!cancelled) {
          setRefPreviewState({ runId: primaryReferenceId, data: null });
        }
      });
    return () => {
      cancelled = true;
    };
  }, [primaryReferenceId]);

  const refPreview =
    primaryReferenceId && refPreviewState?.runId === primaryReferenceId
      ? refPreviewState.data
      : null;
  const refPreviewLoading =
    Boolean(primaryReferenceId) && refPreviewState?.runId !== primaryReferenceId;

  // Debounced backend search for reference runs
  const searchKey = `${refQuery.trim()}::${templatesOnly}`;
  useEffect(() => {
    const trimmed = refQuery.trim();
    if (!trimmed && !templatesOnly) return;
    let cancelled = false;
    const timer = setTimeout(() => {
      listRuns({
        q: trimmed || undefined,
        status: "completed",
        templates_only: templatesOnly || undefined,
      })
        .then((res) => {
          if (!cancelled) {
            setSearchState({ key: searchKey, runs: res });
          }
        })
        .catch(() => {});
    }, 200);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [refQuery, templatesOnly, searchKey]);

  const rawDisplayedRefRuns =
    refQuery.trim() || templatesOnly
      ? searchState?.key === searchKey
        ? searchState.runs
        : runs
      : runs;
  const displayedRefRuns = [...rawDisplayedRefRuns].sort(
    (a, b) => Number(Boolean(b.is_template)) - Number(Boolean(a.is_template))
  );

  // Fetch remote @mention matches when query is non-empty
  const mentionQuery = mentionRange?.query.trim().toLowerCase() ?? "";
  useEffect(() => {
    if (!mentionQuery) return;
    let cancelled = false;
    const timer = setTimeout(() => {
      listRuns({ q: mentionQuery, status: "completed" })
        .then((res) => {
          if (!cancelled && res.length > 0) {
            setRemoteMentionState({ query: mentionQuery, runs: res.slice(0, 6) });
          }
        })
        .catch(() => {});
    }, 150);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [mentionQuery]);

  const mentionMatches = useMemo(() => {
    if (!mentionRange) return [];
    if (mentionQuery && remoteMentionState?.query === mentionQuery) {
      return remoteMentionState.runs;
    }
    return [...runs]
      .sort((a, b) => Number(Boolean(b.is_template)) - Number(Boolean(a.is_template)))
      .filter((r) => {
        if (!mentionQuery) return true;
        return (
          (r.name && r.name.toLowerCase().includes(mentionQuery)) ||
          r.run_id.toLowerCase().includes(mentionQuery) ||
          (r.summary && r.summary.toLowerCase().includes(mentionQuery)) ||
          r.directive.toLowerCase().includes(mentionQuery)
        );
      })
      .slice(0, 6);
  }, [mentionRange, mentionQuery, remoteMentionState, runs]);

  const addReferenceRun = useCallback((runId: string) => {
    setReferenceRuns((prev) => {
      if (prev.includes(runId)) return prev;
      if (prev.length >= 3) return prev;
      return [...prev, runId];
    });
  }, []);

  const toggleReferenceRun = useCallback((runId: string) => {
    setReferenceRuns((prev) => {
      if (prev.includes(runId)) {
        return prev.filter((id) => id !== runId);
      }
      if (prev.length >= 3) return prev;
      return [...prev, runId];
    });
  }, []);

  const handleDirectiveChange = (e: React.ChangeEvent<HTMLTextAreaElement>) => {
    const val = e.target.value;
    const caret = e.target.selectionStart ?? val.length;
    setDirective(val);
    const prefix = val.slice(0, caret);
    const match = /(?:^|\s)@([^\s@]*)$/.exec(prefix);
    if (match) {
      const atOffset = prefix.lastIndexOf("@");
      setMentionRange({ start: atOffset, end: caret, query: match[1] });
      setMentionIdx(0);
    } else {
      setMentionRange(null);
    }
  };

  const applyMentionSelection = useCallback(
    (run: RunSummary) => {
      if (!mentionRange) return;
      const label = run.name || run.run_id;
      const before = directive.slice(0, mentionRange.start);
      const after = directive.slice(mentionRange.end);
      const inserted = `@${label}${after.startsWith(" ") ? "" : " "}`;
      const nextText = `${before}${inserted}${after}`;
      setDirective(nextText);
      setMentionRange(null);
      addReferenceRun(run.run_id);
      requestAnimationFrame(() => {
        const el = directiveRef.current;
        if (el) {
          const pos = before.length + inserted.length;
          el.focus();
          el.setSelectionRange(pos, pos);
        }
      });
    },
    [addReferenceRun, directive, mentionRange]
  );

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
    const canInheritData =
      reuseMode === "followup_derivatives" && referenceRuns.length > 0;
    if ((!selectedPath && !canInheritData) || !directive.trim()) return;

    setSubmitting(true);
    setError(null);

    try {
      const result = await createRun({
        data_path: selectedPath || "",
        directive: directive.trim(),
        reference_run_id: referenceRuns[0] || undefined,
        reference_run_ids: referenceRuns.length > 0 ? referenceRuns : undefined,
        name: runName.trim() || undefined,
        study_tag: studyTag.trim() || undefined,
        reuse_mode: reuseMode,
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
      <div className="relative">
        <label
          htmlFor="directive"
          className="block text-sm font-semibold text-slate-300 mb-2"
        >
          📝 Analysis Directive
        </label>
        <textarea
          ref={directiveRef}
          id="directive"
          value={directive}
          onChange={handleDirectiveChange}
          onKeyDown={(e) => {
            if (!mentionRange || mentionMatches.length === 0) return;
            if (e.key === "ArrowDown") {
              e.preventDefault();
              setMentionIdx((prev) => (prev + 1) % mentionMatches.length);
            } else if (e.key === "ArrowUp") {
              e.preventDefault();
              setMentionIdx((prev) => (prev - 1 + mentionMatches.length) % mentionMatches.length);
            } else if (e.key === "Enter" || e.key === "Tab") {
              e.preventDefault();
              applyMentionSelection(mentionMatches[mentionIdx] || mentionMatches[0]);
            } else if (e.key === "Escape") {
              e.preventDefault();
              setMentionRange(null);
            }
          }}
          onDrop={handleDrop}
          onDragOver={(e) => e.preventDefault()}
          placeholder="Describe your analysis goals, or type @ to link a previous run (e.g. 'Follow @ds004408-alpha-v1 on this dataset')"
          rows={4}
          className="w-full bg-slate-800/50 border border-white/10 rounded-lg px-4 py-3 text-sm text-slate-200 placeholder-slate-500 focus:ring-2 focus:ring-indigo-500/50 focus:border-indigo-500/50 outline-none transition-all resize-y"
        />
        {mentionRange && mentionMatches.length > 0 && (
          <div
            role="listbox"
            aria-label="Reference run suggestions"
            className="absolute left-0 right-0 z-30 mt-1 rounded-lg border border-indigo-500/30 bg-slate-900 shadow-2xl overflow-hidden divide-y divide-white/5"
          >
            {mentionMatches.map((run, idx) => (
              <button
                key={run.run_id}
                type="button"
                role="option"
                aria-selected={idx === mentionIdx}
                onMouseDown={(e) => {
                  e.preventDefault();
                  applyMentionSelection(run);
                }}
                className={`w-full text-left px-3 py-2 text-xs transition-colors cursor-pointer flex items-center justify-between gap-2 ${
                  idx === mentionIdx
                    ? "bg-indigo-500/25 text-indigo-100"
                    : "hover:bg-white/5 text-slate-300"
                }`}
              >
                <div className="min-w-0">
                  <div className="font-medium truncate flex items-center gap-1.5">
                    {run.is_template && <span title="Protocol Template">📌</span>}
                    <span>{run.name || run.run_id}</span>
                  </div>
                  <div className="text-[11px] text-slate-400 truncate">
                    {run.summary || run.directive}
                  </div>
                </div>
                <span className="text-[10px] font-mono text-slate-500 shrink-0">
                  {run.is_approved ? "✅" : ""}
                </span>
              </button>
            ))}
          </div>
        )}
        <p className="mt-1 text-xs text-slate-500">
          Drag & drop a .txt or .md file, type <code className="font-mono text-indigo-300">@run-name</code> to reference a past run, or type directly
        </p>
      </div>

      {/* --- Optional Run Name & Study Tag --- */}
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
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
        <div>
          <label
            htmlFor="study-tag"
            className="block text-sm font-semibold text-slate-300 mb-2"
          >
            🗂️ Study Tag{" "}
            <span className="font-normal text-slate-500">(optional)</span>
          </label>
          <input
            id="study-tag"
            type="text"
            value={studyTag}
            onChange={(e) => setStudyTag(e.target.value)}
            placeholder="e.g., pilot-n20, oddball-erp"
            className="w-full bg-slate-800/50 border border-white/10 rounded-lg px-4 py-2.5 text-sm text-slate-200 placeholder-slate-500 focus:ring-2 focus:ring-cyan-500/50 focus:border-cyan-500/50 outline-none"
          />
        </div>
      </div>

      {/* --- Searchable Reference Run Picker --- */}
      <div>
        <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
          <label
            htmlFor="reference-run-search"
            className="block text-sm font-semibold text-slate-300"
          >
            🔗 Reference Run(s){" "}
            <span className="font-normal text-slate-500">(optional, up to 3)</span>
          </label>
          <button
            type="button"
            onClick={() => setTemplatesOnly((prev) => !prev)}
            className={`flex items-center gap-1 text-[11px] px-2.5 py-1 rounded-md border transition-colors cursor-pointer ${
              templatesOnly
                ? "bg-amber-500/20 text-amber-200 border-amber-500/40"
                : "bg-slate-800/60 text-slate-400 border-white/10 hover:text-slate-200"
            }`}
          >
            <Pin className="w-3 h-3" />
            Templates only
          </button>
        </div>

        {referenceRuns.length > 0 && (
          <div className="mb-2 space-y-2">
            <div className="flex flex-wrap gap-1.5">
              {referenceRuns.map((refId, idx) => {
                const matched = runs.find((r) => r.run_id === refId);
                return (
                  <span
                    key={refId}
                    className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-indigo-500/15 border border-indigo-500/30 text-xs text-indigo-200"
                  >
                    {idx === 0 && (
                      <span className="text-[10px] uppercase tracking-wider text-indigo-300 font-semibold">
                        Primary
                      </span>
                    )}
                    <strong className="truncate max-w-[200px]">
                      {matched?.name || refId}
                    </strong>
                    <button
                      type="button"
                      onClick={() =>
                        setReferenceRuns((prev) => prev.filter((id) => id !== refId))
                      }
                      className="text-indigo-300 hover:text-white p-0.5 cursor-pointer"
                      aria-label={`Remove reference run ${matched?.name || refId}`}
                    >
                      <X className="w-3 h-3" />
                    </button>
                  </span>
                );
              })}
            </div>

            {/* Reference Methodology Preview + Reuse Mode */}
            <div className="rounded-lg border border-indigo-500/25 bg-slate-900/70 p-3 text-xs space-y-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2 min-w-0">
                  <Sparkles className="w-3.5 h-3.5 text-indigo-400 shrink-0" />
                  <span className="font-semibold text-slate-200 truncate">
                    Reference Preview: {refPreview?.name || primaryReferenceId}
                  </span>
                  {refPreview?.is_approved && (
                    <span className="text-[10px] px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
                      ✅ Automated QA Passed
                    </span>
                  )}
                </div>
                <Link
                  href={`/run/${encodeURIComponent(primaryReferenceId)}`}
                  target="_blank"
                  className="text-[11px] text-indigo-300 hover:text-indigo-200 underline underline-offset-2"
                >
                  Open reference
                </Link>
              </div>

              {refPreviewLoading ? (
                <p className="text-[11px] text-slate-400">Loading methodology preview...</p>
              ) : (
                <>
                  {refPreview?.summary && (
                    <p className="text-[11px] text-slate-300 leading-relaxed">
                      {refPreview.summary}
                    </p>
                  )}
                  {refPreview?.data_path && (
                    <div className="text-[10px] text-slate-400 truncate">
                      Source dataset:{" "}
                      <code className="font-mono text-slate-300">{refPreview.data_path}</code>
                    </div>
                  )}
                  {buildMethodologyPills(refPreview).length > 0 && (
                    <div className="flex flex-wrap gap-1.5">
                      {buildMethodologyPills(refPreview).map((pill) => (
                        <span
                          key={pill}
                          className="text-[10px] font-mono px-2 py-0.5 rounded bg-slate-800 text-indigo-200 border border-white/10"
                        >
                          {pill}
                        </span>
                      ))}
                    </div>
                  )}
                </>
              )}

              <div className="flex flex-wrap items-center justify-between gap-2 pt-1.5 border-t border-white/5">
                <div className="flex items-center gap-1.5">
                  <span className="text-[11px] text-slate-400">Reuse mode:</span>
                  <button
                    type="button"
                    onClick={() => setReuseMode("adapt_to_dataset")}
                    className={`px-2 py-0.5 rounded text-[11px] border cursor-pointer ${
                      reuseMode === "adapt_to_dataset"
                        ? "bg-indigo-500/20 text-indigo-200 border-indigo-500/40"
                        : "bg-slate-800/50 text-slate-400 border-white/10"
                    }`}
                  >
                    Adapt to dataset
                  </button>
                  <button
                    type="button"
                    onClick={() => setReuseMode("strict_replicate")}
                    className={`px-2 py-0.5 rounded text-[11px] border cursor-pointer ${
                      reuseMode === "strict_replicate"
                        ? "bg-purple-500/20 text-purple-200 border-purple-500/40"
                        : "bg-slate-800/50 text-slate-400 border-white/10"
                    }`}
                  >
                    Strict replication
                  </button>
                  <button
                    type="button"
                    onClick={() => setReuseMode("followup_derivatives")}
                    className={`px-2 py-0.5 rounded text-[11px] border cursor-pointer ${
                      reuseMode === "followup_derivatives"
                        ? "bg-amber-500/20 text-amber-200 border-amber-500/40"
                        : "bg-slate-800/50 text-slate-400 border-white/10"
                    }`}
                  >
                    Follow-up derivatives
                  </button>
                </div>

                <button
                  type="button"
                  onClick={() => {
                    const label = refPreview?.name || primaryReferenceId;
                    const templateText = `Replicate the methodology from "${label}" on the selected dataset, matching preprocessing, spectral/connectivity parameters, and summary plots, while adapting dataset-specific subject and channel metadata as needed.`;
                    setDirective((prev) => (prev.trim() ? `${prev.trim()}\n\n${templateText}` : templateText));
                  }}
                  className="text-[11px] px-2.5 py-1 rounded bg-white/5 hover:bg-white/10 text-indigo-300 border border-white/10 transition-colors cursor-pointer"
                >
                  + Fill Replication Directive
                </button>
              </div>
            </div>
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
              {templatesOnly ? "No pinned protocol templates yet." : "No matching completed runs."}
            </p>
          ) : (
            displayedRefRuns.map((run) => {
              const isSelected = referenceRuns.includes(run.run_id);
              return (
                <button
                  key={run.run_id}
                  type="button"
                  onClick={() => toggleReferenceRun(run.run_id)}
                  className={`w-full text-left px-3 py-2 transition-colors cursor-pointer ${
                    isSelected
                      ? "bg-indigo-500/20 text-indigo-200"
                      : "hover:bg-white/5 text-slate-300"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 text-xs">
                    <span className="font-medium truncate flex items-center gap-1.5">
                      {run.is_template && <span title="Protocol Template">📌</span>}
                      <span className="truncate">{run.name || run.run_id}</span>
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
        disabled={
          (!selectedPath &&
            !(reuseMode === "followup_derivatives" && referenceRuns.length > 0)) ||
          !directive.trim() ||
          submitting
        }
        className={`
          w-full py-3 px-6 rounded-lg text-sm font-semibold transition-all duration-200
          ${
            (!selectedPath &&
              !(reuseMode === "followup_derivatives" && referenceRuns.length > 0)) ||
            !directive.trim() ||
            submitting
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
