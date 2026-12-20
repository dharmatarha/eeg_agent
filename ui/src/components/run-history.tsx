"use client";

/**
 * RunHistory — Sidebar listing active and past runs with search and delete support.
 */

import { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { Search, Trash2, X } from "lucide-react";
import { deleteRun, getAuthConfig, listRuns } from "@/lib/api";
import type { RunSummary } from "@/lib/types";

interface RunHistoryProps {
  refreshKey?: number;
}

const ACTIVE_STATUS_LABELS: Record<string, string> = {
  ingest: "Ingesting",
  planner: "Planning",
  awaiting_hitl: "Awaiting HITL",
  queued: "Queued",
  executor: "Executing",
  critic: "Reviewing",
  finalizing: "Finalizing",
};

function formatActiveStatus(status: string): string {
  return ACTIVE_STATUS_LABELS[status] ?? status.replaceAll("_", " ");
}

export function RunHistory({ refreshKey = 0 }: RunHistoryProps) {
  const router = useRouter();
  const pathname = usePathname();
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [query, setQuery] = useState("");
  const [selectedTag, setSelectedTag] = useState<string | null>(null);
  const [requiresAdminKey, setRequiresAdminKey] = useState(false);
  const [confirmDeleteRun, setConfirmDeleteRun] = useState<RunSummary | null>(null);
  const [adminKey, setAdminKey] = useState("");
  const [deleting, setDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);

  const fetchRuns = useCallback((q: string) => {
    listRuns(q.trim() ? { q: q.trim() } : undefined)
      .then(setRuns)
      .catch(() => {})
      .finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    getAuthConfig()
      .then((cfg) => setRequiresAdminKey(cfg.delete_requires_admin_key))
      .catch(() => {});
  }, []);

  useEffect(() => {
    const timer = setTimeout(() => {
      fetchRuns(query);
    }, query ? 200 : 0);
    return () => clearTimeout(timer);
  }, [query, refreshKey, fetchRuns]);

  const handleConfirmDelete = async () => {
    if (!confirmDeleteRun) return;
    setDeleting(true);
    setDeleteError(null);
    try {
      await deleteRun(confirmDeleteRun.run_id, adminKey || undefined);
      const deletedId = confirmDeleteRun.run_id;
      const deletedName = confirmDeleteRun.name;
      setConfirmDeleteRun(null);
      setAdminKey("");
      fetchRuns(query);
      if (pathname?.startsWith("/run/")) {
        const rawSlug = pathname.slice("/run/".length).split("/")[0];
        let currentSlug = rawSlug;
        try {
          currentSlug = decodeURIComponent(rawSlug);
        } catch {
          // leave rawSlug as fallback
        }
        const matchesId = currentSlug === deletedId;
        const matchesName =
          Boolean(deletedName) &&
          currentSlug.toLowerCase() === deletedName!.toLowerCase();
        if (matchesId || matchesName) {
          router.push("/");
        }
      }
    } catch (e) {
      setDeleteError(e instanceof Error ? e.message : "Failed to delete run");
    } finally {
      setDeleting(false);
    }
  };

  if (loading) {
    return (
      <div className="p-4 text-center">
        <div className="animate-spin rounded-full h-5 w-5 border-2 border-indigo-400 border-t-transparent mx-auto" />
      </div>
    );
  }

  const allStudyTags = Array.from(
    new Set(
      runs
        .map((r) => (r.study_tag || "").trim())
        .filter((t): t is string => Boolean(t))
    )
  ).sort((a, b) => a.localeCompare(b));

  const visibleRuns = selectedTag
    ? runs.filter((r) => (r.study_tag || "").trim().toLowerCase() === selectedTag.toLowerCase())
    : runs;

  const activeRuns = visibleRuns.filter(
    (run) =>
      run.status &&
      run.status !== "completed" &&
      run.status !== "failed"
  );
  const pastRuns = visibleRuns.filter(
    (run) =>
      !run.status ||
      run.status === "completed" ||
      run.status === "failed"
  );

  const currentRunSlug = (() => {
    if (!pathname?.startsWith("/run/")) return null;
    const rawSlug = pathname.slice("/run/".length).split("/")[0];
    try {
      return decodeURIComponent(rawSlug);
    } catch {
      return rawSlug;
    }
  })();

  const isSelectedRun = (run: RunSummary): boolean => {
    if (!currentRunSlug) return false;
    if (currentRunSlug === run.run_id) return true;
    return Boolean(run.name) && currentRunSlug.toLowerCase() === run.name!.toLowerCase();
  };

  return (
    <div className="space-y-3 p-2">
      {/* Search bar */}
      <div className="relative px-1">
        <Search className="w-3.5 h-3.5 text-slate-500 absolute left-3.5 top-1/2 -translate-y-1/2" />
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Search runs..."
          aria-label="Search runs"
          className="w-full bg-slate-800/60 border border-white/10 rounded-lg pl-8 pr-7 py-1.5 text-xs text-slate-200 placeholder-slate-500 focus:ring-1 focus:ring-indigo-500/50 focus:border-indigo-500/50 outline-none"
        />
        {query && (
          <button
            type="button"
            onClick={() => setQuery("")}
            className="absolute right-3 top-1/2 -translate-y-1/2 text-slate-500 hover:text-slate-300 cursor-pointer"
            aria-label="Clear search"
          >
            <X className="w-3 h-3" />
          </button>
        )}
      </div>

      {/* Study tag filter pills */}
      {allStudyTags.length > 0 && (
        <div className="flex flex-wrap gap-1 px-1">
          <button
            type="button"
            onClick={() => setSelectedTag(null)}
            className={`text-[10px] px-2 py-0.5 rounded-full border cursor-pointer ${
              selectedTag === null
                ? "bg-cyan-500/20 text-cyan-200 border-cyan-500/40"
                : "bg-slate-800/60 text-slate-400 border-white/10 hover:text-slate-200"
            }`}
          >
            All
          </button>
          {allStudyTags.map((tag) => (
            <button
              key={tag}
              type="button"
              onClick={() => setSelectedTag((prev) => (prev === tag ? null : tag))}
              className={`text-[10px] font-mono px-2 py-0.5 rounded-full border truncate max-w-[140px] cursor-pointer ${
                selectedTag === tag
                  ? "bg-cyan-500/20 text-cyan-200 border-cyan-500/40"
                  : "bg-slate-800/60 text-slate-400 border-white/10 hover:text-slate-200"
              }`}
            >
              #{tag}
            </button>
          ))}
        </div>
      )}

      {/* Inline delete confirmation */}
      {confirmDeleteRun && (
        <div className="mx-1 p-3 rounded-lg bg-red-950/50 border border-red-500/30 space-y-2 text-xs">
          <p className="text-red-200 font-medium">
            Delete{" "}
            <span className="font-mono">
              {confirmDeleteRun.name || confirmDeleteRun.run_id}
            </span>
            ?
          </p>
          <p className="text-[11px] text-red-300/80">
            This permanently removes its database record, checkpoints, and output files.
          </p>
          {requiresAdminKey && (
            <input
              type="password"
              value={adminKey}
              onChange={(e) => setAdminKey(e.target.value)}
              placeholder="Admin API key"
              className="w-full bg-slate-900/80 border border-red-500/30 rounded px-2.5 py-1 text-xs text-slate-200 placeholder-slate-500 outline-none"
            />
          )}
          {deleteError && (
            <p className="text-[11px] text-red-400">{deleteError}</p>
          )}
          <div className="flex items-center justify-end gap-2 pt-1">
            <button
              type="button"
              onClick={() => {
                setConfirmDeleteRun(null);
                setDeleteError(null);
                setAdminKey("");
              }}
              className="px-2 py-1 rounded bg-white/5 hover:bg-white/10 text-slate-300 cursor-pointer"
            >
              Cancel
            </button>
            <button
              type="button"
              disabled={deleting}
              onClick={handleConfirmDelete}
              className="px-2.5 py-1 rounded bg-red-600/80 hover:bg-red-600 text-white font-medium disabled:opacity-50 cursor-pointer"
            >
              {deleting ? "Deleting..." : "Delete"}
            </button>
          </div>
        </div>
      )}

      {runs.length === 0 ? (
        <div className="p-4 text-center text-xs text-slate-500">
          {query ? "No matching runs." : "No runs found."}
        </div>
      ) : (
        <div className="space-y-4">
          {activeRuns.length > 0 && (
            <div className="space-y-1">
              <p className="text-[10px] uppercase tracking-wider text-emerald-400 font-semibold px-2 pb-1 flex items-center gap-1.5">
                <span className="relative flex h-1.5 w-1.5">
                  <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75" />
                  <span className="relative inline-flex rounded-full h-1.5 w-1.5 bg-emerald-500" />
                </span>
                Active Runs
              </p>
              {activeRuns.map((run) => {
                const selected = isSelectedRun(run);
                return (
                <Link
                  key={run.run_id}
                  href={`/run/${run.run_id}`}
                  aria-current={selected ? "page" : undefined}
                  className={`block px-3 py-2 rounded-lg text-sm transition-colors group border ${
                    selected
                      ? "bg-emerald-500/15 border-emerald-500/35 ring-1 ring-emerald-500/20"
                      : "hover:bg-white/5 bg-emerald-500/5 border-emerald-500/10"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-slate-200 font-medium text-xs truncate group-hover:text-indigo-300 transition-colors">
                      {run.name || run.run_id}
                    </span>
                    <span className="text-[10px] font-medium px-1.5 py-0.5 rounded bg-emerald-500/10 text-emerald-400 border border-emerald-500/20 whitespace-nowrap">
                      {formatActiveStatus(run.status)}
                    </span>
                  </div>
                  {run.name && (
                    <div className="text-[10px] font-mono text-slate-500 truncate">
                      {run.run_id}
                    </div>
                  )}
                  <p className="text-xs text-slate-400 truncate mt-1 pl-1">
                    {run.directive?.slice(0, 50)}
                  </p>
                </Link>
                );
              })}
            </div>
          )}

          <div className="space-y-1">
            <p className="text-[10px] uppercase tracking-wider text-slate-500 font-semibold px-2 pb-1">
              Past Runs
            </p>
            {pastRuns.length === 0 ? (
              <div className="text-[11px] text-slate-600 px-2 py-1 italic">
                No past runs yet.
              </div>
            ) : (
              pastRuns.map((run) => {
                const selected = isSelectedRun(run);
                return (
                <div
                  key={run.run_id}
                  className={`group relative flex items-start rounded-lg transition-colors border ${
                    selected
                      ? "bg-indigo-500/15 border-indigo-500/30"
                      : "border-transparent hover:bg-white/5"
                  }`}
                >
                  <Link
                    href={`/run/${run.run_id}`}
                    aria-current={selected ? "page" : undefined}
                    className="flex-1 min-w-0 px-3 py-2 text-sm"
                  >
                    <div className="flex items-center gap-2 pr-5">
                      <span
                        className="text-xs shrink-0"
                        title={
                          run.status === "failed"
                            ? "Failed"
                            : run.is_approved === true
                              ? "Completed & approved"
                              : run.is_approved === false
                                ? "Completed (not approved by QA)"
                                : "In progress"
                        }
                      >
                        {run.status === "failed"
                          ? "❌"
                          : run.is_approved === true
                            ? "✅"
                            : run.is_approved === false
                              ? "⚠️"
                              : "⏳"}
                      </span>
                      <span className="text-slate-300 font-medium text-xs truncate group-hover:text-indigo-300 transition-colors">
                        {run.name || run.run_id}
                      </span>
                      {run.is_template && (
                        <span
                          title="Pinned Protocol Template"
                          className="text-[10px] shrink-0 text-amber-300"
                        >
                          📌
                        </span>
                      )}
                    </div>
                    {run.name && (
                      <div className="text-[10px] font-mono text-slate-500 truncate pl-5">
                        {run.run_id}
                      </div>
                    )}
                    <p className="text-xs text-slate-500 truncate mt-0.5 pl-5">
                      {run.summary || run.directive?.slice(0, 50)}
                    </p>
                    {run.study_tag && (
                      <div className="pl-5 mt-1">
                        <span className="inline-block text-[10px] font-mono px-1.5 py-0.2 rounded bg-cyan-500/10 text-cyan-300 border border-cyan-500/20 truncate max-w-full">
                          #{run.study_tag}
                        </span>
                      </div>
                    )}
                  </Link>
                  <button
                    type="button"
                    onClick={(e) => {
                      e.preventDefault();
                      e.stopPropagation();
                      setDeleteError(null);
                      setConfirmDeleteRun(run);
                    }}
                    title="Delete run"
                    aria-label={`Delete run ${run.name || run.run_id}`}
                    className="opacity-0 group-hover:opacity-100 focus:opacity-100 p-1.5 mt-1.5 mr-1.5 rounded text-slate-500 hover:text-red-400 hover:bg-red-500/10 transition-all cursor-pointer"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
                );
              })
            )}
          </div>
        </div>
      )}
    </div>
  );
}
