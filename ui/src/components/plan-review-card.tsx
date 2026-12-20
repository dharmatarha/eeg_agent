"use client";

/**
 * PlanReviewCard — HITL component for reviewing the analysis plan.
 *
 * Renders the plan as markdown with Approve, Edit/Request Plan Revision, and Reject actions.
 */

import { useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import { useEegSession } from "@/providers/eeg-runtime";

import type { PlanKind } from "@/lib/types";

interface PlanReviewCardProps {
  id: string;
  plan: string;
  requiresAction: boolean;
  planKind?: PlanKind;
}

const LITERATURE_DEFAULTS_FEEDBACK =
  "Please proceed using standard EEG literature defaults for the unspecified parameters and generate the full analysis plan.";

export function PlanReviewCard({
  id,
  plan,
  requiresAction,
  planKind = "plan_ready",
}: PlanReviewCardProps) {
  const { approve, reject, phase, planRejected, messages } = useEegSession();
  const isClarification = planKind === "needs_clarification";
  const [editing, setEditing] = useState(isClarification);
  const [feedback, setFeedback] = useState("");

  const planMessages = messages.filter(
    (m) => m.type === "plan_ready" || m.type === "hitl_required"
  );
  const isLatest =
    planMessages.length === 0 ||
    planMessages[planMessages.length - 1].id === id;
  const isWaiting = phase === "awaiting_hitl" && requiresAction && isLatest;
  const hasApprovalEvidence =
    phase === "executor" ||
    phase === "critic" ||
    phase === "completed" ||
    messages.some(
      (m) =>
        (m.type === "user_submission" && m.content === "✅ Plan approved") ||
        m.type === "code_block"
    );
  const isApprovedCard =
    !isWaiting && isLatest && !planRejected && hasApprovalEvidence;

  const trimmedFeedback = feedback.trim();

  return (
    <div className="rounded-xl border border-white/10 bg-slate-800/60 backdrop-blur overflow-hidden">
      {/* Header */}
      <div
        className={`px-5 py-3 border-b border-white/10 flex items-center justify-between ${
          isClarification
            ? "bg-gradient-to-r from-amber-600/20 to-orange-600/20"
            : "bg-gradient-to-r from-indigo-600/20 to-purple-600/20"
        }`}
      >
        <h3
          className={`text-sm font-semibold flex items-center gap-2 ${
            isClarification ? "text-amber-300" : "text-indigo-300"
          }`}
        >
          <span className="text-lg">{isClarification ? "💬" : "📋"}</span>
          {isClarification ? "Clarification Needed" : "Analysis Plan"}
        </h3>
        {isWaiting && (
          <span className="text-xs px-2 py-1 rounded-full bg-amber-500/20 text-amber-400 animate-pulse font-medium">
            {isClarification ? "Awaiting Answers" : "Awaiting Review"}
          </span>
        )}
        {isApprovedCard && (
          <span className="text-xs px-2 py-1 rounded-full bg-emerald-500/20 text-emerald-400 font-medium">
            ✅ Approved
          </span>
        )}
        {!isLatest && (
          <span className="text-xs px-2 py-1 rounded-full bg-slate-500/20 text-slate-400 font-medium">
            🔄 Revised
          </span>
        )}
        {isLatest && planRejected && (
          <span className="text-xs px-2 py-1 rounded-full bg-red-500/20 text-red-400 font-medium">
            ❌ Rejected
          </span>
        )}
      </div>

      {/* Plan content */}
      <div className="px-5 py-4 max-h-96 overflow-y-auto prose prose-invert prose-sm prose-slate max-w-none">
        <ReactMarkdown
          remarkPlugins={[remarkGfm, remarkMath]}
          rehypePlugins={[rehypeKatex]}
        >
          {plan}
        </ReactMarkdown>
      </div>

      {/* Actions */}
      {isWaiting && (
        <div className="px-5 py-4 border-t border-white/10 space-y-3">
          {isClarification ? (
            <>
              <div className="space-y-2">
                <textarea
                  value={feedback}
                  onChange={(e) => setFeedback(e.target.value)}
                  placeholder="Answer the planner's questions here..."
                  rows={4}
                  className="w-full bg-slate-900/50 border border-amber-500/30 rounded-lg px-3 py-2 text-sm text-slate-200 placeholder-slate-500 outline-none focus:ring-2 focus:ring-amber-500/50 resize-y"
                  autoFocus
                />
              </div>
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  disabled={!trimmedFeedback}
                  onClick={() => {
                    if (!trimmedFeedback) return;
                    approve(trimmedFeedback);
                    setFeedback("");
                  }}
                  className="flex-1 min-w-[200px] py-2 px-4 rounded-lg text-sm font-semibold bg-gradient-to-r from-amber-600 to-orange-500 text-white hover:from-amber-500 hover:to-orange-400 disabled:opacity-40 disabled:cursor-not-allowed transition-all shadow-lg shadow-amber-500/20 cursor-pointer"
                >
                  📨 Send Answers & Generate Plan
                </button>
                <button
                  type="button"
                  onClick={() => {
                    approve(LITERATURE_DEFAULTS_FEEDBACK);
                    setFeedback("");
                  }}
                  className="py-2 px-4 rounded-lg text-sm font-semibold bg-indigo-600/25 text-indigo-200 hover:bg-indigo-600/35 border border-indigo-500/30 transition-all cursor-pointer"
                >
                  ✨ Use Standard Literature Defaults
                </button>
                <button
                  type="button"
                  onClick={reject}
                  className="py-2 px-4 rounded-lg text-sm font-semibold bg-red-600/20 text-red-400 hover:bg-red-600/30 border border-red-500/30 transition-all cursor-pointer"
                >
                  ❌ Cancel Run
                </button>
              </div>
            </>
          ) : (
            <>
              {editing && (
                <div className="space-y-2">
                  <textarea
                    value={feedback}
                    onChange={(e) => setFeedback(e.target.value)}
                    placeholder="Describe the changes or additions you want the Planner to make..."
                    rows={3}
                    className="w-full bg-slate-900/50 border border-white/10 rounded-lg px-3 py-2 text-sm text-slate-200 placeholder-slate-500 outline-none focus:ring-2 focus:ring-indigo-500/50 resize-y"
                    autoFocus
                  />
                </div>
              )}
              <div className="flex gap-2">
                {editing ? (
                  <>
                    <button
                      type="button"
                      disabled={!trimmedFeedback}
                      onClick={() => {
                        if (!trimmedFeedback) return;
                        approve(trimmedFeedback);
                        setEditing(false);
                        setFeedback("");
                      }}
                      className="flex-1 py-2 px-4 rounded-lg text-sm font-semibold bg-gradient-to-r from-indigo-600 to-indigo-500 text-white hover:from-indigo-500 hover:to-indigo-400 disabled:opacity-40 disabled:cursor-not-allowed transition-all shadow-lg shadow-indigo-500/20"
                    >
                      🔄 Request Plan Revision
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setEditing(false);
                        setFeedback("");
                      }}
                      className="py-2 px-4 rounded-lg text-sm font-semibold bg-slate-700 text-slate-300 hover:bg-slate-600 transition-all"
                    >
                      Cancel
                    </button>
                  </>
                ) : (
                  <>
                    <button
                      type="button"
                      onClick={() => approve()}
                      className="flex-1 py-2 px-4 rounded-lg text-sm font-semibold bg-gradient-to-r from-emerald-600 to-emerald-500 text-white hover:from-emerald-500 hover:to-emerald-400 transition-all shadow-lg shadow-emerald-500/20"
                    >
                      ✅ Approve
                    </button>
                    <button
                      type="button"
                      onClick={() => setEditing(true)}
                      className="py-2 px-4 rounded-lg text-sm font-semibold bg-slate-700 text-slate-300 hover:bg-slate-600 transition-all"
                    >
                      ✏️ Edit
                    </button>
                  </>
                )}
                <button
                  type="button"
                  onClick={reject}
                  className="py-2 px-4 rounded-lg text-sm font-semibold bg-red-600/20 text-red-400 hover:bg-red-600/30 border border-red-500/30 transition-all"
                >
                  ❌ Reject
                </button>
              </div>
            </>
          )}
        </div>
      )}
    </div>
  );
}
