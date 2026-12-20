"use client";

/**
 * EEG Runtime Provider — bridges the FastAPI WebSocket stream with
 * assistant-ui's ExternalStoreRuntime.
 *
 * Maintains a local messages array, connects to the WebSocket on mount,
 * handles sequence-based deduplication + bounded reconnects, and converts
 * incoming ServerEvents into EegMessages that feed the ExternalStoreRuntime.
 */

import {
  type ReactNode,
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
} from "react";
import {
  useExternalStoreRuntime,
  AssistantRuntimeProvider,
} from "@assistant-ui/react";
import { convertMessage } from "@/lib/convert-message";
import { connectStream, type WsClient } from "@/lib/ws";
import {
  cancelRun,
  getRunState,
  submitHitlDecision,
  type RunStateResponse,
} from "@/lib/api";
import type {
  EegMessage,
  PlanKind,
  ReuseMode,
  RunPhase,
  ServerEvent,
} from "@/lib/types";

// ---------------------------------------------------------------------------
// Context for imperative actions (HITL, cancel, phase tracking)
// ---------------------------------------------------------------------------

interface EegSessionContext {
  runId: string | null;
  runName: string | null;
  runSummary: string | null;
  runDataPath: string | null;
  runApproved: boolean | null;
  runTimestamp: string | null;
  isTemplate: boolean;
  referenceRunId: string | null;
  referenceRunIds: string[];
  referenceRunName: string | null;
  referenceRunNames: Record<string, string>;
  reuseMode: ReuseMode;
  planKind: PlanKind;
  privacyNotice: string | null;
  dismissPrivacyNotice: () => void;
  planRejected: boolean;
  setRunName: (name: string | null) => void;
  setRunSummary: (summary: string | null) => void;
  setIsTemplate: (isTemplate: boolean) => void;
  phase: RunPhase | null;
  isConnected: boolean;
  /** Connect to a run's WebSocket stream. */
  connect: (runId: string) => Promise<void>;
  /** Send an HITL approval (or revision feedback if non-empty). */
  approve: (feedback?: string) => void;
  /** Send an HITL rejection. */
  reject: () => void;
  /** Cancel the current run. */
  cancel: () => void;
  codeBlocks: EegMessage[];
  plots: EegMessage[];
  messages: EegMessage[];
}

const SessionCtx = createContext<EegSessionContext>({
  runId: null,
  runName: null,
  runSummary: null,
  runDataPath: null,
  runApproved: null,
  runTimestamp: null,
  isTemplate: false,
  referenceRunId: null,
  referenceRunIds: [],
  referenceRunName: null,
  referenceRunNames: {},
  reuseMode: "adapt_to_dataset",
  planKind: "plan_ready",
  privacyNotice: null,
  dismissPrivacyNotice: () => {},
  planRejected: false,
  setRunName: () => {},
  setRunSummary: () => {},
  setIsTemplate: () => {},
  phase: null,
  isConnected: false,
  connect: async () => {},
  approve: () => {},
  reject: () => {},
  cancel: () => {},
  codeBlocks: [],
  plots: [],
  messages: [],
});

export const useEegSession = () => useContext(SessionCtx);

// ---------------------------------------------------------------------------
// Provider component
// ---------------------------------------------------------------------------

let msgCounter = 0;
function nextId(): string {
  return `msg-${Date.now()}-${++msgCounter}`;
}

const MAX_WS_RECONNECTS = 3;

function buildHydratedMessages(runState: RunStateResponse): {
  messages: EegMessage[];
  wasPlanRejected: boolean;
} {
  const now = new Date();
  const hydrated: EegMessage[] = [];

  if (runState.state?.user_directive) {
    hydrated.push({
      id: nextId(),
      role: "user",
      type: "user_submission",
      content: runState.state.user_directive,
      timestamp: now,
    });
  }

  const planApproved =
    typeof runState.state?.plan_approved === "boolean"
      ? runState.state.plan_approved
      : Boolean(runState.state?.is_approved) ||
        Boolean(runState.state?.executed_code_blocks?.length) ||
        runState.phase === "executor" ||
        runState.phase === "critic" ||
        runState.phase === "completed";

  if (runState.state?.analysis_plan) {
    const hydratedPlanKind: PlanKind =
      runState.plan_kind === "needs_clarification" ||
      runState.state?.plan_kind === "needs_clarification"
        ? "needs_clarification"
        : "plan_ready";
    hydrated.push({
      id: nextId(),
      role: "assistant",
      type:
        planApproved || runState.phase !== "awaiting_hitl"
          ? "plan_ready"
          : "hitl_required",
      content: runState.state.analysis_plan,
      metadata: { planKind: hydratedPlanKind },
      timestamp: now,
    });
  }

  if (planApproved) {
    hydrated.push({
      id: nextId(),
      role: "user",
      type: "user_submission",
      content: "✅ Plan approved",
      timestamp: now,
    });
  }

  if (runState.state?.executed_code_blocks) {
    runState.state.executed_code_blocks.forEach((block, idx) => {
      hydrated.push({
        id: nextId(),
        role: "assistant",
        type: "code_block",
        content: block.code,
        metadata: {
          code: block.code,
          logs: block.logs,
          error: block.error,
          index: idx,
        },
        timestamp: now,
      });
    });
  }

  if (runState.state?.generated_plots) {
    runState.state.generated_plots.forEach((plot, idx) => {
      hydrated.push({
        id: nextId(),
        role: "assistant",
        type: "plot",
        content: `Plot ${idx + 1}`,
        metadata: { base64: plot, index: idx },
        timestamp: now,
      });
    });
  }

  if (runState.state?.critic_feedback) {
    hydrated.push({
      id: nextId(),
      role: "assistant",
      type: "critic_verdict",
      content: runState.state.critic_feedback,
      metadata: {
        approved: runState.state.is_approved || false,
        feedback: runState.state.critic_feedback,
      },
      timestamp: now,
    });
  }

  let wasPlanRejected = false;
  if (runState.phase === "failed") {
    wasPlanRejected =
      typeof runState.plan_rejected === "boolean"
        ? runState.plan_rejected
        : !runState.interrupted &&
          !runState.cancelled &&
          !runState.error &&
          runState.state?.is_approved === false &&
          Boolean(runState.state?.analysis_plan) &&
          !(runState.state?.executed_code_blocks?.length);

    let terminalType: "rejected" | "cancelled" | "error" = "error";
    let terminalMsg: string;
    if (wasPlanRejected) {
      terminalType = "rejected";
      terminalMsg = "Plan rejected by user.";
    } else if (runState.cancelled) {
      terminalType = "cancelled";
      terminalMsg = "Run cancelled.";
    } else if (runState.interrupted) {
      terminalMsg =
        "⚠️ This run was interrupted (the backend process was terminated, likely due to an out-of-memory condition). The run cannot be resumed from this point — please start a new analysis.";
    } else {
      terminalMsg = runState.error
        ? `Run failed: ${runState.error}`
        : "This run failed.";
    }
    hydrated.push({
      id: nextId(),
      role: "assistant",
      type: terminalType,
      content: terminalMsg,
      timestamp: now,
    });
  }

  return { messages: hydrated, wasPlanRejected };
}

export function EegRuntimeProvider({ children }: { children: ReactNode }) {
  const [messages, setMessages] = useState<EegMessage[]>([]);
  const [isRunning, setIsRunning] = useState(false);
  const [phase, setPhase] = useState<RunPhase | null>(null);
  const [runId, setRunId] = useState<string | null>(null);
  const [runName, setRunName] = useState<string | null>(null);
  const [runSummary, setRunSummary] = useState<string | null>(null);
  const [runDataPath, setRunDataPath] = useState<string | null>(null);
  const [runApproved, setRunApproved] = useState<boolean | null>(null);
  const [runTimestamp, setRunTimestamp] = useState<string | null>(null);
  const [isTemplate, setIsTemplate] = useState(false);
  const [referenceRunId, setReferenceRunId] = useState<string | null>(null);
  const [referenceRunIds, setReferenceRunIds] = useState<string[]>([]);
  const [referenceRunName, setReferenceRunName] = useState<string | null>(null);
  const [referenceRunNames, setReferenceRunNames] = useState<Record<string, string>>({});
  const [reuseMode, setReuseMode] = useState<ReuseMode>("adapt_to_dataset");
  const [planKind, setPlanKind] = useState<PlanKind>("plan_ready");
  const [privacyNotice, setPrivacyNotice] = useState<string | null>(null);
  const [planRejected, setPlanRejected] = useState(false);
  const dismissPrivacyNotice = useCallback(() => setPrivacyNotice(null), []);
  const [isConnected, setIsConnected] = useState(false);

  const wsRef = useRef<WsClient | null>(null);
  const lastSeqRef = useRef<number>(0);
  const reconnectAttemptRef = useRef<number>(0);
  const reconnectTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const terminalPhaseRef = useRef<boolean>(false);
  const activeRunIdRef = useRef<string | null>(null);

  const clearReconnectTimer = useCallback(() => {
    if (reconnectTimerRef.current !== null) {
      clearTimeout(reconnectTimerRef.current);
      reconnectTimerRef.current = null;
    }
  }, []);

  // Clean up WebSocket and pending reconnects on unmount
  useEffect(() => {
    return () => {
      terminalPhaseRef.current = true;
      clearReconnectTimer();
      wsRef.current?.close();
      wsRef.current = null;
    };
  }, [clearReconnectTimer]);

  // --- Helper to append or update a message (deduplication) ---
  const addOrUpdateMessage = useCallback((msg: EegMessage) => {
    setMessages((prev) => {
      // 1. For code blocks, deduplicate by index
      if (msg.type === "code_block") {
        const idx = msg.metadata?.index;
        const existing = prev.findIndex(
          (m) => m.type === "code_block" && m.metadata?.index === idx
        );
        if (existing !== -1) {
          const next = [...prev];
          next[existing] = {
            ...next[existing],
            content: msg.content,
            metadata: msg.metadata,
          };
          return next;
        }
      }
      // 2. For plots, deduplicate by index
      if (msg.type === "plot") {
        const idx = msg.metadata?.index;
        const existing = prev.findIndex(
          (m) => m.type === "plot" && m.metadata?.index === idx
        );
        if (existing !== -1) {
          const next = [...prev];
          next[existing] = {
            ...next[existing],
            content: msg.content,
            metadata: msg.metadata,
          };
          return next;
        }
      }
      // 3. For plan_ready and hitl_required, deduplicate only within the same planning turn
      if (msg.type === "plan_ready" || msg.type === "hitl_required") {
        let lastPlanIdx = -1;
        for (let i = prev.length - 1; i >= 0; i--) {
          if (
            prev[i].type === "plan_ready" ||
            prev[i].type === "hitl_required"
          ) {
            lastPlanIdx = i;
            break;
          }
        }

        if (lastPlanIdx !== -1) {
          const hasUserMsgAfter = prev
            .slice(lastPlanIdx + 1)
            .some((m) => m.role === "user");
          if (!hasUserMsgAfter) {
            const next = [...prev];
            next[lastPlanIdx] = {
              ...next[lastPlanIdx],
              type: msg.type,
              content: msg.content,
            };
            return next;
          }
        }
      }
      // 4. For critic verdicts, deduplicate by attempt number (preserving retry history)
      if (msg.type === "critic_verdict") {
        const attempt = msg.metadata?.attempt;
        const existing =
          attempt !== undefined
            ? prev.findIndex(
                (m) =>
                  m.type === "critic_verdict" &&
                  m.metadata?.attempt === attempt
              )
            : prev.findIndex(
                (m) =>
                  m.type === "critic_verdict" &&
                  m.content === msg.content &&
                  m.metadata?.approved === msg.metadata?.approved
              );
        if (existing !== -1) {
          const next = [...prev];
          next[existing] = {
            ...next[existing],
            content: msg.content,
            metadata: msg.metadata,
          };
          return next;
        }
      }
      // 5. For user submissions, avoid duplicating immediate optimistic echo
      if (msg.type === "user_submission") {
        const existing = prev.find(
          (m) => m.type === "user_submission" && m.content === msg.content
        );
        if (existing) return prev;
      }
      // 6. Otherwise, append
      return [...prev, msg];
    });
  }, []);

  // --- Hydrate metadata + messages from RunStateResponse ---
  const applyHydratedState = useCallback((runState: RunStateResponse) => {
    const memoryObj =
      runState.memory && typeof runState.memory === "object"
        ? (runState.memory as Record<string, unknown>)
        : null;
    setRunName(runState.name ?? null);
    setRunSummary(runState.summary ?? null);
    setRunDataPath(runState.state?.data_path ?? null);
    setRunApproved(
      typeof runState.state?.is_approved === "boolean"
        ? runState.state.is_approved
        : null
    );
    setRunTimestamp(
      typeof runState.timestamp === "string"
        ? runState.timestamp
        : typeof memoryObj?.timestamp === "string"
          ? memoryObj.timestamp
          : null
    );
    const rawMemRefId = typeof memoryObj?.reference_run_id === "string" ? memoryObj.reference_run_id : null;
    const rawMemTpl = typeof memoryObj?.is_template === "boolean" ? memoryObj.is_template : false;
    const resolvedRefId = runState.reference_run_id ?? rawMemRefId ?? null;
    const resolvedRefIds =
      runState.reference_run_ids && runState.reference_run_ids.length > 0
        ? runState.reference_run_ids
        : resolvedRefId
          ? [resolvedRefId]
          : [];
    setIsTemplate(Boolean(runState.is_template ?? rawMemTpl));
    setReferenceRunId(resolvedRefId);
    setReferenceRunIds(resolvedRefIds);
    setReferenceRunName(runState.reference_run_name ?? null);
    setReferenceRunNames(runState.reference_run_names ?? {});
    setReuseMode(
      runState.reuse_mode === "strict_replicate"
        ? "strict_replicate"
        : runState.reuse_mode === "followup_derivatives"
          ? "followup_derivatives"
          : "adapt_to_dataset"
    );
    setPlanKind(
      runState.plan_kind === "needs_clarification" ||
        runState.state?.plan_kind === "needs_clarification"
        ? "needs_clarification"
        : "plan_ready"
    );
    const hydratedPrivacy =
      runState.privacy_notice || runState.state?.privacy_notice || null;
    setPrivacyNotice(hydratedPrivacy ? String(hydratedPrivacy) : null);
    const { messages: hydrated, wasPlanRejected } = buildHydratedMessages(runState);
    setPlanRejected(wasPlanRejected);
    setMessages(hydrated);
  }, []);

  const rehydrateTerminalOrError = useCallback(
    async (canonicalRunId: string, fallbackMessage: string) => {
      terminalPhaseRef.current = true;
      clearReconnectTimer();
      try {
        const latest = await getRunState(canonicalRunId);
        if (activeRunIdRef.current !== canonicalRunId) return;
        if (latest.phase === "completed" || latest.phase === "failed") {
          applyHydratedState(latest);
          setPhase(latest.phase as RunPhase);
          setIsRunning(false);
          return;
        }
      } catch {
        if (activeRunIdRef.current !== canonicalRunId) return;
      }
      setPhase("failed");
      setIsRunning(false);
      addOrUpdateMessage({
        id: nextId(),
        role: "assistant",
        type: "error",
        content: fallbackMessage,
        timestamp: new Date(),
      });
    },
    [addOrUpdateMessage, applyHydratedState, clearReconnectTimer]
  );

  // --- Handle incoming server events ---
  const handleEvent = useCallback(
    (event: ServerEvent) => {
      if (typeof event.seq === "number") {
        if (event.seq <= lastSeqRef.current) {
          return;
        }
        lastSeqRef.current = event.seq;
      }

      const id = nextId();
      const now = new Date();

      switch (event.type) {
        case "status":
          if (event.phase !== "completed" && event.phase !== "failed") {
            setPhase(event.phase);
          }
          addOrUpdateMessage({
            id,
            role: "assistant",
            type: "status",
            content: event.message,
            metadata: { phase: event.phase },
            timestamp: now,
          });
          break;

        case "plan_ready": {
          const kind: PlanKind =
            event.plan_kind === "needs_clarification"
              ? "needs_clarification"
              : "plan_ready";
          setPlanKind(kind);
          addOrUpdateMessage({
            id,
            role: "assistant",
            type: "plan_ready",
            content: event.plan,
            metadata: { planKind: kind },
            timestamp: now,
          });
          break;
        }

        case "hitl_required": {
          const kind: PlanKind =
            event.plan_kind === "needs_clarification"
              ? "needs_clarification"
              : "plan_ready";
          setPlanKind(kind);
          setPhase("awaiting_hitl");
          addOrUpdateMessage({
            id,
            role: "assistant",
            type: "hitl_required",
            content: event.plan,
            metadata: { planKind: kind },
            timestamp: now,
          });
          break;
        }

        case "privacy_notice":
          setPrivacyNotice(event.message);
          break;

        case "code_block":
          addOrUpdateMessage({
            id,
            role: "assistant",
            type: "code_block",
            content: event.code,
            metadata: {
              code: event.code,
              logs: event.logs,
              error: event.error,
              index: event.index,
            },
            timestamp: now,
          });
          break;

        case "plot":
          addOrUpdateMessage({
            id,
            role: "assistant",
            type: "plot",
            content: `Plot ${event.index + 1}`,
            metadata: { base64: event.base64, index: event.index },
            timestamp: now,
          });
          break;

        case "critic_verdict":
          setPhase("critic");
          setRunApproved(event.approved);
          addOrUpdateMessage({
            id,
            role: "assistant",
            type: "critic_verdict",
            content: event.feedback,
            metadata: {
              approved: event.approved,
              feedback: event.feedback,
              attempt: event.attempt,
            },
            timestamp: now,
          });
          break;

        case "completed": {
          terminalPhaseRef.current = true;
          clearReconnectTimer();
          setPhase("completed");
          setIsRunning(false);
          if (event.summary !== undefined) {
            setRunSummary(event.summary ?? null);
          }
          if (typeof event.is_approved === "boolean") {
            setRunApproved(event.is_approved);
          }
          if (event.data_path) {
            setRunDataPath(event.data_path);
          }
          if (event.timestamp) {
            setRunTimestamp(event.timestamp);
          }
          addOrUpdateMessage({
            id,
            role: "assistant",
            type: "completed",
            content: "Analysis complete",
            metadata: {
              thread_id: event.thread_id,
              artifacts: event.artifacts,
            },
            timestamp: now,
          });
          const completedRunId = activeRunIdRef.current || event.thread_id;
          if (completedRunId) {
            void getRunState(completedRunId)
              .then((latest) => {
                if (activeRunIdRef.current === completedRunId) {
                  applyHydratedState(latest);
                }
              })
              .catch(() => {});
          }
          break;
        }

        case "rejected":
          terminalPhaseRef.current = true;
          clearReconnectTimer();
          setPlanRejected(true);
          setPhase("failed");
          setIsRunning(false);
          addOrUpdateMessage({
            id,
            role: "assistant",
            type: "rejected",
            content: event.message || "Plan rejected by user.",
            metadata: { thread_id: event.thread_id },
            timestamp: now,
          });
          break;

        case "cancelled":
          terminalPhaseRef.current = true;
          clearReconnectTimer();
          setPhase("failed");
          setIsRunning(false);
          if (event.summary !== undefined) {
            setRunSummary(event.summary ?? null);
          }
          if (event.timestamp) {
            setRunTimestamp(event.timestamp);
          }
          addOrUpdateMessage({
            id,
            role: "assistant",
            type: "cancelled",
            content: event.message || "Run cancelled.",
            metadata: { thread_id: event.thread_id },
            timestamp: now,
          });
          break;

        case "error":
          if (event.code === "run_not_active" && activeRunIdRef.current) {
            void rehydrateTerminalOrError(activeRunIdRef.current, event.message);
            break;
          }
          terminalPhaseRef.current = true;
          clearReconnectTimer();
          setPhase("failed");
          setIsRunning(false);
          if (event.summary !== undefined) {
            setRunSummary(event.summary ?? null);
          }
          if (event.timestamp) {
            setRunTimestamp(event.timestamp);
          }
          addOrUpdateMessage({
            id,
            role: "assistant",
            type: "error",
            content: event.message,
            timestamp: now,
          });
          break;
      }
    },
    [addOrUpdateMessage, applyHydratedState, clearReconnectTimer, rehydrateTerminalOrError]
  );

  // --- Attach WebSocket stream with bounded auto-reconnect ---
  const attachWebSocket = useCallback(
    (canonicalRunId: string) => {
      const openSocket = () => {
        if (
          terminalPhaseRef.current ||
          activeRunIdRef.current !== canonicalRunId
        ) {
          return;
        }
        wsRef.current?.close();
        const client = connectStream(
          canonicalRunId,
          {
            onOpen: () => {
              reconnectAttemptRef.current = 0;
              setIsConnected(true);
            },
            onEvent: handleEvent,
            onClose: (closeEvent) => {
              setIsConnected(false);
              if (
                terminalPhaseRef.current ||
                closeEvent.code === 1000 ||
                activeRunIdRef.current !== canonicalRunId
              ) {
                return;
              }
              if (closeEvent.code === 1008) {
                void rehydrateTerminalOrError(
                  canonicalRunId,
                  "Run is no longer active."
                );
                return;
              }
              const attempt = reconnectAttemptRef.current;
              if (attempt >= MAX_WS_RECONNECTS) {
                // Final state check before reporting connection loss
                getRunState(canonicalRunId)
                  .then((latest) => {
                    if (activeRunIdRef.current !== canonicalRunId) return;
                    if (latest.phase === "completed" || latest.phase === "failed") {
                      terminalPhaseRef.current = true;
                      applyHydratedState(latest);
                      setPhase(latest.phase as RunPhase);
                      setIsRunning(false);
                      return;
                    }
                    setIsRunning(false);
                    addOrUpdateMessage({
                      id: nextId(),
                      role: "assistant",
                      type: "error",
                      content:
                        "Lost WebSocket connection while the run is still active. Refresh the page to reconnect.",
                      timestamp: new Date(),
                    });
                  })
                  .catch(() => {
                    if (activeRunIdRef.current !== canonicalRunId) return;
                    setIsRunning(false);
                    addOrUpdateMessage({
                      id: nextId(),
                      role: "assistant",
                      type: "error",
                      content: "Lost connection to server.",
                      timestamp: new Date(),
                    });
                  });
                return;
              }

              reconnectAttemptRef.current = attempt + 1;
              const delayMs = 1000 * Math.pow(2, attempt);
              clearReconnectTimer();
              reconnectTimerRef.current = setTimeout(() => {
                getRunState(canonicalRunId)
                  .then((latest) => {
                    if (activeRunIdRef.current !== canonicalRunId) return;
                    if (latest.phase === "completed" || latest.phase === "failed") {
                      terminalPhaseRef.current = true;
                      applyHydratedState(latest);
                      setPhase(latest.phase as RunPhase);
                      setIsRunning(false);
                      return;
                    }
                    openSocket();
                  })
                  .catch(() => {
                    openSocket();
                  });
              }, delayMs);
            },
            onError: () => {
              // Transient error: let onClose drive reconnect without falsely failing the backend run
              setIsConnected(false);
            },
          },
          lastSeqRef.current
        );
        wsRef.current = client;
      };

      openSocket();
    },
    [
      addOrUpdateMessage,
      applyHydratedState,
      clearReconnectTimer,
      handleEvent,
      rehydrateTerminalOrError,
    ]
  );

  // --- Connect to a run's state & WebSocket ---
  const connect = useCallback(
    async (newRunId: string) => {
      clearReconnectTimer();
      wsRef.current?.close();
      wsRef.current = null;
      lastSeqRef.current = 0;
      reconnectAttemptRef.current = 0;
      terminalPhaseRef.current = false;
      activeRunIdRef.current = newRunId;
      setPlanRejected(false);
      setIsConnected(false);
      setRunId(newRunId);
      setRunName(null);
      setRunSummary(null);
      setRunDataPath(null);
      setRunApproved(null);
      setRunTimestamp(null);
      setIsTemplate(false);
      setReferenceRunId(null);
      setReferenceRunIds([]);
      setReferenceRunName(null);
      setReferenceRunNames({});
      setReuseMode("adapt_to_dataset");
      setPhase(null);
      setMessages([]);

      try {
        const runState = await getRunState(newRunId);
        // Guard against stale async resolution if user navigated to another run
        if (activeRunIdRef.current !== newRunId) {
          return;
        }
        const canonicalRunId = runState.run_id || newRunId;
        activeRunIdRef.current = canonicalRunId;

        setRunId(canonicalRunId);
        applyHydratedState(runState);

        // Case A: Run is already completed
        if (runState.phase === "completed") {
          terminalPhaseRef.current = true;
          setPhase("completed");
          setIsRunning(false);
          setIsConnected(false);
          return;
        }

        // Case B: Run is failed, rejected, cancelled, or was interrupted
        if (runState.phase === "failed") {
          terminalPhaseRef.current = true;
          setPhase("failed");
          setIsRunning(false);
          setIsConnected(false);
          return;
        }

        // Case C: Active run -> Hydrate history and connect WebSocket using canonical run_id
        setPhase(runState.phase as RunPhase);
        setIsRunning(true);
        attachWebSocket(canonicalRunId);
      } catch (err) {
        if (activeRunIdRef.current !== newRunId) {
          return;
        }
        console.error("Failed to connect or hydrate state:", err);
        terminalPhaseRef.current = true;
        setMessages([
          {
            id: `msg-err-${Date.now()}`,
            role: "assistant",
            type: "error",
            content: `Could not load run state: ${err instanceof Error ? err.message : "Unknown error"}`,
            timestamp: new Date(),
          },
        ]);
        setPhase("failed");
        setIsRunning(false);
        setIsConnected(false);
      }
    },
    [applyHydratedState, attachWebSocket, clearReconnectTimer]
  );

  // --- HITL actions (WS primary + REST fallback if socket is closed/reconnecting) ---
  const approve = useCallback(
    (feedback?: string) => {
      const trimmed = feedback?.trim();
      const applyOptimisticApprove = () => {
        if (trimmed) {
          setPhase("planner");
          addOrUpdateMessage({
            id: nextId(),
            role: "user",
            type: "user_submission",
            content: `✏️ Requested plan revision: ${trimmed}`,
            timestamp: new Date(),
          });
        } else {
          setPhase("executor");
          addOrUpdateMessage({
            id: nextId(),
            role: "user",
            type: "user_submission",
            content: "✅ Plan approved",
            timestamp: new Date(),
          });
        }
      };

      if (wsRef.current?.isConnected()) {
        wsRef.current.send({
          type: "hitl_response",
          decision: "approve",
          feedback: trimmed || undefined,
        });
        applyOptimisticApprove();
        return;
      }

      const targetRunId = activeRunIdRef.current;
      if (!targetRunId) return;
      void submitHitlDecision(targetRunId, "approve", trimmed || undefined)
        .then(() => {
          if (activeRunIdRef.current === targetRunId) {
            applyOptimisticApprove();
          }
        })
        .catch((err) => {
          addOrUpdateMessage({
            id: nextId(),
            role: "assistant",
            type: "error",
            content: `Failed to submit plan decision: ${err instanceof Error ? err.message : "Connection unavailable"}`,
            timestamp: new Date(),
          });
        });
    },
    [addOrUpdateMessage]
  );

  const reject = useCallback(() => {
    const applyOptimisticReject = () => {
      terminalPhaseRef.current = true;
      clearReconnectTimer();
      setPlanRejected(true);
      setPhase("failed");
      setIsRunning(false);
      addOrUpdateMessage({
        id: nextId(),
        role: "user",
        type: "user_submission",
        content: "❌ Plan rejected",
        timestamp: new Date(),
      });
    };

    if (wsRef.current?.isConnected()) {
      wsRef.current.send({ type: "hitl_response", decision: "reject" });
      applyOptimisticReject();
      return;
    }

    const targetRunId = activeRunIdRef.current;
    if (!targetRunId) return;
    void submitHitlDecision(targetRunId, "reject")
      .then(() => {
        if (activeRunIdRef.current === targetRunId) {
          applyOptimisticReject();
        }
      })
      .catch((err) => {
        addOrUpdateMessage({
          id: nextId(),
          role: "assistant",
          type: "error",
          content: `Failed to reject plan: ${err instanceof Error ? err.message : "Connection unavailable"}`,
          timestamp: new Date(),
        });
      });
  }, [addOrUpdateMessage, clearReconnectTimer]);

  const cancel = useCallback(() => {
    clearReconnectTimer();
    const targetRunId = activeRunIdRef.current;
    if (wsRef.current?.isConnected()) {
      wsRef.current.send({ type: "cancel" });
      setTimeout(() => {
        if (!terminalPhaseRef.current && activeRunIdRef.current === targetRunId) {
          terminalPhaseRef.current = true;
          wsRef.current?.close();
          setIsConnected(false);
          setIsRunning(false);
          setPhase("failed");
        }
      }, 2000);
      return;
    }
    terminalPhaseRef.current = true;
    if (targetRunId) {
      void cancelRun(targetRunId).catch(() => {});
    }
    setIsConnected(false);
    setIsRunning(false);
    setPhase("failed");
  }, [clearReconnectTimer]);

  const codeBlocks = messages.filter((m) => m.type === "code_block");
  const plots = messages.filter((m) => m.type === "plot");
  const chatMessages = messages.filter(
    (m) =>
      m.type !== "code_block" &&
      m.type !== "plot" &&
      !(
        m.type === "status" &&
        (m.metadata?.phase === "executor" || m.metadata?.phase === "critic")
      )
  );

  // --- assistant-ui runtime ---
  const onNew = useCallback(async () => {
    // The composer is disabled during EEG runs; the only "new message"
    // interaction is the initial form submission, handled outside the runtime.
  }, []);

  const runtime = useExternalStoreRuntime({
    isRunning,
    messages: chatMessages,
    convertMessage,
    onNew,
  });

  const sessionCtx: EegSessionContext = {
    runId,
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
    planKind,
    privacyNotice,
    dismissPrivacyNotice,
    planRejected,
    setRunName,
    setRunSummary,
    setIsTemplate,
    phase,
    isConnected,
    connect,
    approve,
    reject,
    cancel,
    codeBlocks,
    plots,
    messages,
  };

  return (
    <SessionCtx.Provider value={sessionCtx}>
      <AssistantRuntimeProvider runtime={runtime}>
        {children}
      </AssistantRuntimeProvider>
    </SessionCtx.Provider>
  );
}
