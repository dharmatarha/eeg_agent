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
import { getRunState } from "@/lib/api";
import type { EegMessage, RunPhase, ServerEvent } from "@/lib/types";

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
  planRejected: boolean;
  setRunName: (name: string | null) => void;
  setRunSummary: (summary: string | null) => void;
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
  planRejected: false,
  setRunName: () => {},
  setRunSummary: () => {},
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
  const [planRejected, setPlanRejected] = useState(false);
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
          setPhase(event.phase);
          addOrUpdateMessage({
            id,
            role: "assistant",
            type: "status",
            content: event.message,
            metadata: { phase: event.phase },
            timestamp: now,
          });
          break;

        case "plan_ready":
          addOrUpdateMessage({
            id,
            role: "assistant",
            type: "plan_ready",
            content: event.plan,
            timestamp: now,
          });
          break;

        case "hitl_required":
          setPhase("awaiting_hitl");
          addOrUpdateMessage({
            id,
            role: "assistant",
            type: "hitl_required",
            content: event.plan,
            timestamp: now,
          });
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

        case "completed":
          terminalPhaseRef.current = true;
          clearReconnectTimer();
          setPhase("completed");
          setIsRunning(false);
          if (event.summary) {
            setRunSummary(event.summary);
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
          break;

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
          terminalPhaseRef.current = true;
          clearReconnectTimer();
          setPhase("failed");
          setIsRunning(false);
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
    [addOrUpdateMessage, clearReconnectTimer]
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
        const client = connectStream(canonicalRunId, {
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
            const attempt = reconnectAttemptRef.current;
            if (attempt >= MAX_WS_RECONNECTS) {
              // Final state check before reporting connection loss
              getRunState(canonicalRunId)
                .then((latest) => {
                  if (latest.phase === "completed" || latest.phase === "failed") {
                    terminalPhaseRef.current = true;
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
                  if (latest.phase === "completed" || latest.phase === "failed") {
                    terminalPhaseRef.current = true;
                    setPhase(latest.phase as RunPhase);
                    setIsRunning(false);
                    if (latest.summary) setRunSummary(latest.summary);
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
        });
        wsRef.current = client;
      };

      openSocket();
    },
    [addOrUpdateMessage, clearReconnectTimer, handleEvent]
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

      try {
        const runState = await getRunState(newRunId);
        const canonicalRunId = runState.run_id || newRunId;
        activeRunIdRef.current = canonicalRunId;

        const now = new Date();
        const initialMessages: EegMessage[] = [];
        const memoryObj =
          runState.memory && typeof runState.memory === "object"
            ? (runState.memory as Record<string, unknown>)
            : null;
        setRunId(canonicalRunId);
        setRunName(runState.name ?? null);
        setRunSummary(runState.summary ?? null);
        setRunDataPath(runState.state?.data_path ?? null);
        setRunApproved(
          typeof runState.state?.is_approved === "boolean"
            ? runState.state.is_approved
            : null
        );
        setRunTimestamp(
          typeof memoryObj?.timestamp === "string" ? memoryObj.timestamp : null
        );

        if (runState.state?.user_directive) {
          initialMessages.push({
            id: `msg-dir-${Date.now()}`,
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
          initialMessages.push({
            id: `msg-plan-${Date.now()}`,
            role: "assistant",
            type:
              planApproved || runState.phase !== "awaiting_hitl"
                ? "plan_ready"
                : "hitl_required",
            content: runState.state.analysis_plan,
            timestamp: now,
          });
        }

        if (planApproved) {
          initialMessages.push({
            id: `msg-appr-${Date.now()}`,
            role: "user",
            type: "user_submission",
            content: "✅ Plan approved",
            timestamp: now,
          });
        }

        if (runState.state?.executed_code_blocks) {
          runState.state.executed_code_blocks.forEach((block, idx) => {
            initialMessages.push({
              id: `msg-code-${idx}-${Date.now()}`,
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
            initialMessages.push({
              id: `msg-plot-${idx}-${Date.now()}`,
              role: "assistant",
              type: "plot",
              content: `Plot ${idx + 1}`,
              metadata: { base64: plot, index: idx },
              timestamp: now,
            });
          });
        }

        if (runState.state?.critic_feedback) {
          initialMessages.push({
            id: `msg-critic-${Date.now()}`,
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

        // Case A: Run is already completed
        if (runState.phase === "completed") {
          terminalPhaseRef.current = true;
          setMessages(initialMessages);
          setPhase("completed");
          setIsRunning(false);
          setIsConnected(false);
          return;
        }

        // Case B: Run is failed, rejected, cancelled, or was interrupted
        if (runState.phase === "failed") {
          terminalPhaseRef.current = true;
          const wasPlanRejected =
            typeof runState.plan_rejected === "boolean"
              ? runState.plan_rejected
              : !runState.interrupted &&
                !runState.cancelled &&
                !runState.error &&
                runState.state?.is_approved === false &&
                Boolean(runState.state?.analysis_plan) &&
                !(runState.state?.executed_code_blocks?.length);
          setPlanRejected(wasPlanRejected);

          let terminalType: "rejected" | "cancelled" | "error" = "error";
          let terminalMsg: string;
          if (wasPlanRejected) {
            terminalType = "rejected";
            terminalMsg = "❌ Plan rejected by user.";
          } else if (runState.cancelled) {
            terminalType = "cancelled";
            terminalMsg = "Run cancelled.";
          } else if (runState.interrupted) {
            terminalMsg =
              "⚠️ This run was interrupted (the backend process was terminated, likely due to an out-of-memory condition). The run cannot be resumed from this point — please start a new analysis.";
          } else {
            terminalMsg = runState.error
              ? `❌ Run failed: ${runState.error}`
              : "❌ This run failed.";
          }
          initialMessages.push({
            id: `msg-fail-${Date.now()}`,
            role: "assistant",
            type: terminalType,
            content: terminalMsg,
            timestamp: now,
          });
          setMessages(initialMessages);
          setPhase("failed");
          setIsRunning(false);
          setIsConnected(false);
          return;
        }

        // Case C: Active run -> Hydrate history and connect WebSocket using canonical run_id
        setMessages(initialMessages);
        setPhase(runState.phase as RunPhase);
        setIsRunning(true);
        attachWebSocket(canonicalRunId);
      } catch (err) {
        console.error("Failed to connect or hydrate state:", err);
        terminalPhaseRef.current = true;
        setMessages([
          {
            id: `msg-err-${Date.now()}`,
            role: "assistant",
            type: "error",
            content: `❌ Could not load run state: ${err instanceof Error ? err.message : "Unknown error"}`,
            timestamp: new Date(),
          },
        ]);
        setPhase("failed");
        setIsRunning(false);
        setIsConnected(false);
      }
    },
    [attachWebSocket, clearReconnectTimer]
  );

  // --- HITL actions ---
  const approve = useCallback(
    (feedback?: string) => {
      const trimmed = feedback?.trim();
      wsRef.current?.send({
        type: "hitl_response",
        decision: "approve",
        feedback: trimmed || undefined,
      });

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
    },
    [addOrUpdateMessage]
  );

  const reject = useCallback(() => {
    terminalPhaseRef.current = true;
    clearReconnectTimer();
    wsRef.current?.send({ type: "hitl_response", decision: "reject" });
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
  }, [addOrUpdateMessage, clearReconnectTimer]);

  const cancel = useCallback(() => {
    terminalPhaseRef.current = true;
    clearReconnectTimer();
    wsRef.current?.send({ type: "cancel" });
    wsRef.current?.close();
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
    planRejected,
    setRunName,
    setRunSummary,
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
