/**
 * WebSocket client for real-time graph execution streaming.
 *
 * Connects to the FastAPI bridge server and dispatches ServerEvent
 * objects to callbacks. Supports sending ClientCommand messages
 * for HITL responses and cancellation.
 */

import type { ClientCommand, ServerEvent } from "./types";
import { getStreamUrl } from "./api";

export type EventCallback = (event: ServerEvent) => void;

export interface ConnectStreamCallbacks {
  onEvent: EventCallback;
  onOpen?: () => void;
  onClose?: (event: CloseEvent) => void;
  onError?: (error: Event) => void;
}

export interface WsClient {
  /** Send a command to the server (HITL response or cancel). */
  send: (command: ClientCommand) => void;
  /** Close the WebSocket connection cleanly (code 1000). */
  close: () => void;
  /** Whether the connection is currently open. */
  isConnected: () => boolean;
}

/**
 * Connect to the run's WebSocket stream (optionally resuming after `lastSeq`).
 */
export function connectStream(
  runId: string,
  callbacks: ConnectStreamCallbacks,
  lastSeq?: number
): WsClient {
  const url = getStreamUrl(runId, lastSeq);
  const ws = new WebSocket(url);

  ws.onopen = () => {
    callbacks.onOpen?.();
  };

  ws.onmessage = (event) => {
    try {
      const data: ServerEvent = JSON.parse(event.data);
      callbacks.onEvent(data);
    } catch (e) {
      console.error("[ws] Failed to parse server event:", e);
    }
  };

  ws.onclose = (event) => {
    callbacks.onClose?.(event);
  };

  ws.onerror = (event) => {
    console.error("[ws] WebSocket error:", event);
    callbacks.onError?.(event);
  };

  return {
    send: (command: ClientCommand) => {
      if (ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify(command));
      } else {
        console.warn("[ws] Cannot send — socket not open");
      }
    },
    close: () => {
      if (
        ws.readyState === WebSocket.OPEN ||
        ws.readyState === WebSocket.CONNECTING
      ) {
        ws.close(1000, "Client closed stream");
      }
    },
    isConnected: () => ws.readyState === WebSocket.OPEN,
  };
}
