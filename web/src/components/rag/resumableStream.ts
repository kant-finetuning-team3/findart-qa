import type {
  RagRawSseFrame,
  RagRunCancelResponse,
  RagRunStartResponse,
  RagRunStreamErrorCode,
} from "./types";

const DEFAULT_MAX_RECONNECT_ATTEMPTS = 3;
const DEFAULT_BASE_RETRY_DELAY_MS = 500;
const DEFAULT_TERMINAL_EVENTS: readonly string[] = ["done", "error", "cancelled"];

export class RagRunStreamError extends Error {
  readonly code: RagRunStreamErrorCode;
  readonly status?: number;

  constructor(code: RagRunStreamErrorCode, message: string, status?: number) {
    super(message);
    this.name = "RagRunStreamError";
    this.code = code;
    this.status = status;
  }
}

export function parseSseFrame(rawBlock: string): RagRawSseFrame | null {
  if (!rawBlock) return null;
  const normalized = rawBlock.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
  const lines = normalized.split("\n");

  let id: number | null = null;
  let event = "";
  const dataLines: string[] = [];
  let hasField = false;

  for (const line of lines) {
    if (!line || line.startsWith(":")) continue;

    const colonIndex = line.indexOf(":");
    const field = colonIndex === -1 ? line : line.slice(0, colonIndex);
    let value = colonIndex === -1 ? "" : line.slice(colonIndex + 1);
    if (value.startsWith(" ")) {
      value = value.slice(1);
    }

    if (field === "id") {
      hasField = true;
      if (/^\d+$/.test(value.trim())) {
        const parsed = Number.parseInt(value.trim(), 10);
        if (Number.isSafeInteger(parsed) && parsed >= 0) {
          id = parsed;
        }
      }
    } else if (field === "event") {
      hasField = true;
      event = value.trim();
    } else if (field === "data") {
      hasField = true;
      dataLines.push(value);
    }
  }

  if (!hasField || (dataLines.length === 0 && !event)) {
    return null;
  }

  return {
    id,
    event: event || "message",
    data: dataLines.join("\n"),
  };
}

function classifyHttpError(status: number, fallbackMessage: string): RagRunStreamError {
  if (status === 404 || status === 410) {
    return new RagRunStreamError("expired", `Run expired or not found (${status})`, status);
  }
  if (status === 403) {
    return new RagRunStreamError("unauthorized", `Run access denied (${status})`, status);
  }
  return new RagRunStreamError("http", `${fallbackMessage} (${status})`, status);
}

function normalizeEndpoint(endpoint: string): string {
  return endpoint.replace(/\/+$/, "");
}

function sleepAbortable(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) return Promise.resolve();
  return new Promise((resolve) => {
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      resolve();
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

export interface StartRagRunOptions {
  endpoint: string;
  body: Record<string, unknown>;
  headers?: Record<string, string>;
  signal?: AbortSignal;
  fetchImpl?: typeof fetch;
}

export async function startRagRun(options: StartRagRunOptions): Promise<RagRunStartResponse> {
  const fetchFn = options.fetchImpl ?? fetch;
  let res: Response;
  try {
    res = await fetchFn(options.endpoint, {
      method: "POST",
      credentials: "same-origin",
      headers: {
        "Content-Type": "application/json",
        ...options.headers,
      },
      body: JSON.stringify(options.body),
      signal: options.signal,
    });
  } catch (err) {
    if (options.signal?.aborted) {
      throw err;
    }
    throw new RagRunStreamError(
      "network",
      err instanceof Error ? err.message : "Network error while starting run",
    );
  }

  if (!res.ok) {
    throw classifyHttpError(res.status, "Failed to start run");
  }

  let data: unknown;
  try {
    data = await res.json();
  } catch {
    throw new RagRunStreamError("invalid_response", "Invalid response while starting run", res.status);
  }

  if (
    !data ||
    typeof data !== "object" ||
    typeof (data as RagRunStartResponse).run_id !== "string"
  ) {
    throw new RagRunStreamError("invalid_response", "Missing run_id in start response", res.status);
  }

  return data as RagRunStartResponse;
}

export interface SubscribeRagRunOptions {
  runsEndpoint: string;
  runId: string;
  runToken?: string;
  afterSeq?: number;
  headers?: Record<string, string>;
  signal?: AbortSignal;
  maxReconnectAttempts?: number;
  baseRetryDelayMs?: number;
  terminalEvents?: readonly string[];
  fetchImpl?: typeof fetch;
  onFrame: (frame: RagRawSseFrame, seq: number | null) => void;
  onReconnecting?: (attempt: number, maxAttempts: number, lastSeq: number) => void;
  onReconnected?: (attempt: number, lastSeq: number) => void;
}

export interface SubscribeRagRunResult {
  lastSeq: number;
  terminated: boolean;
  terminalEvent: string | null;
}

export async function subscribeRagRun(
  options: SubscribeRagRunOptions,
): Promise<SubscribeRagRunResult> {
  const fetchFn = options.fetchImpl ?? fetch;
  const maxReconnectAttempts = options.maxReconnectAttempts ?? DEFAULT_MAX_RECONNECT_ATTEMPTS;
  const baseRetryDelayMs = options.baseRetryDelayMs ?? DEFAULT_BASE_RETRY_DELAY_MS;
  const terminalSet = new Set(options.terminalEvents ?? DEFAULT_TERMINAL_EVENTS);
  const baseUrl = `${normalizeEndpoint(options.runsEndpoint)}/${encodeURIComponent(options.runId)}/stream`;

  let lastSeq = Math.max(0, Math.floor(options.afterSeq ?? 0));
  let attempt = 0;

  while (true) {
    if (options.signal?.aborted) {
      return { lastSeq, terminated: false, terminalEvent: null };
    }

    const url = `${baseUrl}?after=${lastSeq}`;
    const headers: Record<string, string> = {
      Accept: "text/event-stream",
      ...options.headers,
    };
    if (lastSeq > 0) {
      headers["Last-Event-ID"] = String(lastSeq);
    }
    if (options.runToken) {
      headers["X-Run-Token"] = options.runToken;
    }

    let retryableError: RagRunStreamError | null = null;

    try {
      const res = await fetchFn(url, {
        method: "GET",
        credentials: "same-origin",
        headers,
        signal: options.signal,
      });

      if (!res.ok) {
        const err = classifyHttpError(res.status, "Failed to subscribe run stream");
        // Never retry on 404/410 expired, 403 unauthorized, or other 4xx client errors
        if (res.status >= 400 && res.status < 500) {
          throw err;
        }
        retryableError = err;
      } else if (!res.body) {
        retryableError = new RagRunStreamError("network", "Empty response body for stream", res.status);
      } else {
        if (attempt > 0) {
          const recoveredAttempt = attempt;
          attempt = 0;
          options.onReconnected?.(recoveredAttempt, lastSeq);
        }

        const reader = res.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let buffer = "";
        let terminated = false;
        let terminalEvent: string | null = null;

        const dispatchBlock = (block: string) => {
          const frame = parseSseFrame(block);
          if (!frame) return;
          if (frame.id !== null) {
            if (frame.id <= lastSeq) return;
            lastSeq = frame.id;
          }
          options.onFrame(frame, frame.id);
          if (terminalSet.has(frame.event)) {
            terminated = true;
            terminalEvent = frame.event;
          }
        };

        try {
          while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            buffer = (buffer + decoder.decode(value, { stream: true })).replace(/\r\n/g, "\n");
            const parts = buffer.split("\n\n");
            buffer = parts.pop() ?? "";
            for (const part of parts) {
              dispatchBlock(part);
              if (terminated) break;
            }
            if (terminated) break;
          }

          if (!terminated) {
            const trailing = (buffer + decoder.decode()).replace(/\r\n/g, "\n").trim();
            if (trailing) {
              dispatchBlock(trailing);
            }
          }
        } finally {
          reader.releaseLock();
        }

        if (terminated) {
          return { lastSeq, terminated: true, terminalEvent };
        }
        if (options.signal?.aborted) {
          return { lastSeq, terminated: false, terminalEvent: null };
        }

        retryableError = new RagRunStreamError(
          "network",
          "Stream ended before receiving a terminal event",
        );
      }
    } catch (err) {
      if (options.signal?.aborted) {
        return { lastSeq, terminated: false, terminalEvent: null };
      }
      if (
        err instanceof RagRunStreamError &&
        (err.code === "expired" ||
          err.code === "unauthorized" ||
          (err.status !== undefined && err.status >= 400 && err.status < 500))
      ) {
        throw err;
      }
      retryableError =
        err instanceof RagRunStreamError
          ? err
          : new RagRunStreamError(
              "network",
              err instanceof Error ? err.message : "Network error while reading stream",
            );
    }

    attempt += 1;
    if (attempt > maxReconnectAttempts) {
      throw (
        retryableError ??
        new RagRunStreamError("network", "Stream reconnect attempts exhausted")
      );
    }

    options.onReconnecting?.(attempt, maxReconnectAttempts, lastSeq);
    const delayMs = baseRetryDelayMs * 2 ** (attempt - 1);
    await sleepAbortable(delayMs, options.signal);
  }
}

export interface CancelRagRunOptions {
  runsEndpoint: string;
  runId: string;
  runToken?: string;
  headers?: Record<string, string>;
  signal?: AbortSignal;
  fetchImpl?: typeof fetch;
}

export async function cancelRagRun(options: CancelRagRunOptions): Promise<RagRunCancelResponse> {
  const fetchFn = options.fetchImpl ?? fetch;
  const url = `${normalizeEndpoint(options.runsEndpoint)}/${encodeURIComponent(options.runId)}/cancel`;
  const headers: Record<string, string> = {
    ...options.headers,
  };
  if (options.runToken) {
    headers["X-Run-Token"] = options.runToken;
  }

  let res: Response;
  try {
    res = await fetchFn(url, {
      method: "POST",
      credentials: "same-origin",
      headers,
      signal: options.signal,
    });
  } catch (err) {
    if (options.signal?.aborted) {
      throw err;
    }
    throw new RagRunStreamError(
      "network",
      err instanceof Error ? err.message : "Network error while cancelling run",
    );
  }

  if (!res.ok) {
    throw classifyHttpError(res.status, "Failed to cancel run");
  }

  let data: unknown;
  try {
    data = await res.json();
  } catch {
    throw new RagRunStreamError("invalid_response", "Invalid response while cancelling run", res.status);
  }

  return data as RagRunCancelResponse;
}
