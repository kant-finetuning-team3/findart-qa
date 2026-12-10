import type { RagThreadDetail, RagThreadSummary } from "./types";

export const DEFAULT_THREADS_ENDPOINT = "/api/rag/threads";
export const DEFAULT_THREAD_QUERY_PARAM = "thread";
export const DEFAULT_LEGACY_STORAGE_KEYS: readonly string[] = [
  "orae:rag-portal:threads:v1",
  "orae:rag-portal:threads:v1:active",
];

export interface StorageRemoveLike {
  removeItem(key: string): void;
}

export interface UrlLocationLike {
  pathname: string;
  search: string;
  hash: string;
}

export interface UrlHistoryLike {
  replaceState(data: unknown, unused: string, url?: string | URL | null): void;
}

export interface UrlWindowLike {
  location: UrlLocationLike;
  history: UrlHistoryLike;
}

export interface RagThreadClientOptions {
  endpoint?: string;
  headers?: Record<string, string>;
  signal?: AbortSignal;
  fetchImpl?: typeof fetch;
}

export interface WriteThreadIdToUrlOptions {
  paramName?: string;
  windowLike?: UrlWindowLike | null;
}

export class RagThreadClientError extends Error {
  readonly status?: number;

  constructor(message: string, status?: number) {
    super(message);
    this.name = "RagThreadClientError";
    this.status = status;
  }
}

function normalizeEndpoint(endpoint?: string): string {
  const trimmed = endpoint?.trim();
  if (!trimmed) return DEFAULT_THREADS_ENDPOINT;
  return trimmed.replace(/\/+$/, "") || DEFAULT_THREADS_ENDPOINT;
}

export async function listRagThreads(
  options: RagThreadClientOptions = {},
): Promise<RagThreadSummary[]> {
  const fetchFn = options.fetchImpl ?? fetch;
  const url = normalizeEndpoint(options.endpoint);
  const res = await fetchFn(url, {
    method: "GET",
    credentials: "same-origin",
    headers: {
      Accept: "application/json",
      ...options.headers,
    },
    signal: options.signal,
  });

  if (!res.ok) {
    throw new RagThreadClientError(
      `Failed to list threads (${res.status})`,
      res.status,
    );
  }

  let data: unknown;
  try {
    data = await res.json();
  } catch {
    throw new RagThreadClientError("Invalid thread list response", res.status);
  }

  if (Array.isArray(data)) {
    return data as RagThreadSummary[];
  }
  if (
    data &&
    typeof data === "object" &&
    Array.isArray((data as { threads?: unknown }).threads)
  ) {
    return (data as { threads: RagThreadSummary[] }).threads;
  }
  return [];
}

export async function fetchRagThread(
  threadId: string,
  options: RagThreadClientOptions = {},
): Promise<RagThreadDetail | null> {
  const trimmedId = threadId.trim();
  if (!trimmedId) return null;

  const fetchFn = options.fetchImpl ?? fetch;
  const url = `${normalizeEndpoint(options.endpoint)}/${encodeURIComponent(trimmedId)}`;
  const res = await fetchFn(url, {
    method: "GET",
    credentials: "same-origin",
    headers: {
      Accept: "application/json",
      ...options.headers,
    },
    signal: options.signal,
  });

  if (res.status === 404) {
    return null;
  }
  if (!res.ok) {
    throw new RagThreadClientError(
      `Failed to fetch thread (${res.status})`,
      res.status,
    );
  }

  let data: unknown;
  try {
    data = await res.json();
  } catch {
    throw new RagThreadClientError("Invalid thread detail response", res.status);
  }

  if (
    !data ||
    typeof data !== "object" ||
    typeof (data as RagThreadDetail).thread_id !== "string" ||
    !Array.isArray((data as RagThreadDetail).turns)
  ) {
    throw new RagThreadClientError("Malformed thread detail response", res.status);
  }

  return data as RagThreadDetail;
}

export async function deleteRagThread(
  threadId: string,
  options: RagThreadClientOptions = {},
): Promise<boolean> {
  const trimmedId = threadId.trim();
  if (!trimmedId) return false;

  const fetchFn = options.fetchImpl ?? fetch;
  const url = `${normalizeEndpoint(options.endpoint)}/${encodeURIComponent(trimmedId)}`;
  const res = await fetchFn(url, {
    method: "DELETE",
    credentials: "same-origin",
    headers: {
      Accept: "application/json",
      ...options.headers,
    },
    signal: options.signal,
  });

  if (res.status === 404) {
    return false;
  }
  if (!res.ok) {
    throw new RagThreadClientError(
      `Failed to delete thread (${res.status})`,
      res.status,
    );
  }

  try {
    const data = (await res.json()) as { deleted?: unknown };
    if (typeof data?.deleted === "boolean") {
      return data.deleted;
    }
  } catch {
    // 204 or non-JSON 200 still counts as deleted
  }
  return true;
}

export function readThreadIdFromUrl(
  paramName: string = DEFAULT_THREAD_QUERY_PARAM,
  locationLike?: Pick<UrlLocationLike, "search"> | null,
): string | null {
  const target =
    locationLike !== undefined
      ? locationLike
      : typeof window !== "undefined"
        ? window.location
        : null;
  if (!target) return null;

  try {
    const params = new URLSearchParams(target.search);
    const value = params.get(paramName)?.trim();
    return value && value.length > 0 ? value : null;
  } catch {
    return null;
  }
}

export function writeThreadIdToUrl(
  threadId: string | null,
  options: WriteThreadIdToUrlOptions = {},
): void {
  const paramName = options.paramName ?? DEFAULT_THREAD_QUERY_PARAM;
  const target =
    options.windowLike !== undefined
      ? options.windowLike
      : typeof window !== "undefined"
        ? window
        : null;
  if (!target?.location || !target?.history) return;

  try {
    const params = new URLSearchParams(target.location.search);
    const trimmed = threadId?.trim() ?? "";
    if (trimmed.length > 0) {
      params.set(paramName, trimmed);
    } else {
      params.delete(paramName);
    }

    const query = params.toString();
    const nextUrl = `${target.location.pathname}${query ? `?${query}` : ""}${target.location.hash}`;
    const currentUrl = `${target.location.pathname}${target.location.search}${target.location.hash}`;
    if (nextUrl !== currentUrl) {
      target.history.replaceState(null, "", nextUrl);
    }
  } catch {
    // ignore history security errors
  }
}

export function clearLegacyRagThreadStorage(
  keys: readonly string[] = DEFAULT_LEGACY_STORAGE_KEYS,
  storage?: StorageRemoveLike | null,
): void {
  let target: StorageRemoveLike | null = null;
  if (storage !== undefined) {
    target = storage;
  } else if (typeof window !== "undefined") {
    try {
      target = window.localStorage;
    } catch {
      target = null;
    }
  }
  if (!target) return;

  const uniqueKeys = new Set<string>();
  for (const key of keys) {
    const trimmed = key.trim();
    if (trimmed.length > 0) {
      uniqueKeys.add(trimmed);
    }
  }

  for (const key of uniqueKeys) {
    try {
      target.removeItem(key);
    } catch {
      // ignore storage errors in restricted environments
    }
  }
}
