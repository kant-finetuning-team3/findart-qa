import type { RagConversationThread } from "./types";

/**
 * Legacy compatibility shim kept for registry consumers.
 * Conversation threads and run tokens are now persisted exclusively on the server (SSOT);
 * browser localStorage is never written to and legacy keys are cleared on boot.
 */
export interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}

function resolveStorage(storage?: StorageLike | null): StorageLike | null {
  if (storage !== undefined) return storage;
  if (typeof window === "undefined") return null;
  try {
    return window.localStorage;
  } catch {
    return null;
  }
}

/** @deprecated Threads are loaded from the server via `listRagThreads` / `fetchRagThread`. */
export function loadStoredRagThreads(
  _storageKey: string,
  _storage?: StorageLike | null,
): RagConversationThread[] {
  return [];
}

/** @deprecated Threads are no longer written to localStorage; clears any legacy key instead. */
export function saveStoredRagThreads(
  storageKey: string,
  _threads: RagConversationThread[],
  storage?: StorageLike | null,
): void {
  const target = resolveStorage(storage);
  if (!target) return;
  try {
    target.removeItem(storageKey);
  } catch {
    // ignore storage errors
  }
}

/** @deprecated Active thread selection is stored in the URL (`?thread=<id>`). */
export function loadActiveRagThreadId(
  _storageKey: string,
  _storage?: StorageLike | null,
): string | null {
  return null;
}

/** @deprecated Active thread selection is no longer written to localStorage; clears any legacy key instead. */
export function saveActiveRagThreadId(
  storageKey: string,
  _threadId: string | null,
  storage?: StorageLike | null,
): void {
  const target = resolveStorage(storage);
  if (!target) return;
  try {
    target.removeItem(storageKey);
  } catch {
    // ignore storage errors
  }
}
