import type { RagChatTurn, RagConversationThread } from "./types";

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

function sanitizeTurnForSave(turn: RagChatTurn): RagChatTurn {
  if (turn.running && turn.runId) {
    return { ...turn };
  }
  const next: RagChatTurn = { ...turn };
  delete next.runToken;
  return next;
}

function sanitizeTurnForLoad(turn: RagChatTurn): RagChatTurn {
  if (turn.running) {
    if (typeof turn.runId === "string" && turn.runId.trim().length > 0) {
      return {
        ...turn,
        reconnecting: false,
      };
    }

    // runId가 없는 레거시 실행 중 턴은 재개할 수 없으므로 안전하게 종료 처리한다.
    const finalized: RagChatTurn = {
      ...turn,
      running: false,
      reconnecting: false,
    };
    delete finalized.runToken;

    if (!finalized.answer || finalized.answer.trim().length === 0) {
      finalized.status = "error";
      finalized.statusLabel = "연결 중단";
      finalized.errorMessage =
        finalized.errorMessage || "이전 대화 연결이 중단되었습니다. 다시 질문해 주세요.";
    } else if (!finalized.statusLabel || finalized.statusLabel === "답변 생성 중") {
      finalized.statusLabel = "응답 중단됨";
    }
    return finalized;
  }

  const next: RagChatTurn = {
    ...turn,
    reconnecting: false,
  };
  delete next.runToken;
  return next;
}

export function loadStoredRagThreads(
  storageKey: string,
  storage?: StorageLike | null,
): RagConversationThread[] {
  const target = resolveStorage(storage);
  if (!target) return [];
  try {
    const raw = target.getItem(storageKey);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];

    return parsed
      .filter(
        (item): item is RagConversationThread =>
          Boolean(item) &&
          typeof item === "object" &&
          typeof item.id === "string" &&
          Array.isArray(item.turns),
      )
      .map((thread) => ({
        ...thread,
        turns: thread.turns.map((turn) => sanitizeTurnForLoad(turn)),
      }));
  } catch {
    return [];
  }
}

export function saveStoredRagThreads(
  storageKey: string,
  threads: RagConversationThread[],
  storage?: StorageLike | null,
): void {
  const target = resolveStorage(storage);
  if (!target) return;
  try {
    const sanitized = threads.map((thread) => ({
      ...thread,
      turns: thread.turns.map((turn) => sanitizeTurnForSave(turn)),
    }));
    target.setItem(storageKey, JSON.stringify(sanitized));
  } catch {
    // 스토리지 용량 제한 또는 프라이버시 모드 오류는 무시한다.
  }
}

export function loadActiveRagThreadId(
  storageKey: string,
  storage?: StorageLike | null,
): string | null {
  const target = resolveStorage(storage);
  if (!target) return null;
  try {
    const value = target.getItem(storageKey);
    return value && value.trim().length > 0 ? value : null;
  } catch {
    return null;
  }
}

export function saveActiveRagThreadId(
  storageKey: string,
  threadId: string | null,
  storage?: StorageLike | null,
): void {
  const target = resolveStorage(storage);
  if (!target) return;
  try {
    if (threadId && threadId.trim().length > 0) {
      target.setItem(storageKey, threadId);
    } else {
      target.removeItem(storageKey);
    }
  } catch {
    // 스토리지 용량 제한 또는 프라이버시 모드 오류는 무시한다.
  }
}
