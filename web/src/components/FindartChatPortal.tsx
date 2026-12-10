import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Loader2, SlidersHorizontal } from "lucide-react";
import { DebugPinDialog } from "@/components/DebugPinDialog";
import {
  DiagnosticsDrawer,
  type DiagnosticsFetchStatus,
} from "@/components/DiagnosticsDrawer";
import { FindartSourcePanel } from "@/components/FindartSourcePanel";
import { ThinkingPresetToggle } from "@/components/ThinkingPresetToggle";
import {
  RAG_THEME_PRESETS,
  RagChatWorkspace,
  loadActiveRagThreadId,
  loadStoredRagThreads,
  saveActiveRagThreadId,
  saveStoredRagThreads,
  type RagAnswerStatus,
  type RagChatTurn,
  type RagConversationThread,
  type RagExamplePrompt,
  type RagIndexMeta,
} from "@/components/rag";
import {
  DEFAULT_PUBLIC_THINKING_PRESET,
  RagApiError,
  RagRunStreamError,
  cancelChatRun,
  deleteThread,
  deriveServiceReadiness,
  fetchHealth,
  fetchThread,
  fetchThreadDiagnostics,
  findRecoveredThreadTurn,
  formatUserFacingStreamError,
  getHealthRefetchInterval,
  isPublicThinkingPreset,
  mapSourcesToCitations,
  mergeThreadDiagnosticsIntoTurns,
  resolveRequestThinkingMode,
  resolveThinkingModeOnDebugExit,
  sendFeedback,
  shouldFinalizeUnterminatedStream,
  startChatRun,
  subscribeChatRun,
  type ChatDiagnostics,
  type ChatStatus,
  type PublicThinkingPreset,
  type RagProfile,
  type ThinkingMode,
} from "@/lib/rag-api";

const THINKING_MODE_OPTIONS: ReadonlyArray<{ value: ThinkingMode; label: string }> = [
  { value: "postthink_b512g", label: "2-Stage Post-Think" },
  { value: "adaptive_postthink", label: "Adaptive Post-Think" },
  { value: "b512g", label: "Single Think" },
  { value: "p0lock", label: "직답 p0lock" },
  { value: "endpoint_default", label: "Endpoint Default" },
];

function formatStreamStatusMessage(stage: string, message?: string): string {
  const cleaned = message?.trim();
  if (cleaned) return cleaned;
  switch (stage) {
    case "warming_up":
      return "추론 서버를 깨우고 있습니다. 첫 요청은 잠시 걸릴 수 있습니다…";
    case "thinking":
      return "공시 근거를 검산하고 있습니다…";
    case "generating":
      return "답변을 작성하고 있습니다…";
    default:
      return "관련 공시를 찾고 있습니다…";
  }
}

const STORAGE_KEY_THREADS = "findart:chat:threads:v1";
const STORAGE_KEY_ACTIVE_THREAD = "findart:chat:active-thread:v1";
const MAX_STORED_THREADS = 24;

const FINDART_EXAMPLES: RagExamplePrompt[] = [
  {
    label: "배당 정책",
    question: "삼성전자의 최근 공시된 주주환원 및 배당 정책 핵심 내용을 알려주세요.",
  },
  {
    label: "지배구조",
    question: "SK텔레콤 기업지배구조보고서에서 사외이사 선임 및 이사회 운영 기준을 요약해 주세요.",
  },
  {
    label: "사업 현황",
    question: "현대자동차 사업보고서에 기재된 주요 제품군과 최근 매출 구성 특징은 무엇인가요?",
  },
  {
    label: "연구개발",
    question: "SK하이닉스 공시 기준으로 연구개발 투자 현황과 주요 재무 지표를 정리해 주세요.",
  },
];

const EMPTY_INDEX_META: RagIndexMeta = {
  docCount: 0,
  publishedDocs: 0,
  publishedSections: 0,
  revisionCount: 0,
  lastReindexMs: 0,
  lastEditedNote: null,
};

function createId(prefix: string): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return `${prefix}-${crypto.randomUUID()}`;
  }
  return `${prefix}-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
}

function summarizeThreadTitle(question: string): string {
  const cleaned = question.replace(/\s+/g, " ").trim();
  if (cleaned.length <= 28) return cleaned;
  return `${cleaned.slice(0, 28)}…`;
}

function makeDiagnosticsTraceKey(threadId: string, traceId: string): string {
  return `${threadId}:${traceId}`;
}

function mapChatStatus(status: ChatStatus): { status: RagAnswerStatus; label: string } {
  switch (status) {
    case "sufficient":
      return { status: "answered", label: "근거 충족" };
    case "clarify":
      return { status: "needs_clarification", label: "추가 확인 필요" };
    case "evidence_insufficient":
      return { status: "insufficient", label: "근거 부족" };
    case "blocked":
      return { status: "blocked", label: "요청 제한" };
    case "model_call_failed":
    default:
      return { status: "error", label: "답변 생성 실패" };
  }
}

function loadInitialThreads(): RagConversationThread[] {
  return loadStoredRagThreads(STORAGE_KEY_THREADS).slice(0, MAX_STORED_THREADS);
}

function loadInitialActiveThreadId(threads: RagConversationThread[]): string | null {
  const saved = loadActiveRagThreadId(STORAGE_KEY_ACTIVE_THREAD);
  if (saved && threads.some((t) => t.id === saved)) return saved;
  return threads[0]?.id ?? null;
}

export function FindartChatPortal() {
  const [initialState] = useState(() => {
    const storedThreads = loadInitialThreads();
    return {
      threads: storedThreads,
      activeThreadId: loadInitialActiveThreadId(storedThreads),
    };
  });
  const [threads, setThreads] = useState<RagConversationThread[]>(initialState.threads);
  const [activeThreadId, setActiveThreadId] = useState<string | null>(initialState.activeThreadId);
  const [debugMode, setDebugMode] = useState(false);
  const [debugPin, setDebugPin] = useState<string>("");
  const [showPinDialog, setShowPinDialog] = useState(false);
  const [selectedProfile, setSelectedProfile] = useState<RagProfile>("adaptive_crag");
  const [selectedThinkingMode, setSelectedThinkingMode] =
    useState<ThinkingMode>(DEFAULT_PUBLIC_THINKING_PRESET);
  const [lastPublicPreset, setLastPublicPreset] = useState<PublicThinkingPreset>(
    DEFAULT_PUBLIC_THINKING_PRESET,
  );
  const thinkingModeEditedRef = useRef(false);
  const hydratedTraceKeysRef = useRef<Set<string>>(new Set());
  const [diagnosticsFetchState, setDiagnosticsFetchState] = useState<
    Record<string, "loading" | "unavailable" | "error">
  >({});
  const [diagnosticsRetryTick, setDiagnosticsRetryTick] = useState(0);

  const healthQuery = useQuery({
    queryKey: ["findart-health"],
    queryFn: ({ signal }) => fetchHealth(signal),
    staleTime: 60_000,
    retry: false,
    refetchInterval: (query) => getHealthRefetchInterval(query.state.data, query.state.status),
  });
  const { refetch: refetchHealth } = healthQuery;

  const serviceReadiness = useMemo(
    () =>
      deriveServiceReadiness({
        data: healthQuery.data,
        isError: healthQuery.isError,
      }),
    [healthQuery.data, healthQuery.isError],
  );

  useEffect(() => {
    const serverDefault = healthQuery.data?.default_thinking_mode;
    if (
      !thinkingModeEditedRef.current &&
      serverDefault &&
      THINKING_MODE_OPTIONS.some((opt) => opt.value === serverDefault)
    ) {
      if (isPublicThinkingPreset(serverDefault)) {
        setSelectedThinkingMode(serverDefault);
        setLastPublicPreset(serverDefault);
      } else if (debugMode) {
        setSelectedThinkingMode(serverDefault);
      }
    }
  }, [debugMode, healthQuery.data?.default_thinking_mode]);

  const availableProfiles = useMemo<RagProfile[]>(() => {
    const list = healthQuery.data?.available_profiles;
    if (list && list.length > 0) return list;
    return ["adaptive_crag", "hybrid_no_luna", "bm25_top3"];
  }, [healthQuery.data?.available_profiles]);

  const indexMeta = useMemo<RagIndexMeta>(() => {
    const docCount = healthQuery.data?.document_count ?? 0;
    return {
      ...EMPTY_INDEX_META,
      docCount,
      publishedDocs: docCount,
    };
  }, [healthQuery.data?.document_count]);

  const subscriptionsRef = useRef<Map<string, AbortController>>(new Map());
  const threadsRef = useRef<RagConversationThread[]>(threads);
  threadsRef.current = threads;
  const activeThreadIdRef = useRef<string | null>(activeThreadId);
  activeThreadIdRef.current = activeThreadId;

  useEffect(() => {
    saveStoredRagThreads(STORAGE_KEY_THREADS, threads.slice(0, MAX_STORED_THREADS));
  }, [threads]);

  useEffect(() => {
    saveActiveRagThreadId(STORAGE_KEY_ACTIVE_THREAD, activeThreadId);
  }, [activeThreadId]);

  const activeThread = useMemo(
    () => threads.find((t) => t.id === activeThreadId) ?? null,
    [threads, activeThreadId],
  );

  const isRunning = useMemo(
    () => Boolean(activeThread?.turns.some((turn) => turn.running)),
    [activeThread],
  );

  const updateTurn = useCallback(
    (
      threadId: string,
      turnId: string,
      updater: (turn: RagChatTurn) => RagChatTurn,
      options?: { persistImmediately?: boolean },
    ) => {
      setThreads((prev) => {
        const next = prev.map((thread) =>
          thread.id === threadId
            ? {
                ...thread,
                updatedAt: new Date().toISOString(),
                turns: thread.turns.map((turn) => (turn.id === turnId ? updater(turn) : turn)),
              }
            : thread,
        );
        if (options?.persistImmediately) {
          saveStoredRagThreads(STORAGE_KEY_THREADS, next.slice(0, MAX_STORED_THREADS));
        }
        return next;
      });
    },
    [],
  );

  const rekeyThreadId = useCallback((oldId: string, newId: string) => {
    if (!newId || oldId === newId) return;
    const existingSub = subscriptionsRef.current.get(oldId);
    if (existingSub) {
      subscriptionsRef.current.delete(oldId);
      subscriptionsRef.current.set(newId, existingSub);
    }
    setThreads((prev) => {
      const next = prev.map((thread) => (thread.id === oldId ? { ...thread, id: newId } : thread));
      saveStoredRagThreads(STORAGE_KEY_THREADS, next.slice(0, MAX_STORED_THREADS));
      return next;
    });
    if (activeThreadIdRef.current === oldId) {
      activeThreadIdRef.current = newId;
      saveActiveRagThreadId(STORAGE_KEY_ACTIVE_THREAD, newId);
    }
    setActiveThreadId((prev) => (prev === oldId ? newId : prev));
  }, []);

  const recoverExpiredTurn = useCallback(
    async (threadId: string, turnId: string) => {
      const targetTurn = threadsRef.current
        .find((t) => t.id === threadId)
        ?.turns.find((t) => t.id === turnId);

      try {
        const serverThread = await fetchThread(threadId);
        const matched = targetTurn
          ? findRecoveredThreadTurn(serverThread, {
              question: targetTurn.question,
              traceId: targetTurn.traceId,
            })
          : null;

        if (matched) {
          const mapped = mapChatStatus(matched.status);
          updateTurn(
            threadId,
            turnId,
            (turn) => ({
              ...turn,
              running: false,
              reconnecting: false,
              cancelled: false,
              runToken: undefined,
              answer: matched.answer || turn.answer,
              citations:
                matched.sources.length > 0
                  ? mapSourcesToCitations(matched.sources)
                  : turn.citations,
              status: mapped.status,
              statusLabel: mapped.label,
              traceId: matched.trace_id,
              profile: matched.profile,
              errorMessage: undefined,
            }),
            { persistImmediately: true },
          );
          return;
        }
      } catch {
        // 영속 스레드 조회 실패 시 아래 폴백 안내로 마무리한다.
      }

      updateTurn(
        threadId,
        turnId,
        (turn) => ({
          ...turn,
          running: false,
          reconnecting: false,
          runToken: undefined,
          status: turn.answer ? "answered" : "error",
          statusLabel: turn.answer ? "답변 중단" : "연결 만료",
          errorMessage: turn.answer
            ? "이전 응답 연결이 만료되어 일부 답변만 표시되었습니다. 필요하면 다시 시도해 주세요."
            : "이전 응답의 연결 시간이 만료되었습니다. 아래 '다시 답변' 버튼을 눌러 주세요.",
        }),
        { persistImmediately: true },
      );
    },
    [updateTurn],
  );

  const attachToRun = useCallback(
    async (params: {
      threadId: string;
      turnId: string;
      runId: string;
      runToken: string;
      afterSeq: number;
    }) => {
      const { turnId, runId, runToken, afterSeq } = params;
      let currentThreadId = params.threadId;

      if (subscriptionsRef.current.has(currentThreadId)) {
        return;
      }

      const controller = new AbortController();
      subscriptionsRef.current.set(currentThreadId, controller);

      try {
        const result = await subscribeChatRun({
          runId,
          runToken,
          afterSeq,
          signal: controller.signal,
          onReconnecting: () => {
            updateTurn(currentThreadId, turnId, (turn) => ({
              ...turn,
              reconnecting: true,
              progressText: "연결이 일시적으로 끊겨 다시 이어 붙이고 있습니다…",
            }));
          },
          onReconnected: () => {
            updateTurn(currentThreadId, turnId, (turn) => ({
              ...turn,
              reconnecting: false,
            }));
          },
          onEvent: (ev, seq) => {
            const nextSeq = (prevSeq?: number) =>
              seq !== null ? Math.max(prevSeq ?? 0, seq) : prevSeq;

            if (ev.event === "status") {
              if (ev.data.thread_id && ev.data.thread_id !== currentThreadId) {
                rekeyThreadId(currentThreadId, ev.data.thread_id);
                currentThreadId = ev.data.thread_id;
              }
              updateTurn(currentThreadId, turnId, (turn) => ({
                ...turn,
                reconnecting: false,
                lastEventSeq: nextSeq(turn.lastEventSeq),
                progressText: formatStreamStatusMessage(ev.data.stage, ev.data.message),
                traceId: ev.data.trace_id ?? turn.traceId,
                profile: ev.data.profile ?? turn.profile,
              }));
            } else if (ev.event === "sources") {
              const citations = mapSourcesToCitations(ev.data.sources);
              updateTurn(currentThreadId, turnId, (turn) => ({
                ...turn,
                reconnecting: false,
                lastEventSeq: nextSeq(turn.lastEventSeq),
                citations,
                progressText:
                  citations.length > 0
                    ? `관련 공시 ${citations.length}건을 바탕으로 답변을 작성하고 있습니다…`
                    : "공시 내용을 확인하고 있습니다…",
              }));
            } else if (ev.event === "thinking_delta") {
              updateTurn(currentThreadId, turnId, (turn) => ({
                ...turn,
                reconnecting: false,
                lastEventSeq: nextSeq(turn.lastEventSeq),
                thinking: (turn.thinking ?? "") + ev.data.delta,
                progressText: "공시 근거를 검산하고 있습니다…",
              }));
            } else if (ev.event === "delta") {
              updateTurn(currentThreadId, turnId, (turn) => ({
                ...turn,
                reconnecting: false,
                lastEventSeq: nextSeq(turn.lastEventSeq),
                answer: turn.answer + ev.data.delta,
                progressText: "답변을 작성하고 있습니다…",
              }));
            } else if (ev.event === "diagnostics") {
              updateTurn(currentThreadId, turnId, (turn) => ({
                ...turn,
                reconnecting: false,
                lastEventSeq: nextSeq(turn.lastEventSeq),
                diagnostics: ev.data as unknown as Record<string, unknown>,
                langfuseTraceUrl: ev.data.langfuse_trace_url ?? turn.langfuseTraceUrl,
              }));
            } else if (ev.event === "cancelled") {
              if (ev.data.thread_id && ev.data.thread_id !== currentThreadId) {
                rekeyThreadId(currentThreadId, ev.data.thread_id);
                currentThreadId = ev.data.thread_id;
              }
              updateTurn(
                currentThreadId,
                turnId,
                (turn) => {
                  const finalAnswer = ev.data.answer || turn.answer;
                  return {
                    ...turn,
                    running: false,
                    reconnecting: false,
                    cancelled: true,
                    runToken: undefined,
                    lastEventSeq: nextSeq(turn.lastEventSeq),
                    answer: finalAnswer,
                    citations:
                      ev.data.sources.length > 0
                        ? mapSourcesToCitations(ev.data.sources)
                        : turn.citations,
                    traceId: ev.data.trace_id ?? turn.traceId,
                    status: finalAnswer ? "answered" : "error",
                    statusLabel: "응답 중단",
                    errorMessage: finalAnswer
                      ? "응답 생성을 중단했습니다. 이어서 질문하거나 다시 시도할 수 있습니다."
                      : "응답 생성을 중단했습니다.",
                  };
                },
                { persistImmediately: true },
              );
            } else if (ev.event === "done") {
              if (ev.data.thread_id && ev.data.thread_id !== currentThreadId) {
                rekeyThreadId(currentThreadId, ev.data.thread_id);
                currentThreadId = ev.data.thread_id;
              }
              const mapped = mapChatStatus(ev.data.status);
              updateTurn(
                currentThreadId,
                turnId,
                (turn) => ({
                  ...turn,
                  running: false,
                  reconnecting: false,
                  cancelled: false,
                  runToken: undefined,
                  lastEventSeq: nextSeq(turn.lastEventSeq),
                  answer: ev.data.answer || turn.answer,
                  citations:
                    ev.data.sources.length > 0
                      ? mapSourcesToCitations(ev.data.sources)
                      : turn.citations,
                  status: mapped.status,
                  statusLabel: mapped.label,
                  traceId: ev.data.trace_id,
                  profile: ev.data.profile,
                  thinking: ev.data.thinking ?? turn.thinking,
                  langfuseTraceUrl: ev.data.langfuse_trace_url ?? turn.langfuseTraceUrl,
                  diagnostics:
                    (ev.data.diagnostics as unknown as Record<string, unknown> | null) ??
                    turn.diagnostics,
                  latencyMs: ev.data.latency_ms,
                  modelVersion: ev.data.model_version,
                  errorCode: ev.data.error_code ?? undefined,
                  errorMessage: ev.data.error_message
                    ? formatUserFacingStreamError(ev.data.error_code, ev.data.error_message)
                    : undefined,
                }),
                { persistImmediately: true },
              );
            } else if (ev.event === "error") {
              if (ev.data.thread_id && ev.data.thread_id !== currentThreadId) {
                rekeyThreadId(currentThreadId, ev.data.thread_id);
                currentThreadId = ev.data.thread_id;
              }
              const mapped = mapChatStatus(ev.data.status);
              updateTurn(
                currentThreadId,
                turnId,
                (turn) => ({
                  ...turn,
                  running: false,
                  reconnecting: false,
                  runToken: undefined,
                  lastEventSeq: nextSeq(turn.lastEventSeq),
                  answer: ev.data.answer || turn.answer,
                  citations:
                    ev.data.sources.length > 0
                      ? mapSourcesToCitations(ev.data.sources)
                      : turn.citations,
                  status: mapped.status,
                  statusLabel: mapped.label,
                  traceId: ev.data.trace_id,
                  profile: ev.data.profile,
                  thinking: ev.data.thinking ?? turn.thinking,
                  langfuseTraceUrl: ev.data.langfuse_trace_url ?? turn.langfuseTraceUrl,
                  diagnostics:
                    (ev.data.diagnostics as unknown as Record<string, unknown> | null) ??
                    turn.diagnostics,
                  latencyMs: ev.data.latency_ms,
                  modelVersion: ev.data.model_version,
                  errorCode: ev.data.error_code ?? "model_call_failed",
                  errorMessage: formatUserFacingStreamError(
                    ev.data.error_code,
                    ev.data.error_message,
                  ),
                }),
                { persistImmediately: true },
              );
            }
          },
        });

        // 언마운트·StrictMode abort가 아닌 실제 비정상 종료인 경우에만 턴을 마감한다.
        if (shouldFinalizeUnterminatedStream(result, controller.signal)) {
          updateTurn(
            currentThreadId,
            turnId,
            (turn) => {
              if (!turn.running) return turn;
              return {
                ...turn,
                running: false,
                reconnecting: false,
                runToken: undefined,
                status: turn.answer ? "answered" : "error",
                statusLabel: turn.answer ? "근거 충족" : "답변 생성 실패",
                errorMessage: turn.answer
                  ? undefined
                  : "응답이 정상적으로 마무리되지 않았습니다. 다시 시도해 주세요.",
              };
            },
            { persistImmediately: true },
          );
        }
      } catch (err) {
        if (
          controller.signal.aborted ||
          (err instanceof DOMException && err.name === "AbortError")
        ) {
          // 언마운트 또는 명시적 중단으로 구독이 해제된 경우 상태를 덮어쓰지 않는다.
          return;
        }
        if (err instanceof RagRunStreamError && err.code === "expired") {
          await recoverExpiredTurn(currentThreadId, turnId);
        } else if (err instanceof RagRunStreamError && err.code === "unauthorized") {
          updateTurn(
            currentThreadId,
            turnId,
            (turn) => ({
              ...turn,
              running: false,
              reconnecting: false,
              runToken: undefined,
              status: "error",
              statusLabel: "연결 만료",
              errorMessage: "응답 연결 확인이 만료되었습니다. 아래 '다시 답변' 버튼을 눌러 주세요.",
            }),
            { persistImmediately: true },
          );
        } else {
          const isServerStreamError =
            err instanceof RagRunStreamError &&
            typeof err.status === "number" &&
            err.status >= 500;
          if (
            isServerStreamError ||
            err instanceof RagRunStreamError ||
            !(err instanceof RagApiError) ||
            err.status >= 500
          ) {
            void refetchHealth();
          }
          const message =
            err instanceof RagApiError
              ? err.message
              : isServerStreamError
                ? "일시적인 서버 오류가 발생했습니다. 잠시 후 아래 '다시 답변' 버튼을 눌러 다시 시도해 주세요."
                : "일시적인 연결 오류가 발생했습니다. 잠시 후 다시 시도해 주세요.";
          updateTurn(
            currentThreadId,
            turnId,
            (turn) => ({
              ...turn,
              running: false,
              reconnecting: false,
              runToken: undefined,
              status: turn.answer ? "answered" : "error",
              statusLabel: turn.answer ? "답변 중단" : "답변 생성 실패",
              errorCode:
                err instanceof RagRunStreamError
                  ? err.status
                    ? `stream_http_${err.status}`
                    : `stream_${err.code}`
                  : err instanceof RagApiError
                    ? `api_http_${err.status}`
                    : "network_error",
              errorMessage: message,
            }),
            { persistImmediately: true },
          );
        }
      } finally {
        if (subscriptionsRef.current.get(currentThreadId) === controller) {
          subscriptionsRef.current.delete(currentThreadId);
        }
      }
    },
    [recoverExpiredTurn, refetchHealth, rekeyThreadId, updateTurn],
  );

  // 마운트 시 진행 중인 실행(running + runId + runToken)을 자동 재개하고, 언마운트 시 구독만 해제한다.
  useEffect(() => {
    const activeRuns: Array<{
      threadId: string;
      turnId: string;
      runId: string;
      runToken: string;
      afterSeq: number;
    }> = [];

    for (const thread of threadsRef.current) {
      for (const turn of thread.turns) {
        if (turn.running && turn.runId && turn.runToken) {
          activeRuns.push({
            threadId: thread.id,
            turnId: turn.id,
            runId: turn.runId,
            runToken: turn.runToken,
            afterSeq: turn.lastEventSeq ?? 0,
          });
        }
      }
    }

    for (const item of activeRuns) {
      void attachToRun(item);
    }

    const subs = subscriptionsRef.current;
    return () => {
      for (const controller of subs.values()) {
        controller.abort();
      }
      subs.clear();
    };
  }, [attachToRun]);

  // 점검 모드 진입·스레드 전환·턴 완료 시 활성 스레드의 누락된 진단을 서버에서 1회 일괄 조회한다.
  // 스트리밍 delta 등 무관한 activeThread 참조 변경에 의해 진행 중인 조회가 abort되지 않도록 문자열 시그니처로 안정화한다.
  const pendingDiagnosticsSignature = useMemo(() => {
    if (!debugMode || !activeThread) return "";
    const pinRequired = Boolean(healthQuery.data?.pin_required);
    if (pinRequired && !debugPin) return "";
    const ids: string[] = [];
    for (const turn of activeThread.turns) {
      if (turn.running || turn.cancelled || turn.diagnostics || !turn.traceId) continue;
      const key = makeDiagnosticsTraceKey(activeThread.id, turn.traceId);
      if (hydratedTraceKeysRef.current.has(key)) continue;
      ids.push(turn.traceId);
    }
    return ids.length > 0 ? `${activeThread.id}|${ids.join(",")}` : "";
  }, [
    activeThread,
    debugMode,
    debugPin,
    diagnosticsRetryTick,
    healthQuery.data?.pin_required,
  ]);

  useEffect(() => {
    if (!pendingDiagnosticsSignature) return;
    const sepIdx = pendingDiagnosticsSignature.indexOf("|");
    if (sepIdx <= 0) return;
    const targetThreadId = pendingDiagnosticsSignature.slice(0, sepIdx);
    const pendingTraceIds = pendingDiagnosticsSignature
      .slice(sepIdx + 1)
      .split(",")
      .filter(Boolean);
    if (pendingTraceIds.length === 0) return;

    const pendingKeys = pendingTraceIds.map((traceId) =>
      makeDiagnosticsTraceKey(targetThreadId, traceId),
    );
    const controller = new AbortController();

    setDiagnosticsFetchState((prev) => {
      const next = { ...prev };
      for (const key of pendingKeys) {
        next[key] = "loading";
      }
      return next;
    });

    void (async () => {
      try {
        const res = await fetchThreadDiagnostics(targetThreadId, {
          debugPin: debugPin || undefined,
          signal: controller.signal,
        });
        if (controller.signal.aborted) return;

        if (!res) {
          for (const key of pendingKeys) {
            hydratedTraceKeysRef.current.add(key);
          }
          setDiagnosticsFetchState((prev) => {
            const next = { ...prev };
            for (const key of pendingKeys) {
              next[key] = "unavailable";
            }
            return next;
          });
          return;
        }

        const matchedSet = new Set<string>();
        const missingSet = new Set<string>();
        for (const traceId of pendingTraceIds) {
          if (res.diagnostics_by_trace[traceId]) {
            matchedSet.add(traceId);
          } else {
            missingSet.add(traceId);
          }
        }
        for (const key of pendingKeys) {
          hydratedTraceKeysRef.current.add(key);
        }

        if (matchedSet.size > 0) {
          setThreads((prev) => {
            let changed = false;
            const next = prev.map((thread) => {
              if (thread.id !== targetThreadId) return thread;
              const merged = mergeThreadDiagnosticsIntoTurns(
                thread.turns,
                res.diagnostics_by_trace,
              );
              if (merged.updatedCount === 0) return thread;
              changed = true;
              return { ...thread, turns: merged.turns };
            });
            return changed ? next : prev;
          });
        }

        setDiagnosticsFetchState((prev) => {
          const next = { ...prev };
          for (const traceId of matchedSet) {
            delete next[makeDiagnosticsTraceKey(targetThreadId, traceId)];
          }
          for (const traceId of missingSet) {
            next[makeDiagnosticsTraceKey(targetThreadId, traceId)] = "unavailable";
          }
          return next;
        });
      } catch (err) {
        if (
          controller.signal.aborted ||
          (err instanceof DOMException && err.name === "AbortError")
        ) {
          return;
        }
        if (err instanceof RagApiError && err.status === 403) {
          setDiagnosticsFetchState((prev) => {
            const next = { ...prev };
            for (const key of pendingKeys) {
              delete next[key];
            }
            return next;
          });
          setDebugPin("");
          setDebugMode(false);
          setShowPinDialog(true);
          return;
        }
        for (const key of pendingKeys) {
          hydratedTraceKeysRef.current.add(key);
        }
        setDiagnosticsFetchState((prev) => {
          const next = { ...prev };
          for (const key of pendingKeys) {
            next[key] = "error";
          }
          return next;
        });
      }
    })();

    return () => {
      controller.abort();
      setDiagnosticsFetchState((prev) => {
        let changed = false;
        const next = { ...prev };
        for (const key of pendingKeys) {
          if (next[key] === "loading") {
            delete next[key];
            changed = true;
          }
        }
        return changed ? next : prev;
      });
    };
  }, [debugPin, pendingDiagnosticsSignature]);

  const executeQuestion = useCallback(
    async (question: string, options?: { existingThreadId?: string; retryTurnId?: string }) => {
      const cleaned = question.trim();
      if (!cleaned) return;

      const nowIso = new Date().toISOString();
      const turnId = options?.retryTurnId ?? createId("turn");
      let currentThreadId = options?.existingThreadId ?? activeThreadIdRef.current;

      const pendingTurn: RagChatTurn = {
        id: turnId,
        question: cleaned,
        answer: "",
        status: "answered",
        statusLabel: "검색 중",
        running: true,
        reconnecting: false,
        cancelled: false,
        progressText: "질문을 분석하고 관련 공시를 찾고 있습니다…",
        citations: [],
        escalation: null,
      };

      if (!currentThreadId) {
        currentThreadId = createId("thread");
        const newThread: RagConversationThread = {
          id: currentThreadId,
          title: summarizeThreadTitle(cleaned),
          updatedAt: nowIso,
          turns: [pendingTurn],
        };
        setThreads((prev) => [newThread, ...prev].slice(0, MAX_STORED_THREADS));
        activeThreadIdRef.current = currentThreadId;
        saveActiveRagThreadId(STORAGE_KEY_ACTIVE_THREAD, currentThreadId);
        setActiveThreadId(currentThreadId);
      } else {
        const targetId = currentThreadId;
        const existingSub = subscriptionsRef.current.get(targetId);
        if (existingSub) {
          existingSub.abort();
          subscriptionsRef.current.delete(targetId);
        }
        setThreads((prev) => {
          const exists = prev.some((t) => t.id === targetId);
          if (!exists) {
            return [
              {
                id: targetId,
                title: summarizeThreadTitle(cleaned),
                updatedAt: nowIso,
                turns: [pendingTurn],
              },
              ...prev,
            ].slice(0, MAX_STORED_THREADS);
          }
          return prev.map((thread) => {
            if (thread.id !== targetId) return thread;
            const nextTurns = options?.retryTurnId
              ? thread.turns.map((turn) => (turn.id === options.retryTurnId ? pendingTurn : turn))
              : [...thread.turns, pendingTurn];
            return {
              ...thread,
              title: thread.turns.length === 0 ? summarizeThreadTitle(cleaned) : thread.title,
              updatedAt: nowIso,
              turns: nextTurns,
            };
          });
        });
      }

      let resolvedThreadId = currentThreadId;

      try {
        const effectiveThinkingMode = resolveRequestThinkingMode({
          debugMode,
          selectedThinkingMode,
          lastPublicPreset,
        });
        const started = await startChatRun({
          question: cleaned,
          threadId: resolvedThreadId,
          profile: debugMode ? selectedProfile : undefined,
          thinkingMode: effectiveThinkingMode,
          includeDiagnostics: debugMode,
          includeThinking: debugMode,
          debugPin: debugMode && debugPin ? debugPin : undefined,
        });

        if (started.thread_id && started.thread_id !== resolvedThreadId) {
          rekeyThreadId(resolvedThreadId, started.thread_id);
          resolvedThreadId = started.thread_id;
        }

        updateTurn(
          resolvedThreadId,
          turnId,
          (turn) => ({
            ...turn,
            runId: started.run_id,
            runToken: started.run_token,
            lastEventSeq: 0,
            reconnecting: false,
            cancelled: false,
          }),
          { persistImmediately: true },
        );

        await attachToRun({
          threadId: resolvedThreadId,
          turnId,
          runId: started.run_id,
          runToken: started.run_token,
          afterSeq: 0,
        });
      } catch (err) {
        if (err instanceof RagApiError && err.isRateLimit) {
          updateTurn(
            resolvedThreadId,
            turnId,
            (turn) => ({
              ...turn,
              running: false,
              reconnecting: false,
              runToken: undefined,
              status: "blocked",
              statusLabel: "요청 한도 초과",
              errorMessage: err.message,
            }),
            { persistImmediately: true },
          );
        } else if (err instanceof RagApiError && err.status === 403) {
          setDebugPin("");
          setDebugMode(false);
          setShowPinDialog(true);
          updateTurn(
            resolvedThreadId,
            turnId,
            (turn) => ({
              ...turn,
              running: false,
              reconnecting: false,
              runToken: undefined,
              status: "blocked",
              statusLabel: "점검 인증 필요",
              errorMessage: "점검 모드 비밀번호를 다시 확인해 주세요.",
            }),
            { persistImmediately: true },
          );
        } else {
          if (!(err instanceof RagApiError) || err.status >= 500) {
            void refetchHealth();
          }
          const message =
            err instanceof RagApiError
              ? err.message
              : "일시적인 연결 오류가 발생했습니다. 잠시 후 다시 시도해 주세요.";
          updateTurn(
            resolvedThreadId,
            turnId,
            (turn) => ({
              ...turn,
              running: false,
              reconnecting: false,
              runToken: undefined,
              status: "error",
              statusLabel: "답변 생성 실패",
              errorCode:
                err instanceof RagApiError ? `api_http_${err.status}` : "network_error",
              errorMessage: message,
            }),
            { persistImmediately: true },
          );
        }
      }
    },
    [
      attachToRun,
      debugMode,
      debugPin,
      lastPublicPreset,
      refetchHealth,
      rekeyThreadId,
      selectedProfile,
      selectedThinkingMode,
      updateTurn,
    ],
  );

  const handleSendQuestion = useCallback(
    (question: string) => {
      void executeQuestion(question);
    },
    [executeQuestion],
  );

  const handleCancelRun = useCallback(() => {
    const threadId = activeThreadIdRef.current;
    if (!threadId) return;

    const targetThread = threadsRef.current.find((t) => t.id === threadId);
    const runningTurn = targetThread?.turns.find((t) => t.running);

    const existingSub = subscriptionsRef.current.get(threadId);
    if (existingSub) {
      existingSub.abort();
      subscriptionsRef.current.delete(threadId);
    }

    if (runningTurn) {
      if (runningTurn.runId && runningTurn.runToken) {
        void cancelChatRun({
          runId: runningTurn.runId,
          runToken: runningTurn.runToken,
        }).catch(() => {
          // 이미 종료되었거나 만료된 실행의 취소 실패는 조용히 무시한다.
        });
      }

      updateTurn(
        threadId,
        runningTurn.id,
        (turn) => ({
          ...turn,
          running: false,
          reconnecting: false,
          cancelled: true,
          runToken: undefined,
          status: turn.answer ? "answered" : "error",
          statusLabel: "응답 중단",
          errorMessage: turn.answer
            ? "응답 생성을 중단했습니다. 이어서 질문하거나 다시 시도할 수 있습니다."
            : "응답 생성을 중단했습니다.",
        }),
        { persistImmediately: true },
      );
    }
  }, [updateTurn]);

  const handleRetryTurn = useCallback(
    (turnId: string) => {
      if (!activeThread) return;
      const target = activeThread.turns.find((t) => t.id === turnId);
      if (!target) return;
      void executeQuestion(target.question, {
        existingThreadId: activeThread.id,
        retryTurnId: turnId,
      });
    },
    [activeThread, executeQuestion],
  );

  const handleResetChat = useCallback(() => {
    // 다른 스레드의 백그라운드 스트리밍 구독은 유지한 채 새 대화 화면으로 전환한다.
    setActiveThreadId(null);
  }, []);

  const handleSelectThread = useCallback((threadId: string) => {
    // 다른 스레드의 백그라운드 스트리밍 구독은 유지한 채 활성 스레드만 전환한다.
    setActiveThreadId(threadId);
  }, []);

  const handleDeleteThread = useCallback((threadId: string) => {
    const targetThread = threadsRef.current.find((t) => t.id === threadId);
    if (targetThread) {
      for (const turn of targetThread.turns) {
        if (turn.running && turn.runId && turn.runToken) {
          void cancelChatRun({
            runId: turn.runId,
            runToken: turn.runToken,
          }).catch(() => {
            // 이미 종료되었거나 만료된 실행은 조용히 무시한다.
          });
        }
      }
    }

    const existingSub = subscriptionsRef.current.get(threadId);
    if (existingSub) {
      existingSub.abort();
      subscriptionsRef.current.delete(threadId);
    }

    const prefix = `${threadId}:`;
    for (const key of Array.from(hydratedTraceKeysRef.current)) {
      if (key.startsWith(prefix)) {
        hydratedTraceKeysRef.current.delete(key);
      }
    }
    setDiagnosticsFetchState((prev) => {
      let changed = false;
      const next = { ...prev };
      for (const key of Object.keys(next)) {
        if (key.startsWith(prefix)) {
          delete next[key];
          changed = true;
        }
      }
      return changed ? next : prev;
    });

    setThreads((prev) => {
      const remaining = prev.filter((t) => t.id !== threadId);
      if (activeThreadIdRef.current === threadId) {
        setActiveThreadId(remaining[0]?.id ?? null);
      }
      return remaining;
    });
    void deleteThread(threadId).catch(() => {
      // 서버에 만료되었거나 아직 생성되지 않은 스레드는 조용히 무시한다.
    });
  }, []);

  const handleSendFeedback = useCallback(
    async (payload: {
      turnId: string;
      question: string;
      helpful: boolean | null;
      note?: string;
    }) => {
      if (!activeThread) return;
      const turn = activeThread.turns.find((t) => t.id === payload.turnId);
      if (!turn) return;

      if (payload.helpful === null) {
        updateTurn(activeThread.id, payload.turnId, (prev) => ({
          ...prev,
          feedbackGiven: undefined,
          feedbackError: undefined,
        }));
        return;
      }

      if (!turn.traceId) {
        updateTurn(activeThread.id, payload.turnId, (prev) => ({
          ...prev,
          feedbackError: "평가 대상 응답 식별자가 없어 피드백을 기록할 수 없습니다.",
        }));
        return;
      }

      const prevFeedback = turn.feedbackGiven;
      const feedbackState = payload.helpful ? "helpful" : "needs_improvement";
      updateTurn(activeThread.id, payload.turnId, (prev) => ({
        ...prev,
        feedbackGiven: feedbackState,
        feedbackPending: true,
        feedbackError: undefined,
      }));

      try {
        await sendFeedback({
          traceId: turn.traceId,
          threadId: activeThread.id,
          rating: payload.helpful ? "up" : "down",
          comment: payload.note,
        });
        updateTurn(activeThread.id, payload.turnId, (prev) => ({
          ...prev,
          feedbackGiven: feedbackState,
          feedbackPending: false,
          feedbackError: undefined,
        }));
      } catch (err) {
        const message =
          err instanceof RagApiError
            ? err.message
            : "피드백 저장에 실패했습니다. 잠시 후 다시 시도해 주세요.";
        updateTurn(activeThread.id, payload.turnId, (prev) => ({
          ...prev,
          feedbackGiven: prevFeedback,
          feedbackPending: false,
          feedbackError: message,
        }));
      }
    },
    [activeThread, updateTurn],
  );

  const handleRetryDiagnosticsFetch = useCallback((threadId: string, traceId: string) => {
    const key = makeDiagnosticsTraceKey(threadId, traceId);
    hydratedTraceKeysRef.current.delete(key);
    setDiagnosticsFetchState((prev) => {
      if (!(key in prev)) return prev;
      const next = { ...prev };
      delete next[key];
      return next;
    });
    setDiagnosticsRetryTick((tick) => tick + 1);
  }, []);

  const handleSelectPublicPreset = useCallback((preset: PublicThinkingPreset) => {
    thinkingModeEditedRef.current = true;
    setSelectedThinkingMode(preset);
    setLastPublicPreset(preset);
  }, []);

  const handleToggleDebugMode = useCallback(() => {
    if (debugMode) {
      setDebugMode(false);
      setSelectedThinkingMode((prev) => resolveThinkingModeOnDebugExit(prev, lastPublicPreset));
      return;
    }
    if (healthQuery.data?.pin_required && !debugPin) {
      setShowPinDialog(true);
      return;
    }
    setDebugMode(true);
  }, [debugMode, debugPin, healthQuery.data?.pin_required, lastPublicPreset]);

  const headerExtra = (
    <button
      type="button"
      aria-pressed={debugMode}
      aria-label="점검 모드"
      title="점검 모드"
      onClick={handleToggleDebugMode}
      className={`inline-flex min-h-10 min-w-10 cursor-pointer items-center justify-center gap-1.5 rounded-lg px-2.5 text-[13px] font-medium transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1d4354] sm:min-h-9 sm:min-w-0 ${
        debugMode
          ? "border border-[#1d4354]/30 bg-[#e9f2f6] font-semibold text-[#1d4354] hover:bg-[#dceaf0]"
          : "text-slate-700 hover:bg-slate-100 hover:text-slate-950"
      }`}
    >
      <SlidersHorizontal className="size-3.5" aria-hidden="true" />
      <span className="hidden sm:inline">점검 모드</span>
    </button>
  );

  const headerSubBar = debugMode ? (
    <div
      role="region"
      aria-label="점검 모드 설정"
      className="flex flex-wrap items-center justify-end gap-2"
    >
      <label className="inline-flex max-w-full items-center gap-1.5">
        <span className="text-[11px] font-semibold text-slate-600">프로파일</span>
        <select
          aria-label="RAG 프로파일 선택"
          value={selectedProfile}
          onChange={(e) => setSelectedProfile(e.target.value as RagProfile)}
          className="min-h-9 max-w-full cursor-pointer rounded-lg border border-[#1d4354]/30 bg-[#e9f2f6] px-2.5 font-mono text-xs font-semibold text-[#1d4354] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1d4354]"
        >
          {availableProfiles.map((prof) => (
            <option key={prof} value={prof}>
              {prof}
            </option>
          ))}
        </select>
      </label>
      <label className="inline-flex max-w-full items-center gap-1.5">
        <span className="text-[11px] font-semibold text-slate-600">추론 모드</span>
        <select
          aria-label="추론 모드 선택"
          value={selectedThinkingMode}
          onChange={(e) => {
            const nextMode = e.target.value as ThinkingMode;
            thinkingModeEditedRef.current = true;
            setSelectedThinkingMode(nextMode);
            if (isPublicThinkingPreset(nextMode)) {
              setLastPublicPreset(nextMode);
            }
          }}
          className="min-h-9 max-w-full cursor-pointer rounded-lg border border-[#1d4354]/30 bg-[#e9f2f6] px-2.5 text-xs font-semibold text-[#1d4354] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1d4354]"
        >
          {THINKING_MODE_OPTIONS.map((opt) => (
            <option key={opt.value} value={opt.value}>
              {opt.label}
            </option>
          ))}
        </select>
      </label>
    </div>
  ) : null;

  const statusBanner = serviceReadiness.bannerText ? (
    <div
      role="status"
      aria-live="polite"
      className="flex flex-none items-center justify-center gap-2 border-b border-amber-200/80 bg-amber-50/90 px-4 py-2 text-xs font-medium text-amber-900"
    >
      <Loader2 className="size-3.5 shrink-0 animate-spin text-amber-700" aria-hidden="true" />
      <span>{serviceReadiness.bannerText}</span>
    </div>
  ) : null;

  const activePublicPreset: PublicThinkingPreset = isPublicThinkingPreset(selectedThinkingMode)
    ? selectedThinkingMode
    : lastPublicPreset;

  const composerControls = !debugMode ? (
    <ThinkingPresetToggle value={activePublicPreset} onChange={handleSelectPublicPreset} />
  ) : null;

  return (
    <>
      <RagChatWorkspace
        brandName="FinDart"
        brandSubtitle="기업 공시 도우미"
        assistantName="FinDart 공시 도우미"
        welcomeEyebrow="DART 기업 공시 질의응답"
        welcomeTitle="어떤 공시 내용이 궁금하신가요?"
        welcomeDescription="주요 상장사의 사업보고서·기업지배구조보고서·투자설명서를 바탕으로 사실과 수치를 근거 원문과 함께 안내합니다."
        scopeSummary="사업보고서 · 기업지배구조보고서 · 투자설명서 · 주주총회 공시"
        inputPlaceholder="예: 삼성전자의 최근 공시된 배당 정책을 알려주세요"
        examples={FINDART_EXAMPLES}
        docs={[]}
        indexMeta={indexMeta}
        theme={RAG_THEME_PRESETS.navy}
        turns={activeThread?.turns ?? []}
        threads={threads}
        activeThreadId={activeThreadId}
        isRunning={isRunning}
        submitDisabled={!serviceReadiness.canSubmit}
        submitDisabledMessage={serviceReadiness.blockedSubmitMessage ?? undefined}
        enableDocumentManager={false}
        citationGroupBy="docTitle"
        citationNumbering="hierarchical"
        headerExtra={headerExtra}
        headerSubBar={headerSubBar}
        statusBanner={statusBanner}
        composerControls={composerControls}
        onSendQuestion={handleSendQuestion}
        onCancelRun={handleCancelRun}
        onRetryTurn={handleRetryTurn}
        onResetChat={handleResetChat}
        onSelectThread={handleSelectThread}
        onDeleteThread={handleDeleteThread}
        onSendFeedback={handleSendFeedback}
        renderSourcePanel={({
          citation,
          theme,
          siblingCitations,
          onSelectCitation,
          onClose,
        }) => (
          <FindartSourcePanel
            citation={citation}
            theme={theme}
            siblingCitations={siblingCitations}
            onSelectCitation={onSelectCitation}
            onClose={onClose}
          />
        )}
        renderTurnFooter={
          debugMode
            ? (turn) => {
                if (turn.running) return null;
                const currentThreadId = activeThread?.id ?? null;
                const traceKey =
                  currentThreadId && turn.traceId
                    ? makeDiagnosticsTraceKey(currentThreadId, turn.traceId)
                    : null;
                const pinReady = !healthQuery.data?.pin_required || Boolean(debugPin);
                const status: DiagnosticsFetchStatus = turn.diagnostics
                  ? "ready"
                  : traceKey && diagnosticsFetchState[traceKey]
                    ? diagnosticsFetchState[traceKey]
                    : traceKey &&
                        !turn.cancelled &&
                        pinReady &&
                        !hydratedTraceKeysRef.current.has(traceKey)
                      ? "loading"
                      : "unavailable";
                return (
                  <DiagnosticsDrawer
                    diagnostics={(turn.diagnostics as ChatDiagnostics | null) ?? null}
                    diagnosticsStatus={status}
                    onRetryFetch={
                      currentThreadId && turn.traceId
                        ? () => handleRetryDiagnosticsFetch(currentThreadId, turn.traceId!)
                        : undefined
                    }
                    thinkingText={turn.thinking}
                    traceId={turn.traceId}
                    langfuseTraceUrl={turn.langfuseTraceUrl}
                    profile={turn.profile}
                    modelVersion={turn.modelVersion}
                    latencyMs={turn.latencyMs}
                    errorCode={turn.errorCode}
                  />
                );
              }
            : undefined
        }
      />

      {showPinDialog ? (
        <DebugPinDialog
          onVerified={(verifiedPin) => {
            setDebugPin(verifiedPin);
            setDebugMode(true);
            setShowPinDialog(false);
          }}
          onClose={() => setShowPinDialog(false)}
        />
      ) : null}
    </>
  );
}
