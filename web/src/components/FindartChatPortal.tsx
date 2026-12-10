import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { keepPreviousData, useQuery, useQueryClient } from "@tanstack/react-query";
import { ChevronDown, Loader2, SlidersHorizontal } from "lucide-react";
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
  clearLegacyRagThreadStorage,
  readPortalViewFromUrl,
  readThreadIdFromUrl,
  writePortalViewToUrl,
  writeThreadIdToUrl,
  type RagChatTurn,
  type RagClarificationOption,
  type RagConversationThread,
  type RagDocMetadataField,
  type RagDocSavePayload,
  type RagDocumentQueryState,
  type RagDocumentStudioCopy,
  type RagExamplePrompt,
  type RagIndexMeta,
  type RagPortalDoc,
} from "@/components/rag";
import {
  DEFAULT_PUBLIC_THINKING_PRESET,
  RagApiError,
  RagDocClientError,
  RagRunStreamError,
  cancelChatRun,
  createFindartDoc,
  deleteOrRestoreFindartDoc,
  deleteThread,
  deriveServiceReadiness,
  fetchFindartDocDetail,
  fetchHealth,
  fetchThread,
  fetchThreadDiagnostics,
  fetchThreads,
  findRecoveredThreadTurn,
  formatUserFacingStreamError,
  getHealthRefetchInterval,
  isPublicThinkingPreset,
  listFindartDocs,
  mapChatStatusToRagStatus,
  mapClarificationOptionsToRagOptions,
  mapQueryNoticeToRagQueryNotice,
  mapSourcesToCitations,
  mapThreadTurnToRagChatTurn,
  mergeThreadDiagnosticsIntoTurns,
  parseFindartDocFile,
  resetFindartDocs,
  resolveRequestThinkingMode,
  resolveThinkingModeOnDebugExit,
  sendFeedback,
  shouldFinalizeUnterminatedStream,
  startChatRun,
  subscribeChatRun,
  toggleFindartDocStatus,
  updateFindartDoc,
  type ChatDiagnostics,
  type PublicThinkingPreset,
  type RagProfile,
  type ThinkingMode,
  type ThreadResponse,
  type ThreadSummaryRecord,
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

const LEGACY_STORAGE_KEYS: readonly string[] = [
  "findart:chat:threads:v1",
  "findart:chat:active-thread:v1",
];
const MAX_THREADS_LIST = 24;
const PENDING_THREAD_PREFIX = "pending-thread-";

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

const DOC_PAGE_LIMIT = 20;

const FINDART_DEFAULT_DOC_DRAFT = {
  category: "사업보고서",
};

const FINDART_DOC_METADATA_FIELDS: RagDocMetadataField[] = [
  {
    key: "company",
    label: "발행사",
    placeholder: "예: 삼성전자",
    required: true,
    showInList: true,
    showInDetail: true,
  },
];

const FINDART_DOC_STUDIO_COPY: RagDocumentStudioCopy = {
  eyebrow: "DART 공시 라이브러리",
  listTitle: "수록 공시 문서",
  listDescription: "수록된 기업 공시를 발행사·유형·키워드로 찾아 원문을 열람하고 바로 질문할 수 있습니다.",
  createTitle: "새 공시 문서 등록",
  editTitle: "공시 문서 편집",
  detailFallbackTitle: "공시 원문",
  searchPlaceholder: "기업명, 공시 제목, 내용 검색",
  categoryAllLabel: "전체 공시 유형",
  categoryFilterLabel: "공시 유형 필터",
  statusAllLabel: "전체 상태",
  publishedLabel: "게시 중",
  withdrawnLabel: "사용 중단",
  emptyListMessage: "조건에 맞는 공시 문서가 없습니다.",
  createButtonLabel: "새 공시 등록",
  resetButtonLabel: "기본 공시 복원",
  backToListLabel: "목록으로",
  backToChatLabel: "질문 화면으로",
  askAboutDocLabel: "이 공시로 질문하기",
  unlockWriteLabel: "편집 잠금 해제",
  editButtonLabel: "편집",
  deleteButtonLabel: "공시 삭제",
  restoreButtonLabel: "원본 복원",
  titleFieldLabel: "공시 제목",
  titlePlaceholder: "예: 삼성전자 2025년 사업보고서",
  categoryFieldLabel: "공시 유형",
  metadataSummaryLabel: "발행사 정보",
  bodyFieldLabel: "공시 원문",
  bodyHelperText:
    "제목(#)과 표(|)를 포함해 작성할 수 있으며, .md·.txt·.pdf 파일을 불러와 본문에 바로 채울 수 있습니다.",
  uploadButtonLabel: "파일 불러오기 (.md/.txt/.pdf)",
  saveButtonLabel: "저장 및 반영",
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

function mapThreadSummaryToConversation(summary: ThreadSummaryRecord): RagConversationThread {
  return {
    id: summary.thread_id,
    title: summary.title || "새 대화",
    updatedAt: summary.updated_at,
    createdAt: summary.created_at,
    expiresAt: summary.expires_at,
    turnCount: summary.turn_count,
    hasRunningTurn: summary.has_running_turn,
    turnsLoaded: false,
    turns: [],
  };
}

function mapThreadDetailToConversation(
  detail: ThreadResponse,
  existingTurns?: RagChatTurn[],
): RagConversationThread {
  const existingByTrace = new Map<string, RagChatTurn>();
  if (existingTurns) {
    for (const turn of existingTurns) {
      if (turn.traceId) {
        existingByTrace.set(turn.traceId, turn);
      }
    }
  }
  const turns = detail.turns.map((record) => {
    const mapped = mapThreadTurnToRagChatTurn(record);
    const prev = mapped.traceId ? existingByTrace.get(mapped.traceId) : undefined;
    if (!prev) return mapped;
    return {
      ...mapped,
      diagnostics: prev.diagnostics ?? mapped.diagnostics,
      thinking: prev.thinking ?? mapped.thinking,
      langfuseTraceUrl: prev.langfuseTraceUrl ?? mapped.langfuseTraceUrl,
    };
  });
  return {
    id: detail.thread_id,
    title: detail.title || summarizeThreadTitle(turns[0]?.question ?? "") || "새 대화",
    updatedAt: detail.updated_at,
    createdAt: detail.created_at,
    expiresAt: detail.expires_at,
    turnCount: turns.length,
    hasRunningTurn: turns.some((t) => t.running),
    turnsLoaded: true,
    turns,
  };
}

export function FindartChatPortal() {
  const queryClient = useQueryClient();
  const initialPortalView = useMemo(() => readPortalViewFromUrl(), []);
  const [activeView, setActiveView] = useState<"chat" | "documents">(initialPortalView.view);
  const [selectedDocId, setSelectedDocId] = useState<string | null>(initialPortalView.docId);
  const [companyFilter, setCompanyFilter] = useState<string>("전체");
  const [docQuery, setDocQuery] = useState<RagDocumentQueryState>({
    q: "",
    category: "전체",
    status: "all",
    offset: 0,
    limit: DOC_PAGE_LIMIT,
  });
  const [isSavingDoc, setIsSavingDoc] = useState(false);

  const [threads, setThreads] = useState<RagConversationThread[]>([]);
  const [activeThreadId, setActiveThreadId] = useState<string | null>(() => readThreadIdFromUrl());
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

  const docsQuery = useQuery({
    queryKey: [
      "findart-docs",
      companyFilter,
      docQuery.category,
      docQuery.q,
      docQuery.status,
      docQuery.offset,
      docQuery.limit,
    ],
    queryFn: ({ signal }) =>
      listFindartDocs(
        {
          company: companyFilter !== "전체" ? companyFilter : undefined,
          docType: docQuery.category !== "전체" ? docQuery.category : undefined,
          q: docQuery.q || undefined,
          status: docQuery.status,
          offset: docQuery.offset,
          limit: docQuery.limit,
        },
        { signal },
      ),
    placeholderData: keepPreviousData,
    enabled: activeView === "documents" && Boolean(healthQuery.data?.ready),
    staleTime: 15_000,
  });

  const indexMeta = useMemo<RagIndexMeta>(() => {
    if (docsQuery.data?.indexMeta) {
      return docsQuery.data.indexMeta;
    }
    const docCount = healthQuery.data?.document_count ?? 0;
    return {
      ...EMPTY_INDEX_META,
      docCount,
      publishedDocs: docCount,
    };
  }, [docsQuery.data?.indexMeta, healthQuery.data?.document_count]);

  const subscriptionsRef = useRef<Map<string, AbortController>>(new Map());
  const threadsRef = useRef<RagConversationThread[]>(threads);
  threadsRef.current = threads;
  const activeThreadIdRef = useRef<string | null>(activeThreadId);
  activeThreadIdRef.current = activeThreadId;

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
    ) => {
      setThreads((prev) =>
        prev.map((thread) => {
          if (thread.id !== threadId) return thread;
          const nextTurns = thread.turns.map((turn) =>
            turn.id === turnId ? updater(turn) : turn,
          );
          return {
            ...thread,
            updatedAt: new Date().toISOString(),
            turnCount: nextTurns.length,
            hasRunningTurn: nextTurns.some((turn) => turn.running),
            turnsLoaded: true,
            turns: nextTurns,
          };
        }),
      );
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
    setThreads((prev) =>
      prev.map((thread) => (thread.id === oldId ? { ...thread, id: newId } : thread)),
    );
    if (activeThreadIdRef.current === oldId) {
      activeThreadIdRef.current = newId;
      writeThreadIdToUrl(newId);
    }
    setActiveThreadId((prev) => (prev === oldId ? newId : prev));
  }, []);

  const rekeyTurnId = useCallback((threadId: string, oldTurnId: string, newTurnId: string) => {
    if (!newTurnId || oldTurnId === newTurnId) return;
    setThreads((prev) =>
      prev.map((thread) =>
        thread.id === threadId
          ? {
              ...thread,
              turns: thread.turns.map((turn) =>
                turn.id === oldTurnId ? { ...turn, id: newTurnId } : turn,
              ),
            }
          : thread,
      ),
    );
  }, []);

  const recoverExpiredTurn = useCallback(
    async (threadId: string, turnId: string) => {
      const targetTurn = threadsRef.current
        .find((t) => t.id === threadId)
        ?.turns.find((t) => t.id === turnId);

      try {
        const serverThread = await fetchThread(threadId);
        const matched =
          serverThread?.turns.find((rec) => rec.turn_id && rec.turn_id === turnId) ??
          (targetTurn
            ? findRecoveredThreadTurn(serverThread, {
                question: targetTurn.question,
                traceId: targetTurn.traceId,
              })
            : null);

        if (matched && !matched.running) {
          const recovered = mapThreadTurnToRagChatTurn(matched);
          updateTurn(threadId, turnId, (turn) => ({
            ...turn,
            ...recovered,
            id: turn.id,
            running: false,
            reconnecting: false,
            answer: recovered.answer || turn.answer,
            citations: recovered.citations.length > 0 ? recovered.citations : turn.citations,
            diagnostics: turn.diagnostics,
            thinking: turn.thinking,
            langfuseTraceUrl: turn.langfuseTraceUrl,
          }));
          return;
        }
      } catch {
        // 영속 스레드 조회 실패 시 아래 폴백 안내로 마무리한다.
      }

      updateTurn(threadId, turnId, (turn) => ({
        ...turn,
        running: false,
        reconnecting: false,
        status: turn.answer ? "answered" : "error",
        statusLabel: turn.answer ? "답변 중단" : "연결 만료",
        errorMessage: turn.answer
          ? "이전 응답 연결이 만료되어 일부 답변만 표시되었습니다. 필요하면 다시 시도해 주세요."
          : "이전 응답의 연결 시간이 만료되었습니다. 아래 '다시 답변' 버튼을 눌러 주세요.",
      }));
    },
    [updateTurn],
  );

  const attachToRun = useCallback(
    async (params: {
      threadId: string;
      turnId: string;
      runId: string;
      afterSeq: number;
    }) => {
      const { turnId, runId, afterSeq } = params;
      let currentThreadId = params.threadId;

      if (subscriptionsRef.current.has(currentThreadId)) {
        return;
      }

      const controller = new AbortController();
      subscriptionsRef.current.set(currentThreadId, controller);

      try {
        const result = await subscribeChatRun({
          runId,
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
              updateTurn(currentThreadId, turnId, (turn) => {
                const finalAnswer = ev.data.answer || turn.answer;
                return {
                  ...turn,
                  running: false,
                  reconnecting: false,
                  cancelled: true,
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
              });
            } else if (ev.event === "done") {
              if (ev.data.thread_id && ev.data.thread_id !== currentThreadId) {
                rekeyThreadId(currentThreadId, ev.data.thread_id);
                currentThreadId = ev.data.thread_id;
              }
              const mapped = mapChatStatusToRagStatus(ev.data.status);
              updateTurn(currentThreadId, turnId, (turn) => ({
                ...turn,
                running: false,
                reconnecting: false,
                cancelled: false,
                lastEventSeq: nextSeq(turn.lastEventSeq),
                answer: ev.data.answer || turn.answer,
                citations: mapSourcesToCitations(ev.data.sources),
                queryNotice: mapQueryNoticeToRagQueryNotice(ev.data.query_notice),
                clarificationOptions: mapClarificationOptionsToRagOptions(
                  ev.data.clarification_options,
                ),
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
              }));
            } else if (ev.event === "error") {
              if (ev.data.thread_id && ev.data.thread_id !== currentThreadId) {
                rekeyThreadId(currentThreadId, ev.data.thread_id);
                currentThreadId = ev.data.thread_id;
              }
              const mapped = mapChatStatusToRagStatus(ev.data.status);
              updateTurn(currentThreadId, turnId, (turn) => ({
                ...turn,
                running: false,
                reconnecting: false,
                lastEventSeq: nextSeq(turn.lastEventSeq),
                answer: ev.data.answer || turn.answer,
                citations:
                  ev.data.sources.length > 0
                    ? mapSourcesToCitations(ev.data.sources)
                    : turn.citations,
                queryNotice: mapQueryNoticeToRagQueryNotice(ev.data.query_notice),
                clarificationOptions: mapClarificationOptionsToRagOptions(
                  ev.data.clarification_options,
                ),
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
              }));
            }
          },
        });

        // 언마운트·StrictMode abort가 아닌 실제 비정상 종료인 경우에만 턴을 마감한다.
        if (shouldFinalizeUnterminatedStream(result, controller.signal)) {
          updateTurn(currentThreadId, turnId, (turn) => {
            if (!turn.running) return turn;
            return {
              ...turn,
              running: false,
              reconnecting: false,
              status: turn.answer ? "answered" : "error",
              statusLabel: turn.answer ? "근거 충족" : "답변 생성 실패",
              errorMessage: turn.answer
                ? undefined
                : "응답이 정상적으로 마무리되지 않았습니다. 다시 시도해 주세요.",
            };
          });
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
          updateTurn(currentThreadId, turnId, (turn) => ({
            ...turn,
            running: false,
            reconnecting: false,
            status: "error",
            statusLabel: "연결 만료",
            errorMessage: "응답 연결 확인이 만료되었습니다. 아래 '다시 답변' 버튼을 눌러 주세요.",
          }));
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
          updateTurn(currentThreadId, turnId, (turn) => ({
            ...turn,
            running: false,
            reconnecting: false,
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
          }));
        }
      } finally {
        if (subscriptionsRef.current.get(currentThreadId) === controller) {
          subscriptionsRef.current.delete(currentThreadId);
        }
      }
    },
    [recoverExpiredTurn, refetchHealth, rekeyThreadId, updateTurn],
  );

  const loadThreadDetail = useCallback(
    async (threadId: string, signal?: AbortSignal) => {
      if (!threadId || threadId.startsWith(PENDING_THREAD_PREFIX)) return null;
      try {
        const detail = await fetchThread(threadId, { signal });
        if (signal?.aborted) return null;

        if (!detail) {
          setThreads((prev) => prev.filter((t) => t.id !== threadId));
          if (activeThreadIdRef.current === threadId) {
            activeThreadIdRef.current = null;
            setActiveThreadId(null);
            writeThreadIdToUrl(null);
          } else if (readThreadIdFromUrl() === threadId) {
            writeThreadIdToUrl(null);
          }
          return null;
        }

        const existingTurns = threadsRef.current.find((t) => t.id === threadId)?.turns;
        const hydrated = mapThreadDetailToConversation(detail, existingTurns);

        setThreads((prev) => {
          const exists = prev.some((t) => t.id === hydrated.id);
          if (exists) {
            return prev.map((t) => (t.id === hydrated.id ? hydrated : t));
          }
          return [hydrated, ...prev].slice(0, MAX_THREADS_LIST);
        });

        for (const turn of hydrated.turns) {
          if (turn.running && turn.runId && !subscriptionsRef.current.has(hydrated.id)) {
            void attachToRun({
              threadId: hydrated.id,
              turnId: turn.id,
              runId: turn.runId,
              afterSeq: 0,
            });
            break;
          }
        }
        return hydrated;
      } catch (err) {
        if (signal?.aborted || (err instanceof DOMException && err.name === "AbortError")) {
          return null;
        }
        return null;
      }
    },
    [attachToRun],
  );

  // 부팅 시 구 localStorage 키를 1회 정리하고 서버 스레드 목록 및 URL ?thread=<id>를 복원한다.
  useEffect(() => {
    clearLegacyRagThreadStorage(LEGACY_STORAGE_KEYS);

    const bootController = new AbortController();
    const initialUrlThreadId = readThreadIdFromUrl();

    void (async () => {
      try {
        const summaries = await fetchThreads({ signal: bootController.signal });
        if (bootController.signal.aborted) return;

        setThreads((prev) => {
          const existingById = new Map(prev.map((t) => [t.id, t]));
          const nextList: RagConversationThread[] = [];
          for (const summary of summaries) {
            const existing = existingById.get(summary.thread_id);
            if (existing?.turnsLoaded) {
              nextList.push({
                ...existing,
                title: summary.title || existing.title,
                updatedAt: summary.updated_at,
                expiresAt: summary.expires_at,
              });
            } else {
              nextList.push(mapThreadSummaryToConversation(summary));
            }
          }
          // 로컬 낙관적 임시 스레드가 있으면 상단에 보존한다.
          const pending = prev.filter((t) => t.id.startsWith(PENDING_THREAD_PREFIX));
          return [...pending, ...nextList].slice(0, MAX_THREADS_LIST);
        });
      } catch {
        // 초기 목록 조회 실패 시 빈 목록으로 안전하게 시작한다.
      }

      if (initialUrlThreadId && !bootController.signal.aborted) {
        await loadThreadDetail(initialUrlThreadId, bootController.signal);
      }
    })();

    const handlePopState = () => {
      const nextPortalView = readPortalViewFromUrl();
      setActiveView(nextPortalView.view);
      setSelectedDocId(nextPortalView.docId);

      const nextThreadId = readThreadIdFromUrl();
      activeThreadIdRef.current = nextThreadId;
      setActiveThreadId(nextThreadId);
      if (nextThreadId) {
        const existing = threadsRef.current.find((t) => t.id === nextThreadId);
        if (!existing?.turnsLoaded) {
          void loadThreadDetail(nextThreadId);
        }
      }
    };
    window.addEventListener("popstate", handlePopState);

    const subs = subscriptionsRef.current;
    return () => {
      bootController.abort();
      window.removeEventListener("popstate", handlePopState);
      for (const controller of subs.values()) {
        controller.abort();
      }
      subs.clear();
    };
  }, [loadThreadDetail]);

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
      let resolvedTurnId = options?.retryTurnId ?? createId("turn");
      const rawThreadId = options?.existingThreadId ?? activeThreadIdRef.current;
      const isNewServerThread = !rawThreadId || rawThreadId.startsWith(PENDING_THREAD_PREFIX);
      let currentThreadId = rawThreadId;

      const pendingTurn: RagChatTurn = {
        id: resolvedTurnId,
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
        queryNotice: null,
        clarificationOptions: [],
      };

      if (!currentThreadId) {
        currentThreadId = createId("pending-thread");
        const newThread: RagConversationThread = {
          id: currentThreadId,
          title: summarizeThreadTitle(cleaned),
          updatedAt: nowIso,
          turnCount: 1,
          hasRunningTurn: true,
          turnsLoaded: true,
          turns: [pendingTurn],
        };
        setThreads((prev) => [newThread, ...prev].slice(0, MAX_THREADS_LIST));
        activeThreadIdRef.current = currentThreadId;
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
                turnCount: 1,
                hasRunningTurn: true,
                turnsLoaded: true,
                turns: [pendingTurn],
              },
              ...prev,
            ].slice(0, MAX_THREADS_LIST);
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
              turnCount: nextTurns.length,
              hasRunningTurn: true,
              turnsLoaded: true,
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
          threadId: isNewServerThread ? undefined : resolvedThreadId,
          retryTurnId: options?.retryTurnId,
          profile: debugMode ? selectedProfile : undefined,
          thinkingMode: effectiveThinkingMode,
          includeDiagnostics: debugMode,
          includeThinking: debugMode,
          debugPin: debugMode && debugPin ? debugPin : undefined,
        });

        if (started.thread_id && started.thread_id !== resolvedThreadId) {
          rekeyThreadId(resolvedThreadId, started.thread_id);
          resolvedThreadId = started.thread_id;
        } else if (started.thread_id && activeThreadIdRef.current === started.thread_id) {
          writeThreadIdToUrl(started.thread_id);
        }

        if (started.turn_id && started.turn_id !== resolvedTurnId) {
          rekeyTurnId(resolvedThreadId, resolvedTurnId, started.turn_id);
          resolvedTurnId = started.turn_id;
        }

        updateTurn(resolvedThreadId, resolvedTurnId, (turn) => ({
          ...turn,
          runId: started.run_id,
          lastEventSeq: 0,
          reconnecting: false,
          cancelled: false,
        }));

        await attachToRun({
          threadId: resolvedThreadId,
          turnId: resolvedTurnId,
          runId: started.run_id,
          afterSeq: 0,
        });
      } catch (err) {
        if (err instanceof RagApiError && err.isRateLimit) {
          updateTurn(resolvedThreadId, resolvedTurnId, (turn) => ({
            ...turn,
            running: false,
            reconnecting: false,
            status: "blocked",
            statusLabel: "요청 한도 초과",
            errorMessage: err.message,
          }));
        } else if (err instanceof RagApiError && err.status === 403) {
          setDebugPin("");
          setDebugMode(false);
          setShowPinDialog(true);
          updateTurn(resolvedThreadId, resolvedTurnId, (turn) => ({
            ...turn,
            running: false,
            reconnecting: false,
            status: "blocked",
            statusLabel: "점검 인증 필요",
            errorMessage: "점검 모드 비밀번호를 다시 확인해 주세요.",
          }));
        } else {
          if (!(err instanceof RagApiError) || err.status >= 500) {
            void refetchHealth();
          }
          const message =
            err instanceof RagApiError
              ? err.message
              : "일시적인 연결 오류가 발생했습니다. 잠시 후 다시 시도해 주세요.";
          updateTurn(resolvedThreadId, resolvedTurnId, (turn) => ({
            ...turn,
            running: false,
            reconnecting: false,
            status: "error",
            statusLabel: "답변 생성 실패",
            errorCode:
              err instanceof RagApiError ? `api_http_${err.status}` : "network_error",
            errorMessage: message,
          }));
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
      rekeyTurnId,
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

  const handleSelectClarificationOption = useCallback(
    (option: RagClarificationOption) => {
      const value = option.value.trim();
      if (!value) return;
      void executeQuestion(value);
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
      if (runningTurn.runId) {
        void cancelChatRun({
          runId: runningTurn.runId,
        }).catch(() => {
          // 이미 종료되었거나 만료된 실행의 취소 실패는 조용히 무시한다.
        });
      }

      updateTurn(threadId, runningTurn.id, (turn) => ({
        ...turn,
        running: false,
        reconnecting: false,
        cancelled: true,
        status: turn.answer ? "answered" : "error",
        statusLabel: "응답 중단",
        errorMessage: turn.answer
          ? "응답 생성을 중단했습니다. 이어서 질문하거나 다시 시도할 수 있습니다."
          : "응답 생성을 중단했습니다.",
      }));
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
    activeThreadIdRef.current = null;
    setActiveThreadId(null);
    writeThreadIdToUrl(null);
  }, []);

  const handleSelectThread = useCallback(
    (threadId: string) => {
      // 다른 스레드의 백그라운드 스트리밍 구독은 유지한 채 활성 스레드만 전환한다.
      activeThreadIdRef.current = threadId;
      setActiveThreadId(threadId);
      if (!threadId.startsWith(PENDING_THREAD_PREFIX)) {
        writeThreadIdToUrl(threadId);
      }
      const existing = threadsRef.current.find((t) => t.id === threadId);
      if (
        !existing?.turnsLoaded ||
        (existing.hasRunningTurn && !subscriptionsRef.current.has(threadId))
      ) {
        void loadThreadDetail(threadId);
      }
    },
    [loadThreadDetail],
  );

  const handleDeleteThread = useCallback((threadId: string) => {
    const targetThread = threadsRef.current.find((t) => t.id === threadId);
    if (targetThread) {
      for (const turn of targetThread.turns) {
        if (turn.running && turn.runId) {
          void cancelChatRun({
            runId: turn.runId,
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

    setThreads((prev) => prev.filter((t) => t.id !== threadId));
    if (activeThreadIdRef.current === threadId) {
      activeThreadIdRef.current = null;
      setActiveThreadId(null);
      writeThreadIdToUrl(null);
    }
    if (!threadId.startsWith(PENDING_THREAD_PREFIX)) {
      void deleteThread(threadId).catch(() => {
        // 서버에 만료되었거나 아직 생성되지 않은 스레드는 조용히 무시한다.
      });
    }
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

  const handleExitDebugMode = useCallback(() => {
    setDebugMode(false);
    setSelectedThinkingMode((prev) => resolveThinkingModeOnDebugExit(prev, lastPublicPreset));
  }, [lastPublicPreset]);

  const handleActiveViewChange = useCallback(
    (nextView: "chat" | "documents", nextDocId?: string | null) => {
      const resolvedDocId = nextView === "documents" ? (nextDocId ?? null) : null;
      setActiveView(nextView);
      setSelectedDocId(resolvedDocId);
      writePortalViewToUrl(nextView, { docId: resolvedDocId });
    },
    [],
  );

  const handleSelectStudioDocId = useCallback(
    (docId: string | null) => {
      setSelectedDocId(docId);
      if (activeView === "documents") {
        writePortalViewToUrl("documents", { docId });
      }
    },
    [activeView],
  );

  const handleDocQueryChange = useCallback((nextQuery: RagDocumentQueryState) => {
    setDocQuery(nextQuery);
  }, []);

  const handleDocAuthFailure = useCallback((err: unknown) => {
    if (err instanceof RagDocClientError && (err.status === 403 || err.code === "forbidden")) {
      setDebugPin("");
      setDebugMode(false);
      setShowPinDialog(true);
    }
  }, []);

  const invalidateDocQueries = useCallback(async () => {
    await Promise.all([
      queryClient.invalidateQueries({ queryKey: ["findart-docs"] }),
      queryClient.invalidateQueries({ queryKey: ["findart-doc"] }),
      queryClient.invalidateQueries({ queryKey: ["findart-health"] }),
    ]);
  }, [queryClient]);

  const handleSaveDocument = useCallback(
    async (
      payload: RagDocSavePayload,
    ): Promise<{
      docId?: string | null;
      document?: RagPortalDoc | null;
      suggestedQuestion?: string;
    }> => {
      setIsSavingDoc(true);
      try {
        const companyFromMeta =
          typeof payload.metadata?.company === "string" ? payload.metadata.company.trim() : "";
        const resolvedCompany = companyFromMeta || payload.department?.trim() || "";
        const resolvedDocType = payload.category?.trim() || "사업보고서";

        let res;
        if (payload.action === "add_doc") {
          res = await createFindartDoc(
            {
              company: resolvedCompany,
              docType: resolvedDocType,
              title: payload.title?.trim() ?? "",
              text: payload.markdown ?? "",
              status: payload.status ?? "published",
            },
            { debugPin },
          );
        } else if (payload.action === "update_doc") {
          res = await updateFindartDoc(
            payload.docId ?? "",
            {
              company: resolvedCompany || undefined,
              docType: resolvedDocType,
              title: payload.title?.trim() || undefined,
              text: payload.markdown,
            },
            { debugPin },
          );
        } else if (payload.action === "toggle_status") {
          res = await toggleFindartDocStatus(
            payload.docId ?? "",
            payload.status ?? "published",
            { debugPin },
          );
        } else if (payload.action === "delete_doc") {
          res = await deleteOrRestoreFindartDoc(payload.docId ?? "", { debugPin });
        } else {
          res = await resetFindartDocs({ debugPin });
        }

        await invalidateDocQueries();
        return {
          docId: res.docId,
          document: res.document,
          suggestedQuestion: res.suggestedQuestion,
        };
      } catch (err) {
        handleDocAuthFailure(err);
        throw err;
      } finally {
        setIsSavingDoc(false);
      }
    },
    [debugPin, handleDocAuthFailure, invalidateDocQueries],
  );

  const handleParseUploadedFile = useCallback(
    async (file: File): Promise<{ title?: string; markdown: string }> => {
      try {
        const parsed = await parseFindartDocFile(file, { debugPin });
        return {
          title: parsed.title,
          markdown: parsed.markdown,
        };
      } catch (err) {
        handleDocAuthFailure(err);
        throw err;
      }
    },
    [debugPin, handleDocAuthFailure],
  );

  const canResetDocs = useMemo(() => {
    const raw = docsQuery.data?.rawIndexMeta;
    if (!raw) return false;
    return raw.custom_docs > 0 || raw.modified_base_docs > 0 || raw.withdrawn_docs > 0;
  }, [docsQuery.data?.rawIndexMeta]);

  const documentMode = debugMode && (docsQuery.data?.writeEnabled ?? true) ? "manage" : "readonly";

  const companyFilterSelect = useMemo(() => {
    const companies = docsQuery.data?.companies ?? [];
    if (companies.length === 0) return null;
    return (
      <div className="relative w-full sm:w-auto sm:max-w-[180px]">
        <select
          aria-label="발행사 필터"
          value={companyFilter}
          onChange={(e) => {
            setCompanyFilter(e.target.value);
            setDocQuery((prev) => ({ ...prev, offset: 0 }));
          }}
          className="h-9 w-full max-w-full cursor-pointer appearance-none truncate rounded-lg border border-slate-300 bg-white py-1.5 pl-3 pr-8 text-[13px] leading-normal text-slate-800 hover:border-slate-400 hover:bg-slate-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1d4354] dark:border-[#334457] dark:bg-[#16202b] dark:text-[#e6edf3] dark:hover:border-[#475d75] dark:hover:bg-[#1c2836] dark:focus-visible:outline-[#56a8c8]"
        >
          <option value="전체">전체 발행사</option>
          {companies.map((company) => (
            <option key={company} value={company}>
              {company}
            </option>
          ))}
        </select>
        <ChevronDown
          className="pointer-events-none absolute right-2.5 top-1/2 size-3.5 -translate-y-1/2 text-slate-500 dark:text-[#94a3b8]"
          aria-hidden="true"
        />
      </div>
    );
  }, [companyFilter, docsQuery.data?.companies]);

  const buildDocQuestion = useCallback((doc: RagPortalDoc) => {
    const prefix = doc.department ? `${doc.department}의 ` : "";
    return `${prefix}'${doc.title}' 공시의 핵심 내용을 요약해 주세요.`;
  }, []);

  const headerExtra = (
    <button
      type="button"
      aria-pressed={debugMode}
      aria-label="점검 모드"
      title="점검 모드"
      onClick={handleToggleDebugMode}
      className={`inline-flex h-8 min-w-8 cursor-pointer items-center justify-center gap-1.5 rounded-lg px-2 text-[13px] font-medium transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1d4354] sm:px-2.5 dark:focus-visible:outline-[#56a8c8] ${
        debugMode
          ? "border border-[#1d4354]/30 bg-[#e9f2f6] font-semibold text-[#1d4354] hover:bg-[#dceaf0] dark:border-[#56a8c8]/40 dark:bg-[rgba(86,168,200,0.16)] dark:text-[#7cc4df] dark:hover:bg-[rgba(86,168,200,0.24)]"
          : "text-slate-700 hover:bg-slate-100 hover:text-slate-950 dark:text-[#cbd5e1] dark:hover:bg-[#16202b] dark:hover:text-[#e6edf3]"
      }`}
    >
      <SlidersHorizontal className="size-4 sm:size-3.5" aria-hidden="true" />
      <span className="hidden sm:inline">점검 모드</span>
    </button>
  );

  const headerSubBar =
    debugMode && activeView === "chat" ? (
      <div
        role="region"
        aria-label="점검 모드 설정"
        className="flex flex-wrap items-center justify-end gap-2"
      >
        <label className="inline-flex max-w-full items-center gap-1.5">
          <span className="text-[11px] font-semibold text-slate-600 dark:text-[#94a3b8]">프로파일</span>
          <div className="relative max-w-full">
            <select
              aria-label="RAG 프로파일 선택"
              value={selectedProfile}
              onChange={(e) => setSelectedProfile(e.target.value as RagProfile)}
              className="h-8 max-w-full cursor-pointer appearance-none rounded-lg border border-[#1d4354]/30 bg-[#e9f2f6] py-1.5 pl-2.5 pr-7 font-mono text-xs font-semibold leading-normal text-[#1d4354] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1d4354] dark:border-[#56a8c8]/40 dark:bg-[#16202b] dark:text-[#7cc4df] dark:focus-visible:outline-[#56a8c8]"
            >
              {availableProfiles.map((prof) => (
                <option key={prof} value={prof}>
                  {prof}
                </option>
              ))}
            </select>
            <ChevronDown
              className="pointer-events-none absolute right-2 top-1/2 size-3.5 -translate-y-1/2 text-[#1d4354] dark:text-[#7cc4df]"
              aria-hidden="true"
            />
          </div>
        </label>
        <label className="inline-flex max-w-full items-center gap-1.5">
          <span className="text-[11px] font-semibold text-slate-600 dark:text-[#94a3b8]">추론 모드</span>
          <div className="relative max-w-full">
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
              className="h-8 max-w-full cursor-pointer appearance-none rounded-lg border border-[#1d4354]/30 bg-[#e9f2f6] py-1.5 pl-2.5 pr-7 text-xs font-semibold leading-normal text-[#1d4354] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1d4354] dark:border-[#56a8c8]/40 dark:bg-[#16202b] dark:text-[#7cc4df] dark:focus-visible:outline-[#56a8c8]"
            >
              {THINKING_MODE_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
            <ChevronDown
              className="pointer-events-none absolute right-2 top-1/2 size-3.5 -translate-y-1/2 text-[#1d4354] dark:text-[#7cc4df]"
              aria-hidden="true"
            />
          </div>
        </label>
      </div>
    ) : null;

  const statusBanner = serviceReadiness.bannerText ? (
    <div
      role="status"
      aria-live="polite"
      className="flex flex-none items-center justify-center gap-2 border-b border-amber-200/80 bg-amber-50/90 px-4 py-2 text-xs font-medium text-amber-900 dark:border-amber-500/30 dark:bg-amber-500/15 dark:text-amber-200"
    >
      <Loader2 className="size-3.5 shrink-0 animate-spin text-amber-700 dark:text-amber-300" aria-hidden="true" />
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
        assistantName="FinDart"
        showTurnStatusBadge={false}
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
        isSavingDoc={isSavingDoc}
        enableDocumentManager={true}
        documentMode={documentMode}
        documentNavLabel="공시 문서"
        activeView={activeView}
        initialDocumentId={selectedDocId}
        onActiveViewChange={handleActiveViewChange}
        onSaveDocument={handleSaveDocument}
        onParseUploadedFile={handleParseUploadedFile}
        documentStudioProps={{
          items: docsQuery.data?.items ?? [],
          categories: docsQuery.data?.docTypes ?? [],
          totalCount: docsQuery.data?.total ?? 0,
          pageOffset: docQuery.offset,
          pageLimit: docQuery.limit,
          loadingList: docsQuery.isLoading || docsQuery.isFetching,
          canResetDocs,
          enableFeedbackQueue: false,
          copy: FINDART_DOC_STUDIO_COPY,
          metadataFields: FINDART_DOC_METADATA_FIELDS,
          defaultDraft: FINDART_DEFAULT_DOC_DRAFT,
          extraToolbarFilters: companyFilterSelect,
          onQueryChange: handleDocQueryChange,
          onFetchDocDetail: fetchFindartDocDetail,
          onSelectDocId: handleSelectStudioDocId,
          onRequestUnlockWrite: handleToggleDebugMode,
          onLockWrite: handleExitDebugMode,
          buildDocQuestion,
        }}
        citationGroupBy="docTitle"
        citationNumbering="hierarchical"
        headerExtra={headerExtra}
        headerSubBar={headerSubBar}
        statusBanner={statusBanner}
        composerControls={composerControls}
        onSendQuestion={handleSendQuestion}
        onSelectClarificationOption={handleSelectClarificationOption}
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
                    answerStatus={turn.status}
                    statusLabel={turn.statusLabel}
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
