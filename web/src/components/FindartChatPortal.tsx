import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { SlidersHorizontal } from "lucide-react";
import { DebugPinDialog } from "@/components/DebugPinDialog";
import { DiagnosticsDrawer } from "@/components/DiagnosticsDrawer";
import { FindartSourcePanel } from "@/components/FindartSourcePanel";
import {
  RAG_THEME_PRESETS,
  RagChatWorkspace,
  type RagAnswerStatus,
  type RagChatTurn,
  type RagCitation,
  type RagConversationThread,
  type RagExamplePrompt,
  type RagIndexMeta,
} from "@/components/rag";
import {
  RagApiError,
  deleteThread,
  fetchHealth,
  sendFeedback,
  streamChat,
  type ChatDiagnostics,
  type ChatStatus,
  type RagProfile,
  type SourceCitation,
  type ThinkingMode,
} from "@/lib/rag-api";

const THINKING_MODE_OPTIONS: ReadonlyArray<{ value: ThinkingMode; label: string }> = [
  { value: "postthink_b512g", label: "2-Stage Post-Think" },
  { value: "adaptive_postthink", label: "Adaptive Post-Think" },
  { value: "b512g", label: "Single Think" },
  { value: "p0lock", label: "직답 p0lock" },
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

function mapSourcesToCitations(sources: SourceCitation[]): RagCitation[] {
  return sources.map((src, idx) => {
    const rankNum = src.rank ?? idx + 1;
    const spanLabel =
      src.line_span && src.line_span.length >= 2
        ? `${src.line_span[0]}~${src.line_span[1]}행`
        : `${rankNum}번 근거`;
    const docLabel = [src.company, src.doc_type].filter(Boolean).join(" · ");
    return {
      id: src.source_id || `${src.document_id}-${rankNum}`,
      docId: src.document_id,
      docTitle: src.title || docLabel || src.document_id.slice(0, 10),
      sectionId: `${src.document_id}:${src.line_span?.[0] ?? rankNum}:${rankNum}`,
      sectionHeading: docLabel ? `${docLabel} · ${spanLabel}` : spanLabel,
      snippet: src.excerpt,
      department: src.company,
      company: src.company,
      docType: src.doc_type,
      lineSpan: src.line_span,
      score: src.score,
    };
  });
}

function loadStoredThreads(): RagConversationThread[] {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY_THREADS);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as unknown;
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter(
        (item): item is RagConversationThread =>
          Boolean(item) &&
          typeof item === "object" &&
          typeof (item as RagConversationThread).id === "string" &&
          Array.isArray((item as RagConversationThread).turns),
      )
      .slice(0, MAX_STORED_THREADS)
      .map((thread) => ({
        ...thread,
        // 새로고침 시 중단된 실행 상태 복구
        turns: thread.turns.map((turn) =>
          turn.running
            ? {
                ...turn,
                running: false,
                status: turn.answer ? "answered" : "error",
                statusLabel: turn.answer ? "답변 중단" : "응답 중단",
                errorMessage: turn.answer
                  ? turn.errorMessage
                  : "이전 응답이 완료되기 전에 화면이 새로고침되었습니다. 다시 시도해 주세요.",
              }
            : turn,
        ),
      }));
  } catch {
    return [];
  }
}

function loadStoredActiveThreadId(threads: RagConversationThread[]): string | null {
  try {
    const saved = window.localStorage.getItem(STORAGE_KEY_ACTIVE_THREAD);
    if (saved && threads.some((t) => t.id === saved)) return saved;
  } catch {
    // 저장소 접근 불가 시 무시한다.
  }
  return threads[0]?.id ?? null;
}

export function FindartChatPortal() {
  const [initialState] = useState(() => {
    const storedThreads = loadStoredThreads();
    return {
      threads: storedThreads,
      activeThreadId: loadStoredActiveThreadId(storedThreads),
    };
  });
  const [threads, setThreads] = useState<RagConversationThread[]>(initialState.threads);
  const [activeThreadId, setActiveThreadId] = useState<string | null>(initialState.activeThreadId);
  const [isRunning, setIsRunning] = useState(false);
  const [debugMode, setDebugMode] = useState(false);
  const [debugPin, setDebugPin] = useState<string>("");
  const [showPinDialog, setShowPinDialog] = useState(false);
  const [selectedProfile, setSelectedProfile] = useState<RagProfile>("adaptive_crag");
  const [selectedThinkingMode, setSelectedThinkingMode] =
    useState<ThinkingMode>("postthink_b512g");
  const thinkingModeEditedRef = useRef(false);

  const healthQuery = useQuery({
    queryKey: ["findart-health"],
    queryFn: ({ signal }) => fetchHealth(signal),
    staleTime: 60_000,
    retry: 1,
  });

  useEffect(() => {
    const serverDefault = healthQuery.data?.default_thinking_mode;
    if (
      !thinkingModeEditedRef.current &&
      serverDefault &&
      THINKING_MODE_OPTIONS.some((opt) => opt.value === serverDefault)
    ) {
      setSelectedThinkingMode(serverDefault);
    }
  }, [healthQuery.data?.default_thinking_mode]);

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

  const abortControllerRef = useRef<AbortController | null>(null);
  const activeThreadIdRef = useRef<string | null>(activeThreadId);
  activeThreadIdRef.current = activeThreadId;

  useEffect(() => {
    try {
      window.localStorage.setItem(
        STORAGE_KEY_THREADS,
        JSON.stringify(threads.slice(0, MAX_STORED_THREADS)),
      );
    } catch {
      // 저장 공간 한도 초과 등은 조용히 무시한다.
    }
  }, [threads]);

  useEffect(() => {
    try {
      if (activeThreadId) {
        window.localStorage.setItem(STORAGE_KEY_ACTIVE_THREAD, activeThreadId);
      } else {
        window.localStorage.removeItem(STORAGE_KEY_ACTIVE_THREAD);
      }
    } catch {
      // 저장소 접근 불가 시 무시한다.
    }
  }, [activeThreadId]);

  useEffect(() => {
    return () => {
      abortControllerRef.current?.abort();
    };
  }, []);

  const activeThread = useMemo(
    () => threads.find((t) => t.id === activeThreadId) ?? null,
    [threads, activeThreadId],
  );

  const updateTurn = useCallback(
    (threadId: string, turnId: string, updater: (turn: RagChatTurn) => RagChatTurn) => {
      setThreads((prev) =>
        prev.map((thread) =>
          thread.id === threadId
            ? {
                ...thread,
                updatedAt: new Date().toISOString(),
                turns: thread.turns.map((turn) => (turn.id === turnId ? updater(turn) : turn)),
              }
            : thread,
        ),
      );
    },
    [],
  );

  const rekeyThreadId = useCallback((oldId: string, newId: string) => {
    if (!newId || oldId === newId) return;
    setThreads((prev) =>
      prev.map((thread) => (thread.id === oldId ? { ...thread, id: newId } : thread)),
    );
    if (activeThreadIdRef.current === oldId) {
      activeThreadIdRef.current = newId;
    }
    setActiveThreadId((prev) => (prev === oldId ? newId : prev));
  }, []);

  const executeQuestion = useCallback(
    async (question: string, options?: { existingThreadId?: string; retryTurnId?: string }) => {
      const cleaned = question.trim();
      if (!cleaned) return;

      abortControllerRef.current?.abort();
      const controller = new AbortController();
      abortControllerRef.current = controller;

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
        setActiveThreadId(currentThreadId);
      } else {
        const targetId = currentThreadId;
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

      setIsRunning(true);
      let resolvedThreadId = currentThreadId;

      try {
        const finalResp = await streamChat({
          question: cleaned,
          threadId: resolvedThreadId,
          profile: debugMode ? selectedProfile : undefined,
          thinkingMode: debugMode ? selectedThinkingMode : undefined,
          includeDiagnostics: debugMode,
          includeThinking: debugMode,
          debugPin: debugMode && debugPin ? debugPin : undefined,
          signal: controller.signal,
          onEvent: (ev) => {
            if (ev.event === "status") {
              if (ev.data.thread_id && ev.data.thread_id !== resolvedThreadId) {
                rekeyThreadId(resolvedThreadId, ev.data.thread_id);
                resolvedThreadId = ev.data.thread_id;
              }
              updateTurn(resolvedThreadId, turnId, (turn) => ({
                ...turn,
                progressText: formatStreamStatusMessage(ev.data.stage, ev.data.message),
                traceId: ev.data.trace_id ?? turn.traceId,
                profile: ev.data.profile ?? turn.profile,
              }));
            } else if (ev.event === "sources") {
              const citations = mapSourcesToCitations(ev.data.sources);
              updateTurn(resolvedThreadId, turnId, (turn) => ({
                ...turn,
                citations,
                progressText:
                  citations.length > 0
                    ? `관련 공시 ${citations.length}건을 바탕으로 답변을 작성하고 있습니다…`
                    : "공시 내용을 확인하고 있습니다…",
              }));
            } else if (ev.event === "thinking_delta") {
              updateTurn(resolvedThreadId, turnId, (turn) => ({
                ...turn,
                thinking: (turn.thinking ?? "") + ev.data.delta,
                progressText: "공시 근거를 검산하고 있습니다…",
              }));
            } else if (ev.event === "delta") {
              updateTurn(resolvedThreadId, turnId, (turn) => ({
                ...turn,
                answer: turn.answer + ev.data.delta,
                progressText: "답변을 작성하고 있습니다…",
              }));
            } else if (ev.event === "diagnostics") {
              updateTurn(resolvedThreadId, turnId, (turn) => ({
                ...turn,
                diagnostics: ev.data as unknown as Record<string, unknown>,
                langfuseTraceUrl: ev.data.langfuse_trace_url ?? turn.langfuseTraceUrl,
              }));
            } else if (ev.event === "done") {
              if (ev.data.thread_id && ev.data.thread_id !== resolvedThreadId) {
                rekeyThreadId(resolvedThreadId, ev.data.thread_id);
                resolvedThreadId = ev.data.thread_id;
              }
              const mapped = mapChatStatus(ev.data.status);
              updateTurn(resolvedThreadId, turnId, (turn) => ({
                ...turn,
                running: false,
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
                errorMessage: ev.data.error_message ?? undefined,
              }));
            } else if (ev.event === "error") {
              if (ev.data.thread_id && ev.data.thread_id !== resolvedThreadId) {
                rekeyThreadId(resolvedThreadId, ev.data.thread_id);
                resolvedThreadId = ev.data.thread_id;
              }
              const mapped = mapChatStatus(ev.data.status);
              updateTurn(resolvedThreadId, turnId, (turn) => ({
                ...turn,
                running: false,
                answer: ev.data.answer || turn.answer,
                citations:
                  ev.data.sources.length > 0
                    ? mapSourcesToCitations(ev.data.sources)
                    : turn.citations,
                status: mapped.status,
                statusLabel: mapped.label,
                traceId: ev.data.trace_id,
                profile: ev.data.profile,
                latencyMs: ev.data.latency_ms,
                modelVersion: ev.data.model_version,
                errorMessage:
                  ev.data.error_message ||
                  "답변 생성 중 일시적인 오류가 발생했습니다. 아래 다시 시도 버튼을 눌러 주세요.",
              }));
            }
          },
        });

        // 스트림이 done/error 이벤트 없이 종료된 경우 안전하게 마감한다.
        if (!finalResp) {
          updateTurn(resolvedThreadId, turnId, (turn) => {
            if (!turn.running) return turn;
            return {
              ...turn,
              running: false,
              status: turn.answer ? "answered" : "error",
              statusLabel: turn.answer ? "근거 충족" : "답변 생성 실패",
              errorMessage: turn.answer
                ? undefined
                : "응답이 정상적으로 마무리되지 않았습니다. 다시 시도해 주세요.",
            };
          });
        }
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") {
          updateTurn(resolvedThreadId, turnId, (turn) => ({
            ...turn,
            running: false,
            status: turn.answer ? "answered" : "error",
            statusLabel: "응답 중단",
            errorMessage: turn.answer
              ? "응답 생성을 중단했습니다. 이어서 질문하거나 다시 시도할 수 있습니다."
              : "응답 생성을 중단했습니다.",
          }));
        } else if (err instanceof RagApiError && err.isRateLimit) {
          updateTurn(resolvedThreadId, turnId, (turn) => ({
            ...turn,
            running: false,
            status: "blocked",
            statusLabel: "요청 한도 초과",
            errorMessage: err.message,
          }));
        } else if (err instanceof RagApiError && err.status === 403) {
          setDebugPin("");
          setDebugMode(false);
          setShowPinDialog(true);
          updateTurn(resolvedThreadId, turnId, (turn) => ({
            ...turn,
            running: false,
            status: "blocked",
            statusLabel: "점검 인증 필요",
            errorMessage: "점검 모드 비밀번호를 다시 확인해 주세요.",
          }));
        } else {
          const message =
            err instanceof RagApiError
              ? err.message
              : "일시적인 연결 오류가 발생했습니다. 잠시 후 다시 시도해 주세요.";
          updateTurn(resolvedThreadId, turnId, (turn) => ({
            ...turn,
            running: false,
            status: "error",
            statusLabel: "답변 생성 실패",
            errorMessage: message,
          }));
        }
      } finally {
        if (abortControllerRef.current === controller) {
          abortControllerRef.current = null;
        }
        setIsRunning(false);
      }
    },
    [debugMode, debugPin, rekeyThreadId, selectedProfile, selectedThinkingMode, updateTurn],
  );

  const handleSendQuestion = useCallback(
    (question: string) => {
      void executeQuestion(question);
    },
    [executeQuestion],
  );

  const handleCancelRun = useCallback(() => {
    abortControllerRef.current?.abort();
  }, []);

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
    abortControllerRef.current?.abort();
    setIsRunning(false);
    setActiveThreadId(null);
  }, []);

  const handleSelectThread = useCallback((threadId: string) => {
    abortControllerRef.current?.abort();
    setIsRunning(false);
    setActiveThreadId(threadId);
  }, []);

  const handleDeleteThread = useCallback((threadId: string) => {
    if (activeThreadIdRef.current === threadId) {
      abortControllerRef.current?.abort();
      setIsRunning(false);
    }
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

  const handleToggleDebugMode = useCallback(() => {
    if (debugMode) {
      setDebugMode(false);
      return;
    }
    if (healthQuery.data?.pin_required && !debugPin) {
      setShowPinDialog(true);
      return;
    }
    setDebugMode(true);
  }, [debugMode, debugPin, healthQuery.data?.pin_required]);

  const headerExtra = (
    <div className="flex flex-wrap items-center justify-end gap-1.5">
      {debugMode ? (
        <>
          <label className="inline-flex items-center">
            <span className="sr-only">RAG 프로파일 선택</span>
            <select
              aria-label="RAG 프로파일 선택"
              value={selectedProfile}
              onChange={(e) => setSelectedProfile(e.target.value as RagProfile)}
              className="min-h-8 cursor-pointer rounded-lg border border-[#1d4354]/30 bg-[#e9f2f6] px-2 font-mono text-[11px] font-semibold text-[#1d4354] focus-visible:outline-2 focus-visible:outline-offset-2"
            >
              {availableProfiles.map((prof) => (
                <option key={prof} value={prof}>
                  {prof}
                </option>
              ))}
            </select>
          </label>
          <label className="inline-flex items-center">
            <span className="sr-only">추론 모드 선택</span>
            <select
              aria-label="추론 모드 선택"
              value={selectedThinkingMode}
              onChange={(e) => {
                thinkingModeEditedRef.current = true;
                setSelectedThinkingMode(e.target.value as ThinkingMode);
              }}
              className="min-h-8 cursor-pointer rounded-lg border border-[#1d4354]/30 bg-[#e9f2f6] px-2 text-[11px] font-semibold text-[#1d4354] focus-visible:outline-2 focus-visible:outline-offset-2"
            >
              {THINKING_MODE_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          </label>
        </>
      ) : null}
      <button
        type="button"
        aria-pressed={debugMode}
        onClick={handleToggleDebugMode}
        className={`inline-flex min-h-9 cursor-pointer items-center gap-1.5 rounded-lg px-2.5 text-[13px] font-medium transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 ${
          debugMode
            ? "border border-[#1d4354]/30 bg-[#e9f2f6] font-semibold text-[#1d4354] hover:bg-[#dceaf0]"
            : "text-slate-700 hover:bg-slate-100 hover:text-slate-950"
        }`}
      >
        <SlidersHorizontal className="size-3.5" aria-hidden="true" />
        <span className="hidden sm:inline">점검 모드</span>
      </button>
    </div>
  );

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
        enableDocumentManager={false}
        headerExtra={headerExtra}
        onSendQuestion={handleSendQuestion}
        onCancelRun={handleCancelRun}
        onRetryTurn={handleRetryTurn}
        onResetChat={handleResetChat}
        onSelectThread={handleSelectThread}
        onDeleteThread={handleDeleteThread}
        onSendFeedback={handleSendFeedback}
        renderSourcePanel={({ citation, theme, onClose }) => (
          <FindartSourcePanel citation={citation} theme={theme} onClose={onClose} />
        )}
        renderTurnFooter={
          debugMode
            ? (turn) =>
                !turn.running ? (
                  <DiagnosticsDrawer
                    diagnostics={(turn.diagnostics as ChatDiagnostics | null) ?? null}
                    thinkingText={turn.thinking}
                    traceId={turn.traceId}
                    langfuseTraceUrl={turn.langfuseTraceUrl}
                    profile={turn.profile}
                    modelVersion={turn.modelVersion}
                    latencyMs={turn.latencyMs}
                  />
                ) : null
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
