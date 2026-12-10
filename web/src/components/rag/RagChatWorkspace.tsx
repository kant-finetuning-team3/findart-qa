import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type ReactNode,
  type TouchEvent as ReactTouchEvent,
  type WheelEvent as ReactWheelEvent,
} from "react";
import {
  ArrowDown,
  ArrowUp,
  ArrowUpRight,
  Building2,
  Check,
  Copy,
  FileText,
  HelpCircle,
  MessageSquare,
  PanelLeft,
  RotateCw,
  Square,
  SquarePen,
  ThumbsDown,
  ThumbsUp,
  Trash2,
  X,
} from "lucide-react";
import { RagCitationTree } from "./RagCitationTree";
import {
  RagDocumentStudio,
  type RagDocumentStudioProps,
} from "./RagDocumentStudio";
import { RagMarkdown } from "./RagMarkdown";
import { RagSourcePanel } from "./RagSourcePanel";
import { RagUsageGuideDialog } from "./RagUsageGuideDialog";
import {
  decideAutoScroll,
  resolveFollowModeAfterScroll,
  resolveFollowModeOnUpwardIntent,
  shouldShowScrollToLatest,
  type AutoScrollFollowMode,
  type AutoScrollIntent,
} from "./autoScroll";
import { findSiblingCitations } from "./citationGrouping";
import {
  clampSourcePanelWidth,
  DEFAULT_SOURCE_PANEL_WIDTH,
  MAX_SOURCE_PANEL_WIDTH,
  MIN_SOURCE_PANEL_WIDTH,
} from "./markdownParser";
import {
  RAG_THEME_PRESETS,
  type RagChatTurn,
  type RagCitation,
  type RagCitationGroupBy,
  type RagCitationNumbering,
  type RagConversationThread,
  type RagDocSavePayload,
  type RagDocumentMode,
  type RagExamplePrompt,
  type RagFeedbackItem,
  type RagIndexMeta,
  type RagNumberedCitation,
  type RagPortalDoc,
  type RagThemeConfig,
} from "./types";

export interface RagSourcePanelRenderParams {
  citation: RagCitation;
  doc: RagPortalDoc | null;
  theme: RagThemeConfig;
  siblingCitations: RagNumberedCitation[];
  onSelectCitation: (citation: RagCitation) => void;
  onClose: () => void;
}

export interface RagChatWorkspaceProps {
  brandName: string;
  brandSubtitle?: string;
  brandMarkSrc?: string;
  assistantName: string;
  welcomeEyebrow?: string;
  welcomeTitle?: string;
  welcomeDescription?: string;
  scopeSummary: string;
  inputPlaceholder?: string;
  examples: RagExamplePrompt[];
  docs: RagPortalDoc[];
  indexMeta: RagIndexMeta;
  categories?: string[];
  theme?: RagThemeConfig;
  turns: RagChatTurn[];
  threads?: RagConversationThread[];
  activeThreadId?: string | null;
  feedbackItems?: RagFeedbackItem[];
  isRunning: boolean;
  submitDisabled?: boolean;
  submitDisabledMessage?: string;
  isSavingDoc?: boolean;
  enableDocumentManager?: boolean;
  documentMode?: RagDocumentMode;
  documentNavLabel?: string;
  activeView?: "chat" | "documents";
  initialDocumentId?: string | null;
  onActiveViewChange?: (view: "chat" | "documents", docId?: string | null) => void;
  documentStudioProps?: Partial<Omit<RagDocumentStudioProps, "theme" | "onBackToChat">>;
  renderDocumentStudio?: (params: {
    initialDocId: string | null;
    onBackToChat: (suggestedQuestion?: string) => void;
  }) => ReactNode;
  viewportHeightClassName?: string;
  onSendQuestion: (question: string) => void;
  onCancelRun?: () => void;
  onRetryTurn?: (turnId: string) => void;
  onResetChat: () => void;
  onSelectThread?: (threadId: string) => void;
  onDeleteThread?: (threadId: string) => void;
  onSaveDocument?: (payload: RagDocSavePayload) => Promise<{
    docId?: string | null;
    document?: RagPortalDoc | null;
    suggestedQuestion?: string;
  }>;
  onSendFeedback?: (payload: {
    turnId: string;
    question: string;
    helpful: boolean | null;
    note?: string;
  }) => Promise<void> | void;
  onResolveFeedback?: (feedbackId: string, resolvedDocId?: string) => Promise<void> | void;
  onParseUploadedFile?: (file: File) => Promise<{ title?: string; markdown: string }>;
  headerExtra?: ReactNode;
  headerSubBar?: ReactNode;
  statusBanner?: ReactNode;
  composerControls?: ReactNode;
  citationGroupBy?: RagCitationGroupBy;
  citationNumbering?: RagCitationNumbering;
  renderTurnFooter?: (turn: RagChatTurn) => ReactNode;
  renderSourcePanel?: (params: RagSourcePanelRenderParams) => ReactNode;
}

const DEFAULT_SIDEBAR_WIDTH = 264;
const MIN_SIDEBAR_WIDTH = 216;
const MAX_SIDEBAR_WIDTH = 440;
const SIDEBAR_STORAGE_KEY = "orae:rag-sidebar-width";
const SOURCE_PANEL_STORAGE_KEY = "rag-source-panel-width";
const FEEDBACK_REASON_CHIPS = [
  "수치·연도 누락",
  "출처 근거 부족",
  "질문 의도와 다름",
] as const;

function clampSidebarWidth(width: number): number {
  return Math.max(MIN_SIDEBAR_WIDTH, Math.min(MAX_SIDEBAR_WIDTH, Math.round(width)));
}

function formatThreadTime(iso: string): string {
  if (!iso) return "";
  const diffMin = Math.floor((Date.now() - new Date(iso).getTime()) / 60_000);
  if (diffMin < 1) return "방금";
  if (diffMin < 60) return `${diffMin}분 전`;
  const diffHr = Math.floor(diffMin / 60);
  if (diffHr < 24) return `${diffHr}시간 전`;
  return iso.slice(5, 10);
}

export function RagChatWorkspace({
  brandName,
  brandSubtitle = "기업 공시 도우미",
  brandMarkSrc,
  assistantName,
  welcomeEyebrow = "기업 공시 길잡이",
  welcomeTitle = "무엇을 도와드릴까요?",
  welcomeDescription = "수록된 기업 공시 문서를 바탕으로 수치와 사실을 근거 원문과 함께 안내합니다.",
  scopeSummary,
  inputPlaceholder = "궁금한 기업 공시나 재무·지배구조 내용을 물어보세요",
  examples,
  docs,
  indexMeta,
  categories = ["사업보고서", "기업지배구조보고서", "투자설명서", "주주총회"],
  theme = RAG_THEME_PRESETS.navy,
  turns,
  threads = [],
  activeThreadId,
  feedbackItems = [],
  isRunning,
  submitDisabled = false,
  submitDisabledMessage,
  isSavingDoc = false,
  enableDocumentManager = false,
  documentMode,
  documentNavLabel,
  activeView,
  initialDocumentId = null,
  onActiveViewChange,
  documentStudioProps,
  renderDocumentStudio,
  viewportHeightClassName = "h-[100dvh]",
  onSendQuestion,
  onCancelRun,
  onRetryTurn,
  onResetChat,
  onSelectThread,
  onDeleteThread,
  onSaveDocument,
  onSendFeedback,
  onResolveFeedback,
  onParseUploadedFile,
  headerExtra,
  headerSubBar,
  statusBanner,
  composerControls,
  citationGroupBy = "docId",
  citationNumbering = "hierarchical",
  renderTurnFooter,
  renderSourcePanel,
}: RagChatWorkspaceProps) {
  const [internalMode, setInternalMode] = useState<"chat" | "documents">(
    activeView ?? "chat",
  );
  const [studioInitialDocId, setStudioInitialDocId] = useState<string | null>(
    initialDocumentId,
  );
  const mode = activeView ?? internalMode;
  const resolvedDocumentMode: RagDocumentMode =
    documentMode ?? (onSaveDocument ? "manage" : "readonly");
  const resolvedDocNavLabel =
    documentNavLabel ?? (resolvedDocumentMode === "manage" ? "문서 관리" : "문서");

  useEffect(() => {
    if (initialDocumentId !== undefined) {
      setStudioInitialDocId(initialDocumentId);
    }
  }, [initialDocumentId]);

  function setMode(
    next: "chat" | "documents" | ((prev: "chat" | "documents") => "chat" | "documents"),
    nextDocId?: string | null,
  ) {
    const resolved = typeof next === "function" ? next(mode) : next;
    if (activeView === undefined) {
      setInternalMode(resolved);
    }
    onActiveViewChange?.(resolved, nextDocId);
  }
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [sidebarWidth, setSidebarWidth] = useState(DEFAULT_SIDEBAR_WIDTH);
  const [isResizingSidebar, setIsResizingSidebar] = useState(false);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
  const [draft, setDraft] = useState("");
  const [inputError, setInputError] = useState("");
  const [activeCitation, setActiveCitation] = useState<RagCitation | null>(null);
  const [activeCitationTurnId, setActiveCitationTurnId] = useState<string | null>(null);
  const [sourcePanelWidth, setSourcePanelWidth] = useState(DEFAULT_SOURCE_PANEL_WIDTH);
  const [isResizingSourcePanel, setIsResizingSourcePanel] = useState(false);
  const [viewportWidth, setViewportWidth] = useState<number | undefined>(undefined);
  const [showGuide, setShowGuide] = useState(false);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [feedbackOpenTurnId, setFeedbackOpenTurnId] = useState<string | null>(null);
  const [feedbackMemo, setFeedbackMemo] = useState("");
  const [showScrollBottom, setShowScrollBottom] = useState(false);

  const viewportRef = useRef<HTMLDivElement>(null);
  const contentRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const guideTriggerRef = useRef<HTMLButtonElement>(null);
  const citationTriggerRef = useRef<HTMLButtonElement | null>(null);
  const sidebarToggleRef = useRef<HTMLButtonElement>(null);
  const mobileDrawerCloseRef = useRef<HTMLButtonElement>(null);
  const composingRef = useRef(false);
  const resizeCleanupRef = useRef<(() => void) | null>(null);
  const sourceResizeCleanupRef = useRef<(() => void) | null>(null);

  const isEmpty = turns.length === 0;
  const isSendDisabled = draft.trim().length === 0 || isRunning || submitDisabled;
  const openFeedbackCount = feedbackItems.filter((f) => f.status === "open").length;

  useLayoutEffect(() => {
    const el = inputRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(180, Math.max(54, el.scrollHeight))}px`;
    el.style.overflowY = el.scrollHeight > 180 ? "auto" : "hidden";
  }, [draft, mode]);

  useEffect(() => {
    if (!submitDisabled) {
      setInputError("");
    }
  }, [submitDisabled]);

  // 질문을 보낸 직후나 다른 대화를 연 직후에는 스크롤 위치와 상관없이 최신 턴으로 내린다.
  // 스트리밍 중 사용자가 위로 스크롤하면 즉시 고정 이탈(detached)해 스크롤 싸움을 방지하고,
  // 다시 바닥에 도달하거나 "맨 아래로"를 누르면 추종을 재개한다.
  const followModeRef = useRef<AutoScrollFollowMode>("pinned");
  const scrollIntentRef = useRef<AutoScrollIntent>("instant");
  const lastScrollTopRef = useRef(0);
  const touchStartYRef = useRef<number | null>(null);

  const syncScrollBottom = useCallback(() => {
    const vp = viewportRef.current;
    if (!vp) {
      setShowScrollBottom(false);
      return;
    }
    const next = shouldShowScrollToLatest({
      scrollHeight: vp.scrollHeight,
      clientHeight: vp.clientHeight,
      scrollTop: vp.scrollTop,
    });
    setShowScrollBottom((prev) => (prev === next ? prev : next));
  }, []);

  useEffect(() => {
    followModeRef.current = "pinned";
    scrollIntentRef.current = "instant";
    lastScrollTopRef.current = 0;
    setShowScrollBottom(false);
  }, [activeThreadId]);

  useEffect(() => {
    if (mode !== "chat" || isEmpty) {
      setShowScrollBottom(false);
      return;
    }
    syncScrollBottom();
    if (typeof ResizeObserver === "undefined") return;
    const vp = viewportRef.current;
    if (!vp) return;
    const observer = new ResizeObserver(() => {
      syncScrollBottom();
    });
    observer.observe(vp);
    const contentEl = contentRef.current;
    if (contentEl) {
      observer.observe(contentEl);
    }
    return () => {
      observer.disconnect();
    };
  }, [mode, isEmpty, syncScrollBottom]);

  useEffect(() => {
    const vp = viewportRef.current;
    if (!vp || isEmpty) return;
    const distanceFromBottom = vp.scrollHeight - vp.scrollTop - vp.clientHeight;
    const decision = decideAutoScroll({
      mode: followModeRef.current,
      isRunning,
      distanceFromBottom,
      pendingIntent: scrollIntentRef.current,
    });
    scrollIntentRef.current = decision.nextIntent;
    followModeRef.current = decision.nextMode;
    if (decision.shouldScroll) {
      vp.scrollTo({ top: vp.scrollHeight, behavior: decision.behavior });
    }
    if (!decision.shouldScroll || decision.behavior === "auto") {
      syncScrollBottom();
    }
  }, [turns, isEmpty, isRunning, syncScrollBottom]);

  function handleViewportWheel(e: ReactWheelEvent<HTMLElement>) {
    if (e.deltaY < 0) {
      followModeRef.current = resolveFollowModeOnUpwardIntent({
        mode: followModeRef.current,
        isRunning,
      });
    }
  }

  function handleViewportTouchStart(e: ReactTouchEvent<HTMLElement>) {
    touchStartYRef.current = e.touches[0]?.clientY ?? null;
  }

  function handleViewportTouchMove(e: ReactTouchEvent<HTMLElement>) {
    const startY = touchStartYRef.current;
    const currentY = e.touches[0]?.clientY;
    if (startY !== null && currentY !== undefined && currentY - startY > 12) {
      followModeRef.current = resolveFollowModeOnUpwardIntent({
        mode: followModeRef.current,
        isRunning,
      });
    }
  }

  function handleViewportScroll() {
    const vp = viewportRef.current;
    if (!vp) return;
    const distanceFromBottom = vp.scrollHeight - vp.scrollTop - vp.clientHeight;
    followModeRef.current = resolveFollowModeAfterScroll({
      mode: followModeRef.current,
      isRunning,
      prevScrollTop: lastScrollTopRef.current,
      nextScrollTop: vp.scrollTop,
      distanceFromBottom,
    });
    lastScrollTopRef.current = vp.scrollTop;
    const next = shouldShowScrollToLatest({
      scrollHeight: vp.scrollHeight,
      clientHeight: vp.clientHeight,
      scrollTop: vp.scrollTop,
    });
    setShowScrollBottom((prev) => (prev === next ? prev : next));
  }

  function scrollToLatest() {
    const vp = viewportRef.current;
    if (!vp) {
      setShowScrollBottom(false);
      return;
    }
    if (isRunning) {
      followModeRef.current = "pinned";
    }
    scrollIntentRef.current = null;
    if (
      !shouldShowScrollToLatest({
        scrollHeight: vp.scrollHeight,
        clientHeight: vp.clientHeight,
        scrollTop: vp.scrollTop,
      })
    ) {
      setShowScrollBottom(false);
      return;
    }
    vp.scrollTo({ top: vp.scrollHeight, behavior: "smooth" });
  }

  function submitDraft(rawText?: string) {
    const text = (rawText ?? draft).trim();
    if (!text) {
      setInputError("질문 내용을 입력해 주세요.");
      inputRef.current?.focus();
      return;
    }
    if (text.length > 2000) {
      setInputError("질문은 2,000자 이내로 입력해 주세요.");
      return;
    }
    if (isRunning) return;
    if (submitDisabled) {
      setInputError(
        submitDisabledMessage || "공시 검색 인덱스를 초기화하고 있습니다. 잠시 후 다시 시도해 주세요.",
      );
      return;
    }
    setInputError("");
    setDraft("");
    followModeRef.current = "pinned";
    scrollIntentRef.current = "smooth";
    onSendQuestion(text);
  }

  function handleOpenCitation(
    citation: RagCitation,
    trigger: HTMLButtonElement,
    turnId?: string,
  ) {
    citationTriggerRef.current = trigger;
    setActiveCitation(citation);
    if (turnId) {
      setActiveCitationTurnId(turnId);
    }
  }

  function handleSelectSiblingCitation(citation: RagCitation) {
    setActiveCitation(citation);
  }

  function handleCloseCitation() {
    setActiveCitation(null);
    setActiveCitationTurnId(null);
    queueMicrotask(() => {
      citationTriggerRef.current?.focus({ preventScroll: true });
    });
  }

  async function handleCopyAnswer(turn: RagChatTurn) {
    try {
      await navigator.clipboard.writeText(turn.answer);
      setCopiedId(turn.id);
      setTimeout(() => setCopiedId((prev) => (prev === turn.id ? null : prev)), 1800);
    } catch {
      // clipboard unavailable
    }
  }

  function updateSidebarWidth(next: number) {
    const clamped = clampSidebarWidth(next);
    setSidebarWidth(clamped);
    try {
      window.localStorage.setItem(SIDEBAR_STORAGE_KEY, String(clamped));
    } catch {
      // ignore storage errors
    }
  }

  function getAvailableSourceViewportWidth(): number | undefined {
    if (typeof window === "undefined") return undefined;
    const reservedSidebar = sidebarOpen && window.innerWidth >= 1024 ? sidebarWidth : 0;
    return Math.max(0, window.innerWidth - reservedSidebar);
  }

  function updateSourcePanelWidth(next: number) {
    const clamped = clampSourcePanelWidth(next, getAvailableSourceViewportWidth());
    setSourcePanelWidth(clamped);
    try {
      window.localStorage.setItem(SOURCE_PANEL_STORAGE_KEY, String(clamped));
    } catch {
      // ignore storage errors
    }
  }

  useEffect(() => {
    const syncViewport = () => {
      setViewportWidth(window.innerWidth);
    };
    syncViewport();

    try {
      const saved = Number(window.localStorage.getItem(SIDEBAR_STORAGE_KEY));
      if (Number.isFinite(saved) && saved >= MIN_SIDEBAR_WIDTH && saved <= MAX_SIDEBAR_WIDTH) {
        setSidebarWidth(clampSidebarWidth(saved));
      }
    } catch {
      // ignore storage errors
    }

    try {
      const savedSource = Number(window.localStorage.getItem(SOURCE_PANEL_STORAGE_KEY));
      if (Number.isFinite(savedSource) && savedSource > 0) {
        setSourcePanelWidth(clampSourcePanelWidth(savedSource, window.innerWidth));
      }
    } catch {
      // ignore storage errors
    }

    window.addEventListener("resize", syncViewport);
    return () => {
      window.removeEventListener("resize", syncViewport);
      resizeCleanupRef.current?.();
      sourceResizeCleanupRef.current?.();
    };
  }, []);

  function handleSourcePanelResizeStart(e: React.PointerEvent<HTMLDivElement>) {
    e.preventDefault();
    sourceResizeCleanupRef.current?.();
    const startX = e.clientX;
    const startWidth = effectiveSourcePanelWidth;
    let latestWidth = startWidth;

    setIsResizingSourcePanel(true);
    const prevUserSelect = document.body.style.userSelect;
    const prevCursor = document.body.style.cursor;
    document.body.style.userSelect = "none";
    document.body.style.cursor = "col-resize";

    const onPointerMove = (moveEvent: PointerEvent) => {
      const deltaX = moveEvent.clientX - startX;
      latestWidth = clampSourcePanelWidth(
        startWidth - deltaX,
        getAvailableSourceViewportWidth(),
      );
      setSourcePanelWidth(latestWidth);
    };

    const cleanup = () => {
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("pointerup", onPointerEnd);
      window.removeEventListener("pointercancel", onPointerEnd);
      document.body.style.userSelect = prevUserSelect;
      document.body.style.cursor = prevCursor;
      setIsResizingSourcePanel(false);
      sourceResizeCleanupRef.current = null;
    };

    const onPointerEnd = () => {
      cleanup();
      updateSourcePanelWidth(latestWidth);
    };

    sourceResizeCleanupRef.current = cleanup;
    window.addEventListener("pointermove", onPointerMove);
    window.addEventListener("pointerup", onPointerEnd);
    window.addEventListener("pointercancel", onPointerEnd);
  }

  function handleSidebarResizeStart(e: React.PointerEvent<HTMLDivElement>) {
    e.preventDefault();
    resizeCleanupRef.current?.();
    const startX = e.clientX;
    const startWidth = sidebarWidth;
    let latestWidth = startWidth;

    setIsResizingSidebar(true);
    const prevUserSelect = document.body.style.userSelect;
    const prevCursor = document.body.style.cursor;
    document.body.style.userSelect = "none";
    document.body.style.cursor = "col-resize";

    const onPointerMove = (moveEvent: PointerEvent) => {
      latestWidth = clampSidebarWidth(startWidth + (moveEvent.clientX - startX));
      setSidebarWidth(latestWidth);
    };

    const cleanup = () => {
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("pointerup", onPointerEnd);
      window.removeEventListener("pointercancel", onPointerEnd);
      document.body.style.userSelect = prevUserSelect;
      document.body.style.cursor = prevCursor;
      setIsResizingSidebar(false);
      resizeCleanupRef.current = null;
    };

    const onPointerEnd = () => {
      cleanup();
      updateSidebarWidth(latestWidth);
    };

    resizeCleanupRef.current = cleanup;
    window.addEventListener("pointermove", onPointerMove);
    window.addEventListener("pointerup", onPointerEnd);
    window.addEventListener("pointercancel", onPointerEnd);
  }

  function toggleSidebar() {
    if (typeof window !== "undefined" && window.innerWidth < 1024) {
      setMobileSidebarOpen((v) => !v);
    } else {
      setSidebarOpen((v) => !v);
    }
  }

  useEffect(() => {
    if (!mobileSidebarOpen) return;
    mobileDrawerCloseRef.current?.focus({ preventScroll: true });
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setMobileSidebarOpen(false);
        queueMicrotask(() => sidebarToggleRef.current?.focus({ preventScroll: true }));
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [mobileSidebarOpen]);

  useEffect(() => {
    if (!activeCitation) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setActiveCitation(null);
        setActiveCitationTurnId(null);
        queueMicrotask(() => citationTriggerRef.current?.focus({ preventScroll: true }));
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [activeCitation]);

  const activeSourceDoc = activeCitation
    ? docs.find((d) => d.id === activeCitation.docId) ?? null
    : null;

  const activeSiblingCitations = useMemo(() => {
    if (!activeCitation) return [];
    const ownerTurn =
      (activeCitationTurnId
        ? turns.find((turn) => turn.id === activeCitationTurnId)
        : undefined) ??
      [...turns]
        .reverse()
        .find((turn) =>
          turn.citations.some(
            (c) => c.sectionId === activeCitation.sectionId || c.id === activeCitation.id,
          ),
        );
    if (!ownerTurn) return [];
    return findSiblingCitations(ownerTurn.citations, activeCitation, {
      groupBy: citationGroupBy,
      numbering: citationNumbering,
    });
  }, [activeCitation, activeCitationTurnId, turns, citationGroupBy, citationNumbering]);

  const availableSourceViewportWidth =
    viewportWidth !== undefined
      ? Math.max(0, viewportWidth - (sidebarOpen && viewportWidth >= 1024 ? sidebarWidth : 0))
      : undefined;
  const effectiveSourcePanelWidth = clampSourcePanelWidth(
    sourcePanelWidth,
    availableSourceViewportWidth,
  );
  const effectiveMaxSourcePanelWidth = clampSourcePanelWidth(
    MAX_SOURCE_PANEL_WIDTH,
    availableSourceViewportWidth,
  );

  const historyRailContent = (
    <div className="flex h-full w-full min-w-0 flex-col overflow-hidden bg-[#f8fafb] text-slate-900">
      <div className="flex shrink-0 items-center justify-between gap-2 border-b border-slate-200/80 px-3.5 py-3">
        <button
          type="button"
          onClick={() => {
            setMode("chat");
            setActiveCitation(null);
            setActiveCitationTurnId(null);
            setMobileSidebarOpen(false);
            onResetChat();
            queueMicrotask(() => inputRef.current?.focus());
          }}
          style={{ borderColor: theme.accent, color: theme.accent }}
          className="inline-flex min-h-9 min-w-0 flex-1 cursor-pointer items-center justify-center gap-1.5 rounded-xl border bg-white px-3 text-xs font-bold transition-colors hover:bg-slate-100"
        >
          <SquarePen className="size-3.5 shrink-0" aria-hidden="true" />
          <span className="truncate">새 대화 시작</span>
        </button>

        <button
          ref={mobileDrawerCloseRef}
          type="button"
          onClick={() => {
            setMobileSidebarOpen(false);
            queueMicrotask(() => sidebarToggleRef.current?.focus({ preventScroll: true }));
          }}
          aria-label="대화 기록 닫기"
          className="inline-flex min-h-10 min-w-10 shrink-0 cursor-pointer items-center justify-center rounded-lg text-slate-600 transition-colors hover:bg-slate-200/70 lg:hidden"
        >
          <X className="size-4" aria-hidden="true" />
        </button>
      </div>

      <div className="min-w-0 flex-1 overflow-x-hidden overflow-y-auto px-2.5 py-3">
        <p className="mb-2 truncate px-2 text-[11px] font-bold tracking-wide text-slate-500">
          이전 대화 ({threads.length})
        </p>

        {threads.length === 0 ? (
          <div className="mx-1 rounded-xl border border-dashed border-slate-300/90 bg-white/70 p-3.5 text-xs leading-relaxed text-slate-500">
            질문을 시작하면 이전 대화가 여기에 자동 저장됩니다.
          </div>
        ) : (
          <ul className="flex w-full min-w-0 flex-col gap-1" aria-label="이전 대화 목록">
            {threads.map((thread) => {
              const isSelected = thread.id === activeThreadId && mode === "chat";
              const hasRunningTurn =
                thread.turns.length > 0
                  ? thread.turns.some((t) => t.running)
                  : Boolean(thread.hasRunningTurn);
              const displayTurnCount =
                thread.turns.length > 0
                  ? thread.turns.length
                  : (thread.turnCount ?? 0);
              return (
                <li
                  key={thread.id}
                  className="group relative flex w-full min-w-0 items-center gap-1 overflow-hidden"
                >
                  <button
                    type="button"
                    title={thread.title}
                    onClick={() => {
                      setMode("chat");
                      setActiveCitation(null);
                      setActiveCitationTurnId(null);
                      setMobileSidebarOpen(false);
                      onSelectThread?.(thread.id);
                    }}
                    style={
                      isSelected
                        ? {
                            backgroundColor: theme.accentSoft,
                            color: theme.accent,
                          }
                        : undefined
                    }
                    className={`flex min-h-10 min-w-0 flex-1 cursor-pointer items-center gap-2 overflow-hidden rounded-xl px-2.5 py-2 text-left transition-colors ${
                      isSelected
                        ? "font-semibold hover:opacity-85"
                        : "text-slate-700 hover:bg-slate-200/60 hover:text-slate-950"
                    }`}
                  >
                    <MessageSquare
                      className="size-3.5 shrink-0 opacity-70"
                      aria-hidden="true"
                    />
                    <div className="min-w-0 flex-1 overflow-hidden">
                      <span className="flex w-full items-center gap-1.5 text-xs">
                        <span className="min-w-0 flex-1 truncate">{thread.title}</span>
                        {hasRunningTurn ? (
                          <span
                            role="status"
                            aria-label="답변 생성 중"
                            title="답변 생성 중"
                            style={{ backgroundColor: theme.accent }}
                            className="inline-block size-2 shrink-0 animate-pulse rounded-full"
                          />
                        ) : null}
                      </span>
                      <span className="block w-full truncate text-[10px] font-normal text-slate-400">
                        질문 {displayTurnCount}건 · {formatThreadTime(thread.updatedAt)}
                      </span>
                    </div>
                  </button>

                  {onDeleteThread ? (
                    <button
                      type="button"
                      onClick={() => onDeleteThread(thread.id)}
                      aria-label={`${thread.title} 대화 삭제`}
                      className="inline-flex min-h-8 min-w-8 shrink-0 cursor-pointer items-center justify-center rounded-lg text-slate-400 transition-colors hover:bg-red-50 hover:text-red-700"
                    >
                      <Trash2 className="size-3.5" aria-hidden="true" />
                    </button>
                  ) : null}
                </li>
              );
            })}
          </ul>
        )}
      </div>
    </div>
  );

  return (
    <div
      className={`flex ${viewportHeightClassName} min-h-[600px] w-full flex-col overflow-hidden bg-white text-slate-900`}
    >
      {/* Slim minimalist header */}
      <header className="flex min-h-[58px] flex-none items-center justify-between gap-3 border-b border-slate-200/90 bg-white px-4 sm:px-5">
        <div className="flex min-w-0 items-center gap-2">
          {mode === "chat" ? (
            <button
              ref={sidebarToggleRef}
              type="button"
              onClick={toggleSidebar}
              aria-label="이전 대화 목록 열기 또는 닫기"
              className="inline-flex min-h-10 min-w-10 cursor-pointer items-center justify-center rounded-lg text-slate-600 transition-colors hover:bg-slate-100 hover:text-slate-950 sm:min-h-9 sm:min-w-9"
            >
              <PanelLeft className="size-4" aria-hidden="true" />
            </button>
          ) : null}

          {brandMarkSrc ? (
            <img src={brandMarkSrc} width={25} height={25} alt="" className="shrink-0" />
          ) : (
            <span
              style={{ backgroundColor: theme.accent }}
              className="grid size-7 shrink-0 place-items-center rounded-lg text-xs font-bold text-white"
              aria-hidden="true"
            >
              {brandName.slice(0, 1)}
            </span>
          )}
          <div className="flex min-w-0 items-baseline gap-2">
            <button
              type="button"
              onClick={() => setMode("chat")}
              className="cursor-pointer truncate rounded px-1 text-[15px] font-bold tracking-tight text-slate-950 transition-colors hover:bg-slate-100"
            >
              {brandName}
            </button>
            <span className="hidden text-xs font-medium text-slate-500 xl:inline">
              {brandSubtitle}
            </span>
          </div>
        </div>

        <nav className="flex shrink-0 items-center gap-1" aria-label="포털 메뉴">
          {enableDocumentManager ? (
            <button
              type="button"
              onClick={() => {
                setStudioInitialDocId(null);
                setMode((prev) => (prev === "documents" ? "chat" : "documents"), null);
              }}
              style={
                mode === "documents"
                  ? { backgroundColor: theme.accentSoft, color: theme.accent }
                  : undefined
              }
              className={`inline-flex min-h-10 cursor-pointer items-center gap-1.5 rounded-lg px-3 text-[13px] font-semibold transition-colors sm:min-h-9 ${
                mode === "documents"
                  ? "hover:opacity-85"
                  : "text-slate-700 hover:bg-slate-100 hover:text-slate-950"
              }`}
            >
              <FileText className="size-3.5" aria-hidden="true" />
              <span>{resolvedDocNavLabel}</span>
              {openFeedbackCount > 0 && documentStudioProps?.enableFeedbackQueue ? (
                <span className="inline-flex min-w-4 items-center justify-center rounded-full bg-amber-600 px-1 text-[10px] font-bold leading-4 text-white">
                  {openFeedbackCount}
                </span>
              ) : null}
            </button>
          ) : null}

          <button
            type="button"
            disabled={isEmpty && !draft && mode === "chat"}
            onClick={() => {
              setMode("chat");
              setActiveCitation(null);
              setActiveCitationTurnId(null);
              setDraft("");
              setInputError("");
              onResetChat();
              queueMicrotask(() => inputRef.current?.focus());
            }}
            className={`${
              mode === "documents"
                ? "hidden sm:inline-flex"
                : sidebarOpen
                  ? "inline-flex lg:hidden"
                  : "inline-flex"
            } min-h-10 cursor-pointer items-center gap-1.5 rounded-lg px-3 text-[13px] font-medium text-slate-700 transition-colors hover:bg-slate-100 hover:text-slate-950 disabled:cursor-not-allowed disabled:opacity-45 sm:min-h-9`}
          >
            <SquarePen className="size-3.5" aria-hidden="true" />
            <span>새 대화</span>
          </button>

          {headerExtra}

          <button
            ref={guideTriggerRef}
            type="button"
            aria-haspopup="dialog"
            onClick={() => setShowGuide(true)}
            className="inline-flex min-h-10 min-w-10 cursor-pointer items-center justify-center gap-1.5 rounded-lg px-2.5 text-[13px] font-medium text-slate-700 transition-colors hover:bg-slate-100 hover:text-slate-950 sm:min-h-9 sm:min-w-9 sm:px-3"
          >
            <HelpCircle className="size-3.5" aria-hidden="true" />
            <span className="hidden sm:inline">사용 안내</span>
          </button>
        </nav>
      </header>

      {mode === "chat" && headerSubBar ? (
        <div className="flex-none border-b border-slate-200/80 bg-slate-50/90 px-4 py-1.5 sm:px-5">
          {headerSubBar}
        </div>
      ) : null}

      {/* Body */}
      {mode === "documents" && enableDocumentManager ? (
        renderDocumentStudio ? (
          renderDocumentStudio({
            initialDocId: studioInitialDocId,
            onBackToChat: (suggestedQuestion) => {
              setMode("chat", null);
              setActiveCitation(null);
              setActiveCitationTurnId(null);
              if (suggestedQuestion) {
                setDraft("");
                setInputError("");
                onResetChat();
                onSendQuestion(suggestedQuestion);
              }
            },
          })
        ) : (
          <RagDocumentStudio
            mode={resolvedDocumentMode}
            docs={docs}
            indexMeta={indexMeta}
            categories={categories}
            theme={theme}
            initialDocId={studioInitialDocId}
            feedbackItems={feedbackItems}
            busy={isSavingDoc}
            onSaveAction={onSaveDocument}
            onResolveFeedback={onResolveFeedback}
            onParseUploadedFile={onParseUploadedFile}
            {...documentStudioProps}
            onBackToChat={(suggestedQuestion) => {
              setMode("chat", null);
              setActiveCitation(null);
              setActiveCitationTurnId(null);
              if (suggestedQuestion) {
                setDraft("");
                setInputError("");
                onResetChat();
                onSendQuestion(suggestedQuestion);
              }
            }}
          />
        )
      ) : (
        <div className="relative flex min-h-0 flex-1 overflow-hidden">
          {/* Desktop Resizable Left Conversation History Sidebar */}
          {sidebarOpen ? (
            <aside
              aria-label="이전 대화 사이드바"
              style={{ width: `${sidebarWidth}px` }}
              className="relative hidden shrink-0 overflow-visible border-r border-slate-200 lg:flex"
            >
              <div className="min-w-0 flex-1 overflow-hidden">
                {historyRailContent}
              </div>
              <div
                role="separator"
                aria-orientation="vertical"
                aria-label="이전 대화 사이드바 너비 조절"
                aria-valuemin={MIN_SIDEBAR_WIDTH}
                aria-valuemax={MAX_SIDEBAR_WIDTH}
                aria-valuenow={sidebarWidth}
                title="드래그해 사이드바 너비 조절 (더블클릭 시 초기화)"
                tabIndex={0}
                onPointerDown={handleSidebarResizeStart}
                onDoubleClick={() => updateSidebarWidth(DEFAULT_SIDEBAR_WIDTH)}
                onKeyDown={(e) => {
                  if (e.key === "ArrowLeft") {
                    e.preventDefault();
                    updateSidebarWidth(sidebarWidth - 16);
                  } else if (e.key === "ArrowRight") {
                    e.preventDefault();
                    updateSidebarWidth(sidebarWidth + 16);
                  }
                }}
                className={`group/resize absolute inset-y-0 -right-1.5 z-20 flex w-3 cursor-col-resize select-none touch-none items-center justify-center focus-visible:outline-none ${
                  isResizingSidebar ? "bg-slate-400/20" : ""
                }`}
              >
                <span
                  className={`h-10 w-0.5 rounded-full transition-colors ${
                    isResizingSidebar
                      ? "bg-slate-600"
                      : "bg-transparent group-hover/resize:bg-slate-400 group-focus-visible/resize:bg-slate-600"
                  }`}
                  aria-hidden="true"
                />
              </div>
            </aside>
          ) : null}

          {/* Mobile Drawer Left Conversation History */}
          {mobileSidebarOpen ? (
            <div
              role="dialog"
              aria-modal="true"
              aria-label="이전 대화 목록"
              className="fixed inset-0 z-[60] flex bg-slate-950/35 lg:hidden"
            >
              <aside className="h-full w-[min(280px,82vw)] shrink-0 overflow-hidden border-r border-slate-200 bg-white shadow-xl">
                {historyRailContent}
              </aside>
              <button
                type="button"
                aria-label="배경 닫기"
                onClick={() => {
                  setMobileSidebarOpen(false);
                  queueMicrotask(() => sidebarToggleRef.current?.focus({ preventScroll: true }));
                }}
                className="flex-1 cursor-pointer bg-transparent hover:bg-slate-950/10"
              />
            </div>
          ) : null}

          {/* Center Chat Column */}
          <div className="relative flex min-w-0 flex-1 flex-col bg-white">
            {statusBanner}
            <main
              ref={viewportRef}
              onScroll={handleViewportScroll}
              onWheel={handleViewportWheel}
              onTouchStart={handleViewportTouchStart}
              onTouchMove={handleViewportTouchMove}
              aria-label="대화 내용"
              className={`min-h-0 flex-1 overflow-y-auto px-4 sm:px-6 ${
                isEmpty ? "flex flex-col justify-center" : "py-7"
              }`}
              style={
                isEmpty
                  ? {
                      background: `radial-gradient(64% 48% at 50% 0%, ${theme.accentSoft}99 0%, #ffffff 74%)`,
                    }
                  : undefined
              }
            >
              {isEmpty ? (
                <section className="mx-auto flex w-full max-w-[720px] flex-col items-center py-6 text-center">
                  <span
                    style={{
                      backgroundColor: theme.accentSoft,
                      color: theme.accent,
                    }}
                    className="inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold"
                  >
                    <span>{welcomeEyebrow}</span>
                    {indexMeta.publishedDocs > 0 ? (
                      <>
                        <span className="opacity-50">·</span>
                        <span className="tabular-nums">
                          {indexMeta.publishedSections > 0
                            ? `게시 문서 ${indexMeta.publishedDocs.toLocaleString()}종 (${indexMeta.publishedSections.toLocaleString()}조항)`
                            : `수록 공시 ${indexMeta.publishedDocs.toLocaleString()}건`}
                        </span>
                      </>
                    ) : null}
                  </span>

                  <h1 className="mt-4 text-2xl font-bold tracking-tight text-slate-950 sm:text-[34px] sm:leading-[1.28]">
                    {welcomeTitle}
                  </h1>
                  <p className="mt-2.5 max-w-lg text-sm leading-relaxed text-slate-600 sm:text-[15px]">
                    {welcomeDescription}
                  </p>

                  {/* Centered Composer inside Empty State */}
                  <div className="mt-7 w-full text-left">
                    <form
                      onSubmit={(e) => {
                        e.preventDefault();
                        submitDraft();
                      }}
                      noValidate
                    >
                      <div
                        className={`rounded-2xl border bg-white p-4 shadow-[0_8px_30px_rgba(23,46,65,0.06)] transition-colors focus-within:border-slate-500 ${
                          inputError ? "border-red-500" : "border-slate-300/90"
                        }`}
                      >
                        <label htmlFor="rag-chat-input" className="sr-only">
                          질문 입력
                        </label>
                        <textarea
                          id="rag-chat-input"
                          ref={inputRef}
                          rows={2}
                          value={draft}
                          onChange={(e) => {
                            setDraft(e.target.value);
                            if (inputError) setInputError("");
                          }}
                          onCompositionStart={() => {
                            composingRef.current = true;
                          }}
                          onCompositionEnd={() => {
                            composingRef.current = false;
                          }}
                          onKeyDown={(e) => {
                            if (
                              composingRef.current ||
                              e.nativeEvent.isComposing ||
                              e.nativeEvent.keyCode === 229
                            ) {
                              return;
                            }
                            if (e.key === "Enter" && !e.shiftKey) {
                              e.preventDefault();
                              submitDraft();
                            }
                          }}
                          placeholder={inputPlaceholder}
                          className="block w-full resize-none border-0 bg-transparent text-[15px] leading-relaxed text-slate-900 placeholder:text-slate-400 focus:outline-none"
                        />

                        {inputError ? (
                          <p role="alert" className="mt-1.5 text-xs font-medium text-red-700">
                            {inputError}
                          </p>
                        ) : null}

                        <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
                          <div className="flex min-w-0 flex-wrap items-center gap-2.5">
                            {composerControls}
                            <span className="hidden text-xs text-slate-400 sm:inline">
                              Enter 전송 · Shift+Enter 줄바꿈
                            </span>
                          </div>
                          <button
                            type="submit"
                            disabled={isSendDisabled}
                            style={isSendDisabled ? undefined : { backgroundColor: theme.accent }}
                            className={`inline-flex min-h-9 shrink-0 items-center gap-1.5 rounded-xl px-4 text-xs font-semibold transition-colors ${
                              isSendDisabled
                                ? "cursor-not-allowed bg-slate-200 text-slate-400"
                                : "cursor-pointer text-white hover:opacity-90"
                            }`}
                          >
                            <span>전송</span>
                            <ArrowUp className="size-3.5" aria-hidden="true" />
                          </button>
                        </div>
                      </div>
                    </form>

                    {/* 2x2 Clean Starter Cards */}
                    <div
                      className="mt-5 grid grid-cols-1 gap-2.5 sm:grid-cols-2"
                      role="group"
                      aria-label="자주 묻는 질문"
                    >
                      {examples.map((ex) => (
                        <button
                          key={ex.label}
                          type="button"
                          disabled={isRunning || submitDisabled}
                          onClick={() => submitDraft(ex.question)}
                          className="group flex min-h-[54px] w-full min-w-0 cursor-pointer items-center justify-between gap-3 overflow-hidden rounded-xl border border-slate-200/90 bg-white/90 px-4 py-3 text-left transition-all hover:border-slate-400 hover:bg-slate-50/90 disabled:cursor-not-allowed disabled:opacity-55"
                        >
                          <div className="min-w-0 flex-1 overflow-hidden">
                            <span
                              style={{ color: theme.accent }}
                              className="block truncate text-[11px] font-bold"
                            >
                              {ex.label}
                            </span>
                            <span className="mt-0.5 line-clamp-2 text-[13px] leading-snug font-medium text-slate-800">
                              {ex.question}
                            </span>
                          </div>
                          <ArrowUpRight
                            className="size-4 shrink-0 text-slate-400 transition-transform group-hover:translate-x-0.5 group-hover:-translate-y-0.5 group-hover:text-slate-700"
                            aria-hidden="true"
                          />
                        </button>
                      ))}
                    </div>
                  </div>
                </section>
              ) : (
                <div ref={contentRef} className="mx-auto w-full max-w-[720px]">
                  <h1 className="sr-only">{brandName} 대화</h1>
                  <ol className="grid gap-8" aria-label="메시지 목록">
                    {turns.map((turn) => (
                      <li key={turn.id} className="grid gap-4">
                        {/* User Bubble */}
                        <div className="flex justify-end">
                          <div
                            style={{ backgroundColor: theme.userBubbleBg }}
                            className="max-w-[85%] rounded-[20px_20px_5px_20px] px-4 py-3 text-[15px] leading-relaxed text-slate-900 whitespace-pre-wrap break-words"
                          >
                            {turn.question}
                          </div>
                        </div>

                        {/* Assistant Response */}
                        <article className="grid gap-2.5">
                          <div className="flex items-center gap-2">
                            <span
                              style={{ backgroundColor: theme.accent }}
                              className="grid size-6 shrink-0 place-items-center rounded-md text-[11px] font-bold text-white"
                              aria-hidden="true"
                            >
                              {assistantName.slice(0, 1)}
                            </span>
                            <strong className="text-[13px] font-bold text-slate-900">
                              {assistantName}
                            </strong>
                            {!turn.running ? (
                              <span
                                className={`ml-auto inline-flex items-center rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
                                  turn.status === "answered"
                                    ? "bg-[#f0fdf4] text-[#15803d]"
                                    : turn.status === "general"
                                      ? "bg-[#e9f2f6] text-[#1d4354]"
                                      : turn.status === "needs_clarification"
                                        ? "bg-[#fffbeb] text-[#b45309]"
                                        : turn.status === "insufficient"
                                          ? "bg-[#f1f5f9] text-[#475569]"
                                          : "bg-[#fef2f2] text-[#b91c1c]"
                                }`}
                              >
                                {turn.statusLabel}
                              </span>
                            ) : null}
                          </div>

                          {turn.running ? (
                            <p
                              role="status"
                              className="flex items-center gap-2 text-xs font-medium text-slate-500"
                            >
                              <span
                                style={{ backgroundColor: theme.accent }}
                                className="inline-block size-2 animate-pulse rounded-full"
                              />
                              <span>
                                {turn.reconnecting
                                  ? "연결이 잠시 끊겨 다시 연결하고 있습니다…"
                                  : turn.progressText || "관련 공시에서 근거를 찾고 있습니다…"}
                              </span>
                            </p>
                          ) : null}

                          {turn.answer ? (
                            <RagMarkdown
                              text={turn.answer}
                              citations={turn.citations}
                              activeSectionId={activeCitation?.sectionId}
                              onOpenCitation={(citation, trigger) =>
                                handleOpenCitation(citation, trigger, turn.id)
                              }
                              accentColor={theme.accent}
                              accentSoftColor={theme.accentSoft}
                            />
                          ) : null}

                          {turn.errorMessage ? (
                            <div
                              role="alert"
                              className={`rounded-xl border px-4 py-3 text-sm ${
                                turn.status === "error" || turn.status === "blocked"
                                  ? "border-red-200 bg-[#fef2f2] text-[#b91c1c]"
                                  : "border-amber-200 bg-[#fffbeb] text-[#b45309]"
                              }`}
                            >
                              {turn.errorMessage}
                            </div>
                          ) : null}

                          {/* Source Cards (비근거 상태에서는 출처 트리를 이중 방어로 비노출) */}
                          {!turn.running &&
                          turn.status !== "insufficient" &&
                          turn.status !== "general" &&
                          turn.status !== "blocked" &&
                          turn.status !== "needs_clarification" &&
                          turn.citations.length > 0 ? (
                            <RagCitationTree
                              citations={turn.citations}
                              activeSectionId={activeCitation?.sectionId}
                              activeCitationId={activeCitation?.id}
                              groupBy={citationGroupBy}
                              numbering={citationNumbering}
                              accentColor={theme.accent}
                              accentSoftColor={theme.accentSoft}
                              onOpenCitation={(citation, trigger) =>
                                handleOpenCitation(citation, trigger, turn.id)
                              }
                            />
                          ) : null}

                          {/* Department Guidance Bar */}
                          {!turn.running && turn.escalation ? (
                            <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-200/80 bg-slate-50/80 px-3.5 py-2.5 text-xs text-slate-700">
                              <span className="inline-flex items-center gap-1.5">
                                <Building2
                                  className="size-3.5 shrink-0"
                                  style={{ color: theme.accent }}
                                  aria-hidden="true"
                                />
                                <strong className="font-semibold text-slate-900">
                                  {turn.escalation.department}
                                </strong>
                                <span className="text-slate-400">·</span>
                                <span>{turn.escalation.contact}</span>
                              </span>
                              <span className="rounded-md border border-slate-200/70 bg-white px-2 py-0.5 text-[11px] font-medium text-slate-600">
                                {turn.escalation.menuPath}
                              </span>
                            </div>
                          ) : null}

                          {/* Quiet Action + Enterprise AX Feedback Loop Bar */}
                          {!turn.running ? (
                            <div className="grid gap-2 pt-0.5">
                              <div className="flex flex-wrap items-center justify-between gap-2">
                                <div className="flex items-center gap-1">
                                  {turn.answer ? (
                                    <button
                                      type="button"
                                      onClick={() => void handleCopyAnswer(turn)}
                                      className="inline-flex min-h-8 cursor-pointer items-center gap-1 rounded-md px-2 text-xs font-medium text-slate-500 transition-colors hover:bg-slate-100 hover:text-slate-900"
                                    >
                                      {copiedId === turn.id ? (
                                        <>
                                          <Check className="size-3.5 text-emerald-600" aria-hidden="true" />
                                          <span>복사됨</span>
                                        </>
                                      ) : (
                                        <>
                                          <Copy className="size-3.5" aria-hidden="true" />
                                          <span>복사</span>
                                        </>
                                      )}
                                    </button>
                                  ) : null}
                                  {onRetryTurn ? (
                                    <button
                                      type="button"
                                      disabled={isRunning || submitDisabled}
                                      onClick={() => {
                                        followModeRef.current = "pinned";
                                        scrollIntentRef.current = "smooth";
                                        onRetryTurn(turn.id);
                                      }}
                                      className="inline-flex min-h-8 cursor-pointer items-center gap-1 rounded-md px-2 text-xs font-medium text-slate-500 transition-colors hover:bg-slate-100 hover:text-slate-900 disabled:cursor-not-allowed disabled:opacity-45"
                                    >
                                      <RotateCw className="size-3.5" aria-hidden="true" />
                                      <span>다시 답변</span>
                                    </button>
                                  ) : null}
                                </div>

                                {onSendFeedback ? (
                                  <div className="flex items-center gap-1">
                                    <button
                                      type="button"
                                      disabled={Boolean(turn.feedbackPending)}
                                      aria-pressed={turn.feedbackGiven === "helpful"}
                                      title={
                                        turn.feedbackGiven === "helpful"
                                          ? "도움됨 기록 완료"
                                          : "답변이 도움이 됨"
                                      }
                                      onClick={() => {
                                        const isActive = turn.feedbackGiven === "helpful";
                                        setFeedbackOpenTurnId(null);
                                        void onSendFeedback({
                                          turnId: turn.id,
                                          question: turn.question,
                                          helpful: isActive ? null : true,
                                        });
                                      }}
                                      className={`inline-flex min-h-8 cursor-pointer items-center gap-1 rounded-md px-2 text-xs font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${
                                        turn.feedbackGiven === "helpful"
                                          ? "border border-emerald-200 bg-emerald-50 text-emerald-700 hover:bg-emerald-100"
                                          : "border border-transparent text-slate-500 hover:bg-slate-100 hover:text-slate-900"
                                      }`}
                                    >
                                      <ThumbsUp
                                        className={`size-3.5 ${
                                          turn.feedbackGiven === "helpful" ? "fill-emerald-600/20" : ""
                                        }`}
                                        aria-hidden="true"
                                      />
                                      <span>
                                        {turn.feedbackGiven === "helpful" ? "도움됨 기록됨" : "도움됨"}
                                      </span>
                                    </button>
                                    <button
                                      type="button"
                                      disabled={Boolean(turn.feedbackPending)}
                                      aria-pressed={turn.feedbackGiven === "needs_improvement"}
                                      aria-expanded={feedbackOpenTurnId === turn.id}
                                      title="답변 개선 의견 남기기"
                                      onClick={() => {
                                        setFeedbackMemo("");
                                        setFeedbackOpenTurnId((prev) =>
                                          prev === turn.id ? null : turn.id,
                                        );
                                      }}
                                      className={`inline-flex min-h-8 cursor-pointer items-center gap-1 rounded-md px-2 text-xs font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${
                                        turn.feedbackGiven === "needs_improvement"
                                          ? "border border-amber-200 bg-amber-50 text-amber-800 hover:bg-amber-100/80"
                                          : feedbackOpenTurnId === turn.id
                                            ? "border border-slate-200 bg-slate-100 text-slate-900 hover:bg-slate-200/70"
                                            : "border border-transparent text-slate-500 hover:bg-slate-100 hover:text-slate-900"
                                      }`}
                                    >
                                      <ThumbsDown
                                        className={`size-3.5 ${
                                          turn.feedbackGiven === "needs_improvement"
                                            ? "fill-amber-600/20"
                                            : ""
                                        }`}
                                        aria-hidden="true"
                                      />
                                      <span>
                                        {turn.feedbackGiven === "needs_improvement"
                                          ? "보완 요청됨"
                                          : "보완 요청"}
                                      </span>
                                    </button>
                                  </div>
                                ) : null}
                              </div>

                              {turn.feedbackError ? (
                                <p
                                  role="alert"
                                  className="rounded-lg border border-red-200 bg-[#fef2f2] px-3 py-1.5 text-xs font-medium text-[#b91c1c]"
                                >
                                  {turn.feedbackError}
                                </p>
                              ) : null}

                              {feedbackOpenTurnId === turn.id && onSendFeedback ? (
                                <form
                                  onSubmit={(e) => {
                                    e.preventDefault();
                                    const memo = feedbackMemo.trim();
                                    setFeedbackOpenTurnId(null);
                                    void onSendFeedback({
                                      turnId: turn.id,
                                      question: turn.question,
                                      helpful: false,
                                      note: memo || undefined,
                                    });
                                  }}
                                  className="mt-1 grid gap-2.5 rounded-2xl border border-slate-200/90 bg-[#f8fafb] p-3.5 shadow-2xs"
                                >
                                  <div className="flex items-center justify-between gap-2">
                                    <p className="text-xs font-semibold text-slate-900">
                                      답변 개선 의견
                                    </p>
                                    <button
                                      type="button"
                                      aria-label="보완 요청 닫기"
                                      onClick={() => setFeedbackOpenTurnId(null)}
                                      className="inline-flex min-h-7 min-w-7 cursor-pointer items-center justify-center rounded-lg text-slate-400 transition-colors hover:bg-slate-200/70 hover:text-slate-800"
                                    >
                                      <X className="size-3.5" aria-hidden="true" />
                                    </button>
                                  </div>

                                  <div className="flex flex-wrap gap-1.5" role="group" aria-label="보완 사유 선택">
                                    {FEEDBACK_REASON_CHIPS.map((chip) => {
                                      const isChosen = feedbackMemo === chip;
                                      return (
                                        <button
                                          key={chip}
                                          type="button"
                                          style={
                                            isChosen
                                              ? {
                                                  borderColor: theme.accent,
                                                  backgroundColor: theme.accentSoft,
                                                  color: theme.accent,
                                                }
                                              : undefined
                                          }
                                          onClick={() =>
                                            setFeedbackMemo((prev) =>
                                              prev === chip ? "" : chip,
                                            )
                                          }
                                          className={`inline-flex min-h-7 cursor-pointer items-center rounded-lg border px-2.5 text-[11px] font-medium transition-colors ${
                                            isChosen
                                              ? "font-semibold hover:opacity-85"
                                              : "border-slate-200 bg-white text-slate-600 hover:border-slate-300 hover:bg-slate-100 hover:text-slate-900"
                                          }`}
                                        >
                                          {chip}
                                        </button>
                                      );
                                    })}
                                  </div>

                                  <div className="flex flex-wrap items-center gap-2 rounded-xl border border-slate-200 bg-white px-3 py-1.5 focus-within:border-slate-400">
                                    <input
                                      value={feedbackMemo}
                                      onChange={(e) => setFeedbackMemo(e.target.value)}
                                      placeholder="부족한 기준이나 추가할 내용을 간단히 적어 주세요"
                                      aria-label="보완 의견 입력"
                                      className="min-h-8 min-w-[160px] flex-1 bg-transparent text-[13px] text-slate-900 placeholder:text-slate-400 focus:outline-none"
                                    />
                                    <div className="flex items-center gap-1.5">
                                      <button
                                        type="button"
                                        onClick={() => setFeedbackOpenTurnId(null)}
                                        className="inline-flex min-h-8 cursor-pointer items-center rounded-lg px-2.5 text-xs font-medium text-slate-600 transition-colors hover:bg-slate-100 hover:text-slate-900"
                                      >
                                        취소
                                      </button>
                                      <button
                                        type="submit"
                                        style={{ backgroundColor: theme.accent }}
                                        className="inline-flex min-h-8 cursor-pointer items-center rounded-lg px-3 text-xs font-semibold text-white transition-colors hover:opacity-90"
                                      >
                                        요청 등록
                                      </button>
                                    </div>
                                  </div>
                                </form>
                              ) : null}
                            </div>
                          ) : null}

                          {renderTurnFooter ? renderTurnFooter(turn) : null}
                        </article>
                      </li>
                    ))}
                  </ol>
                </div>
              )}
            </main>

            {/* Bottom Docked Composer when Conversation is Active */}
            {!isEmpty ? (
              <footer className="relative flex-none border-t border-slate-100 bg-white/95 px-4 pb-4 pt-3 backdrop-blur-xs sm:px-6">
                {showScrollBottom ? (
                  <button
                    type="button"
                    onClick={scrollToLatest}
                    className="absolute -top-11 left-1/2 inline-flex min-h-8 -translate-x-1/2 cursor-pointer items-center gap-1 rounded-full border border-slate-300 bg-white px-3 text-xs font-semibold text-slate-700 shadow-sm transition-colors hover:bg-slate-50"
                  >
                    <ArrowDown className="size-3.5" aria-hidden="true" />
                    <span>최신 답변</span>
                  </button>
                ) : null}

                <div className="mx-auto w-full max-w-[720px]">
                  <form
                    onSubmit={(e) => {
                      e.preventDefault();
                      submitDraft();
                    }}
                    noValidate
                  >
                    <div
                      className={`rounded-2xl border bg-white px-4 pt-3 pb-2.5 shadow-xs transition-colors focus-within:border-slate-500 ${
                        inputError ? "border-red-500" : "border-slate-300"
                      }`}
                    >
                      <label htmlFor="rag-chat-dock-input" className="sr-only">
                        추가 질문 입력
                      </label>
                      <textarea
                        id="rag-chat-dock-input"
                        ref={inputRef}
                        rows={1}
                        value={draft}
                        onChange={(e) => {
                          setDraft(e.target.value);
                          if (inputError) setInputError("");
                        }}
                        onCompositionStart={() => {
                          composingRef.current = true;
                        }}
                        onCompositionEnd={() => {
                          composingRef.current = false;
                        }}
                        onKeyDown={(e) => {
                          if (
                            composingRef.current ||
                            e.nativeEvent.isComposing ||
                            e.nativeEvent.keyCode === 229
                          ) {
                            return;
                          }
                          if (e.key === "Enter" && !e.shiftKey) {
                            e.preventDefault();
                            submitDraft();
                          }
                        }}
                        placeholder={inputPlaceholder}
                        className="block max-h-[160px] min-h-[32px] w-full resize-none border-0 bg-transparent text-[15px] leading-relaxed text-slate-900 placeholder:text-slate-400 focus:outline-none"
                      />

                      {inputError ? (
                        <p role="alert" className="mt-1.5 text-xs font-medium text-red-700">
                          {inputError}
                        </p>
                      ) : null}

                      <div className="mt-2 flex flex-wrap items-center justify-between gap-2">
                        <div className="flex min-w-0 flex-wrap items-center gap-2">
                          {composerControls}
                        </div>
                        {isRunning && onCancelRun ? (
                          <button
                            type="button"
                            onClick={onCancelRun}
                            className="inline-flex min-h-9 shrink-0 cursor-pointer items-center gap-1 rounded-xl border border-slate-300 bg-slate-100 px-3 text-xs font-semibold text-slate-800 transition-colors hover:bg-slate-200"
                          >
                            <Square className="size-3 fill-current" aria-hidden="true" />
                            <span>중단</span>
                          </button>
                        ) : (
                          <button
                            type="submit"
                            disabled={isSendDisabled}
                            style={isSendDisabled ? undefined : { backgroundColor: theme.accent }}
                            className={`inline-flex min-h-9 shrink-0 items-center gap-1 rounded-xl px-3.5 text-xs font-semibold transition-colors ${
                              isSendDisabled
                                ? "cursor-not-allowed bg-slate-200 text-slate-400"
                                : "cursor-pointer text-white hover:opacity-90"
                            }`}
                          >
                            <span>전송</span>
                            <ArrowUp className="size-3.5" aria-hidden="true" />
                          </button>
                        )}
                      </div>
                    </div>
                  </form>
                  <div className="mt-2 hidden items-center justify-between gap-2 px-1 text-[11px] text-slate-400 sm:flex">
                    <span>Enter 전송 · Shift+Enter 줄바꿈</span>
                    <span>수록된 공시 원문 기준으로 안내합니다</span>
                  </div>
                </div>
              </footer>
            ) : null}
          </div>

          {/* Right Split Source Panel */}
          {activeCitation ? (
            <div className="fixed inset-0 z-40 flex justify-end bg-slate-950/30 lg:static lg:z-auto lg:bg-transparent">
              <div
                style={
                  {
                    "--source-panel-w": `${effectiveSourcePanelWidth}px`,
                  } as CSSProperties
                }
                className="relative flex h-full w-full shrink-0 lg:w-[var(--source-panel-w)]"
              >
                <div
                  role="separator"
                  aria-orientation="vertical"
                  aria-label="참고 원문 패널 너비 조절"
                  aria-valuemin={MIN_SOURCE_PANEL_WIDTH}
                  aria-valuemax={effectiveMaxSourcePanelWidth}
                  aria-valuenow={effectiveSourcePanelWidth}
                  title="드래그해 원문 패널 너비 조절 (더블클릭 시 초기화)"
                  tabIndex={0}
                  onPointerDown={handleSourcePanelResizeStart}
                  onDoubleClick={() => updateSourcePanelWidth(DEFAULT_SOURCE_PANEL_WIDTH)}
                  onKeyDown={(e) => {
                    if (e.key === "ArrowLeft") {
                      e.preventDefault();
                      updateSourcePanelWidth(effectiveSourcePanelWidth + 24);
                    } else if (e.key === "ArrowRight") {
                      e.preventDefault();
                      updateSourcePanelWidth(effectiveSourcePanelWidth - 24);
                    }
                  }}
                  style={{ "--grip-accent": theme.accent } as CSSProperties}
                  className={`group/source-resize absolute inset-y-0 -left-1.5 z-20 hidden w-3 cursor-col-resize select-none touch-none items-center justify-center focus-visible:outline-none lg:flex ${
                    isResizingSourcePanel ? "bg-slate-400/20" : ""
                  }`}
                >
                  <span
                    aria-hidden="true"
                    style={
                      isResizingSourcePanel
                        ? { borderColor: theme.accent, backgroundColor: theme.accentSoft }
                        : undefined
                    }
                    className={`flex flex-col items-center justify-center gap-0.5 rounded-full border px-0.5 py-1.5 shadow-2xs transition-colors ${
                      isResizingSourcePanel
                        ? ""
                        : "border-slate-200/90 bg-white/95 group-hover/source-resize:border-[var(--grip-accent)] group-hover/source-resize:bg-slate-50 group-focus-visible/source-resize:border-[var(--grip-accent)]"
                    }`}
                  >
                    {[0, 1, 2].map((dot) => (
                      <span
                        key={dot}
                        style={
                          isResizingSourcePanel
                            ? { backgroundColor: theme.accent }
                            : undefined
                        }
                        className={`size-1 rounded-full transition-colors ${
                          isResizingSourcePanel
                            ? ""
                            : "bg-slate-300 group-hover/source-resize:bg-[var(--grip-accent)] group-focus-visible/source-resize:bg-[var(--grip-accent)]"
                        }`}
                      />
                    ))}
                  </span>
                </div>

                <div className="h-full w-full min-w-0">
                  {renderSourcePanel ? (
                    renderSourcePanel({
                      citation: activeCitation,
                      doc: activeSourceDoc,
                      theme,
                      siblingCitations: activeSiblingCitations,
                      onSelectCitation: handleSelectSiblingCitation,
                      onClose: handleCloseCitation,
                    })
                  ) : (
                    <RagSourcePanel
                      citation={activeCitation}
                      doc={activeSourceDoc}
                      theme={theme}
                      canEditDocuments={enableDocumentManager}
                      siblingCitations={activeSiblingCitations}
                      onSelectCitation={handleSelectSiblingCitation}
                      onClose={handleCloseCitation}
                      onEditDocument={(docId) => {
                        setActiveCitation(null);
                        setActiveCitationTurnId(null);
                        setStudioInitialDocId(docId);
                        setMode("documents", docId);
                      }}
                    />
                  )}
                </div>
              </div>
            </div>
          ) : null}
        </div>
      )}

      {showGuide ? (
        <RagUsageGuideDialog
          brandName={brandName}
          scopeSummary={scopeSummary}
          enableDocumentManager={enableDocumentManager}
          triggerRef={guideTriggerRef}
          onClose={() => setShowGuide(false)}
        />
      ) : null}
    </div>
  );
}
