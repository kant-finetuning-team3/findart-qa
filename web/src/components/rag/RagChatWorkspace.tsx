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
  CornerDownRight,
  FileText,
  HelpCircle,
  Info,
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
import { ThemeToggle } from "./ThemeToggle";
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
  MAX_SOURCE_PANEL_WIDTH,
  MIN_SOURCE_PANEL_WIDTH,
} from "./markdownParser";
import {
  RAG_THEME_PRESETS,
  buildRagThemeScopeVars,
  type RagChatTurn,
  type RagCitation,
  type RagCitationGroupBy,
  type RagCitationNumbering,
  type RagClarificationOption,
  type RagConversationThread,
  type RagDocSavePayload,
  type RagDocumentMode,
  type RagExamplePrompt,
  type RagFeedbackItem,
  type RagIndexMeta,
  type RagNumberedCitation,
  type RagPortalDoc,
  type RagQueryNotice,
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
  /** @deprecated 미니멀 빈 화면 전환 이후 렌더링하지 않으며 하위 호환용으로만 유지됩니다. */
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
  showTurnStatusBadge?: boolean;
  isSavingDoc?: boolean;
  enableDocumentManager?: boolean;
  enableThemeToggle?: boolean;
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
  onSelectClarificationOption?: (
    option: RagClarificationOption,
    turn: RagChatTurn,
  ) => void;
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

const DEFAULT_SIDEBAR_WIDTH = 240;
const MIN_SIDEBAR_WIDTH = 200;
const MAX_SIDEBAR_WIDTH = 440;
const COMPACT_SOURCE_PANEL_WIDTH = 460;
const THREE_PANE_MIN_WIDTH = 1440;
const EMPTY_TEXTAREA_MIN_HEIGHT = 46;
const DOCKED_TEXTAREA_MIN_HEIGHT = 30;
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

export interface RagQueryNoticeBarProps {
  notice?: RagQueryNotice | null;
}

export interface RagClarificationOptionsProps {
  options: RagClarificationOption[];
  disabled?: boolean;
  ariaLabel?: string;
  onSelect: (option: RagClarificationOption) => void;
}

export interface DispatchClarificationSelectionParams {
  option: RagClarificationOption;
  turn: RagChatTurn;
  isLatestTurn: boolean;
  isRunning: boolean;
  submitDisabled: boolean;
  onSelectClarificationOption?: (
    option: RagClarificationOption,
    turn: RagChatTurn,
  ) => void;
  onSendQuestion: (question: string) => void;
}

/** 답변 복사 시 질의 보정/상속 안내 문구를 제외하고 순수 답변 본문만 반환한다. */
export function getTurnCopyText(turn: RagChatTurn): string {
  return turn.answer;
}

/** 최신 완료 턴에 선택 가능한 후보 칩이 있을 때만 노출한다. */
export function shouldShowClarificationOptions(
  turn: RagChatTurn,
  isLatestTurn: boolean,
): boolean {
  return (
    !turn.running &&
    isLatestTurn &&
    Array.isArray(turn.clarificationOptions) &&
    turn.clarificationOptions.length > 0
  );
}

/** 되묻기/전환 후보 칩 선택을 중복 클릭 가드와 함께 안전하게 전달한다. */
export function dispatchClarificationSelection({
  option,
  turn,
  isLatestTurn,
  isRunning,
  submitDisabled,
  onSelectClarificationOption,
  onSendQuestion,
}: DispatchClarificationSelectionParams): boolean {
  if (isRunning || submitDisabled || turn.running || !isLatestTurn) {
    return false;
  }
  if (onSelectClarificationOption) {
    onSelectClarificationOption(option, turn);
  } else {
    onSendQuestion(option.value);
  }
  return true;
}

/** 질의 보정·문맥 상속·안내 사실을 답변 본문과 분리해 보여주는 인라인 안내 바. */
export function RagQueryNoticeBar({ notice }: RagQueryNoticeBarProps) {
  const text = notice?.text?.trim();
  if (!notice || !text) {
    return null;
  }
  const isCorrected = notice.kind === "corrected";
  const isInherited = notice.kind === "inherited";
  const toneClassName = isCorrected
    ? "border-[#c8dce6] bg-[#eef5f8] text-[#14303d] dark:border-[#2a4254] dark:bg-[#13222e] dark:text-[#cde7f2]"
    : "border-slate-200/90 bg-slate-50 text-slate-700 dark:border-[#243242] dark:bg-[#16202b] dark:text-[#cbd5e1]";
  const iconClassName = isCorrected
    ? "size-3.5 shrink-0 text-[#1d4354] dark:text-[#7cc4df]"
    : "size-3.5 shrink-0 text-slate-500 dark:text-[#94a3b8]";

  return (
    <div
      role="note"
      data-rag-query-notice={notice.kind}
      className={`flex items-start gap-2 rounded-lg border px-3 py-2 text-xs leading-relaxed ${toneClassName}`}
    >
      {isInherited ? (
        <CornerDownRight className={`${iconClassName} mt-0.5`} aria-hidden="true" />
      ) : (
        <Info className={`${iconClassName} mt-0.5`} aria-hidden="true" />
      )}
      <span className="min-w-0 break-words font-medium">{text}</span>
    </div>
  );
}

/** 최신 완료 턴 하단에 렌더링되는 원클릭 후보 선택 칩 목록. */
export function RagClarificationOptions({
  options,
  disabled = false,
  ariaLabel = "선택 가능한 항목",
  onSelect,
}: RagClarificationOptionsProps) {
  if (!options || options.length === 0) {
    return null;
  }

  return (
    <div
      role="group"
      aria-label={ariaLabel}
      data-rag-clarification-options=""
      className="flex flex-wrap gap-1.5 pt-0.5"
    >
      {options.map((option, idx) => (
        <button
          key={`${option.value}-${idx}`}
          type="button"
          disabled={disabled}
          title={option.description || undefined}
          onClick={() => {
            if (disabled) return;
            onSelect(option);
          }}
          className="inline-flex min-h-8 max-w-full cursor-pointer items-center rounded-full border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-800 transition-colors hover:border-[var(--rag-accent)] hover:bg-[var(--rag-accent-soft)] hover:text-[var(--rag-accent)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--rag-accent)] disabled:cursor-not-allowed disabled:opacity-50 dark:border-[#334457] dark:bg-[#16202b] dark:text-[#e6edf3] dark:hover:border-[#56a8c8] dark:hover:bg-[rgba(86,168,200,0.16)] dark:hover:text-[#7cc4df]"
        >
          <span className="truncate">{option.label}</span>
        </button>
      ))}
    </div>
  );
}

export function RagChatWorkspace({
  brandName,
  brandSubtitle = "기업 공시 도우미",
  brandMarkSrc,
  assistantName,
  welcomeEyebrow: _welcomeEyebrow = "기업 공시 길잡이",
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
  showTurnStatusBadge = false,
  isSavingDoc = false,
  enableDocumentManager = false,
  enableThemeToggle = true,
  documentMode,
  documentNavLabel,
  activeView,
  initialDocumentId = null,
  onActiveViewChange,
  documentStudioProps,
  renderDocumentStudio,
  viewportHeightClassName = "h-[100dvh]",
  onSendQuestion,
  onSelectClarificationOption,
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
  const [sidebarOpen, setSidebarOpen] = useState(() => threads.length > 0);
  const [sidebarWidth, setSidebarWidth] = useState(DEFAULT_SIDEBAR_WIDTH);
  const [isResizingSidebar, setIsResizingSidebar] = useState(false);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
  const [draft, setDraft] = useState("");
  const [inputError, setInputError] = useState("");
  const [activeCitation, setActiveCitation] = useState<RagCitation | null>(null);
  const [activeCitationTurnId, setActiveCitationTurnId] = useState<string | null>(null);
  const [sourcePanelWidth, setSourcePanelWidth] = useState(COMPACT_SOURCE_PANEL_WIDTH);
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
  const userToggledSidebarRef = useRef(false);
  const prevThreadCountRef = useRef(threads.length);
  const prevHasActiveCitationRef = useRef(false);
  const sidebarRestoreOnCitationCloseRef = useRef<boolean | null>(null);
  const pendingFocusInputRef = useRef(false);

  const isEmpty = turns.length === 0;
  const isSendDisabled = draft.trim().length === 0 || isRunning || submitDisabled;
  const openFeedbackCount = feedbackItems.filter((f) => f.status === "open").length;

  useLayoutEffect(() => {
    const el = inputRef.current;
    if (!el) return;
    const minHeight = isEmpty ? EMPTY_TEXTAREA_MIN_HEIGHT : DOCKED_TEXTAREA_MIN_HEIGHT;
    const maxHeight = isEmpty ? 180 : 160;
    el.style.height = "auto";
    el.style.height = `${Math.min(maxHeight, Math.max(minHeight, el.scrollHeight))}px`;
    el.style.overflowY = el.scrollHeight > maxHeight ? "auto" : "hidden";
  }, [draft, mode, isEmpty]);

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

  useEffect(() => {
    if (mode === "chat" && pendingFocusInputRef.current && inputRef.current) {
      pendingFocusInputRef.current = false;
      inputRef.current.focus();
    }
  }, [mode, isEmpty]);

  function handleResetToNewChat() {
    const alreadyEmptyChat = mode === "chat" && isEmpty;
    setMode("chat", null);
    setActiveCitation(null);
    setActiveCitationTurnId(null);
    setMobileSidebarOpen(false);
    setDraft("");
    setInputError("");
    onResetChat();
    if (alreadyEmptyChat) {
      pendingFocusInputRef.current = false;
      queueMicrotask(() => inputRef.current?.focus());
    } else {
      pendingFocusInputRef.current = true;
    }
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

  function handleSelectClarificationOption(
    option: RagClarificationOption,
    turn: RagChatTurn,
    isLatestTurn: boolean,
  ) {
    const dispatched = dispatchClarificationSelection({
      option,
      turn,
      isLatestTurn,
      isRunning,
      submitDisabled,
      onSelectClarificationOption,
      onSendQuestion,
    });
    if (!dispatched) return;
    setInputError("");
    followModeRef.current = "pinned";
    scrollIntentRef.current = "smooth";
  }

  async function handleCopyAnswer(turn: RagChatTurn) {
    try {
      await navigator.clipboard.writeText(getTurnCopyText(turn));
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
      if (threads.length > 0) {
        userToggledSidebarRef.current = true;
      }
      sidebarRestoreOnCitationCloseRef.current = null;
      setSidebarOpen((v) => !v);
    }
  }

  const hasActiveCitation = Boolean(activeCitation);

  // 대화 0건에서 첫 대화가 생성/로드되면 수동 토글 이력이 없는 경우 사이드바를 자동 오픈한다.
  useEffect(() => {
    const prevCount = prevThreadCountRef.current;
    prevThreadCountRef.current = threads.length;
    if (prevCount === 0 && threads.length > 0 && !userToggledSidebarRef.current) {
      const isNarrowThreePane =
        hasActiveCitation &&
        typeof window !== "undefined" &&
        window.innerWidth >= 1024 &&
        window.innerWidth < THREE_PANE_MIN_WIDTH;
      if (isNarrowThreePane) {
        sidebarRestoreOnCitationCloseRef.current = true;
      } else {
        setSidebarOpen(true);
      }
    }
  }, [threads.length, hasActiveCitation]);

  // 1024~1439px 구간에서 우측 원문 패널이 열리면 좌측 사이드바를 자동 접힘 처리하고 닫히면 복원한다.
  useEffect(() => {
    const wasOpen = prevHasActiveCitationRef.current;
    prevHasActiveCitationRef.current = hasActiveCitation;

    if (!wasOpen && hasActiveCitation) {
      if (
        typeof window !== "undefined" &&
        window.innerWidth >= 1024 &&
        window.innerWidth < THREE_PANE_MIN_WIDTH &&
        sidebarOpen
      ) {
        sidebarRestoreOnCitationCloseRef.current = true;
        setSidebarOpen(false);
      }
    } else if (wasOpen && !hasActiveCitation) {
      if (sidebarRestoreOnCitationCloseRef.current === true) {
        sidebarRestoreOnCitationCloseRef.current = null;
        setSidebarOpen(true);
      }
    }
  }, [hasActiveCitation, sidebarOpen]);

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

  const themeScopeStyle = useMemo(
    () => buildRagThemeScopeVars(theme) as CSSProperties,
    [theme],
  );

  const historyRailContent = (
    <div className="flex h-full w-full min-w-0 flex-col overflow-hidden bg-[#f8fafb] text-slate-900 dark:bg-[#111922] dark:text-[#e6edf3]">
      <div className="flex shrink-0 items-center justify-between gap-2 border-b border-slate-200/80 px-2.5 py-2.5 dark:border-[#243242]">
        <button
          type="button"
          onClick={handleResetToNewChat}
          className="inline-flex min-h-9 min-w-0 flex-1 cursor-pointer items-center justify-start gap-2 rounded-lg px-2.5 text-[13px] font-medium text-slate-700 transition-colors hover:bg-slate-200/70 hover:text-slate-950 dark:text-[#cbd5e1] dark:hover:bg-[#16202b] dark:hover:text-[#e6edf3]"
        >
          <SquarePen className="size-3.5 shrink-0 text-slate-500 dark:text-[#94a3b8]" aria-hidden="true" />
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
          className="inline-flex min-h-9 min-w-9 shrink-0 cursor-pointer items-center justify-center rounded-lg text-slate-600 transition-colors hover:bg-slate-200/70 lg:hidden dark:text-[#94a3b8] dark:hover:bg-[#16202b] dark:hover:text-[#e6edf3]"
        >
          <X className="size-4" aria-hidden="true" />
        </button>
      </div>

      <div className="min-w-0 flex-1 overflow-x-hidden overflow-y-auto px-2 py-2.5">
        {threads.length === 0 ? null : (
          <>
            <p className="mb-1.5 truncate px-2 text-[11px] font-semibold tracking-wide text-slate-500 dark:text-[#94a3b8]">
              이전 대화
            </p>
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
                            backgroundColor: "var(--rag-accent-soft)",
                            color: "var(--rag-accent)",
                          }
                        : undefined
                    }
                    className={`flex min-h-10 min-w-0 flex-1 cursor-pointer items-center gap-2 overflow-hidden rounded-xl px-2.5 py-2 text-left transition-colors ${
                      isSelected
                        ? "font-semibold hover:opacity-85"
                        : "text-slate-700 hover:bg-slate-200/60 hover:text-slate-950 dark:text-[#cbd5e1] dark:hover:bg-[#16202b] dark:hover:text-[#e6edf3]"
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
                            style={{ backgroundColor: "var(--rag-accent)" }}
                            className="inline-block size-2 shrink-0 animate-pulse rounded-full"
                          />
                        ) : null}
                      </span>
                      <span className="block w-full truncate text-[10px] font-normal text-slate-400 dark:text-[#8b9cb0]">
                        질문 {displayTurnCount}건 · {formatThreadTime(thread.updatedAt)}
                      </span>
                    </div>
                  </button>

                  {onDeleteThread ? (
                    <button
                      type="button"
                      onClick={() => onDeleteThread(thread.id)}
                      aria-label={`${thread.title} 대화 삭제`}
                      className="inline-flex min-h-8 min-w-8 shrink-0 cursor-pointer items-center justify-center rounded-lg text-slate-400 transition-all hover:bg-red-50 hover:text-red-700 focus-visible:opacity-100 lg:opacity-0 lg:group-hover:opacity-100 lg:group-focus-within:opacity-100 dark:text-[#8b9cb0] dark:hover:bg-red-500/15 dark:hover:text-red-300"
                    >
                      <Trash2 className="size-3.5" aria-hidden="true" />
                    </button>
                  ) : null}
                </li>
              );
            })}
            </ul>
          </>
        )}
      </div>
    </div>
  );

  return (
    <div
      data-rag-theme-scope=""
      style={themeScopeStyle}
      className={`flex ${viewportHeightClassName} min-h-[600px] w-full flex-col overflow-hidden bg-white text-slate-900 dark:bg-[#0b1117] dark:text-[#e6edf3]`}
    >
      {/* Slim minimalist header */}
      <header className="flex h-12 min-h-[48px] flex-none items-center justify-between gap-2 border-b border-slate-200/90 bg-white px-3 sm:px-4 dark:border-[#243242] dark:bg-[#111922]">
        <div className="flex min-w-0 items-center gap-1.5 sm:gap-2">
          {mode === "chat" ? (
            <button
              ref={sidebarToggleRef}
              type="button"
              onClick={toggleSidebar}
              aria-label="이전 대화 목록 열기 또는 닫기"
              className="inline-flex size-8 shrink-0 cursor-pointer items-center justify-center rounded-lg text-slate-600 transition-colors hover:bg-slate-100 hover:text-slate-950 dark:text-[#94a3b8] dark:hover:bg-[#16202b] dark:hover:text-[#e6edf3]"
            >
              <PanelLeft className="size-4" aria-hidden="true" />
            </button>
          ) : null}

          <button
            type="button"
            onClick={handleResetToNewChat}
            aria-label={`${brandName} 새 대화`}
            title="새 대화 시작"
            className="flex min-w-0 cursor-pointer items-center gap-2 rounded-lg px-1.5 py-1 text-left transition-colors hover:bg-slate-100 dark:hover:bg-[#16202b]"
          >
            {brandMarkSrc ? (
              <img src={brandMarkSrc} width={22} height={22} alt="" className="shrink-0" />
            ) : (
              <span
                style={{ backgroundColor: "var(--rag-accent-fill)" }}
                className="grid size-6 shrink-0 place-items-center rounded-md text-[11px] font-bold text-white"
                aria-hidden="true"
              >
                {brandName.slice(0, 1)}
              </span>
            )}
            <span className="truncate text-[14px] font-bold tracking-tight text-slate-950 dark:text-[#e6edf3]">
              {brandName}
            </span>
          </button>
          {brandSubtitle ? (
            <span className="hidden truncate text-xs font-medium text-slate-500 xl:inline dark:text-[#94a3b8]">
              {brandSubtitle}
            </span>
          ) : null}
        </div>

        <nav className="flex shrink-0 items-center gap-1" aria-label="포털 메뉴">
          {enableDocumentManager ? (
            <button
              type="button"
              aria-label={resolvedDocNavLabel}
              title={resolvedDocNavLabel}
              onClick={() => {
                setStudioInitialDocId(null);
                setMode((prev) => (prev === "documents" ? "chat" : "documents"), null);
              }}
              style={
                mode === "documents"
                  ? { backgroundColor: "var(--rag-accent-soft)", color: "var(--rag-accent)" }
                  : undefined
              }
              className={`inline-flex h-8 min-w-8 cursor-pointer items-center justify-center gap-1.5 rounded-lg px-2 text-[13px] font-semibold transition-colors sm:px-2.5 ${
                mode === "documents"
                  ? "hover:opacity-85"
                  : "text-slate-700 hover:bg-slate-100 hover:text-slate-950 dark:text-[#cbd5e1] dark:hover:bg-[#16202b] dark:hover:text-[#e6edf3]"
              }`}
            >
              <FileText className="size-4 sm:size-3.5" aria-hidden="true" />
              <span className="hidden sm:inline">{resolvedDocNavLabel}</span>
              {openFeedbackCount > 0 && documentStudioProps?.enableFeedbackQueue ? (
                <span className="inline-flex min-w-4 items-center justify-center rounded-full bg-amber-600 px-1 text-[10px] font-bold leading-4 text-white">
                  {openFeedbackCount}
                </span>
              ) : null}
            </button>
          ) : null}

          {mode === "chat" ? (
            <button
              type="button"
              disabled={isEmpty && !draft}
              onClick={handleResetToNewChat}
              className={`${
                sidebarOpen ? "hidden sm:inline-flex lg:hidden" : "hidden sm:inline-flex"
              } h-8 cursor-pointer items-center gap-1.5 rounded-lg px-2.5 text-[13px] font-medium text-slate-700 transition-colors hover:bg-slate-100 hover:text-slate-950 disabled:cursor-not-allowed disabled:opacity-45 dark:text-[#cbd5e1] dark:hover:bg-[#16202b] dark:hover:text-[#e6edf3]`}
            >
              <SquarePen className="size-3.5" aria-hidden="true" />
              <span>새 대화</span>
            </button>
          ) : null}

          {headerExtra}

          <button
            ref={guideTriggerRef}
            type="button"
            aria-label="사용 안내"
            title="사용 안내"
            aria-haspopup="dialog"
            onClick={() => setShowGuide(true)}
            className="inline-flex h-8 min-w-8 cursor-pointer items-center justify-center gap-1.5 rounded-lg px-2 text-[13px] font-medium text-slate-700 transition-colors hover:bg-slate-100 hover:text-slate-950 sm:px-2.5 dark:text-[#cbd5e1] dark:hover:bg-[#16202b] dark:hover:text-[#e6edf3]"
          >
            <HelpCircle className="size-4 sm:size-3.5" aria-hidden="true" />
            <span className="hidden sm:inline">사용 안내</span>
          </button>

          {enableThemeToggle ? (
            <ThemeToggle className="size-8 min-h-8 min-w-8" />
          ) : null}
        </nav>
      </header>

      {mode === "chat" && headerSubBar ? (
        <div className="flex-none border-b border-slate-200/80 bg-slate-50/90 px-4 py-1.5 sm:px-5 dark:border-[#243242] dark:bg-[#111922]/95">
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
              className="relative hidden shrink-0 overflow-visible border-r border-slate-200 lg:flex dark:border-[#243242]"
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
                  isResizingSidebar ? "bg-slate-400/20 dark:bg-[#56a8c8]/20" : ""
                }`}
              >
                <span
                  className={`h-10 w-0.5 rounded-full transition-colors ${
                    isResizingSidebar
                      ? "bg-slate-600 dark:bg-[#56a8c8]"
                      : "bg-transparent group-hover/resize:bg-slate-400 group-focus-visible/resize:bg-slate-600 dark:group-hover/resize:bg-[#475d75] dark:group-focus-visible/resize:bg-[#56a8c8]"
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
              className="fixed inset-0 z-[60] flex bg-slate-950/35 lg:hidden dark:bg-black/60"
            >
              <aside className="h-full w-[min(280px,82vw)] shrink-0 overflow-hidden border-r border-slate-200 bg-white shadow-xl dark:border-[#243242] dark:bg-[#111922]">
                {historyRailContent}
              </aside>
              <button
                type="button"
                aria-label="배경 닫기"
                onClick={() => {
                  setMobileSidebarOpen(false);
                  queueMicrotask(() => sidebarToggleRef.current?.focus({ preventScroll: true }));
                }}
                className="flex-1 cursor-pointer bg-transparent hover:bg-slate-950/10 dark:hover:bg-black/20"
              />
            </div>
          ) : null}

          {/* Center Chat Column */}
          <div className="relative flex min-w-0 flex-1 flex-col bg-white dark:bg-[#0b1117]">
            {statusBanner}
            <main
              ref={viewportRef}
              onScroll={handleViewportScroll}
              onWheel={handleViewportWheel}
              onTouchStart={handleViewportTouchStart}
              onTouchMove={handleViewportTouchMove}
              aria-label="대화 내용"
              className={`min-h-0 flex-1 overflow-y-auto px-4 sm:px-6 ${
                isEmpty ? "flex flex-col justify-center" : "pt-6 pb-12"
              }`}
            >
              {isEmpty ? (
                <section className="mx-auto flex w-full max-w-[720px] flex-col items-center py-6 text-center">
                  <h1 className="text-2xl font-semibold tracking-tight text-slate-950 sm:text-[26px] sm:leading-[1.3] dark:text-[#f1f5f9]">
                    {welcomeTitle}
                  </h1>
                  <p className="mt-2 max-w-xl text-[13.5px] leading-relaxed text-slate-500 dark:text-[#94a3b8]">
                    {welcomeDescription}
                  </p>
                  {indexMeta.publishedDocs > 0 ? (
                    <p className="mt-1 text-xs whitespace-nowrap tabular-nums text-slate-400 dark:text-[#64748b]">
                      수록 공시 {indexMeta.publishedDocs.toLocaleString()}건
                    </p>
                  ) : null}

                  {/* Centered Composer inside Empty State */}
                  <div className="mt-6 w-full text-left">
                    <form
                      onSubmit={(e) => {
                        e.preventDefault();
                        submitDraft();
                      }}
                      noValidate
                    >
                      <div
                        className={`rounded-2xl border bg-white px-4 py-3 shadow-[0_6px_24px_rgba(23,46,65,0.05)] transition-colors focus-within:border-slate-400 dark:bg-[#16202b] dark:shadow-[0_6px_24px_rgba(0,0,0,0.3)] dark:focus-within:border-[#56a8c8] ${
                          inputError
                            ? "border-red-500 dark:border-red-400"
                            : "border-slate-300/90 dark:border-[#243242]"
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
                          className="block min-h-[46px] w-full resize-none border-0 bg-transparent text-[14px] leading-[1.65] text-slate-900 placeholder:text-slate-400 focus:outline-none dark:text-[#e6edf3] dark:placeholder:text-[#7d90a6]"
                        />

                        {inputError ? (
                          <p
                            role="alert"
                            className="mt-1.5 text-xs font-medium text-red-700 dark:text-red-300"
                          >
                            {inputError}
                          </p>
                        ) : submitDisabled && submitDisabledMessage ? (
                          <p
                            role="status"
                            className="mt-1.5 text-xs font-medium text-amber-700 dark:text-amber-300"
                          >
                            {submitDisabledMessage}
                          </p>
                        ) : null}

                        <div className="mt-2.5 flex items-center justify-between gap-2">
                          <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                            {composerControls}
                          </div>
                          <button
                            type="submit"
                            disabled={isSendDisabled}
                            aria-label="전송"
                            title={submitDisabled && submitDisabledMessage ? submitDisabledMessage : "전송"}
                            style={
                              isSendDisabled
                                ? undefined
                                : { backgroundColor: "var(--rag-accent-fill)" }
                            }
                            className={`inline-flex size-8 shrink-0 items-center justify-center rounded-full transition-colors ${
                              isSendDisabled
                                ? "cursor-not-allowed bg-slate-200 text-slate-400 dark:bg-[#243242] dark:text-[#64748b]"
                                : "cursor-pointer text-white hover:opacity-90"
                            }`}
                          >
                            <ArrowUp className="size-4" aria-hidden="true" />
                          </button>
                        </div>
                      </div>
                    </form>

                    {/* 2x2 Clean Mini Starter Cards */}
                    <div
                      className="mt-4 grid grid-cols-1 gap-2 sm:grid-cols-2"
                      role="group"
                      aria-label="자주 묻는 질문"
                    >
                      {examples.map((ex) => (
                        <button
                          key={ex.label}
                          type="button"
                          disabled={isRunning || submitDisabled}
                          onClick={() => submitDraft(ex.question)}
                          className="group flex min-h-[50px] w-full min-w-0 cursor-pointer items-center justify-between gap-2.5 overflow-hidden rounded-xl border border-slate-200/85 bg-white px-3.5 py-2.5 text-left transition-colors hover:border-slate-300 hover:bg-slate-50/80 disabled:cursor-not-allowed disabled:opacity-55 dark:border-[#243242] dark:bg-[#111922] dark:hover:border-[#334457] dark:hover:bg-[#16202b]"
                        >
                          <div className="min-w-0 flex-1 overflow-hidden">
                            <span
                              style={{ color: "var(--rag-accent)" }}
                              className="block truncate text-[11px] font-semibold leading-tight"
                            >
                              {ex.label}
                            </span>
                            <span className="mt-0.5 line-clamp-1 text-[12.5px] leading-snug text-slate-700 dark:text-[#cbd5e1]">
                              {ex.question}
                            </span>
                          </div>
                          <ArrowUpRight
                            className="size-3.5 shrink-0 text-slate-400 transition-transform group-hover:translate-x-0.5 group-hover:-translate-y-0.5 group-hover:text-slate-700 dark:text-[#8b9cb0] dark:group-hover:text-[#e6edf3]"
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
                  <ol className="grid gap-11 sm:gap-12" aria-label="메시지 목록">
                    {turns.map((turn, turnIndex) => {
                      const isLatestTurn = turnIndex === turns.length - 1;
                      return (
                      <li key={turn.id} className="grid gap-4">
                        {/* User Bubble */}
                        <div className="flex justify-end">
                          <div
                            style={{ backgroundColor: "var(--rag-user-bubble)" }}
                            className="max-w-[85%] rounded-2xl px-3.5 py-2 text-[14px] leading-[1.65] text-slate-900 whitespace-pre-wrap break-words dark:text-[#e6edf3]"
                          >
                            {turn.question}
                          </div>
                        </div>

                        {/* Assistant Response */}
                        <article className="grid gap-2.5">
                          <div className="flex items-center gap-1.5">
                            <span
                              style={{ backgroundColor: "var(--rag-accent-fill)" }}
                              className="grid size-5 shrink-0 place-items-center rounded-md text-[10px] font-bold text-white"
                              aria-hidden="true"
                            >
                              {assistantName.slice(0, 1)}
                            </span>
                            <strong className="text-xs font-semibold text-slate-900 dark:text-[#e6edf3]">
                              {assistantName}
                            </strong>
                            {!turn.running && showTurnStatusBadge && turn.statusLabel ? (
                              <span
                                className={`ml-auto inline-flex items-center rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
                                  turn.status === "answered"
                                    ? "bg-[#f0fdf4] text-[#15803d] dark:bg-emerald-500/15 dark:text-emerald-300"
                                    : turn.status === "general"
                                      ? "bg-[#e9f2f6] text-[#1d4354] dark:bg-[rgba(86,168,200,0.16)] dark:text-[#7cc4df]"
                                      : turn.status === "needs_clarification"
                                        ? "bg-[#fffbeb] text-[#b45309] dark:bg-amber-500/15 dark:text-amber-300"
                                        : turn.status === "insufficient"
                                          ? "bg-[#f1f5f9] text-[#475569] dark:bg-[#16202b] dark:text-[#cbd5e1]"
                                          : "bg-[#fef2f2] text-[#b91c1c] dark:bg-red-500/15 dark:text-red-300"
                                }`}
                              >
                                {turn.statusLabel}
                              </span>
                            ) : null}
                          </div>

                          {turn.running ? (
                            <p
                              role="status"
                              className="flex items-center gap-2 text-xs font-medium text-slate-500 dark:text-[#94a3b8]"
                            >
                              <span
                                style={{ backgroundColor: "var(--rag-accent)" }}
                                className="inline-block size-2 animate-pulse rounded-full"
                              />
                              <span>
                                {turn.reconnecting
                                  ? "연결이 잠시 끊겨 다시 연결하고 있습니다…"
                                  : turn.progressText || "관련 공시에서 근거를 찾고 있습니다…"}
                              </span>
                            </p>
                          ) : null}

                          {turn.queryNotice ? (
                            <RagQueryNoticeBar notice={turn.queryNotice} />
                          ) : null}

                          {turn.answer ? (
                            <RagMarkdown
                              text={turn.answer}
                              citations={turn.citations}
                              activeSectionId={activeCitation?.sectionId}
                              onOpenCitation={(citation, trigger) =>
                                handleOpenCitation(citation, trigger, turn.id)
                              }
                              accentColor="var(--rag-accent)"
                              accentFillColor="var(--rag-accent-fill)"
                              accentSoftColor="var(--rag-accent-soft)"
                            />
                          ) : null}

                          {turn.errorMessage ? (
                            <div
                              role="alert"
                              className={`rounded-xl border px-4 py-3 text-sm ${
                                turn.status === "error" || turn.status === "blocked"
                                  ? "border-red-200 bg-[#fef2f2] text-[#b91c1c] dark:border-red-500/35 dark:bg-red-500/15 dark:text-red-300"
                                  : "border-amber-200 bg-[#fffbeb] text-[#b45309] dark:border-amber-500/35 dark:bg-amber-500/15 dark:text-amber-300"
                              }`}
                            >
                              {turn.errorMessage}
                            </div>
                          ) : null}

                          {shouldShowClarificationOptions(turn, isLatestTurn) ? (
                            <RagClarificationOptions
                              options={turn.clarificationOptions ?? []}
                              disabled={isRunning || submitDisabled}
                              onSelect={(option) =>
                                handleSelectClarificationOption(
                                  option,
                                  turn,
                                  isLatestTurn,
                                )
                              }
                            />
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
                              accentColor="var(--rag-accent)"
                              accentFillColor="var(--rag-accent-fill)"
                              accentSoftColor="var(--rag-accent-soft)"
                              onOpenCitation={(citation, trigger) =>
                                handleOpenCitation(citation, trigger, turn.id)
                              }
                            />
                          ) : null}

                          {/* Department Guidance Bar */}
                          {!turn.running && turn.escalation ? (
                            <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-200/80 bg-slate-50/80 px-3.5 py-2.5 text-xs text-slate-700 dark:border-[#243242] dark:bg-[#111922] dark:text-[#cbd5e1]">
                              <span className="inline-flex items-center gap-1.5">
                                <Building2
                                  className="size-3.5 shrink-0"
                                  style={{ color: "var(--rag-accent)" }}
                                  aria-hidden="true"
                                />
                                <strong className="font-semibold text-slate-900 dark:text-[#e6edf3]">
                                  {turn.escalation.department}
                                </strong>
                                <span className="text-slate-400 dark:text-[#64748b]">·</span>
                                <span>{turn.escalation.contact}</span>
                              </span>
                              <span className="rounded-md border border-slate-200/70 bg-white px-2 py-0.5 text-[11px] font-medium text-slate-600 dark:border-[#243242] dark:bg-[#16202b] dark:text-[#94a3b8]">
                                {turn.escalation.menuPath}
                              </span>
                            </div>
                          ) : null}

                          {/* Quiet Action + Enterprise AX Feedback Loop Bar */}
                          {!turn.running ? (
                            <div className="grid gap-2 pt-0.5">
                              <div
                                className={`flex flex-wrap items-center justify-between gap-2 ${
                                  isLatestTurn
                                    ? ""
                                    : "opacity-65 transition-opacity hover:opacity-100 focus-within:opacity-100"
                                }`}
                              >
                                <div className="flex items-center gap-1">
                                  {turn.answer ? (
                                    <button
                                      type="button"
                                      onClick={() => void handleCopyAnswer(turn)}
                                      aria-label={copiedId === turn.id ? "복사됨" : "답변 복사"}
                                      title={copiedId === turn.id ? "복사됨" : "답변 복사"}
                                      className="inline-flex size-7 cursor-pointer items-center justify-center rounded-md text-slate-500 transition-colors hover:bg-slate-100 hover:text-slate-900 dark:text-[#94a3b8] dark:hover:bg-[#16202b] dark:hover:text-[#e6edf3]"
                                    >
                                      {copiedId === turn.id ? (
                                        <Check
                                          className="size-3.5 text-emerald-600 dark:text-emerald-400"
                                          aria-hidden="true"
                                        />
                                      ) : (
                                        <Copy className="size-3.5" aria-hidden="true" />
                                      )}
                                    </button>
                                  ) : null}
                                  {onRetryTurn ? (
                                    <button
                                      type="button"
                                      disabled={isRunning || submitDisabled}
                                      aria-label="다시 답변"
                                      title="다시 답변"
                                      onClick={() => {
                                        followModeRef.current = "pinned";
                                        scrollIntentRef.current = "smooth";
                                        onRetryTurn(turn.id);
                                      }}
                                      className="inline-flex size-7 cursor-pointer items-center justify-center rounded-md text-slate-500 transition-colors hover:bg-slate-100 hover:text-slate-900 disabled:cursor-not-allowed disabled:opacity-45 dark:text-[#94a3b8] dark:hover:bg-[#16202b] dark:hover:text-[#e6edf3]"
                                    >
                                      <RotateCw className="size-3.5" aria-hidden="true" />
                                    </button>
                                  ) : null}
                                </div>

                                {onSendFeedback ? (
                                  <div className="flex items-center gap-1">
                                    <button
                                      type="button"
                                      disabled={Boolean(turn.feedbackPending)}
                                      aria-pressed={turn.feedbackGiven === "helpful"}
                                      aria-label={
                                        turn.feedbackGiven === "helpful"
                                          ? "도움됨 기록됨 (다시 눌러 해제)"
                                          : "도움됨"
                                      }
                                      title={
                                        turn.feedbackGiven === "helpful"
                                          ? "다시 눌러 도움됨 해제"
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
                                      className={`inline-flex h-7 cursor-pointer items-center justify-center rounded-md text-[11px] font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${
                                        turn.feedbackGiven === "helpful"
                                          ? "gap-1 border border-emerald-200 bg-emerald-50 px-2 text-emerald-700 hover:bg-emerald-100 dark:border-emerald-500/35 dark:bg-emerald-500/15 dark:text-emerald-300 dark:hover:bg-emerald-500/25"
                                          : "w-7 border border-transparent text-slate-500 hover:bg-slate-100 hover:text-slate-900 dark:text-[#94a3b8] dark:hover:bg-[#16202b] dark:hover:text-[#e6edf3]"
                                      }`}
                                    >
                                      <ThumbsUp
                                        className={`size-3.5 ${
                                          turn.feedbackGiven === "helpful"
                                            ? "fill-emerald-600/20 dark:fill-emerald-400/25"
                                            : ""
                                        }`}
                                        aria-hidden="true"
                                      />
                                      {turn.feedbackGiven === "helpful" ? (
                                        <span>도움됨 기록됨</span>
                                      ) : null}
                                    </button>
                                    <button
                                      type="button"
                                      disabled={Boolean(turn.feedbackPending)}
                                      aria-pressed={turn.feedbackGiven === "needs_improvement"}
                                      aria-expanded={feedbackOpenTurnId === turn.id}
                                      aria-label={
                                        turn.feedbackGiven === "needs_improvement"
                                          ? "보완 요청됨"
                                          : "보완 요청"
                                      }
                                      title={
                                        turn.feedbackGiven === "needs_improvement"
                                          ? "보완 요청됨"
                                          : "답변 개선 의견 남기기"
                                      }
                                      onClick={() => {
                                        setFeedbackMemo("");
                                        setFeedbackOpenTurnId((prev) =>
                                          prev === turn.id ? null : turn.id,
                                        );
                                      }}
                                      className={`inline-flex h-7 cursor-pointer items-center justify-center rounded-md text-[11px] font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${
                                        turn.feedbackGiven === "needs_improvement"
                                          ? "gap-1 border border-amber-200 bg-amber-50 px-2 text-amber-800 hover:bg-amber-100/80 dark:border-amber-500/35 dark:bg-amber-500/15 dark:text-amber-300 dark:hover:bg-amber-500/25"
                                          : feedbackOpenTurnId === turn.id
                                            ? "w-7 border border-slate-200 bg-slate-100 text-slate-900 hover:bg-slate-200/70 dark:border-[#334457] dark:bg-[#16202b] dark:text-[#e6edf3] dark:hover:bg-[#1e2b3a]"
                                            : "w-7 border border-transparent text-slate-500 hover:bg-slate-100 hover:text-slate-900 dark:text-[#94a3b8] dark:hover:bg-[#16202b] dark:hover:text-[#e6edf3]"
                                      }`}
                                    >
                                      <ThumbsDown
                                        className={`size-3.5 ${
                                          turn.feedbackGiven === "needs_improvement"
                                            ? "fill-amber-600/20 dark:fill-amber-400/25"
                                            : ""
                                        }`}
                                        aria-hidden="true"
                                      />
                                      {turn.feedbackGiven === "needs_improvement" ? (
                                        <span>보완 요청됨</span>
                                      ) : null}
                                    </button>
                                  </div>
                                ) : null}
                              </div>

                              {turn.feedbackError ? (
                                <p
                                  role="alert"
                                  className="rounded-lg border border-red-200 bg-[#fef2f2] px-3 py-1.5 text-xs font-medium text-[#b91c1c] dark:border-red-500/35 dark:bg-red-500/15 dark:text-red-300"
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
                                  className="mt-1 grid gap-2.5 rounded-2xl border border-slate-200/90 bg-[#f8fafb] p-3.5 shadow-2xs dark:border-[#243242] dark:bg-[#111922]"
                                >
                                  <div className="flex items-center justify-between gap-2">
                                    <p className="text-xs font-semibold text-slate-900 dark:text-[#e6edf3]">
                                      답변 개선 의견
                                    </p>
                                    <button
                                      type="button"
                                      aria-label="보완 요청 닫기"
                                      onClick={() => setFeedbackOpenTurnId(null)}
                                      className="inline-flex min-h-7 min-w-7 cursor-pointer items-center justify-center rounded-lg text-slate-400 transition-colors hover:bg-slate-200/70 hover:text-slate-800 dark:text-[#8b9cb0] dark:hover:bg-[#16202b] dark:hover:text-[#e6edf3]"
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
                                                  borderColor: "var(--rag-accent)",
                                                  backgroundColor: "var(--rag-accent-soft)",
                                                  color: "var(--rag-accent)",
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
                                              : "border-slate-200 bg-white text-slate-600 hover:border-slate-300 hover:bg-slate-100 hover:text-slate-900 dark:border-[#243242] dark:bg-[#16202b] dark:text-[#cbd5e1] dark:hover:border-[#334457] dark:hover:bg-[#1e2b3a] dark:hover:text-[#e6edf3]"
                                          }`}
                                        >
                                          {chip}
                                        </button>
                                      );
                                    })}
                                  </div>

                                  <div className="flex flex-wrap items-center gap-2 rounded-xl border border-slate-200 bg-white px-3 py-1.5 focus-within:border-slate-400 dark:border-[#334457] dark:bg-[#16202b] dark:focus-within:border-[#56a8c8]">
                                    <input
                                      value={feedbackMemo}
                                      onChange={(e) => setFeedbackMemo(e.target.value)}
                                      placeholder="부족한 기준이나 추가할 내용을 간단히 적어 주세요"
                                      aria-label="보완 의견 입력"
                                      className="min-h-8 min-w-[160px] flex-1 bg-transparent text-[13px] text-slate-900 placeholder:text-slate-400 focus:outline-none dark:text-[#e6edf3] dark:placeholder:text-[#7d90a6]"
                                    />
                                    <div className="flex items-center gap-1.5">
                                      <button
                                        type="button"
                                        onClick={() => setFeedbackOpenTurnId(null)}
                                        className="inline-flex min-h-8 cursor-pointer items-center rounded-lg px-2.5 text-xs font-medium text-slate-600 transition-colors hover:bg-slate-100 hover:text-slate-900 dark:text-[#94a3b8] dark:hover:bg-[#1e2b3a] dark:hover:text-[#e6edf3]"
                                      >
                                        취소
                                      </button>
                                      <button
                                        type="submit"
                                        style={{ backgroundColor: "var(--rag-accent-fill)" }}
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
                      );
                    })}
                  </ol>
                </div>
              )}
            </main>

            {/* Bottom Docked Composer when Conversation is Active */}
            {!isEmpty ? (
              <footer className="relative flex-none bg-white/95 px-4 pb-3 pt-1.5 backdrop-blur-xs sm:px-6 dark:bg-[#0b1117]/95">
                <div
                  aria-hidden="true"
                  className="pointer-events-none absolute inset-x-0 -top-10 h-10 bg-gradient-to-t from-white via-white/90 to-transparent dark:from-[#0b1117] dark:via-[#0b1117]/90"
                />
                {showScrollBottom ? (
                  <button
                    type="button"
                    onClick={scrollToLatest}
                    aria-label="최신 답변"
                    title="최신 답변으로 이동"
                    className="absolute -top-9 left-1/2 z-10 inline-flex size-8 -translate-x-1/2 cursor-pointer items-center justify-center rounded-full border border-slate-200/90 bg-white/95 text-slate-600 shadow-md backdrop-blur-xs transition-colors hover:bg-slate-50 hover:text-slate-900 dark:border-[#334457] dark:bg-[#16202b]/95 dark:text-[#e6edf3] dark:hover:bg-[#1e2b3a]"
                  >
                    <ArrowDown className="size-4" aria-hidden="true" />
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
                      className={`rounded-2xl border bg-white px-3.5 py-2 shadow-xs transition-colors focus-within:border-slate-400 dark:bg-[#16202b] dark:focus-within:border-[#56a8c8] ${
                        composerControls ? "" : "flex items-end gap-2"
                      } ${
                        inputError
                          ? "border-red-500 dark:border-red-400"
                          : "border-slate-300/90 dark:border-[#243242]"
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
                        className={`block max-h-[160px] min-h-[30px] resize-none border-0 bg-transparent py-0.5 text-[14px] leading-[1.65] text-slate-900 placeholder:text-slate-400 focus:outline-none dark:text-[#e6edf3] dark:placeholder:text-[#7d90a6] ${
                          composerControls ? "w-full" : "flex-1"
                        }`}
                      />

                      {composerControls ? (
                        <div className="mt-1.5 flex items-center justify-between gap-2">
                          <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                            {composerControls}
                          </div>
                          {isRunning && onCancelRun ? (
                            <button
                              type="button"
                              onClick={onCancelRun}
                              aria-label="응답 중단"
                              title="응답 중단"
                              className="inline-flex size-8 shrink-0 cursor-pointer items-center justify-center rounded-full border border-slate-300 bg-slate-100 text-slate-800 transition-colors hover:bg-slate-200 dark:border-[#334457] dark:bg-[#1e2b3a] dark:text-[#e6edf3] dark:hover:bg-[#27384b]"
                            >
                              <Square className="size-3 fill-current" aria-hidden="true" />
                            </button>
                          ) : (
                            <button
                              type="submit"
                              disabled={isSendDisabled}
                              aria-label="전송"
                              title={submitDisabled && submitDisabledMessage ? submitDisabledMessage : "전송"}
                              style={
                                isSendDisabled
                                  ? undefined
                                  : { backgroundColor: "var(--rag-accent-fill)" }
                              }
                              className={`inline-flex size-8 shrink-0 items-center justify-center rounded-full transition-colors ${
                                isSendDisabled
                                  ? "cursor-not-allowed bg-slate-200 text-slate-400 dark:bg-[#243242] dark:text-[#64748b]"
                                  : "cursor-pointer text-white hover:opacity-90"
                              }`}
                            >
                              <ArrowUp className="size-4" aria-hidden="true" />
                            </button>
                          )}
                        </div>
                      ) : isRunning && onCancelRun ? (
                        <button
                          type="button"
                          onClick={onCancelRun}
                          aria-label="응답 중단"
                          title="응답 중단"
                          className="inline-flex size-8 shrink-0 cursor-pointer items-center justify-center rounded-full border border-slate-300 bg-slate-100 text-slate-800 transition-colors hover:bg-slate-200 dark:border-[#334457] dark:bg-[#1e2b3a] dark:text-[#e6edf3] dark:hover:bg-[#27384b]"
                        >
                          <Square className="size-3 fill-current" aria-hidden="true" />
                        </button>
                      ) : (
                        <button
                          type="submit"
                          disabled={isSendDisabled}
                          aria-label="전송"
                          title={submitDisabled && submitDisabledMessage ? submitDisabledMessage : "전송"}
                          style={
                            isSendDisabled
                              ? undefined
                              : { backgroundColor: "var(--rag-accent-fill)" }
                          }
                          className={`inline-flex size-8 shrink-0 items-center justify-center rounded-full transition-colors ${
                            isSendDisabled
                              ? "cursor-not-allowed bg-slate-200 text-slate-400 dark:bg-[#243242] dark:text-[#64748b]"
                              : "cursor-pointer text-white hover:opacity-90"
                          }`}
                        >
                          <ArrowUp className="size-4" aria-hidden="true" />
                        </button>
                      )}
                    </div>
                  </form>
                  {inputError ? (
                    <p
                      role="alert"
                      className="mt-1.5 text-xs font-medium text-red-700 dark:text-red-300"
                    >
                      {inputError}
                    </p>
                  ) : submitDisabled && submitDisabledMessage ? (
                    <p
                      role="status"
                      className="mt-1.5 text-xs font-medium text-amber-700 dark:text-amber-300"
                    >
                      {submitDisabledMessage}
                    </p>
                  ) : null}
                </div>
              </footer>
            ) : null}
          </div>

          {/* Right Split Source Panel */}
          {activeCitation ? (
            <div className="fixed inset-0 z-40 flex justify-end bg-slate-950/30 lg:static lg:z-auto lg:bg-transparent dark:bg-black/60 dark:lg:bg-transparent">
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
                  onDoubleClick={() => updateSourcePanelWidth(COMPACT_SOURCE_PANEL_WIDTH)}
                  onKeyDown={(e) => {
                    if (e.key === "ArrowLeft") {
                      e.preventDefault();
                      updateSourcePanelWidth(effectiveSourcePanelWidth + 24);
                    } else if (e.key === "ArrowRight") {
                      e.preventDefault();
                      updateSourcePanelWidth(effectiveSourcePanelWidth - 24);
                    }
                  }}
                  style={{ "--grip-accent": "var(--rag-accent)" } as CSSProperties}
                  className={`group/source-resize absolute inset-y-0 -left-1.5 z-20 hidden w-3 cursor-col-resize select-none touch-none items-center justify-center focus-visible:outline-none lg:flex ${
                    isResizingSourcePanel ? "bg-slate-400/20 dark:bg-[#56a8c8]/20" : ""
                  }`}
                >
                  <span
                    aria-hidden="true"
                    style={
                      isResizingSourcePanel
                        ? {
                            borderColor: "var(--rag-accent)",
                            backgroundColor: "var(--rag-accent-soft)",
                          }
                        : undefined
                    }
                    className={`flex flex-col items-center justify-center gap-0.5 rounded-full border px-0.5 py-1.5 shadow-2xs transition-colors ${
                      isResizingSourcePanel
                        ? ""
                        : "border-slate-200/90 bg-white/95 group-hover/source-resize:border-[var(--grip-accent)] group-hover/source-resize:bg-slate-50 group-focus-visible/source-resize:border-[var(--grip-accent)] dark:border-[#334457] dark:bg-[#16202b] dark:group-hover/source-resize:bg-[#1e2b3a]"
                    }`}
                  >
                    {[0, 1, 2].map((dot) => (
                      <span
                        key={dot}
                        style={
                          isResizingSourcePanel
                            ? { backgroundColor: "var(--rag-accent)" }
                            : undefined
                        }
                        className={`size-1 rounded-full transition-colors ${
                          isResizingSourcePanel
                            ? ""
                            : "bg-slate-300 group-hover/source-resize:bg-[var(--grip-accent)] group-focus-visible/source-resize:bg-[var(--grip-accent)] dark:bg-[#475d75]"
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
