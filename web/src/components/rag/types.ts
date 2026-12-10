export type RagDocStatus = "published" | "withdrawn";

export type RagDocumentMode = "readonly" | "manage";

export type RagAnswerStatus =
  | "answered"
  | "general"
  | "needs_clarification"
  | "insufficient"
  | "blocked"
  | "error";

export interface RagPortalSection {
  id: string;
  heading: string;
  body: string;
}

export interface RagPortalDoc {
  id: string;
  title: string;
  department: string;
  category: string;
  contact: string;
  menuPath: string;
  version: string;
  updated: string;
  status: RagDocStatus;
  markdown: string;
  sections: RagPortalSection[];
  summary?: string;
  sectionCount?: number;
  isCustom?: boolean;
  isModified?: boolean;
  metadata?: Record<string, unknown>;
}

export interface RagDocMetadataField {
  key: string;
  label: string;
  placeholder?: string;
  required?: boolean;
  defaultValue?: string;
  showInList?: boolean;
  showInDetail?: boolean;
}

export interface RagDocumentStudioCopy {
  eyebrow?: string;
  listTitle?: string;
  listDescription?: string;
  createTitle?: string;
  editTitle?: string;
  detailFallbackTitle?: string;
  feedbackTitle?: string;
  searchPlaceholder?: string;
  categoryAllLabel?: string;
  categoryFilterLabel?: string;
  statusAllLabel?: string;
  publishedLabel?: string;
  withdrawnLabel?: string;
  emptyListMessage?: string;
  createButtonLabel?: string;
  resetButtonLabel?: string;
  backToListLabel?: string;
  backToChatLabel?: string;
  askAboutDocLabel?: string;
  unlockWriteLabel?: string;
  editButtonLabel?: string;
  deleteButtonLabel?: string;
  restoreButtonLabel?: string;
  titleFieldLabel?: string;
  titlePlaceholder?: string;
  categoryFieldLabel?: string;
  metadataSummaryLabel?: string;
  bodyFieldLabel?: string;
  bodyHelperText?: string;
  uploadButtonLabel?: string;
  saveButtonLabel?: string;
}

export interface RagDocumentListItem {
  id: string;
  title: string;
  category: string;
  status: RagDocStatus;
  version: string;
  updated: string;
  summary?: string;
  sectionCount?: number;
  sections?: string[];
  chunkCount?: number;
  isCustom?: boolean;
  isModified?: boolean;
  department?: string;
  contact?: string;
  menuPath?: string;
  metadata?: Record<string, unknown>;
}

export interface RagDocumentPageResult {
  items: RagDocumentListItem[];
  total: number;
  offset: number;
  limit: number;
  categories: string[];
  indexMeta: RagIndexMeta;
  writeEnabled: boolean;
  authRequired: boolean;
}

export interface RagDocMutationResult {
  action:
    | "created"
    | "updated"
    | "status_changed"
    | "deleted"
    | "restored"
    | "reset";
  docId?: string | null;
  document?: RagPortalDoc | null;
  indexMeta?: RagIndexMeta;
  message?: string | null;
  suggestedQuestion?: string;
}

export interface RagDocParseResult {
  filename: string;
  extension: string;
  title: string;
  markdown: string;
  summary?: string;
  sections?: string[];
  pageCount?: number | null;
  byteSize?: number;
}

export interface RagCitation {
  id: string;
  docId: string;
  docTitle: string;
  sectionId: string;
  sectionHeading: string;
  snippet: string;
  groupKey?: string;
  department?: string;
  company?: string;
  docType?: string;
  lineSpan?: [number, number] | number[];
  excerptIndex?: number;
  excerptLabel?: string;
  score?: number | null;
}

export type RagCitationGroupBy =
  | "docId"
  | "docTitle"
  | ((citation: RagCitation) => string);

export type RagCitationNumbering = "hierarchical" | "global";

export interface RagNumberedCitation {
  citation: RagCitation;
  /** 전체 인용 목록 기준 1-based 순번 (본문 [1]/[S1] 매핑용) */
  globalIndex: number;
  /** 문서 그룹 기준 1-based 순번 */
  groupIndex: number;
  /** 그룹 내 발췌 기준 1-based 순번 */
  itemIndex: number;
  /** oraeweb-kit 호환 별칭 (itemIndex와 동일) */
  excerptIndex?: number;
  /** 화면 표시용 번호 ("1" 또는 "1-1", "1-2") */
  displayNumber: string;
  /** oraeweb-kit 호환 별칭 (displayNumber와 동일) */
  displayIndex?: string;
}

export interface RagCitationGroup {
  key: string;
  /** oraeweb-kit 호환 별칭 (key와 동일) */
  groupKey?: string;
  groupIndex: number;
  docId: string;
  docTitle: string;
  department?: string;
  company?: string;
  docType?: string;
  items: RagNumberedCitation[];
}

export interface RagHighlightTarget {
  id: string;
  label?: string;
  heading?: string | null;
  span?: [number, number] | number[] | null;
  lineSpan?: [number, number] | number[] | null;
  active?: boolean;
}

export interface RagEscalation {
  department: string;
  contact: string;
  menuPath: string;
}

export interface RagIndexMeta {
  docCount: number;
  publishedDocs: number;
  publishedSections: number;
  revisionCount: number;
  lastReindexMs: number;
  lastEditedNote: string | null;
}

export type RagRunStatus = "running" | "completed" | "failed" | "cancelled";

export interface RagRunStartResponse {
  run_id: string;
  run_token?: string;
  thread_id: string;
  turn_id?: string;
  status: RagRunStatus;
  created_at: string;
}

export interface RagThreadSourceItem {
  id: string;
  doc_id: string;
  title: string;
  section: string;
  snippet: string;
  score?: number;
  department?: string;
  group_key?: string;
  line_span?: [number, number] | number[];
  excerpt_label?: string;
  excerpt_index?: number;
  company?: string;
  doc_type?: string;
}

export interface RagThreadSummary {
  thread_id: string;
  title: string;
  turn_count: number;
  has_running_turn: boolean;
  created_at: string;
  updated_at: string;
  expires_at: string;
}

export interface RagThreadQueryNoticeRecord {
  kind: RagQueryNoticeKind;
  text: string;
  original_text?: string | null;
  resolved_label?: string | null;
}

export interface RagThreadTurnRecord {
  turn_id: string;
  turn_index: number;
  question: string;
  answer: string;
  status: string;
  run_id: string | null;
  running: boolean;
  cancelled: boolean;
  trace_id: string | null;
  profile: string | null;
  sources: RagThreadSourceItem[];
  model_version: string | null;
  latency_ms: number | null;
  error_code: string | null;
  error_message: string | null;
  feedback_rating: string | null;
  query_notice?: RagThreadQueryNoticeRecord | null;
  clarification_options?: RagClarificationOption[];
  created_at: string;
}

export interface RagThreadDetail {
  thread_id: string;
  title: string;
  turns: RagThreadTurnRecord[];
  created_at: string;
  updated_at: string;
  expires_at: string;
}

export interface RagRunCancelResponse {
  run_id: string;
  status: RagRunStatus;
  cancelled: boolean;
}

export interface RagRawSseFrame {
  id: number | null;
  event: string;
  data: string;
}

export type RagRunStreamErrorCode =
  | "expired"
  | "unauthorized"
  | "network"
  | "http"
  | "invalid_response";

export type RagQueryNoticeKind = "corrected" | "inherited" | "info";

export interface RagQueryNotice {
  kind: RagQueryNoticeKind;
  text: string;
  originalText?: string;
  resolvedLabel?: string;
}

export interface RagClarificationOption {
  label: string;
  value: string;
  description?: string;
}

export interface RagChatTurn {
  id: string;
  question: string;
  answer: string;
  status: RagAnswerStatus;
  statusLabel: string;
  running: boolean;
  progressText?: string;
  citations: RagCitation[];
  escalation: RagEscalation | null;
  queryNotice?: RagQueryNotice | null;
  clarificationOptions?: RagClarificationOption[];
  errorCode?: string | null;
  errorMessage?: string;
  feedbackGiven?: "helpful" | "needs_improvement";
  feedbackPending?: boolean;
  feedbackError?: string;
  traceId?: string | null;
  profile?: string | null;
  thinking?: string;
  langfuseTraceUrl?: string | null;
  diagnostics?: Record<string, unknown> | null;
  latencyMs?: number | null;
  modelVersion?: string | null;
  runId?: string;
  runToken?: string;
  lastEventSeq?: number;
  reconnecting?: boolean;
  cancelled?: boolean;
  createdAt?: string;
}

export interface RagConversationThread {
  id: string;
  title: string;
  updatedAt: string;
  turns: RagChatTurn[];
  turnCount?: number;
  hasRunningTurn?: boolean;
  turnsLoaded?: boolean;
  createdAt?: string;
  expiresAt?: string;
}

export interface RagFeedbackItem {
  id: string;
  question: string;
  reason: "insufficient" | "user_request";
  note?: string;
  status: "open" | "resolved";
  createdAt: string;
  resolvedDocId?: string;
}

export interface RagExamplePrompt {
  label: string;
  question: string;
}

export interface RagThemePalette {
  /** 기본 브랜드 강조 색상 (FinDart Navy: "#1d4354", 다크: "#56a8c8") */
  accent: string;
  /** 주 버튼 채움 색상 (생략 시 accent 사용; 다크 모드에서 고대비 텍스트 accent와 분리) */
  accentFill?: string;
  accentHover: string;
  accentSoft: string;
  userBubbleBg: string;
  canvasBg: string;
}

export interface RagThemeConfig extends RagThemePalette {
  /** 다크 모드(.dark) 오버라이드 팔레트 */
  dark?: Partial<RagThemePalette>;
}

export const RAG_THEME_PRESETS: Record<"navy" | "forest", RagThemeConfig> = {
  navy: {
    accent: "#1d4354",
    accentFill: "#1d4354",
    accentHover: "#14303d",
    accentSoft: "#e9f2f6",
    userBubbleBg: "#edf3f7",
    canvasBg: "#f6f8fa",
    dark: {
      accent: "#56a8c8",
      accentFill: "#21536a",
      accentHover: "#296580",
      accentSoft: "rgba(86, 168, 200, 0.14)",
      userBubbleBg: "#182838",
      canvasBg: "#0b1117",
    },
  },
  forest: {
    accent: "#146b50",
    accentFill: "#146b50",
    accentHover: "#10593f",
    accentSoft: "#e7f3ec",
    userBubbleBg: "#e9efeb",
    canvasBg: "#f7f9f8",
    dark: {
      accent: "#4cc9a0",
      accentFill: "#146b50",
      accentHover: "#198060",
      accentSoft: "rgba(76, 201, 160, 0.14)",
      userBubbleBg: "#162b24",
      canvasBg: "#0c1411",
    },
  },
};

/** RagThemeConfig를 [data-rag-theme-scope]용 라이트/다크 CSS 변수 맵으로 변환한다. */
export function buildRagThemeScopeVars(theme: RagThemeConfig): Record<string, string> {
  const lightAccentFill = theme.accentFill ?? theme.accent;
  const darkAccent = theme.dark?.accent ?? theme.accent;
  const darkAccentFill =
    theme.dark?.accentFill ?? theme.accentFill ?? darkAccent;
  return {
    "--rag-light-accent": theme.accent,
    "--rag-light-accent-fill": lightAccentFill,
    "--rag-light-accent-hover": theme.accentHover,
    "--rag-light-accent-soft": theme.accentSoft,
    "--rag-light-user-bubble": theme.userBubbleBg,
    "--rag-light-canvas": theme.canvasBg,
    "--rag-dark-accent": darkAccent,
    "--rag-dark-accent-fill": darkAccentFill,
    "--rag-dark-accent-hover": theme.dark?.accentHover ?? theme.accentHover,
    "--rag-dark-accent-soft": theme.dark?.accentSoft ?? theme.accentSoft,
    "--rag-dark-user-bubble": theme.dark?.userBubbleBg ?? theme.userBubbleBg,
    "--rag-dark-canvas": theme.dark?.canvasBg ?? theme.canvasBg,
  };
}

export interface RagDocSavePayload {
  action: "update_doc" | "add_doc" | "toggle_status" | "delete_doc" | "reset";
  docId?: string;
  title?: string;
  department?: string;
  category?: string;
  contact?: string;
  menuPath?: string;
  version?: string;
  summary?: string;
  markdown?: string;
  status?: RagDocStatus;
  metadata?: Record<string, unknown>;
  resolveFeedbackId?: string;
}
