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

export interface RagThemeConfig {
  /** 기본 브랜드 강조 색상 (FinDart Navy: "#1d4354") */
  accent: string;
  accentHover: string;
  accentSoft: string;
  userBubbleBg: string;
  canvasBg: string;
}

export const RAG_THEME_PRESETS: Record<"navy" | "forest", RagThemeConfig> = {
  navy: {
    accent: "#1d4354",
    accentHover: "#14303d",
    accentSoft: "#e9f2f6",
    userBubbleBg: "#edf3f7",
    canvasBg: "#f6f8fa",
  },
  forest: {
    accent: "#146b50",
    accentHover: "#10593f",
    accentSoft: "#e7f3ec",
    userBubbleBg: "#e9efeb",
    canvasBg: "#f7f9f8",
  },
};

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
