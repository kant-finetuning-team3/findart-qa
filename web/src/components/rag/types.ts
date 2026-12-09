export type RagDocStatus = "published" | "withdrawn";

export type RagAnswerStatus =
  | "answered"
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
  run_token: string;
  thread_id: string;
  status: RagRunStatus;
  created_at: string;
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
  errorCode?: string;
  errorMessage?: string;
  feedbackGiven?: "helpful" | "needs_improvement";
  feedbackPending?: boolean;
  feedbackError?: string;
  traceId?: string;
  profile?: string;
  thinking?: string;
  langfuseTraceUrl?: string | null;
  diagnostics?: Record<string, unknown> | null;
  latencyMs?: number;
  modelVersion?: string;
  runId?: string;
  runToken?: string;
  lastEventSeq?: number;
  reconnecting?: boolean;
  cancelled?: boolean;
}

export interface RagConversationThread {
  id: string;
  title: string;
  updatedAt: string;
  turns: RagChatTurn[];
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
  markdown?: string;
  status?: RagDocStatus;
  resolveFeedbackId?: string;
}
