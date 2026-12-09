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
  department?: string;
  company?: string;
  docType?: string;
  lineSpan?: number[];
  score?: number | null;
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
