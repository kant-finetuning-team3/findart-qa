import { z } from "zod";
import {
  RagRunStreamError,
  parseSseFrame as parseResumableSseFrame,
  subscribeRagRun,
} from "@/components/rag/resumableStream";
import {
  isLineRangeOverlapping,
  normalizeLineSpan,
} from "@/components/rag/markdownParser";
import { RagDocClientError, type RagDocClientErrorCode } from "@/components/rag/docClient";
import type {
  RagAnswerStatus,
  RagChatTurn,
  RagCitation,
  RagClarificationOption,
  RagDocMutationResult,
  RagDocStatus,
  RagDocumentListItem,
  RagIndexMeta,
  RagPortalDoc,
  RagQueryNotice,
} from "@/components/rag/types";

export { isLineRangeOverlapping, normalizeLineSpan };

export { RagDocClientError, RagRunStreamError };

export const ChatStatusSchema = z.enum([
  "sufficient",
  "general",
  "clarify",
  "evidence_insufficient",
  "model_call_failed",
  "blocked",
]);
export type ChatStatus = z.infer<typeof ChatStatusSchema>;

export const RagProfileSchema = z.enum([
  "adaptive_crag",
  "hybrid_no_luna",
  "bm25_top3",
]);
export type RagProfile = z.infer<typeof RagProfileSchema>;

export const ThinkingModeSchema = z.enum([
  "postthink_b512g",
  "adaptive_postthink",
  "b512g",
  "p0lock",
  "endpoint_default",
]);
export type ThinkingMode = z.infer<typeof ThinkingModeSchema>;

/** 일반 모드에서 X-Debug-Pin 없이 전환 허용되는 공개 안전 프리셋 목록. */
export const PUBLIC_THINKING_PRESETS = ["postthink_b512g", "p0lock"] as const;
export type PublicThinkingPreset = (typeof PUBLIC_THINKING_PRESETS)[number];
export const DEFAULT_PUBLIC_THINKING_PRESET: PublicThinkingPreset = "postthink_b512g";

/** 주어진 추론 모드가 일반 모드에서 무인증 전환 가능한 공개 안전 프리셋인지 판별한다. */
export function isPublicThinkingPreset(
  mode: ThinkingMode | null | undefined,
): mode is PublicThinkingPreset {
  return mode === "postthink_b512g" || mode === "p0lock";
}

/** 점검 모드 종료 시 비공개 모드가 선택되어 있으면 직전 공개 안전 프리셋으로 복귀한다. */
export function resolveThinkingModeOnDebugExit(
  currentMode: ThinkingMode,
  lastPublicPreset: PublicThinkingPreset = DEFAULT_PUBLIC_THINKING_PRESET,
): PublicThinkingPreset {
  return isPublicThinkingPreset(currentMode) ? currentMode : lastPublicPreset;
}

/** 현재 모드(일반/점검)에 맞춰 API 요청에 실을 thinking_mode를 안전하게 결정한다. */
export function resolveRequestThinkingMode(params: {
  debugMode: boolean;
  selectedThinkingMode: ThinkingMode;
  lastPublicPreset?: PublicThinkingPreset;
}): ThinkingMode {
  const {
    debugMode,
    selectedThinkingMode,
    lastPublicPreset = DEFAULT_PUBLIC_THINKING_PRESET,
  } = params;
  if (debugMode) {
    return selectedThinkingMode;
  }
  return isPublicThinkingPreset(selectedThinkingMode)
    ? selectedThinkingMode
    : lastPublicPreset;
}

export const FeedbackRatingSchema = z.enum(["up", "down"]);
export type FeedbackRating = z.infer<typeof FeedbackRatingSchema>;

export const SourceCitationSchema = z.object({
  source_id: z.string().nullable().optional(),
  rank: z.number().int().nullable().optional(),
  document_id: z.string(),
  company: z.string(),
  doc_type: z.string(),
  title: z.string(),
  excerpt: z.string(),
  line_span: z.array(z.number().int()).default([]),
  score: z.number().nullable().optional(),
  excerpt_index: z.number().int().nullable().optional(),
  excerpt_label: z.string().nullable().optional(),
});
export type SourceCitation = z.infer<typeof SourceCitationSchema>;

/** 백엔드 SourceCitation 목록을 충돌 없는 sectionId와 발췌 메타가 포함된 RagCitation으로 변환한다. */
export function mapSourcesToCitations(sources: SourceCitation[]): RagCitation[] {
  return sources.map((src, idx) => {
    const rankNum = src.rank ?? idx + 1;
    const span = normalizeLineSpan(src.line_span);
    const spanKey = span ? `${span[0]}-${span[1]}` : `${rankNum}`;
    const spanLabel = span ? `${span[0]}~${span[1]}행` : `${rankNum}번 근거`;
    const docLabel = [src.company, src.doc_type].filter(Boolean).join(" · ");
    return {
      id: src.source_id || `${src.document_id}-${rankNum}`,
      docId: src.document_id,
      docTitle: src.title || docLabel || src.document_id.slice(0, 10),
      sectionId: `${src.document_id}:${spanKey}:${rankNum}`,
      sectionHeading: docLabel ? `${docLabel} · ${spanLabel}` : spanLabel,
      snippet: src.excerpt,
      department: src.company,
      company: src.company,
      docType: src.doc_type,
      lineSpan: src.line_span,
      excerptIndex: src.excerpt_index ?? undefined,
      excerptLabel: src.excerpt_label ?? undefined,
      score: src.score,
    };
  });
}

export const CandidateTelemetrySchema = z.object({
  rank: z.number().int(),
  document_id: z.string(),
  company: z.string().default(""),
  doc_type: z.string().default(""),
  title: z.string().default(""),
  rrf_score: z.number().nullable().optional(),
  bm25_rank: z.number().int().nullable().optional(),
  dense_rank: z.number().int().nullable().optional(),
  selected: z.boolean().default(false),
});
export type CandidateTelemetry = z.infer<typeof CandidateTelemetrySchema>;

export const LatencyBreakdownSchema = z.object({
  total_ms: z.number().default(0),
  routing_ms: z.number().nullable().optional(),
  retrieval_ms: z.number().nullable().optional(),
  luna_ms: z.number().nullable().optional(),
  ttft_ms: z.number().nullable().optional(),
  generation_ms: z.number().nullable().optional(),
});
export type LatencyBreakdown = z.infer<typeof LatencyBreakdownSchema>;

export const ChatDiagnosticsSchema = z.object({
  profile: RagProfileSchema,
  routing_action: z.string().nullable().optional(),
  tracked_slots: z.record(z.string(), z.unknown()).default({}),
  standalone_query: z.string().nullable().optional(),
  candidates: z.array(CandidateTelemetrySchema).default([]),
  margin_gap: z.number().nullable().optional(),
  adaptive_skip: z.boolean().nullable().optional(),
  crag_action: z.string().nullable().optional(),
  hop_count: z.number().int().default(0),
  fallback_used: z.boolean().default(false),
  fallback_reason: z.string().nullable().optional(),
  model_version: z.string().nullable().optional(),
  thinking_mode_requested: z.string().nullable().optional(),
  effective_thinking_mode: z.string().nullable().optional(),
  thinking_fallback_reason: z.string().nullable().optional(),
  max_tokens_clamped: z.boolean().default(false),
  effective_max_tokens: z.number().int().nullable().optional(),
  cold_start_retries: z.number().int().default(0),
  latency_breakdown: LatencyBreakdownSchema.default({ total_ms: 0 }),
  thinking_text: z.string().nullable().optional(),
  usage: z.record(z.string(), z.number()).default({}),
  trace_id: z.string().nullable().optional(),
  langfuse_trace_url: z.string().nullable().optional(),
});
export type ChatDiagnostics = z.infer<typeof ChatDiagnosticsSchema>;
export type DiagnosticsPayload = ChatDiagnostics;

export const QueryNoticeKindSchema = z.enum(["corrected", "inherited", "info"]);
export type QueryNoticeKind = z.infer<typeof QueryNoticeKindSchema>;

export const QueryNoticeSchema = z.object({
  kind: QueryNoticeKindSchema,
  text: z.string(),
  original_text: z.string().nullable().optional(),
  resolved_label: z.string().nullable().optional(),
});
export type QueryNotice = z.infer<typeof QueryNoticeSchema>;

export const ClarificationOptionSchema = z.object({
  label: z.string(),
  value: z.string(),
  description: z.string().nullable().optional(),
});
export type ClarificationOption = z.infer<typeof ClarificationOptionSchema>;

/** 백엔드 QueryNotice를 UI RagQueryNotice로 변환한다. */
export function mapQueryNoticeToRagQueryNotice(
  notice: QueryNotice | null | undefined,
): RagQueryNotice | null {
  if (!notice) return null;
  return {
    kind: notice.kind,
    text: notice.text,
    originalText: notice.original_text ?? undefined,
    resolvedLabel: notice.resolved_label ?? undefined,
  };
}

/** 백엔드 ClarificationOption 목록을 UI RagClarificationOption 목록으로 변환한다. */
export function mapClarificationOptionsToRagOptions(
  options: ClarificationOption[] | null | undefined,
): RagClarificationOption[] {
  if (!options || options.length === 0) return [];
  return options.map((opt) => ({
    label: opt.label,
    value: opt.value,
    description: opt.description ?? undefined,
  }));
}

export const ChatResponseSchema = z.object({
  answer: z.string(),
  sources: z.array(SourceCitationSchema).default([]),
  model_version: z.string(),
  latency_ms: z.number(),
  trace_id: z.string(),
  status: ChatStatusSchema,
  thread_id: z.string(),
  profile: RagProfileSchema.default("adaptive_crag"),
  langfuse_trace_url: z.string().nullable().optional(),
  thinking: z.string().nullable().optional(),
  error_code: z.string().nullable().optional(),
  error_message: z.string().nullable().optional(),
  query_notice: QueryNoticeSchema.nullable().optional(),
  clarification_options: z.array(ClarificationOptionSchema).default([]),
  diagnostics: ChatDiagnosticsSchema.nullable().optional(),
});
export type ChatResponse = z.infer<typeof ChatResponseSchema>;

export const DocumentOutlineItemSchema = z.object({
  section_id: z.number().int(),
  title: z.string(),
  level: z.number().int().default(1),
  start_line: z.number().int(),
  end_line: z.number().int(),
});
export type DocumentOutlineItem = z.infer<typeof DocumentOutlineItemSchema>;

export const DocumentStatusSchema = z.enum(["published", "withdrawn"]);
export type DocumentStatus = z.infer<typeof DocumentStatusSchema>;

export const DocumentResponseSchema = z.object({
  document_id: z.string(),
  company: z.string(),
  doc_type: z.string(),
  title: z.string(),
  text: z.string(),
  line_count: z.number().int(),
  outline: z.array(DocumentOutlineItemSchema).default([]),
  source_references: z.array(z.record(z.string(), z.unknown())).default([]),
  status: DocumentStatusSchema.default("published"),
  version: z.number().int().default(1),
  updated_at: z.string().nullable().optional(),
  is_custom: z.boolean().default(false),
  is_modified: z.boolean().default(false),
  summary: z.string().nullable().optional(),
});
export type DocumentResponse = z.infer<typeof DocumentResponseSchema>;

export const DocumentCatalogItemSchema = z.object({
  document_id: z.string(),
  company: z.string(),
  doc_type: z.string(),
  title: z.string(),
  status: DocumentStatusSchema.default("published"),
  version: z.number().int().default(1),
  updated_at: z.string().nullable().optional(),
  is_custom: z.boolean().default(false),
  is_modified: z.boolean().default(false),
  summary: z.string().default(""),
  line_count: z.number().int().default(0),
  section_count: z.number().int().default(0),
  sections: z.array(z.string()).default([]),
});
export type DocumentCatalogItem = z.infer<typeof DocumentCatalogItemSchema>;

export const DocumentIndexMetaSchema = z.object({
  corpus_rev: z.number().int().default(0),
  total_docs: z.number().int().default(0),
  published_docs: z.number().int().default(0),
  withdrawn_docs: z.number().int().default(0),
  base_docs: z.number().int().default(0),
  custom_docs: z.number().int().default(0),
  modified_base_docs: z.number().int().default(0),
  max_custom_docs: z.number().int().default(30),
  last_updated_at: z.string().nullable().optional(),
});
export type DocumentIndexMeta = z.infer<typeof DocumentIndexMetaSchema>;

export const DocumentCatalogResponseSchema = z.object({
  items: z.array(DocumentCatalogItemSchema).default([]),
  total: z.number().int().default(0),
  offset: z.number().int().default(0),
  limit: z.number().int().default(20),
  companies: z.array(z.string()).default([]),
  doc_types: z.array(z.string()).default([]),
  index_meta: DocumentIndexMetaSchema.default({
    corpus_rev: 0,
    total_docs: 0,
    published_docs: 0,
    withdrawn_docs: 0,
    base_docs: 0,
    custom_docs: 0,
    modified_base_docs: 0,
    max_custom_docs: 30,
  }),
  write_enabled: z.boolean().default(true),
  auth_required: z.boolean().default(false),
});
export type DocumentCatalogResponse = z.infer<typeof DocumentCatalogResponseSchema>;

export const DocumentMutationActionSchema = z.enum([
  "created",
  "updated",
  "status_changed",
  "deleted",
  "restored",
  "reset",
]);
export type DocumentMutationAction = z.infer<typeof DocumentMutationActionSchema>;

export const DocumentMutationResponseSchema = z.object({
  action: DocumentMutationActionSchema,
  document_id: z.string().nullable().optional(),
  document: DocumentResponseSchema.nullable().optional(),
  index_meta: DocumentIndexMetaSchema,
  message: z.string().nullable().optional(),
});
export type DocumentMutationResponse = z.infer<typeof DocumentMutationResponseSchema>;

export const DocumentParseResponseSchema = z.object({
  filename: z.string(),
  format: z.enum(["md", "txt", "pdf"]),
  suggested_title: z.string(),
  text: z.string(),
  char_count: z.number().int().default(0),
  line_count: z.number().int().default(0),
  page_count: z.number().int().nullable().optional(),
  byte_size: z.number().int().default(0),
});
export type DocumentParseResponse = z.infer<typeof DocumentParseResponseSchema>;

export const FeedbackResponseSchema = z.object({
  ok: z.boolean().default(true),
  feedback_id: z.number().int(),
  trace_id: z.string(),
  rating: FeedbackRatingSchema,
  langfuse_exported: z.boolean().default(false),
});
export type FeedbackResponse = z.infer<typeof FeedbackResponseSchema>;

export const HealthResponseSchema = z.object({
  status: z.enum(["ready", "not_ready"]),
  ready: z.boolean(),
  default_profile: RagProfileSchema,
  available_profiles: z.array(RagProfileSchema).default([]),
  document_count: z.number().int().default(0),
  model_version: z.string().default(""),
  llm_provider: z.string().default(""),
  default_thinking_mode: ThinkingModeSchema.default("postthink_b512g"),
  tutor_endpoint_host: z.string().nullable().optional(),
  langfuse_enabled: z.boolean().default(false),
  pin_required: z.boolean().default(false),
  daily_chat_used: z.number().int().default(0),
  daily_chat_limit: z.number().int().default(0),
  reason: z.string().nullable().optional(),
});
export type HealthResponse = z.infer<typeof HealthResponseSchema>;
export type HealthReadyResponse = HealthResponse;

export const ThreadDeleteResponseSchema = z.object({
  deleted: z.boolean(),
  thread_id: z.string(),
});
export type ThreadDeleteResponse = z.infer<typeof ThreadDeleteResponseSchema>;

export const DebugPinVerifyResponseSchema = z.object({
  ok: z.boolean(),
  pin_required: z.boolean(),
});
export type DebugPinVerifyResponse = z.infer<typeof DebugPinVerifyResponseSchema>;

export const RunStatusSchema = z.enum(["running", "completed", "failed", "cancelled"]);
export type RunStatus = z.infer<typeof RunStatusSchema>;

export const ChatRunCreateResponseSchema = z.object({
  run_id: z.string(),
  run_token: z.string().optional(),
  thread_id: z.string(),
  turn_id: z.string().nullable().optional(),
  status: RunStatusSchema,
  created_at: z.string(),
});
export type ChatRunCreateResponse = z.infer<typeof ChatRunCreateResponseSchema>;

export const ChatRunCancelResponseSchema = z.object({
  run_id: z.string(),
  status: RunStatusSchema,
  cancelled: z.boolean(),
});
export type ChatRunCancelResponse = z.infer<typeof ChatRunCancelResponseSchema>;

export const ThreadSummaryRecordSchema = z.object({
  thread_id: z.string(),
  title: z.string().default(""),
  turn_count: z.number().int().default(0),
  has_running_turn: z.boolean().default(false),
  created_at: z.string(),
  updated_at: z.string(),
  expires_at: z.string(),
});
export type ThreadSummaryRecord = z.infer<typeof ThreadSummaryRecordSchema>;

export const ThreadListResponseSchema = z.object({
  threads: z.array(ThreadSummaryRecordSchema).default([]),
});
export type ThreadListResponse = z.infer<typeof ThreadListResponseSchema>;

export const ThreadTurnRecordSchema = z.object({
  turn_id: z.string().default(""),
  turn_index: z.number().int(),
  question: z.string(),
  answer: z.string().default(""),
  status: ChatStatusSchema.default("sufficient"),
  run_id: z.string().nullable().optional(),
  running: z.boolean().default(false),
  cancelled: z.boolean().default(false),
  trace_id: z.string().default(""),
  profile: RagProfileSchema.default("adaptive_crag"),
  sources: z.array(SourceCitationSchema).default([]),
  model_version: z.string().nullable().optional(),
  latency_ms: z.number().nullable().optional(),
  error_code: z.string().nullable().optional(),
  error_message: z.string().nullable().optional(),
  feedback_rating: FeedbackRatingSchema.nullable().optional(),
  query_notice: QueryNoticeSchema.nullable().optional(),
  clarification_options: z.array(ClarificationOptionSchema).default([]),
  created_at: z.string(),
});
export type ThreadTurnRecord = z.infer<typeof ThreadTurnRecordSchema>;

export const ThreadResponseSchema = z.object({
  thread_id: z.string(),
  title: z.string().default(""),
  slot_state: z.record(z.string(), z.unknown()).default({}),
  turn_history: z.array(z.record(z.string(), z.unknown())).default([]),
  turn_summaries: z.array(z.record(z.string(), z.unknown())).default([]),
  turns: z.array(ThreadTurnRecordSchema).default([]),
  created_at: z.string(),
  updated_at: z.string(),
  expires_at: z.string(),
});
export type ThreadResponse = z.infer<typeof ThreadResponseSchema>;

export const ThreadDiagnosticsResponseSchema = z.object({
  thread_id: z.string(),
  diagnostics_by_trace: z.record(z.string(), ChatDiagnosticsSchema).default({}),
  updated_at: z.string(),
  expires_at: z.string(),
});
export type ThreadDiagnosticsResponse = z.infer<typeof ThreadDiagnosticsResponseSchema>;

// SSE 이벤트 스키마
export const SSEStatusPayloadSchema = z.object({
  stage: z.string().default("retrieving"),
  message: z.string().default("관련 공시를 찾고 있습니다."),
  thread_id: z.string().optional(),
  trace_id: z.string().optional(),
  profile: RagProfileSchema.optional(),
});

export const SSESourcesPayloadSchema = z.object({
  sources: z.array(SourceCitationSchema).default([]),
});

export const SSEDeltaPayloadSchema = z.object({
  delta: z.string(),
});

export const SSECancelledPayloadSchema = z.object({
  run_id: z.string().optional(),
  thread_id: z.string().optional(),
  trace_id: z.string().nullable().optional(),
  status: z.literal("cancelled").default("cancelled"),
  answer: z.string().default(""),
  sources: z.array(SourceCitationSchema).default([]),
});
export type SSECancelledPayload = z.infer<typeof SSECancelledPayloadSchema>;

export type ChatStreamEvent =
  | { event: "status"; data: z.infer<typeof SSEStatusPayloadSchema> }
  | { event: "sources"; data: z.infer<typeof SSESourcesPayloadSchema> }
  | { event: "thinking_delta"; data: z.infer<typeof SSEDeltaPayloadSchema> }
  | { event: "delta"; data: z.infer<typeof SSEDeltaPayloadSchema> }
  | { event: "diagnostics"; data: ChatDiagnostics }
  | { event: "cancelled"; data: SSECancelledPayload }
  | { event: "done"; data: ChatResponse }
  | { event: "error"; data: ChatResponse };

export class RagApiError extends Error {
  readonly status: number;
  readonly isRateLimit: boolean;
  readonly detail?: string;

  constructor(message: string, status: number, detail?: string) {
    super(message);
    this.name = "RagApiError";
    this.status = status;
    this.isRateLimit = status === 429;
    this.detail = detail;
  }
}

export interface ChatStreamRequest {
  question: string;
  thread_id?: string;
  retry_turn_id?: string;
  profile?: RagProfile;
  thinking_mode?: ThinkingMode;
  include_diagnostics: boolean;
  include_thinking: boolean;
}

export interface StreamChatParams {
  question: string;
  threadId?: string | null;
  retryTurnId?: string | null;
  profile?: RagProfile;
  thinkingMode?: ThinkingMode;
  includeDiagnostics?: boolean;
  includeThinking?: boolean;
  debugPin?: string;
  signal?: AbortSignal;
  onEvent: (event: ChatStreamEvent) => void;
}

/** 채팅 스트리밍 API 요청 본문(ChatStreamRequest)을 직렬화한다. */
export function buildChatStreamRequest({
  question,
  threadId,
  retryTurnId,
  profile,
  thinkingMode,
  includeDiagnostics = false,
  includeThinking = false,
}: Omit<StreamChatParams, "debugPin" | "signal" | "onEvent">): ChatStreamRequest {
  const payload: ChatStreamRequest = {
    question,
    include_diagnostics: includeDiagnostics,
    include_thinking: includeThinking,
  };
  const trimmedThreadId = threadId?.trim();
  if (trimmedThreadId) payload.thread_id = trimmedThreadId;
  const trimmedRetryTurnId = retryTurnId?.trim();
  if (trimmedRetryTurnId) payload.retry_turn_id = trimmedRetryTurnId;
  if (profile) payload.profile = profile;
  if (thinkingMode) payload.thinking_mode = thinkingMode;
  return payload;
}

/** 단일 SSE 프레임(빈 줄로 구분된 블록)을 이벤트명과 원시 데이터 문자열로 파싱한다. */
export function parseSseFrame(frame: string): { event: string; data: string } | null {
  const parsed = parseResumableSseFrame(frame);
  if (!parsed || parsed.data.length === 0) return null;
  return { event: parsed.event, data: parsed.data };
}

/** 파싱된 SSE 프레임을 Zod 스키마로 검증해 타입 안전한 ChatStreamEvent로 변환한다. */
export function decodeSseEvent(eventName: string, rawData: string): ChatStreamEvent | null {
  let parsedJson: unknown;
  try {
    parsedJson = JSON.parse(rawData);
  } catch {
    return null;
  }

  switch (eventName) {
    case "status": {
      const res = SSEStatusPayloadSchema.safeParse(parsedJson);
      return res.success ? { event: "status", data: res.data } : null;
    }
    case "sources": {
      const res = SSESourcesPayloadSchema.safeParse(parsedJson);
      return res.success ? { event: "sources", data: res.data } : null;
    }
    case "thinking_delta": {
      const res = SSEDeltaPayloadSchema.safeParse(parsedJson);
      return res.success ? { event: "thinking_delta", data: res.data } : null;
    }
    case "delta": {
      const res = SSEDeltaPayloadSchema.safeParse(parsedJson);
      return res.success ? { event: "delta", data: res.data } : null;
    }
    case "diagnostics": {
      const res = ChatDiagnosticsSchema.safeParse(parsedJson);
      return res.success ? { event: "diagnostics", data: res.data } : null;
    }
    case "cancelled": {
      const res = SSECancelledPayloadSchema.safeParse(parsedJson);
      return res.success ? { event: "cancelled", data: res.data } : null;
    }
    case "done": {
      const res = ChatResponseSchema.safeParse(parsedJson);
      return res.success ? { event: "done", data: res.data } : null;
    }
    case "error": {
      const res = ChatResponseSchema.safeParse(parsedJson);
      return res.success ? { event: "error", data: res.data } : null;
    }
    default:
      return null;
  }
}

async function extractErrorDetail(res: Response): Promise<string | undefined> {
  try {
    const body = (await res.json()) as { detail?: unknown; message?: unknown };
    if (typeof body.detail === "string" && body.detail.trim()) return body.detail;
    if (typeof body.message === "string" && body.message.trim()) return body.message;
  } catch {
    // 본문이 JSON이 아닐 수 있으므로 무시한다.
  }
  return undefined;
}

const TECHNICAL_LEAK_RE =
  /(?:HTTP\s+\d{3}|튜터\s*모델|엔드포인트|Traceback|Exception|Error:|\/opt\/|\/home\/|\/tmp\/)/i;

const DEFAULT_SERVER_RETRY_MESSAGE =
  "일시적인 서버 오류로 답변을 생성하지 못했습니다. 잠시 후 아래 '다시 답변' 버튼을 눌러 다시 시도해 주세요.";

/** HTTP 상태 코드를 사용자 친화적 한국어 오류로 변환하며 5xx·검증 오류의 내부 detail은 차단한다. */
export function buildFriendlyHttpError(status: number, detail?: string): RagApiError {
  if (status === 400 || status === 422) {
    return new RagApiError(
      "요청 내용을 확인해 주세요. 질문 길이와 입력 형식을 확인한 뒤 다시 시도해 주세요.",
      status,
      detail,
    );
  }
  if (status === 403) {
    return new RagApiError(
      "점검 모드 비밀번호 확인이 필요합니다.",
      403,
      detail,
    );
  }
  if (status === 404) {
    return new RagApiError(
      detail || "요청한 정보를 찾을 수 없습니다.",
      404,
      detail,
    );
  }
  if (status === 429) {
    return new RagApiError(
      detail || "잠시 요청이 몰려 응답을 제한하고 있습니다. 잠시 후 다시 질문해 주세요.",
      429,
      detail,
    );
  }
  if (status === 503) {
    const safe503 =
      detail && !TECHNICAL_LEAK_RE.test(detail)
        ? detail
        : "공시 검색 준비가 아직 완료되지 않았습니다. 잠시 후 다시 시도해 주세요.";
    return new RagApiError(safe503, 503, detail);
  }
  if (status >= 500) {
    return new RagApiError(
      "일시적인 서버 오류가 발생했습니다. 잠시 후 다시 시도해 주세요.",
      status,
      detail,
    );
  }
  const safeDetail = detail && !TECHNICAL_LEAK_RE.test(detail) ? detail : undefined;
  return new RagApiError(
    safeDetail || "요청을 처리하는 중 일시적인 오류가 발생했습니다. 다시 시도해 주세요.",
    status,
    detail,
  );
}

/** SSE error 이벤트의 error_code·원문 문구를 최종 사용자용 안전 한국어 안내로 정규화한다. */
export function formatUserFacingStreamError(
  errorCode?: string | null,
  rawMessage?: string | null,
): string {
  const code = (errorCode || "").trim().toLowerCase();
  if (code === "timeout") {
    return "답변 생성 시간이 초과되었습니다. 잠시 후 아래 '다시 답변' 버튼을 눌러 다시 시도해 주세요.";
  }
  if (code === "connection_error" || code === "api_error") {
    return "답변 서버와 일시적으로 연결할 수 없습니다. 잠시 후 아래 '다시 답변' 버튼을 눌러 다시 시도해 주세요.";
  }
  if (code === "context_overflow") {
    return "참고할 공시 내용이 너무 길어 답변을 생성하지 못했습니다. 질문을 더 구체적으로 나누어 다시 질문해 주세요.";
  }
  if (code === "http_429") {
    return "현재 요청이 몰려 답변 생성이 지연되고 있습니다. 잠시 후 다시 시도해 주세요.";
  }
  if (code === "empty_response") {
    return "답변을 생성하지 못했습니다. 잠시 후 아래 '다시 답변' 버튼을 눌러 다시 시도해 주세요.";
  }
  if (code === "internal_error" || code === "model_call_failed" || /^http_\d+$/.test(code)) {
    return DEFAULT_SERVER_RETRY_MESSAGE;
  }

  const trimmed = rawMessage?.trim();
  if (trimmed && !TECHNICAL_LEAK_RE.test(trimmed)) {
    return trimmed;
  }
  return DEFAULT_SERVER_RETRY_MESSAGE;
}

/** POST /api/v1/chat/stream SSE 스트림을 구독하고 Zod 검증된 이벤트를 전달한다. */
export async function streamChat({
  question,
  threadId,
  retryTurnId,
  profile,
  thinkingMode,
  includeDiagnostics = false,
  includeThinking = false,
  debugPin,
  signal,
  onEvent,
}: StreamChatParams): Promise<ChatResponse | null> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    Accept: "text/event-stream",
  };
  if (debugPin) {
    headers["X-Debug-Pin"] = debugPin;
  }

  const payload = buildChatStreamRequest({
    question,
    threadId,
    retryTurnId,
    profile,
    thinkingMode,
    includeDiagnostics,
    includeThinking,
  });

  const res = await fetch("/api/v1/chat/stream", {
    method: "POST",
    credentials: "same-origin",
    headers,
    body: JSON.stringify(payload),
    signal,
  });

  if (!res.ok) {
    const detail = await extractErrorDetail(res);
    throw buildFriendlyHttpError(res.status, detail);
  }

  if (!res.body) {
    throw new RagApiError("응답 스트림을 읽을 수 없습니다. 다시 시도해 주세요.", 500);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let finalResponse: ChatResponse | null = null;

  const flushFrames = (isFinal: boolean) => {
    const normalized = buffer.replace(/\r\n/g, "\n");
    const parts = normalized.split("\n\n");
    buffer = isFinal ? "" : (parts.pop() ?? "");

    for (const part of parts) {
      if (!part.trim()) continue;
      const frame = parseSseFrame(part);
      if (!frame) continue;
      const decoded = decodeSseEvent(frame.event, frame.data);
      if (!decoded) continue;
      if (decoded.event === "done" || decoded.event === "error") {
        finalResponse = decoded.data;
      }
      onEvent(decoded);
    }
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) {
        buffer += decoder.decode();
        flushFrames(true);
        break;
      }
      buffer += decoder.decode(value, { stream: true });
      flushFrames(false);
    }
  } finally {
    reader.releaseLock();
  }

  return finalResponse;
}

export interface StartChatRunParams
  extends Omit<StreamChatParams, "onEvent"> {
  fetchImpl?: typeof fetch;
}

/** POST /api/v1/chat/runs 백그라운드 실행을 시작하고 서버 발급 thread_id·turn_id·run_id를 받는다. */
export async function startChatRun({
  question,
  threadId,
  retryTurnId,
  profile,
  thinkingMode,
  includeDiagnostics = false,
  includeThinking = false,
  debugPin,
  signal,
  fetchImpl,
}: StartChatRunParams): Promise<ChatRunCreateResponse> {
  const fetchFn = fetchImpl ?? fetch;
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    Accept: "application/json",
  };
  if (debugPin) {
    headers["X-Debug-Pin"] = debugPin;
  }

  const payload = buildChatStreamRequest({
    question,
    threadId,
    retryTurnId,
    profile,
    thinkingMode,
    includeDiagnostics,
    includeThinking,
  });

  const res = await fetchFn("/api/v1/chat/runs", {
    method: "POST",
    credentials: "same-origin",
    headers,
    body: JSON.stringify(payload),
    signal,
  });

  if (!res.ok) {
    const detail = await extractErrorDetail(res);
    throw buildFriendlyHttpError(res.status, detail);
  }

  const data: unknown = await res.json();
  return ChatRunCreateResponseSchema.parse(data);
}

export interface SubscribeChatRunParams {
  runId: string;
  runToken?: string;
  afterSeq?: number;
  signal?: AbortSignal;
  maxReconnectAttempts?: number;
  baseRetryDelayMs?: number;
  fetchImpl?: typeof fetch;
  onEvent: (event: ChatStreamEvent, seq: number | null) => void;
  onReconnecting?: (attempt: number, maxAttempts: number, lastSeq: number) => void;
  onReconnected?: (attempt: number, lastSeq: number) => void;
}

export interface SubscribeChatRunResult {
  lastSeq: number;
  terminated: boolean;
  terminalEvent: string | null;
  finalResponse: ChatResponse | null;
}

/** GET /api/v1/chat/runs/{run_id}/stream 재개 가능한 SSE 스트림을 구독하고 Zod 검증 이벤트를 전달한다. */
export async function subscribeChatRun({
  runId,
  runToken,
  afterSeq = 0,
  signal,
  maxReconnectAttempts,
  baseRetryDelayMs,
  fetchImpl,
  onEvent,
  onReconnecting,
  onReconnected,
}: SubscribeChatRunParams): Promise<SubscribeChatRunResult> {
  let finalResponse: ChatResponse | null = null;

  const result = await subscribeRagRun({
    runsEndpoint: "/api/v1/chat/runs",
    runId,
    runToken,
    afterSeq,
    signal,
    maxReconnectAttempts,
    baseRetryDelayMs,
    terminalEvents: ["done", "error", "cancelled"],
    fetchImpl,
    onFrame: (frame, seq) => {
      const decoded = decodeSseEvent(frame.event, frame.data);
      if (!decoded) return;
      if (decoded.event === "done" || decoded.event === "error") {
        finalResponse = decoded.data;
      }
      onEvent(decoded, seq);
    },
    onReconnecting,
    onReconnected,
  });

  return {
    ...result,
    finalResponse,
  };
}

/** 구독이 종료 이벤트 없이 반환됐을 때 언마운트·StrictMode abort가 아닌 실제 비정상 종료인지 판정한다. */
export function shouldFinalizeUnterminatedStream(
  result: { terminated: boolean },
  signal?: AbortSignal,
): boolean {
  if (signal?.aborted) return false;
  return !result.terminated;
}

export interface CancelChatRunParams {
  runId: string;
  runToken?: string;
  signal?: AbortSignal;
  fetchImpl?: typeof fetch;
}

/** POST /api/v1/chat/runs/{run_id}/cancel 실행 중인 백그라운드 Run을 명시적으로 중단한다. */
export async function cancelChatRun({
  runId,
  runToken,
  signal,
  fetchImpl,
}: CancelChatRunParams): Promise<ChatRunCancelResponse> {
  const fetchFn = fetchImpl ?? fetch;
  const headers: Record<string, string> = {
    Accept: "application/json",
  };
  if (runToken) {
    headers["X-Run-Token"] = runToken;
  }
  const res = await fetchFn(
    `/api/v1/chat/runs/${encodeURIComponent(runId)}/cancel`,
    {
      method: "POST",
      credentials: "same-origin",
      headers,
      signal,
    },
  );
  if (!res.ok) {
    const detail = await extractErrorDetail(res);
    throw buildFriendlyHttpError(res.status, detail);
  }
  const data: unknown = await res.json();
  return ChatRunCancelResponseSchema.parse(data);
}

/** 백엔드 ChatStatus를 UI RagAnswerStatus와 한국어 상태 라벨로 변환한다. */
export function mapChatStatusToRagStatus(
  status: ChatStatus,
): { status: RagAnswerStatus; label: string } {
  switch (status) {
    case "sufficient":
      return { status: "answered", label: "근거 충족" };
    case "general":
      return { status: "general", label: "안내" };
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

/** 서버 ThreadTurnRecord를 UI RagChatTurn으로 변환한다(runToken·진단 비포함). */
export function mapThreadTurnToRagChatTurn(record: ThreadTurnRecord): RagChatTurn {
  const citations = mapSourcesToCitations(record.sources);
  const feedbackGiven =
    record.feedback_rating === "up"
      ? "helpful"
      : record.feedback_rating === "down"
        ? "needs_improvement"
        : undefined;

  let status: RagAnswerStatus;
  let statusLabel: string;
  let progressText: string | undefined;
  let errorMessage: string | undefined;

  if (record.running) {
    status = "answered";
    statusLabel = "답변 생성 중";
    progressText = "이전 답변을 이어서 불러오고 있습니다…";
  } else if (record.cancelled) {
    status = record.answer ? "answered" : "error";
    statusLabel = "응답 중단";
    errorMessage =
      record.error_message ||
      (record.answer
        ? "응답 생성을 중단했습니다. 이어서 질문하거나 다시 시도할 수 있습니다."
        : "응답 생성을 중단했습니다.");
  } else {
    const mapped = mapChatStatusToRagStatus(record.status);
    status = mapped.status;
    statusLabel = mapped.label;
    errorMessage = record.error_message
      ? formatUserFacingStreamError(record.error_code, record.error_message)
      : undefined;
  }

  return {
    id: record.turn_id || `turn-${record.turn_index}`,
    question: record.question,
    answer: record.answer,
    status,
    statusLabel,
    running: record.running,
    reconnecting: false,
    cancelled: record.cancelled,
    progressText,
    citations,
    escalation: null,
    queryNotice: mapQueryNoticeToRagQueryNotice(record.query_notice),
    clarificationOptions: mapClarificationOptionsToRagOptions(record.clarification_options),
    runId: record.run_id ?? undefined,
    traceId: record.trace_id || undefined,
    profile: record.profile,
    modelVersion: record.model_version ?? undefined,
    latencyMs: record.latency_ms ?? undefined,
    errorCode: record.error_code ?? undefined,
    errorMessage,
    feedbackGiven,
    createdAt: record.created_at,
  };
}

/** GET /api/v1/threads 현재 익명 세션이 소유한 스레드 경량 목록을 조회한다. */
export async function fetchThreads(options?: {
  signal?: AbortSignal;
  fetchImpl?: typeof fetch;
}): Promise<ThreadSummaryRecord[]> {
  const fetchFn = options?.fetchImpl ?? fetch;
  const res = await fetchFn("/api/v1/threads", {
    method: "GET",
    credentials: "same-origin",
    headers: { Accept: "application/json" },
    signal: options?.signal,
  });
  if (!res.ok) {
    const detail = await extractErrorDetail(res);
    throw buildFriendlyHttpError(res.status, detail);
  }
  const data: unknown = await res.json();
  return ThreadListResponseSchema.parse(data).threads;
}

/** GET /api/v1/threads/{thread_id} SQLite 영속 스레드 턴을 조회한다(404 시 null 반환). */
export async function fetchThread(
  threadId: string,
  options?: { signal?: AbortSignal; fetchImpl?: typeof fetch },
): Promise<ThreadResponse | null> {
  const fetchFn = options?.fetchImpl ?? fetch;
  const res = await fetchFn(`/api/v1/threads/${encodeURIComponent(threadId)}`, {
    method: "GET",
    credentials: "same-origin",
    headers: { Accept: "application/json" },
    signal: options?.signal,
  });
  if (res.status === 404) {
    return null;
  }
  if (!res.ok) {
    const detail = await extractErrorDetail(res);
    throw buildFriendlyHttpError(res.status, detail);
  }
  const data: unknown = await res.json();
  return ThreadResponseSchema.parse(data);
}

/** GET /api/v1/threads/{thread_id}/diagnostics 점검 모드용 저장 진단 맵을 조회한다(404 시 null 반환). */
export async function fetchThreadDiagnostics(
  threadId: string,
  options?: { debugPin?: string; signal?: AbortSignal; fetchImpl?: typeof fetch },
): Promise<ThreadDiagnosticsResponse | null> {
  const fetchFn = options?.fetchImpl ?? fetch;
  const headers: Record<string, string> = { Accept: "application/json" };
  if (options?.debugPin) {
    headers["X-Debug-Pin"] = options.debugPin;
  }
  const res = await fetchFn(
    `/api/v1/threads/${encodeURIComponent(threadId)}/diagnostics`,
    {
      method: "GET",
      credentials: "same-origin",
      headers,
      signal: options?.signal,
    },
  );
  if (res.status === 404) {
    return null;
  }
  if (!res.ok) {
    const detail = await extractErrorDetail(res);
    throw buildFriendlyHttpError(res.status, detail);
  }
  const data: unknown = await res.json();
  return ThreadDiagnosticsResponseSchema.parse(data);
}

export interface MergeThreadDiagnosticsResult {
  turns: RagChatTurn[];
  updatedCount: number;
  hydratedTraceIds: string[];
  missingTraceIds: string[];
}

/** 서버에서 조회한 trace_id별 진단 정보를 완료된 미충족 턴 목록에 순수 병합한다. */
export function mergeThreadDiagnosticsIntoTurns(
  turns: RagChatTurn[],
  diagnosticsByTrace: Record<string, ChatDiagnostics>,
): MergeThreadDiagnosticsResult {
  let updatedCount = 0;
  const hydratedTraceIds: string[] = [];
  const missingTraceIds: string[] = [];

  const nextTurns = turns.map((turn) => {
    if (turn.running || turn.diagnostics || !turn.traceId) {
      return turn;
    }
    const diag = diagnosticsByTrace[turn.traceId];
    if (!diag) {
      missingTraceIds.push(turn.traceId);
      return turn;
    }
    updatedCount += 1;
    hydratedTraceIds.push(turn.traceId);
    const totalMs = diag.latency_breakdown?.total_ms;
    return {
      ...turn,
      diagnostics: diag as unknown as Record<string, unknown>,
      thinking: turn.thinking || diag.thinking_text || undefined,
      langfuseTraceUrl: turn.langfuseTraceUrl ?? diag.langfuse_trace_url ?? undefined,
      modelVersion: turn.modelVersion ?? diag.model_version ?? undefined,
      latencyMs:
        turn.latencyMs ?? (typeof totalMs === "number" && totalMs > 0 ? totalMs : undefined),
      profile: turn.profile ?? diag.profile,
    };
  });

  return {
    turns: nextTurns,
    updatedCount,
    hydratedTraceIds,
    missingTraceIds,
  };
}

/** 만료된 스트림 복구 시 SQLite 스레드 턴에서 traceId 또는 동일 질문의 최신 완료 턴을 매칭한다. */
export function findRecoveredThreadTurn(
  thread: ThreadResponse | null,
  target: { question: string; traceId?: string | null },
): ThreadTurnRecord | null {
  if (!thread || thread.turns.length === 0) return null;

  const trimmedTrace = target.traceId?.trim();
  if (trimmedTrace) {
    const byTrace = thread.turns.find((rec) => rec.trace_id === trimmedTrace);
    if (byTrace) return byTrace;
  }

  const normalizedQuestion = target.question.trim();
  if (!normalizedQuestion) return null;

  for (let i = thread.turns.length - 1; i >= 0; i -= 1) {
    const rec = thread.turns[i];
    if (rec && rec.question.trim() === normalizedQuestion) {
      return rec;
    }
  }
  return null;
}

/** GET /api/v1/docs/{document_id} 온디맨드 공시 원문을 조회한다. */
export async function fetchDocument(
  documentId: string,
  signal?: AbortSignal,
): Promise<DocumentResponse> {
  const res = await fetch(`/api/v1/docs/${encodeURIComponent(documentId)}`, {
    method: "GET",
    credentials: "same-origin",
    headers: { Accept: "application/json" },
    signal,
  });
  if (!res.ok) {
    const detail = await extractErrorDetail(res);
    if (res.status === 404) {
      throw new RagApiError("해당 공시 원문을 찾을 수 없습니다.", 404, detail);
    }
    throw buildFriendlyHttpError(res.status, detail);
  }
  const data: unknown = await res.json();
  return DocumentResponseSchema.parse(data);
}

/** POST /api/v1/feedback 사용자 평가를 전송한다. */
export async function sendFeedback(params: {
  traceId: string;
  threadId?: string | null;
  rating: FeedbackRating;
  comment?: string;
}): Promise<FeedbackResponse> {
  const res = await fetch("/api/v1/feedback", {
    method: "POST",
    credentials: "same-origin",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/json",
    },
    body: JSON.stringify({
      trace_id: params.traceId,
      thread_id: params.threadId ?? null,
      rating: params.rating,
      comment: params.comment ?? null,
    }),
  });
  if (!res.ok) {
    const detail = await extractErrorDetail(res);
    throw buildFriendlyHttpError(res.status, detail);
  }
  const data: unknown = await res.json();
  return FeedbackResponseSchema.parse(data);
}

/** DELETE /api/v1/threads/{thread_id} 서버에 저장된 대화 맥락을 삭제한다. */
export async function deleteThread(
  threadId: string,
  options?: { signal?: AbortSignal; fetchImpl?: typeof fetch },
): Promise<ThreadDeleteResponse> {
  const fetchFn = options?.fetchImpl ?? fetch;
  const res = await fetchFn(`/api/v1/threads/${encodeURIComponent(threadId)}`, {
    method: "DELETE",
    credentials: "same-origin",
    headers: { Accept: "application/json" },
    signal: options?.signal,
  });
  if (!res.ok) {
    const detail = await extractErrorDetail(res);
    throw buildFriendlyHttpError(res.status, detail);
  }
  const data: unknown = await res.json();
  return ThreadDeleteResponseSchema.parse(data);
}

/** POST /api/v1/debug/verify 점검 모드 비밀번호를 검증한다. */
export async function verifyDebugPin(pin: string): Promise<DebugPinVerifyResponse> {
  const res = await fetch("/api/v1/debug/verify", {
    method: "POST",
    credentials: "same-origin",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/json",
    },
    body: JSON.stringify({ pin }),
  });
  if (res.status === 403) {
    try {
      const data: unknown = await res.json();
      const parsed = DebugPinVerifyResponseSchema.safeParse(data);
      if (parsed.success) return parsed.data;
    } catch {
      // JSON 파싱 실패 시 아래 공통 오류 처리로 넘긴다.
    }
    throw buildFriendlyHttpError(403);
  }
  if (!res.ok) {
    const detail = await extractErrorDetail(res);
    throw buildFriendlyHttpError(res.status, detail);
  }
  const data: unknown = await res.json();
  return DebugPinVerifyResponseSchema.parse(data);
}

export interface StreamAccumulatorState {
  answer: string;
  thinking: string;
  sources: SourceCitation[];
  queryNotice: QueryNotice | null;
  clarificationOptions: ClarificationOption[];
  diagnostics: ChatDiagnostics | null;
  langfuseTraceUrl: string | null;
  traceId: string | null;
  profile: RagProfile | null;
  status: ChatStatus | null;
}

/** 스트리밍 턴의 누적 상태를 초기화한다. */
export function createInitialStreamState(): StreamAccumulatorState {
  return {
    answer: "",
    thinking: "",
    sources: [],
    queryNotice: null,
    clarificationOptions: [],
    diagnostics: null,
    langfuseTraceUrl: null,
    traceId: null,
    profile: null,
    status: null,
  };
}

/** SSE 이벤트를 순수하게 누적하며 thinking_delta와 delta를 엄격히 분리한다. */
export function applyStreamEvent(
  state: StreamAccumulatorState,
  event: ChatStreamEvent,
): StreamAccumulatorState {
  switch (event.event) {
    case "status":
      return {
        ...state,
        traceId: event.data.trace_id ?? state.traceId,
        profile: event.data.profile ?? state.profile,
      };
    case "sources":
      return {
        ...state,
        sources: event.data.sources,
      };
    case "thinking_delta":
      return {
        ...state,
        thinking: state.thinking + event.data.delta,
      };
    case "delta":
      return {
        ...state,
        answer: state.answer + event.data.delta,
      };
    case "diagnostics":
      return {
        ...state,
        diagnostics: event.data,
        langfuseTraceUrl: event.data.langfuse_trace_url ?? state.langfuseTraceUrl,
        traceId: event.data.trace_id ?? state.traceId,
      };
    case "cancelled":
      return {
        ...state,
        answer: event.data.answer || state.answer,
        sources: event.data.sources.length > 0 ? event.data.sources : state.sources,
        traceId: event.data.trace_id || state.traceId,
      };
    case "done":
      return {
        ...state,
        answer: event.data.answer || state.answer,
        thinking: event.data.thinking ?? state.thinking,
        sources: event.data.sources,
        queryNotice: event.data.query_notice ?? null,
        clarificationOptions: event.data.clarification_options ?? [],
        diagnostics: event.data.diagnostics ?? state.diagnostics,
        langfuseTraceUrl: event.data.langfuse_trace_url ?? state.langfuseTraceUrl,
        traceId: event.data.trace_id || state.traceId,
        profile: event.data.profile ?? state.profile,
        status: event.data.status,
      };
    case "error":
      return {
        ...state,
        answer: event.data.answer || state.answer,
        thinking: event.data.thinking ?? state.thinking,
        sources: event.data.sources.length > 0 ? event.data.sources : state.sources,
        queryNotice: event.data.query_notice ?? null,
        clarificationOptions: event.data.clarification_options ?? [],
        diagnostics: event.data.diagnostics ?? state.diagnostics,
        langfuseTraceUrl: event.data.langfuse_trace_url ?? state.langfuseTraceUrl,
        traceId: event.data.trace_id || state.traceId,
        profile: event.data.profile ?? state.profile,
        status: event.data.status,
      };
  }
}

/** 준비 완료 전 /api/health/ready 자동 재조회 간격(밀리초). */
export const HEALTH_POLL_INTERVAL_MS = 2_500;

export type ServiceReadinessPhase = "checking" | "initializing" | "reconnecting" | "ready";

export interface ServiceReadinessState {
  phase: ServiceReadinessPhase;
  canSubmit: boolean;
  bannerText: string | null;
  blockedSubmitMessage: string | null;
}

/** /api/health/ready 응답·오류 상태를 바탕으로 서비스 준비 상태와 안내 문구를 계산한다. */
export function deriveServiceReadiness(params: {
  data?: HealthResponse;
  isError?: boolean;
}): ServiceReadinessState {
  const { data, isError = false } = params;
  if (isError) {
    return {
      phase: "reconnecting",
      canSubmit: false,
      bannerText: "백엔드 API 서버에 연결하고 있습니다. 잠시만 기다려 주세요.",
      blockedSubmitMessage: "백엔드 API 서버에 연결하는 중입니다. 잠시 후 다시 시도해 주세요.",
    };
  }
  if (data?.ready) {
    return {
      phase: "ready",
      canSubmit: true,
      bannerText: null,
      blockedSubmitMessage: null,
    };
  }
  if (data && !data.ready) {
    const reason = data.reason?.trim();
    return {
      phase: "initializing",
      canSubmit: false,
      bannerText:
        reason ||
        "공시 코퍼스·검색 인덱스를 초기화하고 있습니다. 준비가 완료되면 자동으로 질문할 수 있습니다.",
      blockedSubmitMessage:
        reason || "공시 검색 인덱스를 초기화하고 있습니다. 잠시 후 다시 시도해 주세요.",
    };
  }
  return {
    phase: "checking",
    canSubmit: true,
    bannerText: null,
    blockedSubmitMessage: null,
  };
}

/** 준비 완료 전(503 not_ready 또는 연결 실패)에만 주기적으로 /api/health/ready를 재조회한다. */
export function getHealthRefetchInterval(
  data: HealthResponse | undefined,
  status: "pending" | "error" | "success",
): number | false {
  if (status === "error") return HEALTH_POLL_INTERVAL_MS;
  if (data?.ready) return false;
  if (data && !data.ready) return HEALTH_POLL_INTERVAL_MS;
  return false;
}

/** GET /api/health/ready 서비스 준비 상태를 조회한다. */
export async function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const res = await fetch("/api/health/ready", {
    method: "GET",
    credentials: "same-origin",
    headers: { Accept: "application/json" },
    signal,
  });
  let data: unknown;
  try {
    data = await res.json();
  } catch {
    throw buildFriendlyHttpError(res.status);
  }
  return HealthResponseSchema.parse(data);
}

export const DEFAULT_FINDART_DOCS_ENDPOINT = "/api/v1/docs";
export const FINDART_DEBUG_PIN_HEADER = "X-Debug-Pin";

export interface FindartDocApiOptions {
  endpoint?: string;
  debugPin?: string | null;
  authHeaderName?: string;
  signal?: AbortSignal;
  fetchImpl?: typeof fetch;
}

export interface ListFindartDocsQuery {
  company?: string | null;
  docType?: string | null;
  q?: string | null;
  status?: RagDocStatus | "all" | null;
  offset?: number;
  limit?: number;
}

export interface FindartDocPageResult {
  items: RagDocumentListItem[];
  total: number;
  offset: number;
  limit: number;
  companies: string[];
  docTypes: string[];
  indexMeta: RagIndexMeta;
  rawIndexMeta: DocumentIndexMeta;
  writeEnabled: boolean;
  authRequired: boolean;
}

export interface CreateFindartDocInput {
  documentId?: string | null;
  company: string;
  docType: string;
  title: string;
  text: string;
  status?: RagDocStatus;
}

export interface UpdateFindartDocInput {
  company?: string | null;
  docType?: string | null;
  title?: string | null;
  text?: string | null;
  status?: RagDocStatus | null;
}

export interface FindartDocMutationResult extends RagDocMutationResult {
  rawIndexMeta: DocumentIndexMeta;
}

export interface FindartDocParseResult {
  filename: string;
  format: "md" | "txt" | "pdf";
  title: string;
  markdown: string;
  charCount: number;
  lineCount: number;
  pageCount: number | null;
  byteSize: number;
}

function normalizeFindartDocsEndpoint(endpoint?: string): string {
  const trimmed = endpoint?.trim();
  if (!trimmed) return DEFAULT_FINDART_DOCS_ENDPOINT;
  return trimmed.replace(/\/+$/, "") || DEFAULT_FINDART_DOCS_ENDPOINT;
}

function buildFindartDocHeaders(
  options: FindartDocApiOptions,
  extra?: Record<string, string>,
): Record<string, string> {
  const headers: Record<string, string> = {
    Accept: "application/json",
    ...extra,
  };
  const pin = options.debugPin?.trim();
  if (pin) {
    const headerName = options.authHeaderName?.trim() || FINDART_DEBUG_PIN_HEADER;
    headers[headerName] = pin;
  }
  return headers;
}

function mapDocHttpErrorCode(status: number): RagDocClientErrorCode {
  if (status === 401) return "unauthorized";
  if (status === 403) return "forbidden";
  if (status === 404) return "not_found";
  if (status === 409) return "conflict";
  if (status === 413) return "payload_too_large";
  if (status === 415) return "unsupported_media_type";
  if (status === 400 || status === 422) return "validation";
  return "http";
}

async function toFindartDocError(res: Response): Promise<RagDocClientError> {
  const detail = await extractErrorDetail(res);
  const code = mapDocHttpErrorCode(res.status);
  if (code === "forbidden" || code === "unauthorized") {
    return new RagDocClientError(
      "점검 모드 비밀번호 확인이 필요합니다. 비밀번호를 다시 입력해 주세요.",
      code,
      res.status,
    );
  }
  if (code === "payload_too_large") {
    return new RagDocClientError(
      detail || "업로드 파일 용량이 허용 한도를 초과했습니다.",
      code,
      res.status,
    );
  }
  if (code === "unsupported_media_type") {
    return new RagDocClientError(
      detail || "지원하지 않는 파일 형식입니다. (.md, .txt, .pdf만 지원)",
      code,
      res.status,
    );
  }
  if (code === "not_found") {
    return new RagDocClientError(detail || "요청한 공시 문서를 찾을 수 없습니다.", code, res.status);
  }
  if (code === "conflict") {
    return new RagDocClientError(detail || "같은 식별자의 공시 문서가 이미 존재합니다.", code, res.status);
  }
  if (code === "validation") {
    return new RagDocClientError(detail || "입력 내용을 다시 확인해 주세요.", code, res.status);
  }
  return new RagDocClientError(
    detail && !TECHNICAL_LEAK_RE.test(detail)
      ? detail
      : `공시 문서 요청을 처리하지 못했습니다 (${res.status}).`,
    code,
    res.status,
  );
}

function formatDocDateLabel(raw: string | null | undefined): string {
  if (!raw) return "기본 수록";
  return raw.length >= 10 ? raw.slice(0, 10) : raw;
}

/** 백엔드 DocumentIndexMeta를 RagDocumentStudio용 RagIndexMeta로 변환한다. */
export function mapDocumentIndexMeta(meta: DocumentIndexMeta): RagIndexMeta {
  return {
    docCount: meta.total_docs,
    publishedDocs: meta.published_docs,
    publishedSections: 0,
    revisionCount: meta.custom_docs + meta.modified_base_docs,
    lastReindexMs: 0,
    lastEditedNote: meta.last_updated_at ?? null,
  };
}

/** 백엔드 DocumentCatalogItem을 RagDocumentListItem으로 변환한다. */
export function mapCatalogItemToRagDocItem(item: DocumentCatalogItem): RagDocumentListItem {
  return {
    id: item.document_id,
    title: item.title,
    category: item.doc_type,
    status: item.status,
    version: `v${item.version}`,
    updated: formatDocDateLabel(item.updated_at),
    summary: item.summary,
    sectionCount: item.section_count,
    sections: item.sections,
    isCustom: item.is_custom,
    isModified: item.is_modified,
    department: item.company,
    metadata: {
      company: item.company,
      doc_type: item.doc_type,
      line_count: item.line_count,
    },
  };
}

/** 백엔드 DocumentResponse를 RagDocumentStudio용 RagPortalDoc으로 변환한다. */
export function mapDocumentResponseToRagPortalDoc(doc: DocumentResponse): RagPortalDoc {
  return {
    id: doc.document_id,
    title: doc.title,
    department: doc.company,
    category: doc.doc_type,
    contact: "",
    menuPath: "",
    version: `v${doc.version}`,
    updated: formatDocDateLabel(doc.updated_at),
    status: doc.status,
    markdown: doc.text,
    sections: doc.outline.map((item, idx) => ({
      id: `${doc.document_id}-s${idx + 1}`,
      heading: item.title,
      body: `${item.start_line}~${item.end_line}행`,
    })),
    summary: doc.summary ?? "",
    sectionCount: doc.outline.length,
    isCustom: doc.is_custom,
    isModified: doc.is_modified,
    metadata: {
      company: doc.company,
      doc_type: doc.doc_type,
      line_count: doc.line_count,
    },
  };
}

function mapFindartMutationResult(parsed: DocumentMutationResponse): FindartDocMutationResult {
  const mappedDoc = parsed.document ? mapDocumentResponseToRagPortalDoc(parsed.document) : null;
  const suggestedQuestion = mappedDoc
    ? `${mappedDoc.department}의 '${mappedDoc.title}' 핵심 내용을 요약해 주세요.`
    : undefined;
  return {
    action: parsed.action,
    docId: parsed.document_id ?? mappedDoc?.id ?? null,
    document: mappedDoc,
    indexMeta: mapDocumentIndexMeta(parsed.index_meta),
    rawIndexMeta: parsed.index_meta,
    message: parsed.message ?? null,
    suggestedQuestion,
  };
}

/** GET /api/v1/docs 공개 공시 목록을 발행사·공시유형·키워드·상태·페이징으로 조회한다. */
export async function listFindartDocs(
  query: ListFindartDocsQuery = {},
  options: FindartDocApiOptions = {},
): Promise<FindartDocPageResult> {
  const fetchFn = options.fetchImpl ?? fetch;
  const base = normalizeFindartDocsEndpoint(options.endpoint);
  const params = new URLSearchParams();
  if (query.company?.trim() && query.company !== "전체") {
    params.set("company", query.company.trim());
  }
  if (query.docType?.trim() && query.docType !== "전체") {
    params.set("doc_type", query.docType.trim());
  }
  if (query.q?.trim()) {
    params.set("q", query.q.trim());
  }
  if (query.status) {
    params.set("status", query.status);
  }
  if (typeof query.offset === "number" && query.offset >= 0) {
    params.set("offset", String(Math.floor(query.offset)));
  }
  if (typeof query.limit === "number" && query.limit > 0) {
    params.set("limit", String(Math.floor(query.limit)));
  }
  const qs = params.toString();
  const url = `${base}${qs ? `?${qs}` : ""}`;

  const res = await fetchFn(url, {
    method: "GET",
    credentials: "same-origin",
    headers: buildFindartDocHeaders(options),
    signal: options.signal,
  });
  if (!res.ok) {
    throw await toFindartDocError(res);
  }

  let data: unknown;
  try {
    data = await res.json();
  } catch {
    throw new RagDocClientError("공시 목록 응답 형식이 올바르지 않습니다.", "invalid_response", res.status);
  }

  const parsed = DocumentCatalogResponseSchema.parse(data);
  return {
    items: parsed.items.map(mapCatalogItemToRagDocItem),
    total: parsed.total,
    offset: parsed.offset,
    limit: parsed.limit,
    companies: parsed.companies,
    docTypes: parsed.doc_types,
    indexMeta: mapDocumentIndexMeta(parsed.index_meta),
    rawIndexMeta: parsed.index_meta,
    writeEnabled: parsed.write_enabled,
    authRequired: parsed.auth_required,
  };
}

/** GET /api/v1/docs/{document_id} 공시 원문을 조회해 RagPortalDoc으로 반환한다(404 시 null). */
export async function fetchFindartDocDetail(
  documentId: string,
  options: FindartDocApiOptions = {},
): Promise<RagPortalDoc | null> {
  const trimmedId = documentId.trim();
  if (!trimmedId) return null;

  const fetchFn = options.fetchImpl ?? fetch;
  const url = `${normalizeFindartDocsEndpoint(options.endpoint)}/${encodeURIComponent(trimmedId)}`;
  const res = await fetchFn(url, {
    method: "GET",
    credentials: "same-origin",
    headers: buildFindartDocHeaders(options),
    signal: options.signal,
  });
  if (res.status === 404) {
    return null;
  }
  if (!res.ok) {
    throw await toFindartDocError(res);
  }

  let data: unknown;
  try {
    data = await res.json();
  } catch {
    throw new RagDocClientError("공시 원문 응답 형식이 올바르지 않습니다.", "invalid_response", res.status);
  }

  const parsed = DocumentResponseSchema.parse(data);
  return mapDocumentResponseToRagPortalDoc(parsed);
}

/** POST /api/v1/docs 신규 공시 문서를 등록한다(X-Debug-Pin 필요). */
export async function createFindartDoc(
  input: CreateFindartDocInput,
  options: FindartDocApiOptions = {},
): Promise<FindartDocMutationResult> {
  const fetchFn = options.fetchImpl ?? fetch;
  const url = normalizeFindartDocsEndpoint(options.endpoint);
  const res = await fetchFn(url, {
    method: "POST",
    credentials: "same-origin",
    headers: buildFindartDocHeaders(options, { "Content-Type": "application/json" }),
    body: JSON.stringify({
      document_id: input.documentId ?? undefined,
      company: input.company,
      doc_type: input.docType,
      title: input.title,
      text: input.text,
      status: input.status ?? "published",
    }),
    signal: options.signal,
  });
  if (!res.ok) {
    throw await toFindartDocError(res);
  }

  let data: unknown;
  try {
    data = await res.json();
  } catch {
    throw new RagDocClientError("공시 등록 응답 형식이 올바르지 않습니다.", "invalid_response", res.status);
  }

  return mapFindartMutationResult(DocumentMutationResponseSchema.parse(data));
}

/** PUT /api/v1/docs/{document_id} 기존 또는 신규 공시 문서를 수정한다(X-Debug-Pin 필요). */
export async function updateFindartDoc(
  documentId: string,
  input: UpdateFindartDocInput,
  options: FindartDocApiOptions = {},
): Promise<FindartDocMutationResult> {
  const trimmedId = documentId.trim();
  const fetchFn = options.fetchImpl ?? fetch;
  const url = `${normalizeFindartDocsEndpoint(options.endpoint)}/${encodeURIComponent(trimmedId)}`;
  const res = await fetchFn(url, {
    method: "PUT",
    credentials: "same-origin",
    headers: buildFindartDocHeaders(options, { "Content-Type": "application/json" }),
    body: JSON.stringify({
      company: input.company ?? undefined,
      doc_type: input.docType ?? undefined,
      title: input.title ?? undefined,
      text: input.text ?? undefined,
      status: input.status ?? undefined,
    }),
    signal: options.signal,
  });
  if (!res.ok) {
    throw await toFindartDocError(res);
  }

  let data: unknown;
  try {
    data = await res.json();
  } catch {
    throw new RagDocClientError("공시 수정 응답 형식이 올바르지 않습니다.", "invalid_response", res.status);
  }

  return mapFindartMutationResult(DocumentMutationResponseSchema.parse(data));
}

/** PATCH /api/v1/docs/{document_id}/status 공시 문서 게시/사용 중단 상태를 전환한다. */
export async function toggleFindartDocStatus(
  documentId: string,
  status: RagDocStatus,
  options: FindartDocApiOptions = {},
): Promise<FindartDocMutationResult> {
  const trimmedId = documentId.trim();
  const fetchFn = options.fetchImpl ?? fetch;
  const url = `${normalizeFindartDocsEndpoint(options.endpoint)}/${encodeURIComponent(trimmedId)}/status`;
  const res = await fetchFn(url, {
    method: "PATCH",
    credentials: "same-origin",
    headers: buildFindartDocHeaders(options, { "Content-Type": "application/json" }),
    body: JSON.stringify({ status }),
    signal: options.signal,
  });
  if (!res.ok) {
    throw await toFindartDocError(res);
  }

  let data: unknown;
  try {
    data = await res.json();
  } catch {
    throw new RagDocClientError("공시 상태 변경 응답 형식이 올바르지 않습니다.", "invalid_response", res.status);
  }

  return mapFindartMutationResult(DocumentMutationResponseSchema.parse(data));
}

/** DELETE /api/v1/docs/{document_id} 신규 공시는 삭제하고 기본 공시는 원본으로 복원한다. */
export async function deleteOrRestoreFindartDoc(
  documentId: string,
  options: FindartDocApiOptions = {},
): Promise<FindartDocMutationResult> {
  const trimmedId = documentId.trim();
  const fetchFn = options.fetchImpl ?? fetch;
  const url = `${normalizeFindartDocsEndpoint(options.endpoint)}/${encodeURIComponent(trimmedId)}`;
  const res = await fetchFn(url, {
    method: "DELETE",
    credentials: "same-origin",
    headers: buildFindartDocHeaders(options),
    signal: options.signal,
  });
  if (!res.ok) {
    throw await toFindartDocError(res);
  }

  let data: unknown;
  try {
    data = await res.json();
  } catch {
    throw new RagDocClientError("공시 삭제·복원 응답 형식이 올바르지 않습니다.", "invalid_response", res.status);
  }

  return mapFindartMutationResult(DocumentMutationResponseSchema.parse(data));
}

/** POST /api/v1/docs/reset 모든 변경 내역을 초기화하고 기본 공시 905건으로 복원한다. */
export async function resetFindartDocs(
  options: FindartDocApiOptions = {},
): Promise<FindartDocMutationResult> {
  const fetchFn = options.fetchImpl ?? fetch;
  const url = `${normalizeFindartDocsEndpoint(options.endpoint)}/reset`;
  const res = await fetchFn(url, {
    method: "POST",
    credentials: "same-origin",
    headers: buildFindartDocHeaders(options),
    signal: options.signal,
  });
  if (!res.ok) {
    throw await toFindartDocError(res);
  }

  let data: unknown;
  try {
    data = await res.json();
  } catch {
    throw new RagDocClientError("기본 공시 복원 응답 형식이 올바르지 않습니다.", "invalid_response", res.status);
  }

  return mapFindartMutationResult(DocumentMutationResponseSchema.parse(data));
}

/** POST /api/v1/docs/parse 업로드 파일(.md/.txt/.pdf)을 FormData로 전송해 텍스트를 추출한다. */
export async function parseFindartDocFile(
  file: File | Blob,
  options: FindartDocApiOptions & { filename?: string } = {},
): Promise<FindartDocParseResult> {
  const fetchFn = options.fetchImpl ?? fetch;
  const url = `${normalizeFindartDocsEndpoint(options.endpoint)}/parse`;
  const formData = new FormData();
  const resolvedName =
    options.filename || (typeof File !== "undefined" && file instanceof File ? file.name : "document.txt");
  formData.append("file", file, resolvedName);

  const res = await fetchFn(url, {
    method: "POST",
    credentials: "same-origin",
    headers: buildFindartDocHeaders(options),
    body: formData,
    signal: options.signal,
  });
  if (!res.ok) {
    throw await toFindartDocError(res);
  }

  let data: unknown;
  try {
    data = await res.json();
  } catch {
    throw new RagDocClientError("파일 해석 응답 형식이 올바르지 않습니다.", "invalid_response", res.status);
  }

  const parsed = DocumentParseResponseSchema.parse(data);
  return {
    filename: parsed.filename,
    format: parsed.format,
    title: parsed.suggested_title,
    markdown: parsed.text,
    charCount: parsed.char_count,
    lineCount: parsed.line_count,
    pageCount: parsed.page_count ?? null,
    byteSize: parsed.byte_size,
  };
}
