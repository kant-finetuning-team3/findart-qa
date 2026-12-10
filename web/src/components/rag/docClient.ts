import type {
  RagDocMutationResult,
  RagDocParseResult,
  RagDocStatus,
  RagDocumentListItem,
  RagDocumentPageResult,
  RagIndexMeta,
  RagPortalDoc,
  RagPortalSection,
} from "./types";
import type { UrlLocationLike, UrlWindowLike } from "./threadClient";

export const DEFAULT_DOCS_ENDPOINT = "/api/rag/docs";
export const DEFAULT_ADMIN_AUTH_HEADER = "X-Admin-Token";
export const DEFAULT_VIEW_QUERY_PARAM = "view";
export const DEFAULT_DOC_QUERY_PARAM = "doc";

export type RagDocClientErrorCode =
  | "unauthorized"
  | "forbidden"
  | "not_found"
  | "conflict"
  | "payload_too_large"
  | "unsupported_media_type"
  | "validation"
  | "http"
  | "invalid_response";

export interface RagDocClientOptions {
  endpoint?: string;
  adminToken?: string | null;
  authHeaderName?: string;
  verifyEndpoint?: string;
  headers?: Record<string, string>;
  signal?: AbortSignal;
  fetchImpl?: typeof fetch;
}

export interface ListRagDocsQuery {
  q?: string | null;
  category?: string | null;
  status?: RagDocStatus | "all" | null;
  offset?: number;
  limit?: number;
}

export interface CreateRagDocInput {
  docId?: string | null;
  title: string;
  category?: string | null;
  version?: string | null;
  summary?: string | null;
  markdown: string;
  status?: RagDocStatus | null;
  sourcePath?: string | null;
  metadata?: Record<string, unknown> | null;
}

export interface UpdateRagDocInput {
  title?: string | null;
  category?: string | null;
  version?: string | null;
  summary?: string | null;
  markdown?: string | null;
  status?: RagDocStatus | null;
  sourcePath?: string | null;
  metadata?: Record<string, unknown> | null;
}

export interface RagAdminVerifyResult {
  authorized: boolean;
  writeEnabled: boolean;
  authRequired: boolean;
  reason: string | null;
}

export interface ReadPortalViewOptions {
  viewParamName?: string;
  docParamName?: string;
  locationLike?: Pick<UrlLocationLike, "search"> | null;
}

export interface WritePortalViewOptions {
  docId?: string | null;
  viewParamName?: string;
  docParamName?: string;
  windowLike?: UrlWindowLike | null;
}

export interface PortalViewUrlState {
  view: "chat" | "documents";
  docId: string | null;
}

export class RagDocClientError extends Error {
  readonly status?: number;
  readonly code: RagDocClientErrorCode;

  constructor(
    message: string,
    code: RagDocClientErrorCode,
    status?: number,
  ) {
    super(message);
    this.name = "RagDocClientError";
    this.code = code;
    this.status = status;
  }
}

function normalizeEndpoint(endpoint?: string): string {
  const trimmed = endpoint?.trim();
  if (!trimmed) return DEFAULT_DOCS_ENDPOINT;
  return trimmed.replace(/\/+$/, "") || DEFAULT_DOCS_ENDPOINT;
}

function buildAuthHeaders(
  options: RagDocClientOptions,
  extra?: Record<string, string>,
): Record<string, string> {
  const headers: Record<string, string> = {
    Accept: "application/json",
    ...extra,
    ...options.headers,
  };
  const token = options.adminToken?.trim();
  if (token) {
    const headerName = options.authHeaderName?.trim() || DEFAULT_ADMIN_AUTH_HEADER;
    headers[headerName] = token;
  }
  return headers;
}

function mapStatusToErrorCode(status: number): RagDocClientErrorCode {
  if (status === 401) return "unauthorized";
  if (status === 403) return "forbidden";
  if (status === 404) return "not_found";
  if (status === 409) return "conflict";
  if (status === 413) return "payload_too_large";
  if (status === 415) return "unsupported_media_type";
  if (status === 400 || status === 422) return "validation";
  return "http";
}

function defaultErrorMessage(status: number): string {
  if (status === 401 || status === 403) {
    return "편집 권한이 확인되지 않았습니다. 관리자 암호를 다시 확인해 주세요.";
  }
  if (status === 404) {
    return "요청한 문서를 찾을 수 없습니다.";
  }
  if (status === 409) {
    return "같은 문서 식별자가 이미 존재합니다.";
  }
  if (status === 413) {
    return "파일 용량이 허용 한도를 초과했습니다.";
  }
  if (status === 415) {
    return "현재 환경에서 지원하지 않는 파일 형식입니다.";
  }
  if (status === 400 || status === 422) {
    return "입력 내용을 다시 확인해 주세요.";
  }
  return `문서 요청을 처리하지 못했습니다 (${status}).`;
}

async function parseErrorResponse(res: Response): Promise<RagDocClientError> {
  let detail = "";
  try {
    const text = await res.text();
    if (text.trim()) {
      try {
        const parsed = JSON.parse(text) as { detail?: unknown; message?: unknown; error?: unknown };
        if (typeof parsed.detail === "string" && parsed.detail.trim()) {
          detail = parsed.detail.trim();
        } else if (typeof parsed.message === "string" && parsed.message.trim()) {
          detail = parsed.message.trim();
        } else if (typeof parsed.error === "string" && parsed.error.trim()) {
          detail = parsed.error.trim();
        }
      } catch {
        detail = text.trim().slice(0, 200);
      }
    }
  } catch {
    // ignore body read error
  }

  const code = mapStatusToErrorCode(res.status);
  const message =
    code === "forbidden" || code === "unauthorized"
      ? defaultErrorMessage(res.status)
      : detail || defaultErrorMessage(res.status);
  return new RagDocClientError(message, code, res.status);
}

function asRecord(val: unknown): Record<string, unknown> {
  return val && typeof val === "object" && !Array.isArray(val)
    ? (val as Record<string, unknown>)
    : {};
}

function asString(val: unknown, fallback = ""): string {
  return typeof val === "string" ? val : fallback;
}

function asNumber(val: unknown, fallback = 0): number {
  return typeof val === "number" && Number.isFinite(val) ? val : fallback;
}

function asStringArray(val: unknown): string[] {
  return Array.isArray(val) ? val.filter((v): v is string => typeof v === "string") : [];
}

function formatDateLabel(raw: string | null | undefined): string {
  if (!raw) return "";
  return raw.length >= 10 ? raw.slice(0, 10) : raw;
}

function mapIndexMeta(raw: unknown): RagIndexMeta {
  const obj = asRecord(raw);
  const totalDocs = asNumber(obj.total_docs ?? obj.docCount, 0);
  const publishedDocs = asNumber(obj.published_docs ?? obj.publishedDocs, totalDocs);
  const publishedSections = asNumber(
    obj.published_chunks ?? obj.publishedSections ?? obj.total_chunks,
    0,
  );
  const customDocs = asNumber(obj.custom_docs ?? obj.revisionCount, 0);
  return {
    docCount: totalDocs,
    publishedDocs,
    publishedSections,
    revisionCount: customDocs,
    lastReindexMs: asNumber(obj.lastReindexMs, 0),
    lastEditedNote: typeof obj.last_updated_at === "string" ? obj.last_updated_at : null,
  };
}

function mapListItem(raw: unknown): RagDocumentListItem {
  const obj = asRecord(raw);
  const metadata = asRecord(obj.metadata);
  const sections = asStringArray(obj.sections);
  const status: RagDocStatus = obj.status === "withdrawn" ? "withdrawn" : "published";
  const updatedRaw = asString(obj.updated_at ?? obj.updated, "");

  return {
    id: asString(obj.doc_id ?? obj.id, ""),
    title: asString(obj.title, ""),
    category: asString(obj.category, "일반"),
    status,
    version: asString(obj.version, "v1.0"),
    updated: formatDateLabel(updatedRaw),
    summary: asString(obj.summary, ""),
    sectionCount: asNumber(obj.section_count ?? obj.sectionCount, sections.length),
    sections,
    chunkCount: asNumber(obj.chunk_count ?? obj.chunkCount, 0),
    isCustom: Boolean(obj.is_custom ?? obj.isCustom),
    isModified: Boolean(obj.is_modified ?? obj.isModified),
    department: asString(metadata.department ?? obj.department, ""),
    contact: asString(metadata.contact ?? obj.contact, ""),
    menuPath: asString(metadata.menuPath ?? metadata.menu_path ?? obj.menuPath, ""),
    metadata,
  };
}

function mapDocDetail(raw: unknown): RagPortalDoc {
  const obj = asRecord(raw);
  const item = mapListItem(obj);
  const markdown = asString(obj.markdown, "");
  const rawSectionItems = Array.isArray(obj.section_items)
    ? obj.section_items
    : Array.isArray(obj.sections)
      ? obj.sections
      : [];

  const sections: RagPortalSection[] = rawSectionItems.map((entry, idx) => {
    if (typeof entry === "string") {
      return {
        id: `${item.id}-s${idx + 1}`,
        heading: entry,
        body: "",
      };
    }
    const sec = asRecord(entry);
    return {
      id: asString(sec.id, `${item.id}-s${idx + 1}`),
      heading: asString(sec.heading ?? sec.section, `항목 ${idx + 1}`),
      body: asString(sec.content ?? sec.body, ""),
    };
  });

  return {
    id: item.id,
    title: item.title,
    department: item.department ?? "",
    category: item.category,
    contact: item.contact ?? "",
    menuPath: item.menuPath ?? "",
    version: item.version,
    updated: item.updated,
    status: item.status,
    markdown,
    sections,
    summary: item.summary,
    sectionCount: item.sectionCount ?? sections.length,
    isCustom: item.isCustom,
    isModified: item.isModified,
    metadata: item.metadata,
  };
}

function mapMutationResult(raw: unknown): RagDocMutationResult {
  const obj = asRecord(raw);
  const actionRaw = asString(obj.action, "updated");
  const action = (
    ["created", "updated", "status_changed", "deleted", "restored", "reset"].includes(actionRaw)
      ? actionRaw
      : "updated"
  ) as RagDocMutationResult["action"];

  return {
    action,
    docId: typeof obj.doc_id === "string" ? obj.doc_id : null,
    document: obj.document ? mapDocDetail(obj.document) : null,
    indexMeta: obj.index_meta ? mapIndexMeta(obj.index_meta) : undefined,
    message: typeof obj.message === "string" ? obj.message : null,
  };
}

export async function listRagDocs(
  query: ListRagDocsQuery = {},
  options: RagDocClientOptions = {},
): Promise<RagDocumentPageResult> {
  const fetchFn = options.fetchImpl ?? fetch;
  const base = normalizeEndpoint(options.endpoint);
  const params = new URLSearchParams();
  if (query.q?.trim()) params.set("q", query.q.trim());
  if (query.category?.trim() && query.category !== "전체") {
    params.set("category", query.category.trim());
  }
  if (query.status) params.set("status", query.status);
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
    headers: buildAuthHeaders(options),
    signal: options.signal,
  });

  if (!res.ok) {
    throw await parseErrorResponse(res);
  }

  let data: unknown;
  try {
    data = await res.json();
  } catch {
    throw new RagDocClientError("문서 목록 응답 형식이 올바르지 않습니다.", "invalid_response", res.status);
  }

  if (Array.isArray(data)) {
    const items = data.map(mapListItem);
    const categories = Array.from(new Set(items.map((item) => item.category).filter(Boolean)));
    const publishedDocs = items.filter((item) => item.status === "published").length;
    return {
      items,
      total: items.length,
      offset: query.offset ?? 0,
      limit: query.limit ?? items.length,
      categories,
      indexMeta: {
        docCount: items.length,
        publishedDocs,
        publishedSections: items.reduce((sum, item) => sum + (item.sectionCount ?? 0), 0),
        revisionCount: items.filter((item) => item.isCustom || item.isModified).length,
        lastReindexMs: 0,
        lastEditedNote: null,
      },
      writeEnabled: false,
      authRequired: true,
    };
  }

  const obj = asRecord(data);
  const items = Array.isArray(obj.items) ? obj.items.map(mapListItem) : [];
  const categories = asStringArray(obj.categories);
  const indexMeta = mapIndexMeta(obj.index_meta ?? obj.indexMeta);

  return {
    items,
    total: asNumber(obj.total, items.length),
    offset: asNumber(obj.offset, query.offset ?? 0),
    limit: asNumber(obj.limit, query.limit ?? 50),
    categories:
      categories.length > 0
        ? categories
        : Array.from(new Set(items.map((item) => item.category).filter(Boolean))),
    indexMeta,
    writeEnabled: Boolean(obj.write_enabled ?? obj.writeEnabled ?? false),
    authRequired: Boolean(obj.auth_required ?? obj.authRequired ?? true),
  };
}

export async function fetchRagDocDetail(
  docId: string,
  options: RagDocClientOptions = {},
): Promise<RagPortalDoc | null> {
  const trimmedId = docId.trim();
  if (!trimmedId) return null;

  const fetchFn = options.fetchImpl ?? fetch;
  const url = `${normalizeEndpoint(options.endpoint)}/${encodeURIComponent(trimmedId)}`;
  const res = await fetchFn(url, {
    method: "GET",
    credentials: "same-origin",
    headers: buildAuthHeaders(options),
    signal: options.signal,
  });

  if (res.status === 404) {
    return null;
  }
  if (!res.ok) {
    throw await parseErrorResponse(res);
  }

  let data: unknown;
  try {
    data = await res.json();
  } catch {
    throw new RagDocClientError("문서 상세 응답 형식이 올바르지 않습니다.", "invalid_response", res.status);
  }

  return mapDocDetail(data);
}

export async function createRagDoc(
  input: CreateRagDocInput,
  options: RagDocClientOptions = {},
): Promise<RagDocMutationResult> {
  const fetchFn = options.fetchImpl ?? fetch;
  const url = normalizeEndpoint(options.endpoint);
  const res = await fetchFn(url, {
    method: "POST",
    credentials: "same-origin",
    headers: buildAuthHeaders(options, { "Content-Type": "application/json" }),
    body: JSON.stringify({
      doc_id: input.docId ?? undefined,
      title: input.title,
      category: input.category ?? undefined,
      version: input.version ?? undefined,
      summary: input.summary ?? undefined,
      markdown: input.markdown,
      status: input.status ?? undefined,
      source_path: input.sourcePath ?? undefined,
      metadata: input.metadata ?? undefined,
    }),
    signal: options.signal,
  });

  if (!res.ok) {
    throw await parseErrorResponse(res);
  }

  let data: unknown;
  try {
    data = await res.json();
  } catch {
    throw new RagDocClientError("문서 등록 응답 형식이 올바르지 않습니다.", "invalid_response", res.status);
  }

  return mapMutationResult(data);
}

export async function updateRagDoc(
  docId: string,
  input: UpdateRagDocInput,
  options: RagDocClientOptions = {},
): Promise<RagDocMutationResult> {
  const trimmedId = docId.trim();
  const fetchFn = options.fetchImpl ?? fetch;
  const url = `${normalizeEndpoint(options.endpoint)}/${encodeURIComponent(trimmedId)}`;
  const res = await fetchFn(url, {
    method: "PUT",
    credentials: "same-origin",
    headers: buildAuthHeaders(options, { "Content-Type": "application/json" }),
    body: JSON.stringify({
      title: input.title ?? undefined,
      category: input.category ?? undefined,
      version: input.version ?? undefined,
      summary: input.summary ?? undefined,
      markdown: input.markdown ?? undefined,
      status: input.status ?? undefined,
      source_path: input.sourcePath ?? undefined,
      metadata: input.metadata ?? undefined,
    }),
    signal: options.signal,
  });

  if (!res.ok) {
    throw await parseErrorResponse(res);
  }

  let data: unknown;
  try {
    data = await res.json();
  } catch {
    throw new RagDocClientError("문서 수정 응답 형식이 올바르지 않습니다.", "invalid_response", res.status);
  }

  return mapMutationResult(data);
}

export async function toggleRagDocStatus(
  docId: string,
  status: RagDocStatus,
  options: RagDocClientOptions = {},
): Promise<RagDocMutationResult> {
  const trimmedId = docId.trim();
  const fetchFn = options.fetchImpl ?? fetch;
  const url = `${normalizeEndpoint(options.endpoint)}/${encodeURIComponent(trimmedId)}/status`;
  const res = await fetchFn(url, {
    method: "PATCH",
    credentials: "same-origin",
    headers: buildAuthHeaders(options, { "Content-Type": "application/json" }),
    body: JSON.stringify({ status }),
    signal: options.signal,
  });

  if (!res.ok) {
    throw await parseErrorResponse(res);
  }

  let data: unknown;
  try {
    data = await res.json();
  } catch {
    throw new RagDocClientError("게시 상태 변경 응답 형식이 올바르지 않습니다.", "invalid_response", res.status);
  }

  return mapMutationResult(data);
}

export async function deleteRagDoc(
  docId: string,
  options: RagDocClientOptions = {},
): Promise<RagDocMutationResult> {
  const trimmedId = docId.trim();
  const fetchFn = options.fetchImpl ?? fetch;
  const url = `${normalizeEndpoint(options.endpoint)}/${encodeURIComponent(trimmedId)}`;
  const res = await fetchFn(url, {
    method: "DELETE",
    credentials: "same-origin",
    headers: buildAuthHeaders(options),
    signal: options.signal,
  });

  if (!res.ok) {
    throw await parseErrorResponse(res);
  }

  let data: unknown;
  try {
    data = await res.json();
  } catch {
    throw new RagDocClientError("문서 삭제 응답 형식이 올바르지 않습니다.", "invalid_response", res.status);
  }

  return mapMutationResult(data);
}

export async function resetRagDocs(
  options: RagDocClientOptions = {},
): Promise<RagDocMutationResult> {
  const fetchFn = options.fetchImpl ?? fetch;
  const url = `${normalizeEndpoint(options.endpoint)}/reset`;
  const res = await fetchFn(url, {
    method: "POST",
    credentials: "same-origin",
    headers: buildAuthHeaders(options),
    signal: options.signal,
  });

  if (!res.ok) {
    throw await parseErrorResponse(res);
  }

  let data: unknown;
  try {
    data = await res.json();
  } catch {
    throw new RagDocClientError("기본 문서 복원 응답 형식이 올바르지 않습니다.", "invalid_response", res.status);
  }

  return mapMutationResult(data);
}

export async function parseRagDocFile(
  file: File | Blob,
  options: RagDocClientOptions & { filename?: string } = {},
): Promise<RagDocParseResult> {
  const fetchFn = options.fetchImpl ?? fetch;
  const url = `${normalizeEndpoint(options.endpoint)}/parse`;
  const formData = new FormData();
  const resolvedName =
    options.filename || (typeof File !== "undefined" && file instanceof File ? file.name : "document.txt");
  formData.append("file", file, resolvedName);

  const res = await fetchFn(url, {
    method: "POST",
    credentials: "same-origin",
    headers: buildAuthHeaders(options),
    body: formData,
    signal: options.signal,
  });

  if (!res.ok) {
    throw await parseErrorResponse(res);
  }

  let data: unknown;
  try {
    data = await res.json();
  } catch {
    throw new RagDocClientError("파일 해석 응답 형식이 올바르지 않습니다.", "invalid_response", res.status);
  }

  const obj = asRecord(data);
  return {
    filename: asString(obj.filename, resolvedName),
    extension: asString(obj.extension, ""),
    title: asString(obj.title, resolvedName.replace(/\.[^.]+$/, "")),
    markdown: asString(obj.markdown, ""),
    summary: asString(obj.summary, ""),
    sections: asStringArray(obj.sections),
    pageCount: typeof obj.page_count === "number" ? obj.page_count : null,
    byteSize: asNumber(obj.byte_size, 0),
  };
}

export async function verifyRagAdminToken(
  token: string,
  options: RagDocClientOptions = {},
): Promise<RagAdminVerifyResult> {
  const fetchFn = options.fetchImpl ?? fetch;
  const verifyUrl =
    options.verifyEndpoint?.trim() || `${normalizeEndpoint(options.endpoint)}/admin/verify`;
  const trimmed = token.trim();

  const res = await fetchFn(verifyUrl, {
    method: "POST",
    credentials: "same-origin",
    headers: buildAuthHeaders(
      { ...options, adminToken: trimmed },
      { "Content-Type": "application/json" },
    ),
    body: JSON.stringify({ token: trimmed }),
    signal: options.signal,
  });

  if (res.status === 401 || res.status === 403) {
    return {
      authorized: false,
      writeEnabled: true,
      authRequired: true,
      reason: "invalid_token",
    };
  }
  if (!res.ok) {
    throw await parseErrorResponse(res);
  }

  let data: unknown;
  try {
    data = await res.json();
  } catch {
    throw new RagDocClientError("권한 확인 응답 형식이 올바르지 않습니다.", "invalid_response", res.status);
  }

  const obj = asRecord(data);
  const authorized = Boolean(
    obj.authorized ?? obj.ok ?? obj.valid ?? false,
  );
  return {
    authorized,
    writeEnabled: Boolean(obj.write_enabled ?? obj.writeEnabled ?? true),
    authRequired: Boolean(obj.auth_required ?? obj.authRequired ?? true),
    reason: typeof obj.reason === "string" ? obj.reason : null,
  };
}

export function readPortalViewFromUrl(
  options: ReadPortalViewOptions = {},
): PortalViewUrlState {
  const viewParam = options.viewParamName ?? DEFAULT_VIEW_QUERY_PARAM;
  const docParam = options.docParamName ?? DEFAULT_DOC_QUERY_PARAM;
  const target =
    options.locationLike !== undefined
      ? options.locationLike
      : typeof window !== "undefined"
        ? window.location
        : null;

  if (!target) {
    return { view: "chat", docId: null };
  }

  try {
    const params = new URLSearchParams(target.search);
    const rawView = params.get(viewParam)?.trim().toLowerCase();
    if (rawView === "docs" || rawView === "documents") {
      const rawDoc = params.get(docParam)?.trim();
      return {
        view: "documents",
        docId: rawDoc && rawDoc.length > 0 ? rawDoc : null,
      };
    }
    return { view: "chat", docId: null };
  } catch {
    return { view: "chat", docId: null };
  }
}

export function writePortalViewToUrl(
  view: "chat" | "documents",
  options: WritePortalViewOptions = {},
): void {
  const viewParam = options.viewParamName ?? DEFAULT_VIEW_QUERY_PARAM;
  const docParam = options.docParamName ?? DEFAULT_DOC_QUERY_PARAM;
  const target =
    options.windowLike !== undefined
      ? options.windowLike
      : typeof window !== "undefined"
        ? window
        : null;

  if (!target?.location || !target?.history) return;

  try {
    const params = new URLSearchParams(target.location.search);
    if (view === "documents") {
      params.set(viewParam, "docs");
      const trimmedDoc = options.docId?.trim() ?? "";
      if (trimmedDoc.length > 0) {
        params.set(docParam, trimmedDoc);
      } else {
        params.delete(docParam);
      }
    } else {
      const currentView = params.get(viewParam)?.trim().toLowerCase();
      if (currentView === "docs" || currentView === "documents") {
        params.delete(viewParam);
      }
      params.delete(docParam);
    }

    const query = params.toString();
    const nextUrl = `${target.location.pathname}${query ? `?${query}` : ""}${target.location.hash}`;
    const currentUrl = `${target.location.pathname}${target.location.search}${target.location.hash}`;
    if (nextUrl !== currentUrl) {
      target.history.replaceState(null, "", nextUrl);
    }
  } catch {
    // ignore history security errors
  }
}

export type StudioViewState =
  | { kind: "list" }
  | { kind: "feedback" }
  | { kind: "read"; docId: string }
  | { kind: "edit"; docId: string }
  | { kind: "create" };

export interface FormatDocumentCountLabelInput {
  visibleTotal: number;
  publishedDocs: number;
  publishedSections?: number;
  isFiltered: boolean;
}

/** 외부 initialDocId 동기화 시 동일 문서의 편집 상태를 보존하고, 다른 문서일 때만 열람 화면으로 전환한다. */
export function resolveStudioViewForInitialDocId(
  currentView: StudioViewState,
  initialDocId: string | null | undefined,
): StudioViewState {
  const trimmed = initialDocId?.trim();
  if (!trimmed) return currentView;
  if (
    (currentView.kind === "read" || currentView.kind === "edit") &&
    currentView.docId === trimmed
  ) {
    return currentView;
  }
  return { kind: "read", docId: trimmed };
}

/** 문서 목록 요약에서 원시 마크다운 기호와 HTML 태그를 제거해 단일 행 미리보기 텍스트로 정제한다. */
export function formatDocumentSummaryPreview(
  rawSummary: string | null | undefined,
  maxLength?: number,
): string {
  if (!rawSummary) return "";
  const cleaned = rawSummary
    .replace(/<br\s*\/?>/gi, " ")
    .replace(/<\/?[a-zA-Z][^>]*>/g, " ")
    .replace(/!\[([^\]]*)\]\([^)]*\)/g, "$1")
    .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
    .replace(/(?:^|\n)\s{0,3}#{1,6}\s+/g, " ")
    .replace(/(?:^|\n)\s*>\s?/g, " ")
    .replace(/\*\*|__|~~|`/g, "")
    .replace(/(^|\s)\*(\S)/g, "$1$2")
    .replace(/(\S)\*(\s|$)/g, "$1$2")
    .replace(/\s+/g, " ")
    .trim();
  if (typeof maxLength === "number" && maxLength > 0 && cleaned.length > maxLength) {
    return cleaned.slice(0, maxLength).trimEnd();
  }
  return cleaned;
}

function normalizeSectionCompareKey(text: string): string {
  return text.toLowerCase().replace(/\s+/g, " ").trim();
}

function stripRedundantTitlePrefix(section: string, cleanedTitle: string): string {
  if (!cleanedTitle) return section;
  const escaped = cleanedTitle.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const stripped = section
    .replace(new RegExp(`^${escaped}\\s*(?:[·•|/>:\\-–—]+)\\s*`, "i"), "")
    .trim();
  return stripped;
}

const GENERIC_SECTION_HEADINGS = new Set(["서문", "본문"]);

/** 동일 제목의 공시 문서 목록에서 각 청크·문서를 구분할 대표 섹션 부제를 추출한다. */
export function extractDistinctSectionPreview(
  item: Pick<RagDocumentListItem, "title" | "sections" | "summary">,
  maxSections = 2,
): string {
  const cleanedTitle = formatDocumentSummaryPreview(item.title);
  const titleKey = normalizeSectionCompareKey(cleanedTitle);
  const rawSections = Array.isArray(item.sections) ? item.sections : [];
  const distinct: string[] = [];
  const seen = new Set<string>();

  for (const raw of rawSections) {
    if (distinct.length >= maxSections) break;
    const cleaned = formatDocumentSummaryPreview(raw);
    if (!cleaned) continue;

    const candidate = stripRedundantTitlePrefix(cleaned, cleanedTitle);
    const key = normalizeSectionCompareKey(candidate);
    if (
      !key ||
      (titleKey && key === titleKey) ||
      GENERIC_SECTION_HEADINGS.has(key) ||
      seen.has(key)
    ) {
      continue;
    }

    seen.add(key);
    distinct.push(candidate);
  }

  if (distinct.length > 0) {
    return distinct.join(" · ");
  }
  return formatDocumentSummaryPreview(item.summary);
}

/** 필터 활성 여부에 따라 문서 목록 상단의 건수 요약 라벨을 생성한다. */
export function formatDocumentCountLabel({
  visibleTotal,
  publishedDocs,
  publishedSections,
  isFiltered,
}: FormatDocumentCountLabelInput): string {
  const totalLabel = visibleTotal.toLocaleString("ko-KR");
  const publishedLabel = publishedDocs.toLocaleString("ko-KR");
  if (isFiltered) {
    return `검색 결과 ${totalLabel}건 / 전체 게시 ${publishedLabel}건`;
  }
  if (typeof publishedSections === "number" && publishedSections > 0) {
    return `게시 중 ${publishedLabel}건 · 검색 구간 ${publishedSections.toLocaleString("ko-KR")}개`;
  }
  return `게시 중 ${publishedLabel}건`;
}
