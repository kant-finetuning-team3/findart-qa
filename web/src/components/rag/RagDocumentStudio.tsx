import { type ReactNode, useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowLeft,
  ArrowRight,
  Bold,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Eye,
  FilePenLine,
  FilePlus2,
  FileUp,
  Heading2,
  List,
  Lock,
  LockOpen,
  MessageSquare,
  MessageSquareWarning,
  RotateCcw,
  Search,
  Table2,
  Trash2,
} from "lucide-react";
import { RagMarkdown } from "./RagMarkdown";
import type {
  RagDocMetadataField,
  RagDocSavePayload,
  RagDocStatus,
  RagDocumentListItem,
  RagDocumentMode,
  RagDocumentStudioCopy,
  RagFeedbackItem,
  RagIndexMeta,
  RagPortalDoc,
  RagThemeConfig,
} from "./types";

export interface RagDocumentQueryState {
  q: string;
  category: string;
  status: RagDocStatus | "all";
  offset: number;
  limit: number;
}

export interface RagDocumentStudioProps {
  mode?: RagDocumentMode;
  docs?: RagPortalDoc[];
  items?: RagDocumentListItem[];
  indexMeta: RagIndexMeta;
  categories?: string[];
  theme: RagThemeConfig;
  initialDocId?: string | null;
  copy?: RagDocumentStudioCopy;
  metadataFields?: RagDocMetadataField[];
  defaultDraft?: {
    title?: string;
    category?: string;
    markdown?: string;
    metadata?: Record<string, string>;
  };
  enableFeedbackQueue?: boolean;
  feedbackItems?: RagFeedbackItem[];
  busy?: boolean;
  totalCount?: number;
  pageOffset?: number;
  pageLimit?: number;
  loadingList?: boolean;
  loadingDetail?: boolean;
  canResetDocs?: boolean;
  extraToolbarFilters?: ReactNode;
  onQueryChange?: (query: RagDocumentQueryState) => void;
  onFetchDocDetail?: (docId: string) => Promise<RagPortalDoc | null>;
  onSelectDocId?: (docId: string | null) => void;
  onRequestUnlockWrite?: () => void;
  onLockWrite?: () => void;
  suggestTargetDoc?: (question: string, docs: RagDocumentListItem[]) => string;
  buildDocQuestion?: (doc: RagPortalDoc) => string;
  onSaveAction?: (payload: RagDocSavePayload) => Promise<{
    docId?: string | null;
    document?: RagPortalDoc | null;
    suggestedQuestion?: string;
  }>;
  onResolveFeedback?: (feedbackId: string, resolvedDocId?: string) => Promise<void> | void;
  onParseUploadedFile?: (file: File) => Promise<{ title?: string; markdown: string }>;
  onBackToChat: (suggestedQuestion?: string) => void;
}

type StudioView =
  | { kind: "list" }
  | { kind: "feedback" }
  | { kind: "read"; docId: string }
  | { kind: "edit"; docId: string }
  | { kind: "create" };

const DEFAULT_COPY: Required<RagDocumentStudioCopy> = {
  eyebrow: "문서 라이브러리",
  listTitle: "등록 문서 목록",
  listDescription: "등록된 문서를 검색하고 원문을 열람한 뒤 바로 질문할 수 있습니다.",
  createTitle: "새 문서 등록",
  editTitle: "문서 편집",
  detailFallbackTitle: "문서 상세",
  feedbackTitle: "보완 필요 질문",
  searchPlaceholder: "제목, 분류, 내용 검색",
  categoryAllLabel: "전체 분류",
  categoryFilterLabel: "분류 필터",
  statusAllLabel: "전체 상태",
  publishedLabel: "게시 중",
  withdrawnLabel: "사용 중단",
  emptyListMessage: "조건에 맞는 문서가 없습니다.",
  createButtonLabel: "새 문서 등록",
  resetButtonLabel: "기본 문서 복원",
  backToListLabel: "목록으로",
  backToChatLabel: "질문 화면으로",
  askAboutDocLabel: "이 문서로 질문하기",
  unlockWriteLabel: "편집 잠금 해제",
  editButtonLabel: "편집",
  deleteButtonLabel: "문서 삭제",
  restoreButtonLabel: "원본 복원",
  titleFieldLabel: "문서 제목",
  titlePlaceholder: "예: 서비스 이용 안내",
  categoryFieldLabel: "분류",
  metadataSummaryLabel: "추가 메타 정보",
  bodyFieldLabel: "문서 본문",
  bodyHelperText: "## 제목 단위로 나누면 답변 출처와 원문 강조가 자동으로 연결됩니다.",
  uploadButtonLabel: "PDF·텍스트 불러오기",
  saveButtonLabel: "저장 후 반영",
};

const DEFAULT_MARKDOWN_TEMPLATE =
  "## 개요\n핵심 기준과 적용 대상을 구체적으로 입력해 주세요.\n\n| 구분 | 기준 | 비고 |\n| --- | --- | --- |\n| 기본 항목 | 핵심 내용 입력 | 참고 사항 |\n\n## 세부 절차\n관련 절차와 확인 사항을 안내해 주세요.";

function docToListItem(doc: RagPortalDoc): RagDocumentListItem {
  return {
    id: doc.id,
    title: doc.title,
    category: doc.category || "일반",
    status: doc.status,
    version: doc.version || "v1.0",
    updated: doc.updated || "",
    summary: doc.summary ?? "",
    sectionCount: doc.sectionCount ?? doc.sections.length,
    sections: doc.sections.map((s) => s.heading),
    isCustom: doc.isCustom,
    isModified: doc.isModified,
    department: doc.department,
    contact: doc.contact,
    menuPath: doc.menuPath,
    metadata: doc.metadata,
  };
}

function readMetadataValue(
  doc: {
    department?: string;
    contact?: string;
    menuPath?: string;
    metadata?: Record<string, unknown>;
  },
  key: string,
): string {
  const fromMeta = doc.metadata?.[key];
  if (typeof fromMeta === "string") return fromMeta;
  if (typeof fromMeta === "number") return String(fromMeta);
  if (key === "department" && doc.department) return doc.department;
  if (key === "contact" && doc.contact) return doc.contact;
  if (key === "menuPath" && doc.menuPath) return doc.menuPath;
  return "";
}

export function RagDocumentStudio({
  mode = "readonly",
  docs = [],
  items,
  indexMeta,
  categories = ["일반"],
  theme,
  initialDocId = null,
  copy: copyOverrides,
  metadataFields = [],
  defaultDraft,
  enableFeedbackQueue = false,
  feedbackItems = [],
  busy = false,
  totalCount,
  pageOffset = 0,
  pageLimit = 20,
  loadingList = false,
  loadingDetail = false,
  canResetDocs,
  extraToolbarFilters,
  onQueryChange,
  onFetchDocDetail,
  onSelectDocId,
  onRequestUnlockWrite,
  onLockWrite,
  suggestTargetDoc,
  buildDocQuestion,
  onSaveAction,
  onResolveFeedback,
  onParseUploadedFile,
  onBackToChat,
}: RagDocumentStudioProps) {
  const copy = useMemo(
    () => ({ ...DEFAULT_COPY, ...copyOverrides }),
    [copyOverrides],
  );
  const canManage = mode === "manage" && Boolean(onSaveAction);
  const isServerPaged = Boolean(onQueryChange);

  const [view, setView] = useState<StudioView>(
    initialDocId ? { kind: "read", docId: initialDocId } : { kind: "list" },
  );
  const [searchText, setSearchText] = useState("");
  const [categoryFilter, setCategoryFilter] = useState("전체");
  const [statusFilter, setStatusFilter] = useState<RagDocStatus | "all">("all");
  const [clientPageOffset, setClientPageOffset] = useState(0);
  const [mobileEditorTab, setMobileEditorTab] = useState<"edit" | "preview">("edit");
  const [uploadingFile, setUploadingFile] = useState(false);
  const [detailsOpen, setDetailsOpen] = useState(false);
  const [targetDocByFeedback, setTargetDocByFeedback] = useState<Record<string, string>>({});
  const [detailCache, setDetailCache] = useState<Record<string, RagPortalDoc>>({});
  const [fetchingDocId, setFetchingDocId] = useState<string | null>(null);
  const [confirmingAction, setConfirmingAction] = useState<
    null | { kind: "delete"; doc: RagPortalDoc } | { kind: "reset" }
  >(null);

  // Editor form fields
  const [title, setTitle] = useState("");
  const [category, setCategory] = useState(categories[0] ?? "일반");
  const [metadataValues, setMetadataValues] = useState<Record<string, string>>({});
  const [markdown, setMarkdown] = useState("");
  const [pendingFeedbackId, setPendingFeedbackId] = useState<string | undefined>(undefined);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [notice, setNotice] = useState<{
    message: string;
    suggestedQuestion?: string;
  } | null>(null);

  const editorTextareaRef = useRef<HTMLTextAreaElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const studioTopRef = useRef<HTMLDivElement>(null);
  const onQueryChangeRef = useRef(onQueryChange);
  onQueryChangeRef.current = onQueryChange;
  const onFetchDocDetailRef = useRef(onFetchDocDetail);
  onFetchDocDetailRef.current = onFetchDocDetail;
  const onSelectDocIdRef = useRef(onSelectDocId);
  onSelectDocIdRef.current = onSelectDocId;
  const didInitQueryRef = useRef(false);

  const normalizedCategories = useMemo(() => {
    const merged = new Set<string>(categories.filter(Boolean));
    for (const d of docs) {
      if (d.category) merged.add(d.category);
    }
    if (items) {
      for (const item of items) {
        if (item.category) merged.add(item.category);
      }
    }
    if (merged.size === 0) merged.add("일반");
    return Array.from(merged);
  }, [categories, docs, items]);

  const listMetadataFields = useMemo(
    () => metadataFields.filter((f) => f.showInList),
    [metadataFields],
  );
  const detailMetadataFields = useMemo(
    () => metadataFields.filter((f) => f.showInDetail !== false),
    [metadataFields],
  );

  // Sync external initialDocId changes
  useEffect(() => {
    if (initialDocId) {
      setView({ kind: "read", docId: initialDocId });
    }
  }, [initialDocId]);

  // If mode drops back to readonly while editing/creating, leave editor cleanly
  useEffect(() => {
    if (!canManage && (view.kind === "edit" || view.kind === "create")) {
      setView(view.kind === "edit" ? { kind: "read", docId: view.docId } : { kind: "list" });
      setConfirmingAction(null);
    }
  }, [canManage, view]);

  // Notify parent when active docId changes for URL persistence (?view=docs&doc=<id>)
  useEffect(() => {
    const nextDocId =
      view.kind === "read" || view.kind === "edit" ? view.docId : null;
    onSelectDocIdRef.current?.(nextDocId);
  }, [view]);

  // Server query debounce on search/filter change
  useEffect(() => {
    if (!onQueryChangeRef.current) return;
    if (!didInitQueryRef.current) {
      didInitQueryRef.current = true;
      return;
    }
    const timer = setTimeout(() => {
      onQueryChangeRef.current?.({
        q: searchText.trim(),
        category: categoryFilter,
        status: statusFilter,
        offset: 0,
        limit: pageLimit,
      });
    }, 220);
    return () => clearTimeout(timer);
  }, [searchText, categoryFilter, statusFilter, pageLimit]);

  // Load detail on demand when opening a doc that isn't cached or doesn't have markdown
  const activeDocId =
    view.kind === "read" || view.kind === "edit" ? view.docId : null;

  const docsById = useMemo(() => {
    const map = new Map<string, RagPortalDoc>();
    for (const d of docs) {
      map.set(d.id, d);
    }
    return map;
  }, [docs]);

  const activeDoc: RagPortalDoc | null = activeDocId
    ? detailCache[activeDocId] ?? docsById.get(activeDocId) ?? null
    : null;

  useEffect(() => {
    if (!activeDocId || !onFetchDocDetailRef.current) return;
    if (detailCache[activeDocId]) return;
    const existing = docsById.get(activeDocId);
    if (existing && existing.markdown.trim().length > 0 && !isServerPaged) return;

    let cancelled = false;
    setFetchingDocId(activeDocId);
    setErrorMsg(null);
    void onFetchDocDetailRef
      .current(activeDocId)
      .then((detail) => {
        if (cancelled) return;
        if (detail) {
          setDetailCache((prev) => ({ ...prev, [detail.id]: detail }));
        } else {
          setErrorMsg("요청한 문서를 찾을 수 없습니다.");
        }
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setErrorMsg(err instanceof Error ? err.message : "문서 원문을 불러오지 못했습니다.");
      })
      .finally(() => {
        if (!cancelled) {
          setFetchingDocId((prev) => (prev === activeDocId ? null : prev));
        }
      });

    return () => {
      cancelled = true;
    };
  }, [activeDocId, detailCache, docsById, isServerPaged]);

  const openFeedbacks = useMemo(
    () => feedbackItems.filter((f) => f.status === "open"),
    [feedbackItems],
  );

  const allListItems: RagDocumentListItem[] = useMemo(
    () => items ?? docs.map(docToListItem),
    [items, docs],
  );

  const filteredClientItems = useMemo(() => {
    if (isServerPaged) return allListItems;
    const q = searchText.trim().toLowerCase();
    return allListItems.filter((item) => {
      if (categoryFilter !== "전체" && item.category !== categoryFilter) return false;
      if (statusFilter !== "all" && item.status !== statusFilter) return false;
      if (!q) return true;
      const fullDoc = docsById.get(item.id);
      const metaText = metadataFields
        .map((f) => readMetadataValue(item, f.key))
        .join(" ")
        .toLowerCase();
      return (
        item.title.toLowerCase().includes(q) ||
        item.category.toLowerCase().includes(q) ||
        (item.summary ?? "").toLowerCase().includes(q) ||
        metaText.includes(q) ||
        (fullDoc?.markdown.toLowerCase().includes(q) ?? false)
      );
    });
  }, [
    isServerPaged,
    allListItems,
    searchText,
    categoryFilter,
    statusFilter,
    docsById,
    metadataFields,
  ]);

  const effectiveOffset = isServerPaged ? pageOffset : clientPageOffset;
  const effectiveTotal = isServerPaged
    ? (totalCount ?? allListItems.length)
    : filteredClientItems.length;
  const visibleItems = useMemo(() => {
    if (isServerPaged) return allListItems;
    return filteredClientItems.slice(clientPageOffset, clientPageOffset + pageLimit);
  }, [isServerPaged, allListItems, filteredClientItems, clientPageOffset, pageLimit]);

  const hasPrevPage = effectiveOffset > 0;
  const hasNextPage = effectiveOffset + pageLimit < effectiveTotal;
  const showResetButton =
    canManage &&
    (canResetDocs ??
      (indexMeta.revisionCount > 0 ||
        allListItems.some((item) => item.isCustom || item.isModified)));

  function goToPage(nextOffset: number) {
    const safeOffset = Math.max(0, nextOffset);
    if (isServerPaged) {
      onQueryChange?.({
        q: searchText.trim(),
        category: categoryFilter,
        status: statusFilter,
        offset: safeOffset,
        limit: pageLimit,
      });
    } else {
      setClientPageOffset(safeOffset);
    }
  }

  function resolveSuggestedDocId(question: string): string {
    if (suggestTargetDoc) {
      return suggestTargetDoc(question, allListItems);
    }
    const q = question.trim().toLowerCase();
    if (q) {
      const words = q.split(/\s+/).filter((w) => w.length >= 2);
      const match = allListItems.find((item) => {
        const hay = `${item.title} ${item.category} ${item.summary ?? ""}`.toLowerCase();
        return words.some((w) => hay.includes(w));
      });
      if (match) return match.id;
    }
    return allListItems[0]?.id ?? "";
  }

  function buildInitialMetadata(doc?: RagPortalDoc): Record<string, string> {
    const out: Record<string, string> = {};
    for (const field of metadataFields) {
      out[field.key] = doc
        ? readMetadataValue(doc, field.key)
        : (defaultDraft?.metadata?.[field.key] ?? field.defaultValue ?? "");
    }
    return out;
  }

  function validateEditorFields(): boolean {
    if (title.trim().length < 2) {
      setErrorMsg("문서 제목을 2자 이상 입력해 주세요.");
      studioTopRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
      return false;
    }
    for (const field of metadataFields) {
      if (field.required && !(metadataValues[field.key] ?? "").trim()) {
        setDetailsOpen(true);
        setErrorMsg(`${field.label} 항목을 입력해 주세요.`);
        studioTopRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
        return false;
      }
    }
    if (markdown.trim().length < 12) {
      setMobileEditorTab("edit");
      setErrorMsg("문서 본문을 12자 이상 입력해 주세요.");
      queueMicrotask(() => editorTextareaRef.current?.focus());
      return false;
    }
    return true;
  }

  async function openEditById(docId: string, feedbackToAppend?: RagFeedbackItem) {
    if (!canManage) return;
    setErrorMsg(null);
    setNotice(null);
    setConfirmingAction(null);

    let target: RagPortalDoc | null = detailCache[docId] ?? docsById.get(docId) ?? null;
    if ((!target || !target.markdown.trim()) && onFetchDocDetail) {
      setFetchingDocId(docId);
      try {
        target = await onFetchDocDetail(docId);
        if (target) {
          setDetailCache((prev) => ({ ...prev, [target!.id]: target! }));
        }
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : "문서 원문을 불러오지 못했습니다.");
        setFetchingDocId(null);
        return;
      } finally {
        setFetchingDocId(null);
      }
    }

    if (!target) {
      setErrorMsg("편집할 문서를 찾을 수 없습니다.");
      return;
    }

    openEdit(target, feedbackToAppend);
  }

  function openEdit(doc: RagPortalDoc, feedbackToAppend?: RagFeedbackItem) {
    if (!canManage) return;
    setErrorMsg(null);
    setNotice(null);
    setConfirmingAction(null);
    setDetailsOpen(metadataFields.some((f) => f.required));
    setTitle(doc.title);
    setCategory(doc.category || normalizedCategories[0] || "일반");
    setMetadataValues(buildInitialMetadata(doc));
    if (feedbackToAppend) {
      setMarkdown(
        `${doc.markdown.trim()}\n\n## 추가 안내\n질문 "${feedbackToAppend.question}"에 대한 기준을 입력해 주세요.`,
      );
      setPendingFeedbackId(feedbackToAppend.id);
    } else {
      setMarkdown(doc.markdown);
      setPendingFeedbackId(undefined);
    }
    setMobileEditorTab("edit");
    setView({ kind: "edit", docId: doc.id });
  }

  function openCreate(fromFeedback?: RagFeedbackItem) {
    if (!canManage) return;
    setErrorMsg(null);
    setNotice(null);
    setConfirmingAction(null);
    setDetailsOpen(metadataFields.some((f) => f.required));
    if (fromFeedback) {
      const compactTitle = fromFeedback.question.replace(/[?？!]+$/, "").slice(0, 26);
      setTitle(`${compactTitle} 안내`);
      setMarkdown(
        `## 개요\n"${fromFeedback.question}" 문의에 대한 기준과 절차를 구체적으로 입력해 주세요.\n\n## 세부 안내\n적용 조건과 참고 사항을 작성해 주세요.`,
      );
      setPendingFeedbackId(fromFeedback.id);
    } else {
      setTitle(defaultDraft?.title ?? "");
      setMarkdown(defaultDraft?.markdown ?? DEFAULT_MARKDOWN_TEMPLATE);
      setPendingFeedbackId(undefined);
    }
    setCategory(defaultDraft?.category ?? normalizedCategories[0] ?? "일반");
    setMetadataValues(buildInitialMetadata());
    setMobileEditorTab("edit");
    setView({ kind: "create" });
  }

  function insertSnippet(snippet: string) {
    const el = editorTextareaRef.current;
    if (!el) {
      setMarkdown((prev) => `${prev}${prev.endsWith("\n") ? "" : "\n\n"}${snippet}`);
      return;
    }
    const start = el.selectionStart ?? markdown.length;
    const end = el.selectionEnd ?? markdown.length;
    const before = markdown.slice(0, start);
    const after = markdown.slice(end);
    setMarkdown(`${before}${snippet}${after}`);
    queueMicrotask(() => {
      el.focus();
      const cursor = before.length + snippet.length;
      el.setSelectionRange(cursor, cursor);
    });
  }

  function wrapBoldSelection() {
    const el = editorTextareaRef.current;
    if (!el) return;
    const start = el.selectionStart ?? 0;
    const end = el.selectionEnd ?? 0;
    const selected = markdown.slice(start, end) || "강조할 내용";
    const wrapped = `**${selected}**`;
    setMarkdown(`${markdown.slice(0, start)}${wrapped}${markdown.slice(end)}`);
    queueMicrotask(() => {
      el.focus();
      el.setSelectionRange(start + 2, start + 2 + selected.length);
    });
  }

  async function handleFileUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    setErrorMsg(null);
    setUploadingFile(true);
    try {
      if (onParseUploadedFile) {
        const parsed = await onParseUploadedFile(file);
        if (parsed.title && (view.kind === "create" || !title.trim())) {
          setTitle(parsed.title);
        }
        setMarkdown(parsed.markdown);
      } else {
        const text = await file.text();
        if (!title.trim()) {
          setTitle(file.name.replace(/\.[^.]+$/, ""));
        }
        setMarkdown(text);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "문서 파일을 읽어오지 못했습니다.");
    } finally {
      setUploadingFile(false);
    }
  }

  function buildMetadataPayload(): Record<string, unknown> {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(metadataValues)) {
      if (v.trim()) out[k] = v.trim();
    }
    return out;
  }

  async function handleSubmitEdit(e: React.FormEvent) {
    e.preventDefault();
    if (!canManage || !onSaveAction || !activeDoc) return;
    setErrorMsg(null);
    if (!validateEditorFields()) return;
    const metaPayload = buildMetadataPayload();
    try {
      const res = await onSaveAction({
        action: "update_doc",
        docId: activeDoc.id,
        title: title.trim(),
        category,
        department: typeof metaPayload.department === "string" ? metaPayload.department : activeDoc.department,
        contact: typeof metaPayload.contact === "string" ? metaPayload.contact : activeDoc.contact,
        menuPath: typeof metaPayload.menuPath === "string" ? metaPayload.menuPath : activeDoc.menuPath,
        metadata: metaPayload,
        markdown,
        resolveFeedbackId: pendingFeedbackId,
      });
      if (res.document) {
        setDetailCache((prev) => ({ ...prev, [res.document!.id]: res.document! }));
      } else {
        setDetailCache((prev) => {
          const next = { ...prev };
          delete next[activeDoc.id];
          return next;
        });
      }
      setPendingFeedbackId(undefined);
      setNotice({
        message: `'${title.trim()}' 변경 내용이 반영되었습니다.`,
        suggestedQuestion: res.suggestedQuestion,
      });
      setView({ kind: "read", docId: activeDoc.id });
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "문서를 저장하지 못했습니다.");
    }
  }

  async function handleSubmitCreate(e: React.FormEvent) {
    e.preventDefault();
    if (!canManage || !onSaveAction) return;
    setErrorMsg(null);
    if (!validateEditorFields()) return;
    const metaPayload = buildMetadataPayload();
    try {
      const res = await onSaveAction({
        action: "add_doc",
        title: title.trim(),
        category,
        department: typeof metaPayload.department === "string" ? metaPayload.department : "",
        contact: typeof metaPayload.contact === "string" ? metaPayload.contact : "",
        menuPath: typeof metaPayload.menuPath === "string" ? metaPayload.menuPath : "",
        metadata: metaPayload,
        markdown,
        resolveFeedbackId: pendingFeedbackId,
      });
      if (res.document) {
        setDetailCache((prev) => ({ ...prev, [res.document!.id]: res.document! }));
      }
      setPendingFeedbackId(undefined);
      setNotice({
        message: `'${title.trim()}' 문서가 등록되어 답변 근거에 포함되었습니다.`,
        suggestedQuestion: res.suggestedQuestion,
      });
      const nextId = res.docId ?? res.document?.id;
      setView(nextId ? { kind: "read", docId: nextId } : { kind: "list" });
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "새 문서를 등록하지 못했습니다.");
    }
  }

  async function handleToggleStatus(doc: RagPortalDoc) {
    if (!canManage || !onSaveAction) return;
    setErrorMsg(null);
    const nextStatus: RagDocStatus = doc.status === "published" ? "withdrawn" : "published";
    try {
      const res = await onSaveAction({
        action: "toggle_status",
        docId: doc.id,
        status: nextStatus,
      });
      if (res.document) {
        setDetailCache((prev) => ({ ...prev, [res.document!.id]: res.document! }));
      } else {
        setDetailCache((prev) => ({
          ...prev,
          [doc.id]: { ...doc, status: nextStatus },
        }));
      }
      setNotice({
        message:
          nextStatus === "published"
            ? `'${doc.title}' 문서를 다시 게시했습니다.`
            : `'${doc.title}' 문서를 답변 근거에서 제외했습니다.`,
      });
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "게시 상태를 변경하지 못했습니다.");
    }
  }

  async function handleConfirmDeleteOrRestore(doc: RagPortalDoc) {
    if (!canManage || !onSaveAction) return;
    setErrorMsg(null);
    setConfirmingAction(null);
    try {
      const res = await onSaveAction({
        action: "delete_doc",
        docId: doc.id,
      });
      if (res.document) {
        setDetailCache((prev) => ({ ...prev, [res.document!.id]: res.document! }));
        setNotice({
          message: `'${doc.title}' 문서를 원본으로 복원했습니다.`,
          suggestedQuestion: res.suggestedQuestion,
        });
        setView({ kind: "read", docId: doc.id });
      } else {
        setDetailCache((prev) => {
          const next = { ...prev };
          delete next[doc.id];
          return next;
        });
        setNotice({
          message: `'${doc.title}' 문서를 삭제했습니다.`,
          suggestedQuestion: res.suggestedQuestion,
        });
        setView({ kind: "list" });
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "문서 처리에 실패했습니다.");
    }
  }

  async function handleConfirmResetDocs() {
    if (!canManage || !onSaveAction) return;
    setErrorMsg(null);
    setConfirmingAction(null);
    try {
      const res = await onSaveAction({ action: "reset" });
      setDetailCache({});
      setView({ kind: "list" });
      setNotice({
        message: "기본 문서 상태로 복원했습니다.",
        suggestedQuestion: res.suggestedQuestion,
      });
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "기본 문서 복원에 실패했습니다.");
    }
  }

  const isWide = view.kind === "edit" || view.kind === "create";
  const isDetailLoading =
    Boolean(loadingDetail) || (Boolean(activeDocId) && fetchingDocId === activeDocId);

  return (
    <div ref={studioTopRef} className="flex-1 overflow-y-auto" style={{ backgroundColor: theme.canvasBg }}>
      <div
        className={`mx-auto w-full px-4 py-7 sm:px-8 sm:py-9 ${
          isWide ? "max-w-[1400px]" : "max-w-[1080px]"
        }`}
      >
        {/* Top contextual breadcrumb */}
        <div className="mb-6 flex flex-wrap items-center justify-between gap-3">
          <div className="grid gap-1">
            <p className="text-xs font-bold tracking-wide" style={{ color: theme.accent }}>
              {copy.eyebrow}
            </p>
            <h1 className="text-2xl font-bold tracking-tight text-slate-950">
              {view.kind === "list"
                ? copy.listTitle
                : view.kind === "feedback"
                  ? copy.feedbackTitle
                  : view.kind === "create"
                    ? copy.createTitle
                    : view.kind === "edit"
                      ? copy.editTitle
                      : activeDoc?.title ?? copy.detailFallbackTitle}
            </h1>
            {view.kind === "list" || view.kind === "feedback" ? (
              <p className="text-sm text-slate-600">{copy.listDescription}</p>
            ) : null}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {view.kind !== "list" && view.kind !== "feedback" ? (
              <button
                type="button"
                onClick={() => {
                  setErrorMsg(null);
                  setConfirmingAction(null);
                  setView({ kind: "list" });
                }}
                className="inline-flex min-h-10 cursor-pointer items-center gap-1.5 rounded-xl border border-slate-300 bg-white px-3.5 text-xs font-semibold text-slate-700 transition-colors hover:border-slate-400 hover:bg-slate-50"
              >
                <ArrowLeft className="size-3.5" aria-hidden="true" />
                <span>{copy.backToListLabel}</span>
              </button>
            ) : null}

            {!canManage && onRequestUnlockWrite && (view.kind === "list" || view.kind === "read") ? (
              <button
                type="button"
                onClick={onRequestUnlockWrite}
                className="inline-flex min-h-10 cursor-pointer items-center gap-1.5 rounded-xl border border-slate-300 bg-white px-3.5 text-xs font-semibold text-slate-700 transition-colors hover:border-slate-400 hover:bg-slate-50"
              >
                <LockOpen className="size-3.5" aria-hidden="true" />
                <span>{copy.unlockWriteLabel}</span>
              </button>
            ) : null}

            {canManage && onLockWrite && (view.kind === "list" || view.kind === "read") ? (
              <button
                type="button"
                onClick={onLockWrite}
                className="inline-flex min-h-10 cursor-pointer items-center gap-1.5 rounded-xl border border-slate-300 bg-white px-3.5 text-xs font-semibold text-slate-700 transition-colors hover:border-slate-400 hover:bg-slate-50"
              >
                <Lock className="size-3.5" aria-hidden="true" />
                <span>편집 잠금</span>
              </button>
            ) : null}

            {canManage && (view.kind === "list" || view.kind === "feedback") ? (
              <>
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => openCreate()}
                  style={{ backgroundColor: theme.accent }}
                  className="inline-flex min-h-10 cursor-pointer items-center gap-1.5 rounded-xl px-4 text-xs font-semibold text-white transition-colors hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  <FilePlus2 className="size-3.5" aria-hidden="true" />
                  <span>{copy.createButtonLabel}</span>
                </button>
                {showResetButton ? (
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => setConfirmingAction({ kind: "reset" })}
                    className="inline-flex min-h-10 cursor-pointer items-center gap-1.5 rounded-xl border border-slate-300 bg-white px-3.5 text-xs font-semibold text-slate-700 transition-colors hover:border-slate-400 hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    <RotateCcw className="size-3.5" aria-hidden="true" />
                    <span>{copy.resetButtonLabel}</span>
                  </button>
                ) : null}
              </>
            ) : null}

            <button
              type="button"
              onClick={() => onBackToChat()}
              className="inline-flex min-h-10 cursor-pointer items-center gap-1.5 rounded-xl border border-slate-300 bg-white px-3.5 text-xs font-semibold text-slate-800 transition-colors hover:border-slate-400 hover:bg-slate-50"
            >
              <span>{copy.backToChatLabel}</span>
              <ArrowRight className="size-3.5" aria-hidden="true" />
            </button>
          </div>
        </div>

        {/* Inline confirmation guard for destructive actions */}
        {confirmingAction ? (
          <div
            role="alertdialog"
            aria-label="작업 확인"
            className="mb-5 flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-amber-300 bg-amber-50 px-4 py-3 text-sm text-amber-950"
          >
            <p className="font-medium">
              {confirmingAction.kind === "reset"
                ? "수정하거나 새로 추가한 문서를 모두 되돌리고 기본 문서로 복원할까요?"
                : confirmingAction.doc.isCustom
                  ? `'${confirmingAction.doc.title}' 문서를 완전히 삭제할까요?`
                  : `'${confirmingAction.doc.title}' 문서를 기본 원본으로 복원할까요?`}
            </p>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setConfirmingAction(null)}
                className="inline-flex min-h-8 cursor-pointer items-center rounded-lg border border-slate-300 bg-white px-3 text-xs font-semibold text-slate-700 hover:bg-slate-50"
              >
                취소
              </button>
              <button
                type="button"
                disabled={busy}
                onClick={() => {
                  if (confirmingAction.kind === "reset") {
                    void handleConfirmResetDocs();
                  } else {
                    void handleConfirmDeleteOrRestore(confirmingAction.doc);
                  }
                }}
                className="inline-flex min-h-8 cursor-pointer items-center rounded-lg bg-red-700 px-3 text-xs font-semibold text-white hover:bg-red-800 disabled:opacity-50"
              >
                {confirmingAction.kind === "reset"
                  ? "복원 실행"
                  : confirmingAction.doc.isCustom
                    ? "삭제 실행"
                    : "원본 복원"}
              </button>
            </div>
          </div>
        ) : null}

        {/* Optional Section switcher between Docs & Feedback Queue */}
        {enableFeedbackQueue && (view.kind === "list" || view.kind === "feedback") ? (
          <div className="mb-5 flex flex-wrap gap-2" role="tablist" aria-label="문서 보기 전환">
            <button
              type="button"
              role="tab"
              aria-selected={view.kind === "list"}
              onClick={() => {
                setErrorMsg(null);
                setView({ kind: "list" });
              }}
              style={
                view.kind === "list"
                  ? {
                      borderColor: theme.accent,
                      backgroundColor: theme.accentSoft,
                      color: theme.accent,
                    }
                  : undefined
              }
              className={`inline-flex min-h-9 cursor-pointer items-center gap-1.5 rounded-xl border px-3.5 text-xs font-semibold transition-colors ${
                view.kind === "list"
                  ? "hover:opacity-85"
                  : "border-slate-200 bg-white text-slate-700 hover:border-slate-400 hover:bg-slate-50"
              }`}
            >
              <span>등록 문서 ({effectiveTotal})</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={view.kind === "feedback"}
              onClick={() => {
                setErrorMsg(null);
                setView({ kind: "feedback" });
              }}
              style={
                view.kind === "feedback"
                  ? {
                      borderColor: theme.accent,
                      backgroundColor: theme.accentSoft,
                      color: theme.accent,
                    }
                  : undefined
              }
              className={`inline-flex min-h-9 cursor-pointer items-center gap-1.5 rounded-xl border px-3.5 text-xs font-semibold transition-colors ${
                view.kind === "feedback"
                  ? "hover:opacity-85"
                  : "border-slate-200 bg-white text-slate-700 hover:border-slate-400 hover:bg-slate-50"
              }`}
            >
              <MessageSquareWarning className="size-3.5" aria-hidden="true" />
              <span>{copy.feedbackTitle}</span>
              {openFeedbacks.length > 0 ? (
                <span className="rounded-full bg-amber-600 px-1.5 py-0.5 text-[10px] font-bold leading-none text-white">
                  {openFeedbacks.length}
                </span>
              ) : null}
            </button>
          </div>
        ) : null}

        {/* Post-save notice banner */}
        {notice ? (
          <div
            role="status"
            className="mb-5 flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-emerald-200 bg-emerald-50/90 px-4 py-3 text-sm text-emerald-950"
          >
            <div className="flex items-center gap-2">
              <CheckCircle2 className="size-4 shrink-0 text-emerald-700" aria-hidden="true" />
              <span className="font-medium">{notice.message}</span>
            </div>
            <button
              type="button"
              onClick={() => onBackToChat(notice.suggestedQuestion)}
              style={{ backgroundColor: theme.accent }}
              className="inline-flex min-h-9 cursor-pointer items-center gap-1.5 rounded-lg px-3.5 text-xs font-semibold text-white transition-colors hover:opacity-90"
            >
              <span>바뀐 내용 질문하기</span>
              <ArrowRight className="size-3.5" aria-hidden="true" />
            </button>
          </div>
        ) : null}

        {errorMsg ? (
          <div
            role="alert"
            className="mb-5 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-xs font-medium text-red-800"
          >
            {errorMsg}
          </div>
        ) : null}

        {/* VIEW 1: Clean List Table */}
        {view.kind === "list" ? (
          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs sm:p-7">
            <div className="mb-5 flex flex-wrap items-end justify-between gap-3">
              <div className="flex flex-1 flex-wrap items-center gap-2.5">
                <div className="relative min-w-[220px] max-w-md flex-1">
                  <Search
                    className="pointer-events-none absolute left-3 top-3 size-4 text-slate-400"
                    aria-hidden="true"
                  />
                  <input
                    type="search"
                    value={searchText}
                    onChange={(e) => {
                      setSearchText(e.target.value);
                      if (!isServerPaged) setClientPageOffset(0);
                    }}
                    placeholder={copy.searchPlaceholder}
                    aria-label="등록 문서 검색"
                    className="min-h-10 w-full rounded-xl border border-slate-300 bg-white pl-9 pr-3 text-sm text-slate-900 placeholder:text-slate-400 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-slate-900"
                  />
                </div>
                {extraToolbarFilters}
                {normalizedCategories.length > 1 ? (
                  <select
                    aria-label={copy.categoryFilterLabel}
                    value={categoryFilter}
                    onChange={(e) => {
                      setCategoryFilter(e.target.value);
                      if (!isServerPaged) setClientPageOffset(0);
                    }}
                    className="min-h-10 cursor-pointer rounded-xl border border-slate-300 bg-white px-3 text-sm text-slate-800 hover:border-slate-400 hover:bg-slate-50"
                  >
                    <option value="전체">{copy.categoryAllLabel}</option>
                    {normalizedCategories.map((cat) => (
                      <option key={cat} value={cat}>
                        {cat}
                      </option>
                    ))}
                  </select>
                ) : null}
                <select
                  aria-label="게시 상태 필터"
                  value={statusFilter}
                  onChange={(e) => {
                    setStatusFilter(e.target.value as RagDocStatus | "all");
                    if (!isServerPaged) setClientPageOffset(0);
                  }}
                  className="min-h-10 cursor-pointer rounded-xl border border-slate-300 bg-white px-3 text-sm text-slate-800 hover:border-slate-400 hover:bg-slate-50"
                >
                  <option value="all">{copy.statusAllLabel}</option>
                  <option value="published">{copy.publishedLabel}</option>
                  <option value="withdrawn">{copy.withdrawnLabel}</option>
                </select>
              </div>
              <p className="text-xs tabular-nums text-slate-500">
                게시 중 {indexMeta.publishedDocs.toLocaleString("ko-KR")}건
                {indexMeta.publishedSections > 0
                  ? ` · 검색 구간 ${indexMeta.publishedSections.toLocaleString("ko-KR")}개`
                  : ""}
              </p>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left text-sm">
                <thead>
                  <tr className="border-b border-slate-200 bg-slate-50/80 text-xs font-semibold text-slate-500">
                    <th scope="col" className="px-3.5 py-3">
                      {copy.titleFieldLabel}
                    </th>
                    <th scope="col" className="px-3.5 py-3">
                      {copy.categoryFieldLabel}
                    </th>
                    {listMetadataFields.map((field) => (
                      <th key={field.key} scope="col" className="px-3.5 py-3">
                        {field.label}
                      </th>
                    ))}
                    <th scope="col" className="px-3.5 py-3">
                      답변 사용
                    </th>
                    <th scope="col" className="px-3.5 py-3">
                      최근 갱신
                    </th>
                    {canManage ? (
                      <th scope="col" className="px-3.5 py-3 text-right">
                        관리
                      </th>
                    ) : null}
                  </tr>
                </thead>
                <tbody>
                  {loadingList ? (
                    <tr>
                      <td
                        colSpan={4 + listMetadataFields.length + (canManage ? 1 : 0)}
                        className="px-4 py-10 text-center text-sm text-slate-500"
                      >
                        문서 목록을 불러오고 있습니다…
                      </td>
                    </tr>
                  ) : visibleItems.length === 0 ? (
                    <tr>
                      <td
                        colSpan={4 + listMetadataFields.length + (canManage ? 1 : 0)}
                        className="px-4 py-10 text-center text-sm text-slate-500"
                      >
                        {copy.emptyListMessage}
                      </td>
                    </tr>
                  ) : (
                    visibleItems.map((item) => (
                      <tr
                        key={item.id}
                        className="border-b border-slate-100 transition-colors hover:bg-slate-50/80"
                      >
                        <th scope="row" className="px-3.5 py-4 font-semibold text-slate-900">
                          <button
                            type="button"
                            onClick={() => {
                              setErrorMsg(null);
                              setConfirmingAction(null);
                              setView({ kind: "read", docId: item.id });
                            }}
                            style={{ color: theme.accent }}
                            className="cursor-pointer rounded text-left font-semibold underline decoration-transparent underline-offset-4 transition-colors hover:bg-slate-100 hover:decoration-current"
                          >
                            {item.title}
                          </button>
                          <p className="mt-1 text-xs font-normal text-slate-500">
                            {item.version}
                            {typeof item.sectionCount === "number" && item.sectionCount > 0
                              ? ` · ${item.sectionCount}개 항목`
                              : ""}
                            {item.summary ? ` · ${item.summary.slice(0, 64)}` : ""}
                          </p>
                        </th>
                        <td className="px-3.5 py-4 text-xs text-slate-700">{item.category}</td>
                        {listMetadataFields.map((field) => (
                          <td key={field.key} className="px-3.5 py-4 text-xs text-slate-700">
                            {readMetadataValue(item, field.key) || "-"}
                          </td>
                        ))}
                        <td className="px-3.5 py-4">
                          <span
                            className={`inline-flex items-center rounded-full px-2.5 py-1 text-xs font-semibold ${
                              item.status === "published"
                                ? "bg-emerald-50 text-emerald-800"
                                : "bg-amber-50 text-amber-800"
                            }`}
                          >
                            {item.status === "published"
                              ? copy.publishedLabel
                              : copy.withdrawnLabel}
                          </span>
                        </td>
                        <td className="whitespace-nowrap px-3.5 py-4 text-xs text-slate-500">
                          {item.updated || "-"}
                        </td>
                        {canManage ? (
                          <td className="px-3.5 py-4 text-right">
                            <button
                              type="button"
                              disabled={busy}
                              onClick={() => void openEditById(item.id)}
                              className="inline-flex min-h-8 cursor-pointer items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 text-xs font-semibold text-slate-700 transition-colors hover:border-slate-400 hover:bg-slate-100 disabled:opacity-50"
                            >
                              <FilePenLine className="size-3.5" aria-hidden="true" />
                              <span>{copy.editButtonLabel}</span>
                            </button>
                          </td>
                        ) : null}
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>

            {/* Pagination bar */}
            {effectiveTotal > pageLimit ? (
              <div className="mt-5 flex flex-wrap items-center justify-between gap-3 border-t border-slate-100 pt-4 text-xs text-slate-600">
                <span>
                  전체 {effectiveTotal.toLocaleString("ko-KR")}건 중{" "}
                  {(effectiveOffset + 1).toLocaleString("ko-KR")}-
                  {Math.min(effectiveOffset + pageLimit, effectiveTotal).toLocaleString("ko-KR")}
                </span>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    disabled={!hasPrevPage || loadingList}
                    onClick={() => goToPage(effectiveOffset - pageLimit)}
                    className="inline-flex min-h-8 cursor-pointer items-center gap-1 rounded-lg border border-slate-300 bg-white px-2.5 text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-45"
                  >
                    <ChevronLeft className="size-3.5" aria-hidden="true" />
                    <span>이전</span>
                  </button>
                  <button
                    type="button"
                    disabled={!hasNextPage || loadingList}
                    onClick={() => goToPage(effectiveOffset + pageLimit)}
                    className="inline-flex min-h-8 cursor-pointer items-center gap-1 rounded-lg border border-slate-300 bg-white px-2.5 text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-45"
                  >
                    <span>다음</span>
                    <ChevronRight className="size-3.5" aria-hidden="true" />
                  </button>
                </div>
              </div>
            ) : null}
          </div>
        ) : null}

        {/* VIEW 1.5: Optional Feedback Gap Queue */}
        {enableFeedbackQueue && view.kind === "feedback" ? (
          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs sm:p-7">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-3">
              <h2 className="text-base font-bold text-slate-900">미응답 · 보완 요청 내역</h2>
              <span className="text-xs text-slate-500">
                미해결 {openFeedbacks.length}건 / 전체 {feedbackItems.length}건
              </span>
            </div>

            {feedbackItems.length === 0 ? (
              <div className="rounded-xl border border-dashed border-slate-300 px-5 py-10 text-center">
                <p className="text-sm font-semibold text-slate-800">
                  보완이 필요한 질문이 아직 없습니다.
                </p>
                <p className="mt-1 text-xs text-slate-500">
                  등록 문서에 없는 질문이나 보완 요청이 접수되면 여기에 표시됩니다.
                </p>
              </div>
            ) : (
              <ul className="grid gap-3">
                {feedbackItems.map((item) => (
                  <li
                    key={item.id}
                    className={`rounded-xl border p-4 ${
                      item.status === "resolved"
                        ? "border-slate-200 bg-slate-50/70 opacity-75"
                        : "border-amber-200 bg-amber-50/40"
                    }`}
                  >
                    <div className="flex flex-wrap items-start justify-between gap-3">
                      <div className="grid gap-1">
                        <div className="flex flex-wrap items-center gap-2">
                          <span
                            className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
                              item.status === "resolved"
                                ? "bg-emerald-100 text-emerald-800"
                                : item.reason === "insufficient"
                                  ? "bg-amber-100 text-amber-900"
                                  : "bg-sky-100 text-sky-900"
                            }`}
                          >
                            {item.status === "resolved"
                              ? "문서 반영 완료"
                              : item.reason === "insufficient"
                                ? "근거 부족 미응답"
                                : "사용자 보완 요청"}
                          </span>
                          <span className="text-xs text-slate-500">
                            {item.createdAt.slice(0, 10)}
                          </span>
                        </div>
                        <p className="text-sm font-semibold text-slate-900">{item.question}</p>
                        {item.note ? (
                          <p className="text-xs text-slate-600">요청 메모: {item.note}</p>
                        ) : null}
                      </div>

                      {canManage && item.status === "open" ? (
                        <div className="flex flex-wrap items-center gap-1.5">
                          <button
                            type="button"
                            onClick={() => openCreate(item)}
                            style={{ backgroundColor: theme.accent }}
                            className="inline-flex min-h-8 cursor-pointer items-center gap-1 rounded-lg px-3 text-xs font-semibold text-white transition-colors hover:opacity-90"
                          >
                            <FilePlus2 className="size-3.5" aria-hidden="true" />
                            <span>새 문서로 등록</span>
                          </button>
                          {allListItems.length > 0 ? (
                            <div className="flex flex-wrap items-center gap-1.5">
                              <select
                                aria-label="보완할 기존 문서 선택"
                                value={
                                  targetDocByFeedback[item.id] ??
                                  resolveSuggestedDocId(item.question)
                                }
                                onChange={(e) =>
                                  setTargetDocByFeedback((prev) => ({
                                    ...prev,
                                    [item.id]: e.target.value,
                                  }))
                                }
                                className="min-h-8 max-w-[175px] cursor-pointer truncate rounded-lg border border-slate-300 bg-white px-2 text-xs text-slate-700 hover:border-slate-400 hover:bg-slate-50"
                              >
                                {allListItems.map((doc) => (
                                  <option key={doc.id} value={doc.id}>
                                    {doc.title}
                                  </option>
                                ))}
                              </select>
                              <button
                                type="button"
                                onClick={() => {
                                  const chosenId =
                                    targetDocByFeedback[item.id] ??
                                    resolveSuggestedDocId(item.question);
                                  if (chosenId) void openEditById(chosenId, item);
                                }}
                                className="inline-flex min-h-8 cursor-pointer items-center gap-1 rounded-lg border border-slate-300 bg-white px-2.5 text-xs font-semibold text-slate-700 transition-colors hover:border-slate-400 hover:bg-slate-50"
                              >
                                <FilePenLine className="size-3.5" aria-hidden="true" />
                                <span>기존 문서 보완</span>
                              </button>
                            </div>
                          ) : null}
                          {onResolveFeedback ? (
                            <button
                              type="button"
                              onClick={() => void onResolveFeedback(item.id)}
                              className="inline-flex min-h-8 cursor-pointer items-center rounded-lg border border-slate-200 bg-white px-2.5 text-xs font-medium text-slate-600 transition-colors hover:bg-slate-100"
                            >
                              완료 처리
                            </button>
                          ) : null}
                        </div>
                      ) : null}
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </div>
        ) : null}

        {/* VIEW 2: Document Reader */}
        {view.kind === "read" ? (
          isDetailLoading && !activeDoc ? (
            <div className="rounded-2xl border border-slate-200 bg-white p-10 text-center text-sm text-slate-500 shadow-2xs">
              문서 원문을 불러오고 있습니다…
            </div>
          ) : activeDoc ? (
            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs sm:p-7">
              <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-200 pb-5">
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <span
                      className={`inline-flex rounded-full px-2.5 py-0.5 text-xs font-semibold ${
                        activeDoc.status === "published"
                          ? "bg-emerald-50 text-emerald-800"
                          : "bg-amber-50 text-amber-800"
                      }`}
                    >
                      {activeDoc.status === "published"
                        ? copy.publishedLabel
                        : copy.withdrawnLabel}
                    </span>
                    <span className="text-xs font-medium text-slate-500">
                      {activeDoc.version}
                      {activeDoc.updated ? ` · 갱신 ${activeDoc.updated}` : ""}
                    </span>
                  </div>
                  <h2 className="mt-2 text-xl font-bold text-slate-950">{activeDoc.title}</h2>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={() =>
                      onBackToChat(
                        buildDocQuestion
                          ? buildDocQuestion(activeDoc)
                          : `'${activeDoc.title}' 문서의 핵심 내용을 요약해 주세요.`,
                      )
                    }
                    style={{ backgroundColor: theme.accent }}
                    className="inline-flex min-h-10 cursor-pointer items-center gap-1.5 rounded-xl px-4 text-xs font-semibold text-white transition-colors hover:opacity-90"
                  >
                    <MessageSquare className="size-3.5" aria-hidden="true" />
                    <span>{copy.askAboutDocLabel}</span>
                  </button>

                  {canManage ? (
                    <>
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => openEdit(activeDoc)}
                        className="inline-flex min-h-10 cursor-pointer items-center gap-1.5 rounded-xl border border-slate-300 bg-white px-3.5 text-xs font-semibold text-slate-800 transition-colors hover:border-slate-400 hover:bg-slate-50 disabled:opacity-50"
                      >
                        <FilePenLine className="size-3.5" aria-hidden="true" />
                        <span>본문 편집</span>
                      </button>
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => void handleToggleStatus(activeDoc)}
                        className={`inline-flex min-h-10 cursor-pointer items-center rounded-xl border px-3.5 text-xs font-semibold transition-colors disabled:opacity-50 ${
                          activeDoc.status === "published"
                            ? "border-amber-300 bg-white text-amber-900 hover:bg-amber-50"
                            : "border-emerald-300 bg-emerald-50 text-emerald-900 hover:bg-emerald-100"
                        }`}
                      >
                        {activeDoc.status === "published" ? copy.withdrawnLabel : "다시 게시"}
                      </button>
                      {activeDoc.isCustom || activeDoc.isModified ? (
                        <button
                          type="button"
                          disabled={busy}
                          onClick={() => setConfirmingAction({ kind: "delete", doc: activeDoc })}
                          className="inline-flex min-h-10 cursor-pointer items-center gap-1 rounded-xl border border-red-200 bg-white px-3 text-xs font-semibold text-red-700 transition-colors hover:border-red-300 hover:bg-red-50 disabled:opacity-50"
                        >
                          {activeDoc.isCustom ? (
                            <>
                              <Trash2 className="size-3.5" aria-hidden="true" />
                              <span>{copy.deleteButtonLabel}</span>
                            </>
                          ) : (
                            <>
                              <RotateCcw className="size-3.5" aria-hidden="true" />
                              <span>{copy.restoreButtonLabel}</span>
                            </>
                          )}
                        </button>
                      ) : null}
                    </>
                  ) : null}
                </div>
              </div>

              <div className="mt-6 grid gap-7 lg:grid-cols-[minmax(0,1fr)_260px]">
                <article className="min-w-0">
                  <RagMarkdown
                    text={activeDoc.markdown}
                    highlightHeading=""
                    accentColor={theme.accent}
                    accentSoftColor={theme.accentSoft}
                  />
                </article>

                <aside className="self-start rounded-2xl border border-slate-200/80 bg-slate-50/80 p-4 text-xs">
                  <h3 className="text-sm font-bold text-slate-900">문서 정보</h3>
                  <dl className="mt-3 grid gap-2.5">
                    <div>
                      <dt className="text-slate-500">{copy.categoryFieldLabel}</dt>
                      <dd className="mt-0.5 font-semibold text-slate-900">{activeDoc.category}</dd>
                    </div>
                    <div>
                      <dt className="text-slate-500">버전</dt>
                      <dd className="mt-0.5 font-semibold text-slate-900">
                        {activeDoc.version}
                        {activeDoc.updated ? ` (${activeDoc.updated})` : ""}
                      </dd>
                    </div>
                    {detailMetadataFields.map((field) => {
                      const val = readMetadataValue(activeDoc, field.key);
                      if (!val) return null;
                      return (
                        <div key={field.key}>
                          <dt className="text-slate-500">{field.label}</dt>
                          <dd className="mt-0.5 leading-relaxed text-slate-800">{val}</dd>
                        </div>
                      );
                    })}
                    {detailMetadataFields.length === 0 && activeDoc.department ? (
                      <div>
                        <dt className="text-slate-500">담당</dt>
                        <dd className="mt-0.5 font-semibold text-slate-900">
                          {activeDoc.department}
                        </dd>
                      </div>
                    ) : null}
                    {detailMetadataFields.length === 0 && activeDoc.contact ? (
                      <div>
                        <dt className="text-slate-500">문의처</dt>
                        <dd className="mt-0.5 leading-relaxed text-slate-800">
                          {activeDoc.contact}
                        </dd>
                      </div>
                    ) : null}
                  </dl>
                </aside>
              </div>
            </div>
          ) : (
            <div className="rounded-2xl border border-slate-200 bg-white p-10 text-center text-sm text-slate-500 shadow-2xs">
              선택한 문서를 불러올 수 없습니다.
            </div>
          )
        ) : null}

        {/* VIEW 3: Split Markdown Editor + Formatting Toolbar + File Upload */}
        {canManage && (view.kind === "edit" || view.kind === "create") ? (
          <form
            noValidate
            onSubmit={view.kind === "edit" ? handleSubmitEdit : handleSubmitCreate}
            className="grid gap-5 rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs sm:p-6"
          >
            <div className="grid gap-4 sm:grid-cols-3">
              <label className="grid gap-1.5 text-xs font-semibold text-slate-700 sm:col-span-2">
                <span>{copy.titleFieldLabel}</span>
                <input
                  value={title}
                  onChange={(e) => setTitle(e.target.value)}
                  placeholder={copy.titlePlaceholder}
                  className="min-h-10 rounded-xl border border-slate-300 px-3 text-sm font-normal text-slate-900 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-slate-900"
                />
              </label>

              <label className="grid gap-1.5 text-xs font-semibold text-slate-700">
                <span>{copy.categoryFieldLabel}</span>
                <select
                  value={category}
                  onChange={(e) => setCategory(e.target.value)}
                  className="min-h-10 cursor-pointer rounded-xl border border-slate-300 bg-white px-3 text-sm font-normal text-slate-900 hover:border-slate-400 hover:bg-slate-50"
                >
                  {normalizedCategories.map((cat) => (
                    <option key={cat} value={cat}>
                      {cat}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            {metadataFields.length > 0 ? (
              <details
                open={detailsOpen}
                onToggle={(e) => setDetailsOpen(e.currentTarget.open)}
                className="rounded-xl border border-slate-200 bg-slate-50/70 px-4 py-2.5"
              >
                <summary className="cursor-pointer text-xs font-semibold text-slate-700">
                  {copy.metadataSummaryLabel}
                </summary>
                <div className="mt-3 grid gap-3 pb-1 sm:grid-cols-3">
                  {metadataFields.map((field) => (
                    <label key={field.key} className="grid gap-1 text-xs font-medium text-slate-600">
                      <span>
                        {field.label}
                        {field.required ? " *" : ""}
                      </span>
                      <input
                        value={metadataValues[field.key] ?? ""}
                        onChange={(e) =>
                          setMetadataValues((prev) => ({
                            ...prev,
                            [field.key]: e.target.value,
                          }))
                        }
                        placeholder={field.placeholder}
                        className="min-h-9 rounded-lg border border-slate-300 bg-white px-3 text-xs text-slate-900"
                      />
                    </label>
                  ))}
                </div>
              </details>
            ) : null}

            {/* Mobile editor/preview switcher */}
            <div className="flex gap-2 lg:hidden" role="tablist" aria-label="편집 화면 전환">
              <button
                type="button"
                role="tab"
                aria-selected={mobileEditorTab === "edit"}
                onClick={() => setMobileEditorTab("edit")}
                className={`inline-flex min-h-9 cursor-pointer items-center gap-1.5 rounded-lg border px-3 text-xs font-semibold transition-colors ${
                  mobileEditorTab === "edit"
                    ? "border-slate-900 bg-slate-900 text-white hover:bg-slate-800"
                    : "border-slate-300 bg-white text-slate-700 hover:bg-slate-50"
                }`}
              >
                <FilePenLine className="size-3.5" aria-hidden="true" />
                <span>원문 편집</span>
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={mobileEditorTab === "preview"}
                onClick={() => setMobileEditorTab("preview")}
                className={`inline-flex min-h-9 cursor-pointer items-center gap-1.5 rounded-lg border px-3 text-xs font-semibold transition-colors ${
                  mobileEditorTab === "preview"
                    ? "border-slate-900 bg-slate-900 text-white hover:bg-slate-800"
                    : "border-slate-300 bg-white text-slate-700 hover:bg-slate-50"
                }`}
              >
                <Eye className="size-3.5" aria-hidden="true" />
                <span>미리보기</span>
              </button>
            </div>

            {/* Split Editor + Preview */}
            <div className="grid gap-4 lg:grid-cols-2">
              <div
                className={`grid content-start gap-2 ${
                  mobileEditorTab === "preview" ? "hidden lg:grid" : "grid"
                }`}
              >
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
                  <label htmlFor="rag-md-editor" className="font-semibold text-slate-800">
                    {copy.bodyFieldLabel}
                  </label>
                  <div className="flex items-center gap-2">
                    <input
                      ref={fileInputRef}
                      type="file"
                      accept=".pdf,.md,.txt,text/plain,text/markdown,application/pdf"
                      onChange={(e) => void handleFileUpload(e)}
                      className="hidden"
                    />
                    <button
                      type="button"
                      disabled={uploadingFile || busy}
                      onClick={() => fileInputRef.current?.click()}
                      className="inline-flex min-h-7 cursor-pointer items-center gap-1 rounded-lg border border-slate-300 bg-white px-2.5 text-[11px] font-semibold text-slate-700 transition-colors hover:border-slate-400 hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
                    >
                      <FileUp className="size-3.5" aria-hidden="true" />
                      <span>{uploadingFile ? "불러오는 중…" : copy.uploadButtonLabel}</span>
                    </button>
                    <span>{markdown.length.toLocaleString("ko-KR")}자</span>
                  </div>
                </div>

                {/* Mini Formatting Toolbar */}
                <div
                  className="flex flex-wrap items-center gap-1 rounded-xl border border-slate-200 bg-slate-50/90 px-2 py-1.5"
                  role="toolbar"
                  aria-label="문서 서식 도구"
                >
                  <button
                    type="button"
                    onClick={() =>
                      insertSnippet("\n\n## 새 항목 제목\n핵심 기준과 적용 조건을 적어 주세요.")
                    }
                    className="inline-flex min-h-7 cursor-pointer items-center gap-1 rounded-md px-2 text-xs font-medium text-slate-700 transition-colors hover:bg-white hover:text-slate-950"
                  >
                    <Heading2 className="size-3.5" aria-hidden="true" />
                    <span>항목 추가</span>
                  </button>
                  <button
                    type="button"
                    onClick={wrapBoldSelection}
                    className="inline-flex min-h-7 cursor-pointer items-center gap-1 rounded-md px-2 text-xs font-medium text-slate-700 transition-colors hover:bg-white hover:text-slate-950"
                  >
                    <Bold className="size-3.5" aria-hidden="true" />
                    <span>굵게</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => insertSnippet("\n- 핵심 기준:\n- 참고 사항:")}
                    className="inline-flex min-h-7 cursor-pointer items-center gap-1 rounded-md px-2 text-xs font-medium text-slate-700 transition-colors hover:bg-white hover:text-slate-950"
                  >
                    <List className="size-3.5" aria-hidden="true" />
                    <span>항목 목록</span>
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      insertSnippet(
                        "\n\n| 구분 | 기준 | 비고 |\n| --- | --- | --- |\n| 일반 항목 | 내용 입력 | 참고 |\n",
                      )
                    }
                    className="inline-flex min-h-7 cursor-pointer items-center gap-1 rounded-md px-2 text-xs font-medium text-slate-700 transition-colors hover:bg-white hover:text-slate-950"
                  >
                    <Table2 className="size-3.5" aria-hidden="true" />
                    <span>표 넣기</span>
                  </button>
                </div>

                <textarea
                  ref={editorTextareaRef}
                  id="rag-md-editor"
                  rows={16}
                  value={markdown}
                  onChange={(e) => setMarkdown(e.target.value)}
                  className="min-h-[380px] w-full resize-y rounded-xl border border-slate-300 bg-white p-4 font-mono text-[13.5px] leading-relaxed text-slate-900 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-slate-900"
                />
                <p className="text-xs text-slate-500">{copy.bodyHelperText}</p>
              </div>

              <div
                className={`flex flex-col gap-2 ${
                  mobileEditorTab === "edit" ? "hidden lg:flex" : "flex"
                }`}
              >
                <span className="text-xs font-semibold text-slate-500">미리보기</span>
                <div className="min-h-[430px] flex-1 overflow-y-auto rounded-xl border border-slate-200 bg-[#f8fafb] p-5">
                  <h2 className="mb-4 text-lg font-bold text-slate-950">
                    {title || "문서 제목 미리보기"}
                  </h2>
                  <RagMarkdown
                    text={markdown}
                    highlightHeading=""
                    accentColor={theme.accent}
                    accentSoftColor={theme.accentSoft}
                  />
                </div>
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-end gap-2 border-t border-slate-200 pt-4">
              <button
                type="button"
                onClick={() =>
                  setView(
                    view.kind === "edit" && activeDoc
                      ? { kind: "read", docId: activeDoc.id }
                      : { kind: "list" },
                  )
                }
                className="inline-flex min-h-10 cursor-pointer items-center rounded-xl border border-slate-300 bg-white px-4 text-xs font-semibold text-slate-700 transition-colors hover:bg-slate-50"
              >
                취소
              </button>
              <button
                type="submit"
                disabled={busy}
                style={{ backgroundColor: theme.accent }}
                className="inline-flex min-h-10 cursor-pointer items-center rounded-xl px-5 text-xs font-semibold text-white transition-colors hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {busy ? "저장 중…" : copy.saveButtonLabel}
              </button>
            </div>
          </form>
        ) : null}
      </div>
    </div>
  );
}
