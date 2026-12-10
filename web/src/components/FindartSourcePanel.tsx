import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  AlertCircle,
  BookOpen,
  Building2,
  FileText,
  Hash,
  LocateFixed,
  RotateCw,
  X,
} from "lucide-react";
import { RagMarkdown } from "@/components/rag/RagMarkdown";
import { sanitizeInlineLabel } from "@/components/rag/markdownParser";
import {
  buildRagThemeScopeVars,
  type RagCitation,
  type RagNumberedCitation,
  type RagThemeConfig,
} from "@/components/rag/types";
import { fetchDocument, normalizeLineSpan } from "@/lib/rag-api";
import {
  buildSourceHighlightTargets,
  formatSiblingChipLabel,
} from "@/lib/source-panel";

export interface FindartSourcePanelProps {
  citation: RagCitation;
  theme: RagThemeConfig;
  siblingCitations?: RagNumberedCitation[];
  onSelectCitation?: (citation: RagCitation) => void;
  onClose: () => void;
}

type ViewerTab = "excerpt" | "full";

export function FindartSourcePanel({
  citation,
  theme,
  siblingCitations = [],
  onSelectCitation,
  onClose,
}: FindartSourcePanelProps) {
  const [viewTab, setViewTab] = useState<ViewerTab>("full");
  const viewportRef = useRef<HTMLDivElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);

  const docQuery = useQuery({
    queryKey: ["findart-doc", citation.docId],
    queryFn: ({ signal }) => fetchDocument(citation.docId, signal),
    enabled: Boolean(citation.docId),
    staleTime: 5 * 60_000,
    retry: 1,
  });

  const normalizedSpan = useMemo(
    () => normalizeLineSpan(citation.lineSpan),
    [citation.lineSpan],
  );

  const highlightTargets = useMemo(
    () => buildSourceHighlightTargets(citation, siblingCitations),
    [citation, siblingCitations],
  );

  const scrollToHighlighted = useCallback(() => {
    const container = viewportRef.current;
    if (!container) return;
    const highlighted =
      container.querySelector<HTMLElement>('[data-active-highlight="true"]') ??
      container.querySelector<HTMLElement>('[data-highlighted="true"]');
    if (highlighted) {
      highlighted.scrollIntoView({ behavior: "smooth", block: "start" });
    } else {
      container.scrollTo({ top: 0 });
    }
  }, []);

  // 인용 변경 시 발췌/원문 보기 스크롤 동기화
  useEffect(() => {
    if (viewTab === "full" && docQuery.data) {
      const raf = window.requestAnimationFrame(() => {
        scrollToHighlighted();
      });
      return () => window.cancelAnimationFrame(raf);
    }
    viewportRef.current?.scrollTo({ top: 0 });
    return undefined;
  }, [
    citation.id,
    citation.sectionId,
    citation.docId,
    viewTab,
    docQuery.data,
    scrollToHighlighted,
  ]);

  const companyLabel = docQuery.data?.company || citation.company || "";
  const docTypeLabel = docQuery.data?.doc_type || citation.docType || "";
  const titleLabel = sanitizeInlineLabel(docQuery.data?.title || citation.docTitle);
  const sectionHeadingLabel = sanitizeInlineLabel(citation.sectionHeading);
  const shortDocId = citation.docId.length > 10 ? citation.docId.slice(0, 10) : citation.docId;
  const themeScopeStyle = useMemo(
    () => buildRagThemeScopeVars(theme) as CSSProperties,
    [theme],
  );

  return (
    <aside
      aria-label="근거 공시 원문 보기"
      data-rag-theme-scope=""
      style={themeScopeStyle}
      onKeyDown={(e) => {
        if (e.key === "Escape") {
          e.stopPropagation();
          onClose();
        }
      }}
      className="flex h-full w-full flex-col border-l border-slate-200 bg-[#f4f7f9] dark:border-[#243242] dark:bg-[#0b1117]"
    >
      <header className="flex flex-none flex-col gap-2 border-b border-slate-200 bg-white px-4 py-2.5 dark:border-[#243242] dark:bg-[#111922]">
        <div className="flex items-start justify-between gap-2.5">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-1.5">
              {companyLabel ? (
                <span
                  style={{ backgroundColor: "var(--rag-accent-soft)", color: "var(--rag-accent)" }}
                  className="inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[11px] font-bold"
                >
                  <Building2 className="size-3" aria-hidden="true" />
                  <span>{companyLabel}</span>
                </span>
              ) : null}
              {docTypeLabel ? (
                <span className="inline-flex items-center gap-1 rounded-md bg-slate-100 px-1.5 py-0.5 text-[11px] font-semibold text-slate-700 dark:bg-[#16202b] dark:text-[#cbd5e1]">
                  <FileText className="size-3" aria-hidden="true" />
                  <span>{docTypeLabel}</span>
                </span>
              ) : null}
              <span
                title={citation.docId}
                className="inline-flex items-center gap-0.5 rounded-md border border-slate-200 bg-slate-50 px-1.5 py-0.5 font-mono text-[10px] font-medium text-slate-500 tabular-nums dark:border-[#243242] dark:bg-[#16202b] dark:text-[#94a3b8]"
              >
                <Hash className="size-2.5" aria-hidden="true" />
                <span>{shortDocId}</span>
              </span>
            </div>
            <h2 className="mt-1 truncate text-[13.5px] font-bold leading-snug text-slate-900 dark:text-[#e6edf3]" title={titleLabel}>
              {titleLabel}
            </h2>
          </div>

          <button
            ref={closeRef}
            type="button"
            onClick={onClose}
            aria-label="원문 보기 닫기"
            className="inline-flex min-h-8 min-w-8 shrink-0 cursor-pointer items-center justify-center rounded-lg text-slate-600 transition-colors hover:bg-slate-100 hover:text-slate-950 focus-visible:outline-2 focus-visible:outline-offset-2 lg:min-h-7 lg:min-w-7 dark:text-[#94a3b8] dark:hover:bg-[#16202b] dark:hover:text-[#e6edf3]"
          >
            <X className="size-4" aria-hidden="true" />
          </button>
        </div>

        {/* 전체 원문 / 발췌 전환 탭 */}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div
            role="tablist"
            aria-label="공시 보기 방식"
            className="inline-flex rounded-lg border border-slate-200 bg-slate-100/80 p-0.5 dark:border-[#243242] dark:bg-[#16202b]"
          >
            <button
              type="button"
              role="tab"
              aria-selected={viewTab === "full"}
              onClick={() => setViewTab("full")}
              className={`inline-flex min-h-8 cursor-pointer items-center gap-1 rounded-md px-2 text-[11.5px] font-semibold transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 lg:min-h-7 ${
                viewTab === "full"
                  ? "bg-white text-slate-950 shadow-2xs dark:bg-[#213040] dark:text-[#e6edf3]"
                  : "text-slate-600 hover:text-slate-900 dark:text-[#94a3b8] dark:hover:text-[#e6edf3]"
              }`}
            >
              <BookOpen className="size-3" aria-hidden="true" />
              <span>공시 원문</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={viewTab === "excerpt"}
              onClick={() => setViewTab("excerpt")}
              className={`inline-flex min-h-8 cursor-pointer items-center gap-1 rounded-md px-2 text-[11.5px] font-semibold transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 lg:min-h-7 ${
                viewTab === "excerpt"
                  ? "bg-white text-slate-950 shadow-2xs dark:bg-[#213040] dark:text-[#e6edf3]"
                  : "text-slate-600 hover:text-slate-900 dark:text-[#94a3b8] dark:hover:text-[#e6edf3]"
              }`}
            >
              <FileText className="size-3" aria-hidden="true" />
              <span>근거 발췌</span>
            </button>
          </div>

          <div className="flex items-center gap-1.5">
            {normalizedSpan ? (
              <span className="font-mono text-[11px] font-medium text-slate-500 tabular-nums dark:text-[#94a3b8]">
                {normalizedSpan[0]}~{normalizedSpan[1]}행
              </span>
            ) : null}
            {viewTab === "full" && docQuery.data && normalizedSpan ? (
              <button
                type="button"
                onClick={scrollToHighlighted}
                style={{ color: "var(--rag-accent)" }}
                className="inline-flex min-h-8 cursor-pointer items-center gap-1 rounded-md px-2 text-[11px] font-semibold transition-colors hover:bg-slate-100 focus-visible:outline-2 focus-visible:outline-offset-2 lg:min-h-7 dark:hover:bg-[#16202b]"
              >
                <LocateFixed className="size-3" aria-hidden="true" />
                <span>근거 위치</span>
              </button>
            ) : null}
          </div>
        </div>
      </header>

      {siblingCitations.length >= 2 && onSelectCitation ? (
        <nav
          aria-label="같은 공시의 다른 발췌로 이동"
          className="flex flex-none flex-wrap items-center gap-1.5 border-b border-slate-200 bg-slate-50/90 px-4 py-1.5 dark:border-[#243242] dark:bg-[#111922]/90"
        >
          {siblingCitations.map((item) => {
            const isSelected = item.citation.sectionId === citation.sectionId;
            const chipLabel = formatSiblingChipLabel(item.citation);
            const cleanExcerptLabel = item.citation.excerptLabel
              ? sanitizeInlineLabel(item.citation.excerptLabel)
              : "";
            const chipTitle =
              cleanExcerptLabel && cleanExcerptLabel !== chipLabel
                ? `${cleanExcerptLabel} (${chipLabel})`
                : chipLabel;
            return (
              <button
                key={item.citation.sectionId}
                type="button"
                title={chipTitle}
                onClick={() => onSelectCitation(item.citation)}
                aria-current={isSelected || undefined}
                style={
                  isSelected
                    ? {
                        backgroundColor: "var(--rag-accent-fill)",
                        borderColor: "var(--rag-accent-fill)",
                        color: "#ffffff",
                      }
                    : undefined
                }
                className={`inline-flex min-h-7 max-w-full cursor-pointer items-center gap-1 rounded-md border px-2 text-[11px] font-semibold tabular-nums transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 ${
                  isSelected
                    ? ""
                    : "border-slate-200 bg-white text-slate-700 hover:border-slate-300 hover:bg-slate-100 dark:border-[#243242] dark:bg-[#16202b] dark:text-[#cbd5e1] dark:hover:border-[#334457] dark:hover:bg-[#1e2b3a] dark:hover:text-[#e6edf3]"
                }`}
              >
                <span>[{item.displayNumber}]</span>
                <span className="max-w-[140px] truncate">{chipLabel}</span>
              </button>
            );
          })}
        </nav>
      ) : null}

      <div ref={viewportRef} className="flex-1 overflow-y-auto px-4 py-3.5">
        {viewTab === "excerpt" ? (
          <div className="grid min-w-0 gap-2.5">
            <div className="min-w-0 overflow-hidden rounded-xl border border-slate-200 bg-white p-3.5 dark:border-[#243242] dark:bg-[#111922]">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-2 dark:border-[#243242]">
                <p className="text-xs font-bold text-slate-900 dark:text-[#e6edf3]">{sectionHeadingLabel}</p>
                {docQuery.data ? (
                  <span className="font-mono text-[11px] text-slate-500 tabular-nums dark:text-[#94a3b8]">
                    전체 {docQuery.data.line_count.toLocaleString()}행
                  </span>
                ) : null}
              </div>
              <div className="mt-2.5">
                <RagMarkdown
                  text={citation.snippet || "발췌 내용이 없습니다."}
                  baseTextSize="text-[13.5px]"
                  accentColor="var(--rag-accent)"
                  accentFillColor="var(--rag-accent-fill)"
                  accentSoftColor="var(--rag-accent-soft)"
                />
              </div>
            </div>

            <div className="flex items-center justify-between rounded-xl border border-slate-200/80 bg-white/80 px-3 py-2 text-[11.5px] text-slate-600 dark:border-[#243242] dark:bg-[#111922] dark:text-[#94a3b8]">
              <span>앞뒤 문맥과 전체 표를 확인하려면 공시 원문을 열어 보세요.</span>
              <button
                type="button"
                onClick={() => setViewTab("full")}
                style={{ color: "var(--rag-accent)" }}
                className="ml-2 shrink-0 cursor-pointer font-semibold underline-offset-2 hover:underline focus-visible:outline-2 focus-visible:outline-offset-2"
              >
                원문 보기
              </button>
            </div>
          </div>
        ) : docQuery.isPending ? (
          <div
            role="status"
            aria-label="공시 원문을 불러오는 중"
            className="grid gap-3 rounded-xl border border-slate-200 bg-white p-4 dark:border-[#243242] dark:bg-[#111922]"
          >
            <div className="h-4 w-2/5 animate-pulse rounded bg-slate-200 dark:bg-[#243242]" />
            <div className="h-3 w-full animate-pulse rounded bg-slate-100 dark:bg-[#16202b]" />
            <div className="h-3 w-11/12 animate-pulse rounded bg-slate-100 dark:bg-[#16202b]" />
            <div className="h-3 w-4/5 animate-pulse rounded bg-slate-100 dark:bg-[#16202b]" />
            <div className="mt-2 h-24 w-full animate-pulse rounded-lg bg-slate-100 dark:bg-[#16202b]" />
            <div className="h-3 w-full animate-pulse rounded bg-slate-100 dark:bg-[#16202b]" />
            <div className="h-3 w-3/4 animate-pulse rounded bg-slate-100 dark:bg-[#16202b]" />
            <p className="pt-1 text-xs text-slate-500 dark:text-[#94a3b8]">공시 원문을 불러오고 있습니다…</p>
          </div>
        ) : docQuery.isError ? (
          <div
            role="alert"
            className="grid gap-3 rounded-xl border border-red-200 bg-[#fef2f2] p-4 text-sm text-[#b91c1c] dark:border-red-500/35 dark:bg-red-500/15 dark:text-red-300"
          >
            <div className="flex items-start gap-2">
              <AlertCircle className="mt-0.5 size-4 shrink-0" aria-hidden="true" />
              <div className="grid gap-1">
                <p className="font-semibold">공시 원문을 불러오지 못했습니다.</p>
                <p className="text-xs text-red-700/90 dark:text-red-200/90">
                  {docQuery.error instanceof Error
                    ? docQuery.error.message
                    : "일시적인 오류가 발생했습니다. 다시 시도해 주세요."}
                </p>
              </div>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => void docQuery.refetch()}
                className="inline-flex min-h-8 cursor-pointer items-center gap-1.5 rounded-lg border border-red-300 bg-white px-3 text-xs font-semibold text-red-800 transition-colors hover:bg-red-50 focus-visible:outline-2 focus-visible:outline-offset-2 dark:border-red-500/40 dark:bg-[#16202b] dark:text-red-200 dark:hover:bg-red-500/20"
              >
                <RotateCw className="size-3.5" aria-hidden="true" />
                <span>다시 불러오기</span>
              </button>
              <button
                type="button"
                onClick={() => setViewTab("excerpt")}
                className="inline-flex min-h-8 cursor-pointer items-center rounded-lg px-2.5 text-xs font-medium text-slate-700 transition-colors hover:bg-white/70 focus-visible:outline-2 focus-visible:outline-offset-2 dark:text-[#cbd5e1] dark:hover:bg-[#16202b]"
              >
                발췌로 돌아가기
              </button>
            </div>
          </div>
        ) : docQuery.data ? (
          <div className="grid min-w-0 gap-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-200 bg-white px-3 py-2 text-[11.5px] text-slate-600 dark:border-[#243242] dark:bg-[#111922] dark:text-[#94a3b8]">
              <span>
                {normalizedSpan
                  ? `근거 구간(${normalizedSpan[0]}~${normalizedSpan[1]}행)이 강조 표시됩니다.`
                  : "공시 원문 전체입니다."}
              </span>
              <span className="font-mono text-[11px] text-slate-500 tabular-nums dark:text-[#94a3b8]">
                총 {docQuery.data.line_count.toLocaleString()}행
              </span>
            </div>

            <div className="min-w-0 overflow-hidden rounded-xl border border-slate-200 bg-white p-3.5 dark:border-[#243242] dark:bg-[#111922]">
              <RagMarkdown
                text={docQuery.data.text}
                baseTextSize="text-[13.5px]"
                highlightTargets={highlightTargets}
                highlightEdgeBleed
                accentColor="var(--rag-accent)"
                accentFillColor="var(--rag-accent-fill)"
                accentSoftColor="var(--rag-accent-soft)"
              />
            </div>
          </div>
        ) : null}
      </div>
    </aside>
  );
}
