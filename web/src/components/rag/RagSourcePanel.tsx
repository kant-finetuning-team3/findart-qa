import { useEffect, useRef } from "react";
import { Building2, FileText, X } from "lucide-react";
import { RagMarkdown } from "./RagMarkdown";
import type {
  RagCitation,
  RagHighlightTarget,
  RagNumberedCitation,
  RagPortalDoc,
  RagThemeConfig,
} from "./types";

export interface RagSourcePanelProps {
  citation: RagCitation;
  doc: RagPortalDoc | null;
  theme: RagThemeConfig;
  canEditDocuments?: boolean;
  siblingCitations?: RagNumberedCitation[];
  onSelectCitation?: (citation: RagCitation) => void;
  onClose: () => void;
  onEditDocument?: (docId: string) => void;
}

export function RagSourcePanel({
  citation,
  doc,
  theme,
  siblingCitations = [],
  onSelectCitation,
  onClose,
}: RagSourcePanelProps) {
  const viewportRef = useRef<HTMLDivElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    const container = viewportRef.current;
    if (!container) return;
    const raf = window.requestAnimationFrame(() => {
      const highlighted =
        container.querySelector<HTMLElement>('[data-active-highlight="true"]') ??
        container.querySelector<HTMLElement>('[data-highlighted="true"]');
      if (highlighted) {
        highlighted.scrollIntoView({ behavior: "smooth", block: "center" });
      } else {
        container.scrollTo({ top: 0 });
      }
    });
    return () => window.cancelAnimationFrame(raf);
  }, [citation]);

  const highlightTargets: RagHighlightTarget[] =
    siblingCitations.length > 0
      ? siblingCitations
          .filter((item) => item.citation.docId === citation.docId)
          .map((item) => ({
            id: item.citation.sectionId,
            label: item.displayNumber,
            heading: item.citation.sectionHeading,
            lineSpan: item.citation.lineSpan,
            active: item.citation.sectionId === citation.sectionId,
          }))
      : [
          {
            id: citation.sectionId,
            heading: citation.sectionHeading,
            lineSpan: citation.lineSpan,
            active: true,
          },
        ];

  const companyLabel = citation.company || doc?.department || "";
  const docTypeLabel = citation.docType || doc?.category || "";

  return (
    <aside
      aria-label="근거 원문 보기"
      onKeyDown={(e) => {
        if (e.key === "Escape") {
          e.stopPropagation();
          onClose();
        }
      }}
      className="flex h-full w-full flex-col border-l border-slate-200 bg-[#f4f7f9] lg:w-[440px] xl:w-[480px]"
    >
      <header className="flex min-h-[58px] flex-none items-center justify-between gap-3 border-b border-slate-200 bg-white px-5 py-3">
        <div className="min-w-0">
          <p className="text-[11px] font-semibold text-slate-500">
            참고 공시 원문
            {companyLabel ? ` · ${companyLabel}` : ""}
            {docTypeLabel ? ` · ${docTypeLabel}` : ""}
          </p>
          <h2 className="truncate text-sm font-bold text-slate-900">
            {doc?.title ?? citation.docTitle}
          </h2>
        </div>

        <div className="flex shrink-0 items-center gap-1">
          <button
            ref={closeRef}
            type="button"
            onClick={onClose}
            aria-label="원문 보기 닫기"
            className="inline-flex min-h-8 min-w-8 cursor-pointer items-center justify-center rounded-lg text-slate-600 transition-colors hover:bg-slate-100 hover:text-slate-950"
          >
            <X className="size-4" aria-hidden="true" />
          </button>
        </div>
      </header>

      {siblingCitations.length >= 2 && onSelectCitation ? (
        <div className="flex flex-none flex-wrap items-center gap-1.5 border-b border-slate-200 bg-slate-50/80 px-5 py-2">
          {siblingCitations.map((item) => {
            const isSelected = item.citation.sectionId === citation.sectionId;
            return (
              <button
                key={item.citation.sectionId}
                type="button"
                onClick={() => onSelectCitation(item.citation)}
                aria-current={isSelected || undefined}
                style={
                  isSelected
                    ? {
                        backgroundColor: theme.accent,
                        borderColor: theme.accent,
                        color: "#ffffff",
                      }
                    : undefined
                }
                className="inline-flex min-h-7 cursor-pointer items-center gap-1 rounded-md border border-slate-200 bg-white px-2 text-[11px] font-semibold text-slate-700 tabular-nums transition-colors hover:border-slate-300 hover:bg-slate-100 focus-visible:outline-2 focus-visible:outline-offset-2"
              >
                <span>[{item.displayNumber}]</span>
                <span className="max-w-[140px] truncate">
                  {item.citation.excerptLabel || item.citation.sectionHeading}
                </span>
              </button>
            );
          })}
        </div>
      ) : null}

      <div ref={viewportRef} className="flex-1 overflow-y-auto px-5 py-5">
        {doc ? (
          <div className="grid gap-4">
            <div className="rounded-xl border border-slate-200 bg-white p-3.5 text-xs text-slate-600">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="inline-flex items-center gap-1.5 font-semibold text-slate-800">
                  <Building2 className="size-3.5" style={{ color: theme.accent }} aria-hidden="true" />
                  <span>{companyLabel || doc.contact}</span>
                </span>
                {docTypeLabel ? (
                  <span className="inline-flex items-center gap-1 rounded-md bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-700">
                    <FileText className="size-3" aria-hidden="true" />
                    {docTypeLabel}
                  </span>
                ) : null}
              </div>
              {citation.lineSpan && citation.lineSpan.length >= 2 ? (
                <p className="mt-1.5 font-mono text-[11px] text-slate-500 tabular-nums">
                  근거 구간: {citation.lineSpan[0]}~{citation.lineSpan[1]}행
                </p>
              ) : null}
            </div>

            <RagMarkdown
              text={doc.markdown}
              highlightHeading={citation.sectionHeading}
              highlightTargets={highlightTargets}
              accentColor={theme.accent}
              accentSoftColor={theme.accentSoft}
            />
          </div>
        ) : (
          <div className="grid gap-3">
            <div className="rounded-xl border border-slate-200 bg-white p-4 text-sm leading-relaxed text-slate-700">
              <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500">
                {companyLabel ? (
                  <span className="font-semibold text-slate-800">{companyLabel}</span>
                ) : null}
                {docTypeLabel ? (
                  <span className="rounded-md bg-slate-100 px-2 py-0.5 font-medium text-slate-700">
                    {docTypeLabel}
                  </span>
                ) : null}
                {citation.lineSpan && citation.lineSpan.length >= 2 ? (
                  <span className="font-mono text-[11px] tabular-nums">
                    {citation.lineSpan[0]}~{citation.lineSpan[1]}행
                  </span>
                ) : null}
              </div>
              <h3 className="mt-2 font-bold text-slate-900">{citation.sectionHeading}</h3>
              <div className="mt-3">
                <RagMarkdown
                  text={citation.snippet}
                  accentColor={theme.accent}
                  accentSoftColor={theme.accentSoft}
                />
              </div>
            </div>
          </div>
        )}
      </div>
    </aside>
  );
}
