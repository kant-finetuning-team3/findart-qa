import { useEffect, useRef } from "react";
import { Building2, FileText, X } from "lucide-react";
import { RagMarkdown } from "./RagMarkdown";
import type { RagCitation, RagPortalDoc, RagThemeConfig } from "./types";

export interface RagSourcePanelProps {
  citation: RagCitation;
  doc: RagPortalDoc | null;
  theme: RagThemeConfig;
  canEditDocuments?: boolean;
  onClose: () => void;
  onEditDocument?: (docId: string) => void;
}

export function RagSourcePanel({
  citation,
  doc,
  theme,
  onClose,
}: RagSourcePanelProps) {
  const viewportRef = useRef<HTMLDivElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    const container = viewportRef.current;
    if (!container) return;
    const highlighted = container.querySelector<HTMLElement>('[data-highlighted="true"]');
    if (highlighted) {
      highlighted.scrollIntoView({ behavior: "smooth", block: "center" });
    } else {
      container.scrollTo({ top: 0 });
    }
  }, [citation]);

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
