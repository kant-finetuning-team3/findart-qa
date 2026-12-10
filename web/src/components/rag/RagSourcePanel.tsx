import { useEffect, useMemo, useRef, type CSSProperties } from "react";
import { Building2, FilePenLine, X } from "lucide-react";
import { buildSourceHighlightTargets } from "./citationGrouping";
import {
  formatSnippetPreview,
  normalizeLineSpan,
  sanitizeInlineLabel,
} from "./markdownParser";
import { RagMarkdown } from "./RagMarkdown";
import {
  buildRagThemeScopeVars,
  type RagCitation,
  type RagNumberedCitation,
  type RagPortalDoc,
  type RagThemeConfig,
} from "./types";

export interface RagSourcePanelProps {
  citation: RagCitation;
  doc: RagPortalDoc | null;
  theme: RagThemeConfig;
  siblingCitations?: RagNumberedCitation[];
  canEditDocuments?: boolean;
  onClose: () => void;
  onEditDocument?: (docId: string) => void;
  onSelectCitation?: (citation: RagCitation) => void;
}

export function RagSourcePanel({
  citation,
  doc,
  theme,
  siblingCitations,
  canEditDocuments = false,
  onClose,
  onEditDocument,
  onSelectCitation,
}: RagSourcePanelProps) {
  const viewportRef = useRef<HTMLDivElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);

  const highlightTargets = useMemo(
    () => buildSourceHighlightTargets(citation, siblingCitations),
    [citation, siblingCitations],
  );

  const hasSiblingJumpBar = Boolean(
    siblingCitations && siblingCitations.length > 1 && onSelectCitation,
  );
  const headerTitle = sanitizeInlineLabel(doc?.title ?? citation.docTitle);

  useEffect(() => {
    const container = viewportRef.current;
    if (!container) return;
    const activeHighlighted = container.querySelector<HTMLElement>(
      '[data-active-highlight="true"]',
    );
    const highlighted =
      activeHighlighted ??
      container.querySelector<HTMLElement>('[data-highlighted="true"]');
    if (highlighted) {
      highlighted.scrollIntoView({ behavior: "smooth", block: "start" });
    } else {
      container.scrollTo({ top: 0 });
    }
  }, [citation, doc?.id]);

  const themeScopeStyle = useMemo(
    () => buildRagThemeScopeVars(theme) as CSSProperties,
    [theme],
  );

  return (
    <aside
      aria-label="근거 원문 보기"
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
      <header className="flex min-h-[48px] flex-none items-center justify-between gap-2.5 border-b border-slate-200 bg-white px-4 py-2.5 dark:border-[#243242] dark:bg-[#111922]">
        <div className="min-w-0">
          <p className="text-[11px] font-medium text-slate-500 dark:text-[#94a3b8]">
            참고 원문{doc ? ` · ${doc.department} · ${doc.version}` : ""}
          </p>
          <h2 className="truncate text-[13.5px] font-semibold text-slate-900 dark:text-[#e6edf3]">
            {headerTitle}
          </h2>
        </div>

        <div className="flex shrink-0 items-center gap-1">
          {canEditDocuments && doc && onEditDocument ? (
            <button
              type="button"
              onClick={() => onEditDocument(doc.id)}
              className="inline-flex min-h-8 cursor-pointer items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 text-xs font-semibold text-slate-700 transition-colors hover:border-slate-300 hover:bg-slate-50 hover:text-slate-950 dark:border-[#334457] dark:bg-[#16202b] dark:text-[#e6edf3] dark:hover:border-[#475d75] dark:hover:bg-[#1e2b3a]"
            >
              <FilePenLine className="size-3.5" aria-hidden="true" />
              <span>문서 편집</span>
            </button>
          ) : null}
          <button
            ref={closeRef}
            type="button"
            onClick={onClose}
            aria-label="원문 보기 닫기"
            className="inline-flex min-h-9 min-w-9 cursor-pointer items-center justify-center rounded-lg text-slate-600 transition-colors hover:bg-slate-100 hover:text-slate-950 lg:min-h-8 lg:min-w-8 dark:text-[#94a3b8] dark:hover:bg-[#16202b] dark:hover:text-[#e6edf3]"
          >
            <X className="size-4" aria-hidden="true" />
          </button>
        </div>
      </header>

      {hasSiblingJumpBar && siblingCitations ? (
        <div
          className="flex flex-none items-center gap-1.5 overflow-x-auto border-b border-slate-200 bg-slate-50/90 px-4 py-1.5 dark:border-[#243242] dark:bg-[#111922]/90"
          role="navigation"
          aria-label="이 문서의 다른 발췌로 이동"
        >
          {siblingCitations.map((item) => {
            const isActive =
              item.citation.sectionId === citation.sectionId ||
              Boolean(citation.id && item.citation.id === citation.id);
            const rawLabel =
              item.citation.excerptLabel ||
              item.citation.sectionHeading.split(" · ")[0] ||
              item.citation.sectionHeading ||
              "본문 발췌";
            const chipLabel = sanitizeInlineLabel(rawLabel);
            const span = normalizeLineSpan(item.citation.lineSpan);
            const spanHint = span
              ? span[0] === span[1]
                ? `${span[0]}행`
                : `${span[0]}~${span[1]}행`
              : null;
            const badgeNum = item.displayIndex ?? item.displayNumber;

            return (
              <button
                key={`${item.citation.sectionId || item.citation.id}-${item.itemIndex}`}
                type="button"
                onClick={() => onSelectCitation?.(item.citation)}
                aria-current={isActive ? "true" : undefined}
                title={spanHint ? `${chipLabel} (${spanHint})` : chipLabel}
                style={
                  isActive
                    ? {
                        borderColor: "var(--rag-accent)",
                        backgroundColor: "var(--rag-accent-soft)",
                        color: "var(--rag-accent)",
                      }
                    : undefined
                }
                className={`inline-flex min-h-9 max-w-[220px] shrink-0 cursor-pointer items-center gap-1.5 rounded-lg border px-2 py-1 text-[11px] transition-colors focus-visible:outline-2 focus-visible:outline-offset-1 lg:min-h-7 ${
                  isActive
                    ? "font-semibold"
                    : "border-slate-200 bg-white font-medium text-slate-700 hover:border-slate-300 hover:bg-slate-100 hover:text-slate-950 dark:border-[#243242] dark:bg-[#16202b] dark:text-[#cbd5e1] dark:hover:border-[#334457] dark:hover:bg-[#1e2b3a] dark:hover:text-[#e6edf3]"
                }`}
              >
                <span
                  style={
                    isActive
                      ? { backgroundColor: "var(--rag-accent-fill)", color: "#ffffff" }
                      : { backgroundColor: "var(--rag-accent-soft)", color: "var(--rag-accent)" }
                  }
                  className="inline-flex min-h-4 min-w-4 shrink-0 items-center justify-center rounded px-1 text-[10px] font-bold leading-none tabular-nums"
                >
                  {badgeNum}
                </span>
                <span className="truncate">{chipLabel}</span>
              </button>
            );
          })}
        </div>
      ) : null}

      <div ref={viewportRef} className="flex-1 overflow-y-auto px-4 py-4">
        {doc ? (
          <div className="grid gap-3.5">
            <div className="rounded-xl border border-slate-200 bg-white p-3 text-xs text-slate-600 dark:border-[#243242] dark:bg-[#111922] dark:text-[#94a3b8]">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="inline-flex items-center gap-1.5 font-semibold text-slate-800 dark:text-[#e6edf3]">
                  <Building2
                    className="size-3.5"
                    style={{ color: "var(--rag-accent)" }}
                    aria-hidden="true"
                  />
                  <span>{doc.contact}</span>
                </span>
                <span className="text-[11px] text-slate-500 dark:text-[#94a3b8]">
                  개정 {doc.updated}
                </span>
              </div>
              <p className="mt-1.5 text-[11px] text-slate-500 dark:text-[#94a3b8]">
                처리 경로: {doc.menuPath}
              </p>
            </div>

            <div className="overflow-hidden rounded-xl border border-slate-200 bg-white px-4 py-4 dark:border-[#243242] dark:bg-[#111922]">
              <RagMarkdown
                text={doc.markdown}
                highlightHeading={citation.sectionHeading}
                highlightLineSpan={citation.lineSpan}
                highlightTargets={highlightTargets}
                highlightEdgeBleed
                accentColor="var(--rag-accent)"
                accentFillColor="var(--rag-accent-fill)"
                accentSoftColor="var(--rag-accent-soft)"
              />
            </div>
          </div>
        ) : (
          <div className="rounded-xl border border-slate-200 bg-white p-4 text-sm leading-relaxed text-slate-700 dark:border-[#243242] dark:bg-[#111922] dark:text-[#cbd5e1]">
            <h3 className="font-bold text-slate-900 dark:text-[#e6edf3]">
              {sanitizeInlineLabel(citation.sectionHeading)}
            </h3>
            <p className="mt-2 whitespace-pre-line">
              {formatSnippetPreview(citation.snippet) || citation.snippet}
            </p>
          </div>
        )}
      </div>
    </aside>
  );
}
