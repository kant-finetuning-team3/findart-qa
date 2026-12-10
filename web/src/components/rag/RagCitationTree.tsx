import { useEffect, useMemo, useState } from "react";
import { ArrowUpRight, ChevronDown, ChevronRight } from "lucide-react";
import { groupCitations } from "./citationGrouping";
import {
  dedupeCitationMeta,
  formatSnippetPreview,
  normalizeLineSpan,
  sanitizeInlineLabel,
} from "./markdownParser";
import type {
  RagCitation,
  RagCitationGroupBy,
  RagCitationNumbering,
  RagNumberedCitation,
} from "./types";

export interface RagCitationTreeProps {
  citations: RagCitation[];
  activeCitationId?: string | null;
  activeSectionId?: string | null;
  onOpenCitation: (citation: RagCitation, trigger: HTMLButtonElement) => void;
  groupBy?: RagCitationGroupBy;
  numbering?: RagCitationNumbering;
  accentColor?: string;
  accentFillColor?: string;
  accentSoftColor?: string;
  title?: string;
}

function isItemActive(
  item: RagNumberedCitation,
  activeCitationId?: string | null,
  activeSectionId?: string | null,
): boolean {
  if (activeSectionId) {
    return item.citation.sectionId === activeSectionId;
  }
  if (activeCitationId) {
    return item.citation.id === activeCitationId;
  }
  return false;
}

function resolveExcerptHeading(citation: RagCitation): string {
  const raw =
    citation.excerptLabel ||
    citation.sectionHeading?.split(" · ")[0] ||
    citation.sectionHeading ||
    "본문 발췌";
  return sanitizeInlineLabel(raw);
}

function formatLineSpanText(
  lineSpan?: [number, number] | number[] | null,
): string | null {
  const normalized = normalizeLineSpan(lineSpan);
  if (!normalized) return null;
  return normalized[0] === normalized[1]
    ? `${normalized[0]}행`
    : `${normalized[0]}~${normalized[1]}행`;
}

export function RagCitationTree({
  citations,
  activeCitationId,
  activeSectionId,
  onOpenCitation,
  groupBy = "docId",
  numbering = "hierarchical",
  accentColor = "var(--rag-accent, var(--kit-primary, #1d4354))",
  accentFillColor = "var(--rag-accent-fill, var(--kit-primary-fill, #1d4354))",
  accentSoftColor = "var(--rag-accent-soft, var(--kit-primary-tint, #e9f2f6))",
  title = "참고한 원문",
}: RagCitationTreeProps) {
  const groups = useMemo(
    () => groupCitations(citations, { groupBy, numbering }),
    [citations, groupBy, numbering],
  );

  // 기본 펼침 상태: 사용자가 명시적으로 접은 그룹 키만 기록
  const [collapsedKeys, setCollapsedKeys] = useState<Record<string, boolean>>({});

  // 외부에서 활성 인용이 바뀌면 접혀 있던 부모 그룹을 자동으로 펼친다.
  useEffect(() => {
    if (!activeCitationId && !activeSectionId) return;
    const activeGroup = groups.find(
      (group) =>
        group.items.length >= 2 &&
        group.items.some((item) =>
          isItemActive(item, activeCitationId, activeSectionId),
        ),
    );
    if (!activeGroup) return;
    const gKey = activeGroup.groupKey ?? activeGroup.key;
    setCollapsedKeys((prev) => {
      if (!prev[gKey]) return prev;
      const next = { ...prev };
      delete next[gKey];
      return next;
    });
  }, [activeCitationId, activeSectionId, groups]);

  if (groups.length === 0) return null;

  const toggleGroup = (groupKey: string) => {
    setCollapsedKeys((prev) => ({
      ...prev,
      [groupKey]: !prev[groupKey],
    }));
  };

  return (
    <div className="mt-1 min-w-0 max-w-full overflow-hidden border-t border-slate-100 pt-3 dark:border-[#243242]">
      <p className="mb-2 text-[11px] font-semibold text-slate-500 dark:text-[#94a3b8]">
        {title}
      </p>

      <div className="grid grid-cols-1 min-w-0 max-w-full gap-2">
        {groups.map((group) => {
          const gKey = group.groupKey ?? group.key;
          const cleanDocTitle = sanitizeInlineLabel(group.docTitle);
          const metaParts = [group.company, group.department, group.docType]
            .filter((part): part is string => Boolean(part && part.trim()))
            .map((part) => sanitizeInlineLabel(part));

          // 단일 발췌 문서: 트리 토글 없이 1클릭 바로 열기
          if (group.items.length === 1) {
            const item = group.items[0];
            const active = isItemActive(item, activeCitationId, activeSectionId);
            const rawHeadingLabel = resolveExcerptHeading(item.citation);
            const preview = formatSnippetPreview(item.citation.snippet);
            const rawSpanText = formatLineSpanText(item.citation.lineSpan);
            const { headingLabel, spanText } = dedupeCitationMeta({
              docTitle: cleanDocTitle,
              headingLabel: rawHeadingLabel,
              spanText: rawSpanText,
            });
            const badgeNum = item.displayIndex ?? item.displayNumber;

            return (
              <button
                key={`${gKey}-${item.citation.sectionId || item.citation.id || item.globalIndex}`}
                type="button"
                onClick={(e) => onOpenCitation(item.citation, e.currentTarget)}
                aria-current={active ? "true" : undefined}
                style={
                  active
                    ? {
                        borderColor: accentColor,
                        backgroundColor: accentSoftColor,
                      }
                    : undefined
                }
                className="group flex w-full min-w-0 max-w-full cursor-pointer items-start gap-2.5 overflow-hidden rounded-xl border border-slate-200 bg-white px-3 py-2 text-left transition-colors hover:border-slate-300 hover:bg-slate-50 focus-visible:outline-2 focus-visible:outline-offset-2 dark:border-[#243242] dark:bg-[#111922] dark:hover:border-[#334457] dark:hover:bg-[#16202b]"
              >
                <span
                  style={
                    active
                      ? { backgroundColor: accentFillColor, color: "#ffffff" }
                      : { backgroundColor: accentSoftColor, color: accentColor }
                  }
                  className="mt-0.5 inline-flex min-h-5 min-w-5 shrink-0 items-center justify-center rounded px-1 text-[11px] font-bold leading-none tabular-nums"
                >
                  {badgeNum}
                </span>

                <span className="min-w-0 flex-1 overflow-hidden">
                  <span className="flex min-w-0 flex-wrap items-center gap-x-1.5 gap-y-0.5">
                    <span className="truncate text-xs font-semibold text-slate-900 dark:text-[#e6edf3]">
                      {cleanDocTitle}
                    </span>
                    {headingLabel ? (
                      <span className="truncate text-[11px] text-slate-500 dark:text-[#94a3b8]">
                        {headingLabel}
                      </span>
                    ) : null}
                    {spanText ? (
                      <span className="shrink-0 text-[11px] tabular-nums text-slate-400 dark:text-[#8b9cb0]">
                        {spanText}
                      </span>
                    ) : null}
                  </span>
                  {preview ? (
                    <span className="mt-0.5 block truncate text-[11.5px] leading-relaxed text-slate-500 dark:text-[#94a3b8]">
                      {preview}
                    </span>
                  ) : null}
                </span>

                <ArrowUpRight
                  className="mt-0.5 size-3.5 shrink-0 text-slate-400 transition-colors group-hover:text-slate-700 dark:text-[#8b9cb0] dark:group-hover:text-[#e6edf3]"
                  aria-hidden="true"
                />
              </button>
            );
          }

          // 다중 발췌 문서: 접이식 번호 트리 (기본 펼침)
          const isExpanded = !collapsedKeys[gKey];
          const hasActiveChild = group.items.some((item) =>
            isItemActive(item, activeCitationId, activeSectionId),
          );
          const groupMetaBadge =
            metaParts
              .map(
                (part) =>
                  dedupeCitationMeta({
                    docTitle: cleanDocTitle,
                    metaBadge: part,
                  }).metaBadge,
              )
              .find((badge): badge is string => Boolean(badge)) ?? null;

          return (
            <div
              key={gKey}
              style={hasActiveChild ? { borderColor: accentColor } : undefined}
              className="min-w-0 max-w-full overflow-hidden rounded-xl border border-slate-200 bg-white transition-colors dark:border-[#243242] dark:bg-[#111922]"
            >
              <button
                type="button"
                aria-expanded={isExpanded}
                onClick={() => toggleGroup(gKey)}
                className="flex w-full min-w-0 cursor-pointer items-center gap-2 px-3 py-2 text-left transition-colors hover:bg-slate-50 focus-visible:outline-2 focus-visible:outline-offset-[-2px] dark:hover:bg-[#16202b]"
              >
                {isExpanded ? (
                  <ChevronDown
                    className="size-3.5 shrink-0 text-slate-500 dark:text-[#94a3b8]"
                    aria-hidden="true"
                  />
                ) : (
                  <ChevronRight
                    className="size-3.5 shrink-0 text-slate-500 dark:text-[#94a3b8]"
                    aria-hidden="true"
                  />
                )}

                <span
                  style={{
                    backgroundColor: accentSoftColor,
                    color: accentColor,
                  }}
                  className="inline-flex min-h-5 min-w-5 shrink-0 items-center justify-center rounded px-1 text-[11px] font-bold leading-none tabular-nums"
                >
                  {group.groupIndex}
                </span>

                <span className="min-w-0 flex-1 truncate text-xs font-semibold text-slate-900 dark:text-[#e6edf3]">
                  {cleanDocTitle}
                </span>

                {groupMetaBadge ? (
                  <span className="hidden max-w-[140px] shrink-0 truncate text-[11px] text-slate-500 sm:inline dark:text-[#94a3b8]">
                    {groupMetaBadge}
                  </span>
                ) : null}

                <span className="shrink-0 rounded-md bg-slate-100 px-1.5 py-0.5 text-[11px] font-medium tabular-nums text-slate-600 dark:bg-[#16202b] dark:text-[#94a3b8]">
                  발췌 {group.items.length}건
                </span>
              </button>

              {isExpanded ? (
                <div className="border-t border-slate-100 bg-slate-50/40 px-3 py-2 dark:border-[#243242] dark:bg-[#0b1117]/60">
                  <div className="ml-2 grid grid-cols-1 min-w-0 gap-1.5 border-l-2 border-slate-200 pl-3 dark:border-[#243242]">
                    {group.items.map((item) => {
                      const active = isItemActive(
                        item,
                        activeCitationId,
                        activeSectionId,
                      );
                      const rawHeadingLabel = resolveExcerptHeading(item.citation);
                      const preview = formatSnippetPreview(
                        item.citation.snippet,
                      );
                      const rawSpanText = formatLineSpanText(
                        item.citation.lineSpan,
                      );
                      const { headingLabel: dedupedHeading, spanText } =
                        dedupeCitationMeta({
                          headingLabel: rawHeadingLabel,
                          spanText: rawSpanText,
                        });
                      const headingLabel = dedupedHeading ?? rawHeadingLabel;
                      const badgeNum = item.displayIndex ?? item.displayNumber;

                      return (
                        <button
                          key={`${gKey}-${item.citation.sectionId || item.citation.id || item.itemIndex}`}
                          type="button"
                          onClick={(e) =>
                            onOpenCitation(item.citation, e.currentTarget)
                          }
                          aria-current={active ? "true" : undefined}
                          style={
                            active
                              ? {
                                  borderColor: accentColor,
                                  backgroundColor: accentSoftColor,
                                }
                              : undefined
                          }
                          className="group flex w-full min-w-0 max-w-full cursor-pointer items-start gap-2 overflow-hidden rounded-lg border border-slate-200/80 bg-white px-2.5 py-2 text-left transition-colors hover:border-slate-300 hover:bg-slate-50 focus-visible:outline-2 focus-visible:outline-offset-2 dark:border-[#243242] dark:bg-[#111922] dark:hover:border-[#334457] dark:hover:bg-[#16202b]"
                        >
                          <span
                            style={
                              active
                                ? {
                                    backgroundColor: accentFillColor,
                                    color: "#ffffff",
                                  }
                                : {
                                    backgroundColor: accentSoftColor,
                                    color: accentColor,
                                  }
                            }
                            className="mt-0.5 inline-flex shrink-0 items-center justify-center rounded px-1.5 py-0.5 text-[11px] font-bold leading-none tabular-nums"
                          >
                            {badgeNum}
                          </span>

                          <span className="min-w-0 flex-1 overflow-hidden">
                            <span className="flex min-w-0 items-center gap-1.5">
                              <span className="truncate text-xs font-medium text-slate-900 dark:text-[#e6edf3]">
                                {headingLabel}
                              </span>
                              {spanText ? (
                                <span className="shrink-0 text-[11px] tabular-nums text-slate-400 dark:text-[#8b9cb0]">
                                  {spanText}
                                </span>
                              ) : null}
                            </span>
                            {preview ? (
                              <span className="mt-0.5 block truncate text-[11.5px] leading-relaxed text-slate-600 dark:text-[#94a3b8]">
                                {preview}
                              </span>
                            ) : null}
                          </span>

                          <ArrowUpRight
                            className="mt-0.5 size-3.5 shrink-0 text-slate-400 transition-colors group-hover:text-slate-700 dark:text-[#8b9cb0] dark:group-hover:text-[#e6edf3]"
                            aria-hidden="true"
                          />
                        </button>
                      );
                    })}
                  </div>
                </div>
              ) : null}
            </div>
          );
        })}
      </div>
    </div>
  );
}
