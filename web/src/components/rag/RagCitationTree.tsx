import { useEffect, useMemo, useState } from "react";
import { ArrowUpRight, ChevronDown, ChevronRight } from "lucide-react";
import { groupCitations } from "./citationGrouping";
import type {
  RagCitation,
  RagCitationGroupBy,
  RagCitationNumbering,
  RagThemeConfig,
} from "./types";

export interface RagCitationTreeProps {
  citations: RagCitation[];
  activeSectionId?: string | null;
  activeCitationId?: string | null;
  groupBy?: RagCitationGroupBy;
  numbering?: RagCitationNumbering;
  theme: RagThemeConfig;
  onOpenCitation: (citation: RagCitation, trigger: HTMLButtonElement) => void;
}

function formatExcerptPrimaryLabel(citation: RagCitation): string {
  if (citation.excerptLabel?.trim()) {
    return citation.excerptLabel.trim();
  }
  if (citation.lineSpan && citation.lineSpan.length >= 2) {
    const start = Math.min(citation.lineSpan[0], citation.lineSpan[1]);
    const end = Math.max(citation.lineSpan[0], citation.lineSpan[1]);
    return `${start}~${end}행`;
  }
  return citation.sectionHeading.split(" · ")[0] || citation.sectionHeading;
}

function formatSnippetPreview(snippet: string): string {
  return snippet
    .replace(/[#>*`|]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

export function RagCitationTree({
  citations,
  activeSectionId,
  activeCitationId,
  groupBy = "docId",
  numbering = "hierarchical",
  theme,
  onOpenCitation,
}: RagCitationTreeProps) {
  const groups = useMemo(
    () => groupCitations(citations, { groupBy, numbering }),
    [citations, groupBy, numbering],
  );
  const [collapsedKeys, setCollapsedKeys] = useState<Record<string, boolean>>({});

  // 본문 인라인 [1]/[S2] 클릭 등으로 외부 활성 발췌가 바뀌면 접힌 부모 그룹을 자동 펼친다.
  useEffect(() => {
    if (!activeSectionId && !activeCitationId) return;
    const ownerGroup = groups.find((group) =>
      group.items.some(
        (item) =>
          (activeSectionId && item.citation.sectionId === activeSectionId) ||
          (activeCitationId && item.citation.id === activeCitationId),
      ),
    );
    if (!ownerGroup) return;
    setCollapsedKeys((prev) => {
      if (!prev[ownerGroup.key]) return prev;
      const next = { ...prev };
      delete next[ownerGroup.key];
      return next;
    });
  }, [activeSectionId, activeCitationId, groups]);

  if (groups.length === 0) return null;

  const isCitationActive = (citation: RagCitation): boolean => {
    if (activeSectionId) return citation.sectionId === activeSectionId;
    if (activeCitationId) return citation.id === activeCitationId;
    return false;
  };

  const toggleGroup = (key: string) => {
    setCollapsedKeys((prev) => ({
      ...prev,
      [key]: !prev[key],
    }));
  };

  return (
    <div className="grid max-w-full min-w-0 gap-2">
      {groups.map((group) => {
        // 발췌 1건 문서는 토글 없이 1클릭 직행 행으로 표시한다.
        if (group.items.length === 1) {
          const item = group.items[0]!;
          const c = item.citation;
          const isSelected = isCitationActive(c);
          const metaLabel = formatExcerptPrimaryLabel(c);
          return (
            <button
              key={`${group.key}-${c.sectionId}`}
              type="button"
              onClick={(e) => onOpenCitation(c, e.currentTarget)}
              aria-current={isSelected || undefined}
              style={
                isSelected
                  ? {
                      borderColor: theme.accent,
                      backgroundColor: theme.accentSoft,
                    }
                  : undefined
              }
              className="flex min-h-9 w-full max-w-full min-w-0 cursor-pointer items-center gap-2 overflow-hidden rounded-xl border border-slate-200 bg-white px-3 py-2 text-left text-xs text-slate-800 transition-colors hover:border-slate-300 hover:bg-slate-50 focus-visible:outline-2 focus-visible:outline-offset-2"
            >
              <span
                style={{
                  backgroundColor: theme.accentSoft,
                  color: theme.accent,
                }}
                className="inline-flex h-5 min-w-5 shrink-0 items-center justify-center rounded-md px-1 text-[11px] font-bold tabular-nums"
              >
                {item.displayNumber}
              </span>
              <span className="min-w-0 flex-1 truncate font-semibold text-slate-900">
                {c.docTitle}
              </span>
              {metaLabel ? (
                <span className="hidden shrink-0 text-[11px] text-slate-500 tabular-nums sm:inline">
                  {metaLabel}
                </span>
              ) : null}
              <ArrowUpRight className="size-3.5 shrink-0 text-slate-400" aria-hidden="true" />
            </button>
          );
        }

        const isCollapsed = Boolean(collapsedKeys[group.key]);
        const hasActiveChild = group.items.some((item) => isCitationActive(item.citation));

        return (
          <div
            key={group.key}
            style={hasActiveChild ? { borderColor: theme.accent } : undefined}
            className="max-w-full min-w-0 overflow-hidden rounded-xl border border-slate-200 bg-white transition-colors"
          >
            <button
              type="button"
              aria-expanded={!isCollapsed}
              onClick={() => toggleGroup(group.key)}
              className="flex min-h-9 w-full max-w-full min-w-0 cursor-pointer items-center gap-2 px-3 py-2 text-left text-xs text-slate-800 transition-colors hover:bg-slate-50 focus-visible:outline-2 focus-visible:outline-offset-[-2px]"
            >
              <span
                style={{
                  backgroundColor: theme.accentSoft,
                  color: theme.accent,
                }}
                className="inline-flex h-5 min-w-5 shrink-0 items-center justify-center rounded-md px-1 text-[11px] font-bold tabular-nums"
              >
                {group.groupIndex}
              </span>
              <span className="min-w-0 flex-1 truncate font-semibold text-slate-900">
                {group.docTitle}
              </span>
              <span className="shrink-0 rounded-full bg-slate-100 px-2 py-0.5 text-[11px] font-semibold text-slate-600 tabular-nums">
                발췌 {group.items.length}건
              </span>
              {isCollapsed ? (
                <ChevronRight className="size-3.5 shrink-0 text-slate-400" aria-hidden="true" />
              ) : (
                <ChevronDown className="size-3.5 shrink-0 text-slate-400" aria-hidden="true" />
              )}
            </button>

            {!isCollapsed ? (
              <div className="border-t border-slate-100 bg-slate-50/40 px-2.5 py-2">
                <div className="grid min-w-0 gap-1 border-l border-slate-200 pl-2.5">
                  {group.items.map((item) => {
                    const c = item.citation;
                    const isSelected = isCitationActive(c);
                    const primaryLabel = formatExcerptPrimaryLabel(c);
                    const preview = formatSnippetPreview(c.snippet);
                    return (
                      <button
                        key={`${group.key}-${c.sectionId}`}
                        type="button"
                        onClick={(e) => onOpenCitation(c, e.currentTarget)}
                        aria-current={isSelected || undefined}
                        style={
                          isSelected
                            ? {
                                borderColor: theme.accent,
                                backgroundColor: theme.accentSoft,
                              }
                            : undefined
                        }
                        className="flex min-h-8 w-full max-w-full min-w-0 cursor-pointer items-center gap-2 overflow-hidden rounded-lg border border-transparent bg-white px-2.5 py-1.5 text-left text-xs text-slate-800 transition-colors hover:border-slate-200 hover:bg-slate-50 focus-visible:outline-2 focus-visible:outline-offset-2"
                      >
                        <span
                          style={{
                            backgroundColor: isSelected ? theme.accent : theme.accentSoft,
                            color: isSelected ? "#ffffff" : theme.accent,
                          }}
                          className="inline-flex h-5 shrink-0 items-center justify-center rounded-md px-1.5 text-[11px] font-bold tabular-nums"
                        >
                          {item.displayNumber}
                        </span>
                        <span className="shrink-0 font-semibold text-slate-800 tabular-nums">
                          {primaryLabel}
                        </span>
                        {preview ? (
                          <span className="min-w-0 flex-1 truncate text-[11px] text-slate-500">
                            {preview}
                          </span>
                        ) : (
                          <span className="min-w-0 flex-1" />
                        )}
                        <ArrowUpRight
                          className="size-3.5 shrink-0 text-slate-400"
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
  );
}
