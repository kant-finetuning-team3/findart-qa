import * as React from "react";
import {
  groupHighlightedBlocks,
  isLineRangeOverlapping,
  normalizeLineSpan,
  parseInlineTokens,
  parseMarkdownBlocks,
  sanitizeInlineLabel,
  type RagInlineToken,
  type RagMarkdownBlock,
} from "./markdownParser";
import type { RagCitation, RagHighlightTarget } from "./types";

export interface RagMarkdownProps {
  text: string;
  citations?: RagCitation[];
  activeSectionId?: string | null;
  onOpenCitation?: (citation: RagCitation, trigger: HTMLButtonElement) => void;
  highlightHeading?: string | null;
  highlightLineSpan?: [number, number] | number[] | null;
  highlightTargets?: RagHighlightTarget[];
  highlightEdgeBleed?: boolean;
  baseTextSize?: string;
  accentColor?: string;
  accentFillColor?: string;
  accentSoftColor?: string;
}

interface InlineRenderContext {
  citations?: RagCitation[];
  activeSectionId?: string | null;
  onOpenCitation?: RagMarkdownProps["onOpenCitation"];
  accentColor: string;
  accentFillColor: string;
  accentSoftColor: string;
}

function renderInlineTokens(
  tokens: RagInlineToken[],
  ctx: InlineRenderContext,
  keyPrefix = "t",
): React.ReactNode[] {
  return tokens.map((token, idx) => {
    const key = `${keyPrefix}-${idx}`;
    switch (token.type) {
      case "text":
        return <React.Fragment key={key}>{token.value}</React.Fragment>;
      case "break":
        return <br key={key} />;
      case "strong":
        return (
          <strong key={key} className="font-semibold text-slate-950 dark:text-[#f1f5f9]">
            {renderInlineTokens(token.children, ctx, `${key}-b`)}
          </strong>
        );
      case "em":
        return (
          <em key={key} className="italic text-slate-800 dark:text-[#e6edf3]">
            {renderInlineTokens(token.children, ctx, `${key}-e`)}
          </em>
        );
      case "code":
        return (
          <code
            key={key}
            className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[0.88em] text-slate-800 dark:bg-[#16202b] dark:text-[#cbd5e1]"
          >
            {token.value}
          </code>
        );
      case "link":
        return (
          <a
            key={key}
            href={token.href}
            target="_blank"
            rel="noopener noreferrer"
            style={{ color: ctx.accentColor }}
            className="cursor-pointer underline decoration-slate-300 underline-offset-2 transition-opacity hover:opacity-80 focus-visible:outline-2 focus-visible:outline-offset-2 dark:decoration-[#334457]"
          >
            {renderInlineTokens(token.children, ctx, `${key}-l`)}
          </a>
        );
      case "citation": {
        const citedIdx = token.index - 1;
        const cited = ctx.citations?.[citedIdx];
        if (cited && ctx.onOpenCitation) {
          const isCurrent = Boolean(
            ctx.activeSectionId && cited.sectionId === ctx.activeSectionId,
          );
          const labelDoc = sanitizeInlineLabel(cited.docTitle);
          const labelSection = sanitizeInlineLabel(cited.sectionHeading);
          return (
            <button
              key={key}
              type="button"
              onClick={(e) => ctx.onOpenCitation?.(cited, e.currentTarget)}
              aria-current={isCurrent || undefined}
              aria-label={`${labelDoc} ${labelSection} 원문 열기`}
              style={{
                backgroundColor: ctx.accentSoftColor,
                color: ctx.accentColor,
                borderColor: isCurrent ? ctx.accentColor : "transparent",
              }}
              className="mx-0.5 inline-flex min-h-[22px] min-w-[24px] cursor-pointer items-center justify-center rounded-md border px-1.5 align-middle text-[11px] font-bold leading-none tabular-nums transition-colors hover:opacity-85 focus-visible:outline-2 focus-visible:outline-offset-2"
            >
              {citedIdx + 1}
            </button>
          );
        }
        if (ctx.citations && ctx.citations.length > 0) {
          return (
            <span
              key={key}
              style={{
                backgroundColor: ctx.accentSoftColor,
                color: ctx.accentColor,
              }}
              className="mx-0.5 inline-flex min-h-[20px] min-w-[22px] items-center justify-center rounded-md px-1.5 align-middle text-[11px] font-bold leading-none tabular-nums"
            >
              {token.index}
            </span>
          );
        }
        return <React.Fragment key={key}>{token.raw}</React.Fragment>;
      }
      default:
        return null;
    }
  });
}

function renderInline(
  text: string,
  ctx: InlineRenderContext,
  keyPrefix = "in",
): React.ReactNode[] {
  return renderInlineTokens(parseInlineTokens(text), ctx, keyPrefix);
}

function alignClass(alignment: "left" | "center" | "right" | undefined): string {
  if (alignment === "center") return "text-center";
  if (alignment === "right") return "text-right";
  return "text-left";
}

function headingClassName(level: 1 | 2 | 3 | 4 | 5 | 6): string {
  switch (level) {
    case 1:
      return "mt-1.5 text-[18px] font-bold leading-snug tracking-tight text-slate-950 dark:text-[#f1f5f9]";
    case 2:
      return "mt-3 text-[16px] font-bold leading-snug tracking-tight text-slate-950 dark:text-[#f1f5f9]";
    case 3:
      return "mt-2.5 text-[15px] font-bold leading-snug text-slate-900 dark:text-[#e6edf3]";
    case 4:
      return "mt-2 text-[14px] font-semibold leading-snug text-slate-900 dark:text-[#e6edf3]";
    case 5:
      return "mt-1.5 text-[13.5px] font-semibold leading-snug text-slate-800 dark:text-[#dbe4ee]";
    case 6:
    default:
      return "mt-1.5 text-[13px] font-semibold leading-snug text-slate-700 dark:text-[#cbd5e1]";
  }
}

function formatLineSpanLabel(span: [number, number]): string {
  return span[0] === span[1] ? `${span[0]}행` : `${span[0]}~${span[1]}행`;
}

function ScrollableMarkdownTable({
  highlighted,
  children,
}: {
  highlighted: boolean;
  children: React.ReactNode;
}) {
  const scrollRef = React.useRef<HTMLDivElement>(null);
  const [scrollState, setScrollState] = React.useState({
    canScroll: false,
    hasMoreRight: false,
  });

  const updateScrollState = React.useCallback(() => {
    const el = scrollRef.current;
    if (!el) return;
    const canScroll = el.scrollWidth > el.clientWidth + 2;
    const hasMoreRight =
      canScroll && el.scrollLeft + el.clientWidth < el.scrollWidth - 2;
    setScrollState((prev) =>
      prev.canScroll === canScroll && prev.hasMoreRight === hasMoreRight
        ? prev
        : { canScroll, hasMoreRight },
    );
  }, []);

  React.useEffect(() => {
    updateScrollState();
    if (typeof ResizeObserver === "undefined") return;
    const el = scrollRef.current;
    if (!el) return;
    const observer = new ResizeObserver(() => {
      updateScrollState();
    });
    observer.observe(el);
    const tableEl = el.querySelector("table");
    if (tableEl) observer.observe(tableEl);
    return () => {
      observer.disconnect();
    };
  }, [updateScrollState]);

  return (
    <div className="max-w-full">
      {scrollState.canScroll && scrollState.hasMoreRight ? (
        <div className="mb-1 flex items-center justify-end">
          <span className="pointer-events-none inline-flex items-center gap-1 rounded-md border border-transparent bg-slate-100/90 px-1.5 py-0.5 text-[10.5px] font-medium text-slate-500 dark:border-[#243242] dark:bg-[#16202b] dark:text-[#94a3b8]">
            ↔ 좌우 스크롤
          </span>
        </div>
      ) : null}
      <div
        className={
          highlighted
            ? "relative max-w-full overflow-hidden rounded-lg border border-slate-200/90 bg-white dark:border-[#334457] dark:bg-[#111922]"
            : "relative max-w-full overflow-hidden rounded-xl border border-slate-200 bg-white dark:border-[#243242] dark:bg-[#111922]"
        }
      >
        <div
          ref={scrollRef}
          onScroll={updateScrollState}
          className="max-w-full overflow-x-auto"
        >
          {children}
        </div>
        {scrollState.canScroll && scrollState.hasMoreRight ? (
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-y-0 right-0 w-8 bg-gradient-to-l from-white via-white/80 to-transparent dark:from-[#111922] dark:via-[#111922]/85 dark:to-transparent"
          />
        ) : null}
      </div>
    </div>
  );
}

function renderMarkdownBlock(
  block: RagMarkdownBlock,
  key: string,
  ctx: InlineRenderContext,
  baseTextSize: string,
  highlightTarget?: RagHighlightTarget | null,
): React.ReactNode {
  switch (block.type) {
    case "heading": {
      const Tag =
        block.level === 1
          ? "h2"
          : block.level === 2
            ? "h3"
            : block.level === 3
              ? "h4"
              : block.level === 4
                ? "h5"
                : "h6";
      return (
        <Tag key={key} className={headingClassName(block.level)}>
          {renderInline(block.text, ctx, `${key}-h`)}
        </Tag>
      );
    }

    case "table": {
      const colCount = block.hasHeader
        ? block.headers.length
        : Math.max(0, ...block.rows.map((r) => r.cells.length));
      const isEmpty = !block.rows.some((row) => row.cells.some((cell) => cell.trim()));
      const colIndexes = Array.from({ length: colCount }, (_, i) => i);
      const targetSpan = highlightTarget
        ? normalizeLineSpan(highlightTarget.span ?? highlightTarget.lineSpan)
        : null;
      const isPartialTable = Boolean(
        targetSpan &&
          (block.startLine < targetSpan[0] || block.endLine > targetSpan[1]),
      );
      const isActiveTarget = Boolean(highlightTarget?.active);
      const headerRowHighlighted = Boolean(
        isPartialTable &&
          targetSpan &&
          block.headerLine !== null &&
          isLineRangeOverlapping(block.headerLine, block.headerLine, targetSpan),
      );

      return (
        <ScrollableMarkdownTable key={key} highlighted={Boolean(highlightTarget)}>
          <table className="w-full min-w-[360px] border-collapse text-left text-[13px] [overflow-wrap:break-word]">
            {isEmpty ? (
              <caption className="caption-bottom px-3 py-2 text-left text-xs text-slate-600 dark:text-[#94a3b8]">
                표시할 데이터 행이 없습니다.
              </caption>
            ) : null}
            {block.hasHeader && block.headers.length > 0 ? (
              <thead>
                <tr
                  style={
                    headerRowHighlighted && isActiveTarget
                      ? { backgroundColor: ctx.accentSoftColor }
                      : undefined
                  }
                  className={
                    headerRowHighlighted && !isActiveTarget
                      ? "border-b border-slate-200 bg-slate-100/90 text-xs font-bold text-slate-800 dark:border-[#243242] dark:bg-[#1c2938] dark:text-[#e6edf3]"
                      : "border-b border-slate-200 bg-slate-50/90 text-xs font-bold text-slate-700 dark:border-[#243242] dark:bg-[#16202b] dark:text-[#cbd5e1]"
                  }
                >
                  {block.headers.map((h, hIdx) => (
                    <th
                      key={hIdx}
                      scope="col"
                      className={`px-3 py-2.5 whitespace-nowrap tabular-nums [word-break:keep-all] ${hIdx === 0 ? "min-w-[84px]" : ""} ${alignClass(block.alignments[hIdx])}`}
                    >
                      {renderInline(h, ctx, `${key}-th-${hIdx}`)}
                    </th>
                  ))}
                </tr>
              </thead>
            ) : null}
            <tbody>
              {block.rows.map((row, rIdx) => {
                const rowHighlighted = Boolean(
                  isPartialTable &&
                    targetSpan &&
                    isLineRangeOverlapping(row.line, row.line, targetSpan),
                );
                return (
                  <tr
                    key={rIdx}
                    style={
                      rowHighlighted && isActiveTarget
                        ? { backgroundColor: ctx.accentSoftColor }
                        : undefined
                    }
                    className={
                      rowHighlighted && !isActiveTarget
                        ? "border-b border-slate-100 bg-slate-100/80 last:border-b-0 dark:border-[#1e2a38] dark:bg-[#1a2634]"
                        : "border-b border-slate-100 last:border-b-0 dark:border-[#1e2a38]"
                    }
                  >
                    {colIndexes.map((cIdx) => (
                      <td
                        key={cIdx}
                        className={`px-3 py-2 align-top leading-relaxed tabular-nums text-slate-700 [word-break:keep-all] dark:text-[#dbe4ee] ${cIdx === 0 ? "min-w-[84px]" : ""} ${alignClass(block.alignments[cIdx])}`}
                      >
                        {renderInline(
                          row.cells[cIdx] ?? "",
                          ctx,
                          `${key}-td-${rIdx}-${cIdx}`,
                        )}
                      </td>
                    ))}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </ScrollableMarkdownTable>
      );
    }

    case "list": {
      const ListTag = block.ordered ? "ol" : "ul";
      const baseListClass = block.ordered ? "list-decimal" : "list-disc";
      return (
        <ListTag
          key={key}
          className={`${baseListClass} space-y-1.5 pl-5 leading-[1.7] text-slate-800 dark:text-[#e6edf3] ${baseTextSize}`}
        >
          {block.items.map((item, idx) => {
            const nestedDepth = Math.min(item.depth, 5);
            const nestedMarker =
              !block.ordered && nestedDepth === 1
                ? "list-[circle]"
                : !block.ordered && nestedDepth >= 2
                  ? "list-[square]"
                  : "";
            return (
              <li
                key={idx}
                style={
                  nestedDepth > 0
                    ? { marginLeft: `${nestedDepth * 16}px` }
                    : undefined
                }
                className={nestedMarker || undefined}
              >
                {renderInline(item.text, ctx, `${key}-li-${idx}`)}
              </li>
            );
          })}
        </ListTag>
      );
    }

    case "blockquote":
      return (
        <blockquote
          key={key}
          style={{ borderColor: ctx.accentColor }}
          className="border-l-[3px] pl-3.5 text-[13.5px] leading-relaxed text-slate-600 dark:text-[#94a3b8]"
        >
          {renderInline(block.lines.join(" "), ctx, `${key}-bq`)}
        </blockquote>
      );

    case "paragraph":
      return (
        <p
          key={key}
          className={`leading-[1.75] text-slate-800 dark:text-[#e6edf3] ${baseTextSize}`}
        >
          {renderInline(block.text, ctx, `${key}-p`)}
        </p>
      );

    default:
      return null;
  }
}

export function RagMarkdown({
  text,
  citations,
  activeSectionId,
  onOpenCitation,
  highlightHeading,
  highlightLineSpan,
  highlightTargets,
  highlightEdgeBleed = false,
  baseTextSize,
  accentColor = "var(--rag-accent, var(--kit-primary, #1d4354))",
  accentFillColor = "var(--rag-accent-fill, var(--kit-primary-fill, #1d4354))",
  accentSoftColor = "var(--rag-accent-soft, var(--kit-primary-tint, #e9f2f6))",
}: RagMarkdownProps) {
  const ctx: InlineRenderContext = {
    citations,
    activeSectionId,
    onOpenCitation,
    accentColor,
    accentFillColor,
    accentSoftColor,
  };

  // 행 범위 하이라이트 타깃 해석 (highlightTargets가 highlightLineSpan보다 우선)
  const effectiveTargets: Array<RagHighlightTarget & { span: [number, number] }> = [];
  if (highlightTargets && highlightTargets.length > 0) {
    for (const target of highlightTargets) {
      const normalized = normalizeLineSpan(target.span ?? target.lineSpan);
      if (normalized) {
        effectiveTargets.push({ ...target, span: normalized, lineSpan: normalized });
      }
    }
  } else if (highlightLineSpan) {
    const normalized = normalizeLineSpan(highlightLineSpan);
    if (normalized) {
      effectiveTargets.push({
        id: "active-line-span",
        span: normalized,
        lineSpan: normalized,
        active: true,
      });
    }
  }

  // 모드 1: 행 범위 연속 단일 하이라이트 밴드 모드
  if (effectiveTargets.length > 0) {
    const docTextSize = baseTextSize ?? "text-[13.5px]";
    const blocks = parseMarkdownBlocks(text, 1);
    const groups = groupHighlightedBlocks(blocks, effectiveTargets);

    return (
      <div className="space-y-3 break-words [overflow-wrap:anywhere]">
        {groups.map((group, gIdx) => {
          if (!group.target) {
            return (
              <div key={`plain-${gIdx}`} className="space-y-2.5">
                {group.blocks.map((block, bIdx) =>
                  renderMarkdownBlock(
                    block,
                    `g-${gIdx}-b-${bIdx}`,
                    ctx,
                    docTextSize,
                  ),
                )}
              </div>
            );
          }

          const isActive = Boolean(group.target.active);
          const bandLabel = group.target.label
            ? sanitizeInlineLabel(group.target.label)
            : "근거 발췌";
          const normalizedSpan = normalizeLineSpan(
            group.target.span ?? group.target.lineSpan,
          );
          const spanLabel = normalizedSpan
            ? formatLineSpanLabel(normalizedSpan)
            : null;

          const activeBandPadding = highlightEdgeBleed
            ? "-mx-4 border-l-[3px] py-2.5 pl-[13px] pr-4"
            : "-mx-3 rounded-r-lg border-l-[3px] py-2.5 pl-[9px] pr-3";
          const inactiveBandPadding = highlightEdgeBleed
            ? "-mx-4 border-l-2 border-slate-300 bg-slate-50/85 py-2.5 pl-[14px] pr-4 dark:border-[#334457] dark:bg-[#16202b]/85"
            : "-mx-3 rounded-r-lg border-l-2 border-slate-300 bg-slate-50/85 py-2.5 pl-[10px] pr-3 dark:border-[#334457] dark:bg-[#16202b]/85";

          return (
            <div
              key={`band-${group.target.id}-${gIdx}`}
              data-highlighted="true"
              data-active-highlight={isActive ? "true" : undefined}
              style={
                isActive
                  ? {
                      borderColor: accentColor,
                      backgroundColor: accentSoftColor,
                    }
                  : undefined
              }
              className={`scroll-mt-6 transition-colors ${
                isActive ? activeBandPadding : inactiveBandPadding
              }`}
            >
              <div className="mb-2 flex flex-wrap items-center gap-1.5">
                <span
                  style={
                    isActive
                      ? { backgroundColor: accentFillColor, color: "#ffffff" }
                      : undefined
                  }
                  className={
                    isActive
                      ? "inline-flex items-center rounded px-1.5 py-0.5 text-[11px] font-bold leading-none tabular-nums"
                      : "inline-flex items-center rounded bg-slate-200 px-1.5 py-0.5 text-[11px] font-bold leading-none tabular-nums text-slate-700 dark:bg-[#243242] dark:text-[#cbd5e1]"
                  }
                >
                  {bandLabel}
                </span>
                {spanLabel ? (
                  <span className="text-[11px] font-medium tabular-nums text-slate-500 dark:text-[#94a3b8]">
                    {spanLabel}
                  </span>
                ) : null}
              </div>
              <div className="space-y-2.5">
                {group.blocks.map((block, bIdx) =>
                  renderMarkdownBlock(
                    block,
                    `g-${gIdx}-b-${bIdx}`,
                    ctx,
                    docTextSize,
                    group.target,
                  ),
                )}
              </div>
            </div>
          );
        })}
      </div>
    );
  }

  // 모드 2: 하위 호환 헤딩 기반 섹션 카드 뷰어 모드
  if (highlightHeading !== undefined) {
    const docTextSize = baseTextSize ?? "text-[13.5px]";
    const lines = text.split(/\r?\n/);
    const sections: Array<{ heading: string | null; bodyLines: string[] }> = [];
    let current: { heading: string | null; bodyLines: string[] } = {
      heading: null,
      bodyLines: [],
    };

    for (const raw of lines) {
      const h2Match = /^#{2,3}\s+(.+)$/.exec(raw.trim());
      if (h2Match) {
        if (current.heading !== null || current.bodyLines.some((l) => l.trim())) {
          sections.push(current);
        }
        current = { heading: h2Match[1].trim(), bodyLines: [] };
      } else if (/^#\s+/.test(raw.trim())) {
        continue;
      } else {
        current.bodyLines.push(raw);
      }
    }
    if (current.heading !== null || current.bodyLines.some((l) => l.trim())) {
      sections.push(current);
    }

    const normalizedHighlight = highlightHeading
      ? sanitizeInlineLabel(highlightHeading)
      : null;

    return (
      <div className="grid grid-cols-1 min-w-0 gap-3 break-words [overflow-wrap:anywhere]">
        {sections.map((sec, idx) => {
          const secBlocks = parseMarkdownBlocks(sec.bodyLines.join("\n"), 1);
          if (!sec.heading) {
            return (
              <div key={idx} className="min-w-0 space-y-2.5">
                {secBlocks.map((block, bIdx) =>
                  renderMarkdownBlock(
                    block,
                    `sec-${idx}-b-${bIdx}`,
                    ctx,
                    docTextSize,
                  ),
                )}
              </div>
            );
          }

          const cleanHeading = sanitizeInlineLabel(sec.heading);
          const isHighlighted = Boolean(
            highlightHeading &&
              (sec.heading === highlightHeading ||
                sec.heading.includes(highlightHeading) ||
                (normalizedHighlight &&
                  (cleanHeading === normalizedHighlight ||
                    cleanHeading.includes(normalizedHighlight)))),
          );

          return (
            <section
              key={idx}
              data-highlighted={isHighlighted ? "true" : undefined}
              data-active-highlight={isHighlighted ? "true" : undefined}
              style={
                isHighlighted
                  ? {
                      backgroundColor: accentSoftColor,
                      borderColor: accentColor,
                    }
                  : undefined
              }
              className={
                isHighlighted
                  ? "min-w-0 scroll-mt-6 rounded-xl border p-4 transition-colors"
                  : "min-w-0 rounded-xl border border-slate-200/80 bg-white p-4 dark:border-[#243242] dark:bg-[#111922]"
              }
            >
              <h3
                style={isHighlighted ? { color: accentColor } : undefined}
                className="text-[14px] font-bold leading-snug text-slate-900 dark:text-[#e6edf3]"
              >
                {renderInline(sec.heading, ctx, `sec-${idx}-h`)}
              </h3>
              <div className="mt-2.5 min-w-0 space-y-2.5 text-slate-700 dark:text-[#dbe4ee]">
                {secBlocks.map((block, bIdx) =>
                  renderMarkdownBlock(
                    block,
                    `sec-${idx}-b-${bIdx}`,
                    ctx,
                    docTextSize,
                  ),
                )}
              </div>
            </section>
          );
        })}
      </div>
    );
  }

  // 모드 3: 일반 채팅 메시지 렌더링
  const chatTextSize = baseTextSize ?? "text-[15px]";
  const blocks = parseMarkdownBlocks(text, 1);
  return (
    <div className="space-y-3 break-words [overflow-wrap:anywhere]">
      {blocks.map((block, bIdx) =>
        renderMarkdownBlock(block, `chat-b-${bIdx}`, ctx, chatTextSize),
      )}
    </div>
  );
}
