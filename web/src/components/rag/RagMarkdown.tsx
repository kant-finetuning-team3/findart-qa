import * as React from "react";
import { isLineRangeOverlapping, normalizeLineSpan } from "@/lib/rag-api";
import type { RagCitation, RagHighlightTarget } from "./types";

interface RagMarkdownProps {
  text: string;
  citations?: RagCitation[];
  activeSectionId?: string | null;
  onOpenCitation?: (citation: RagCitation, trigger: HTMLButtonElement) => void;
  highlightHeading?: string | null;
  highlightLineSpan?: number[] | null;
  highlightTargets?: RagHighlightTarget[];
  accentColor?: string;
  accentSoftColor?: string;
}

interface NormalizedLineTarget {
  id: string;
  label?: string;
  span: [number, number];
  active: boolean;
}

function renderInline(
  line: string,
  citations: RagCitation[] | undefined,
  activeSectionId: string | null | undefined,
  onOpenCitation: RagMarkdownProps["onOpenCitation"],
  accentColor: string,
  accentSoftColor: string,
): React.ReactNode[] {
  const tokenRe = /(\*\*[^*]+\*\*|`[^`]+`|\[(?:S)?(\d+)\])/g;
  const nodes: React.ReactNode[] = [];
  let lastIdx = 0;
  let match: RegExpExecArray | null;
  let key = 0;

  while ((match = tokenRe.exec(line)) !== null) {
    if (match.index > lastIdx) {
      nodes.push(line.slice(lastIdx, match.index));
    }
    const full = match[0];
    if (full.startsWith("**") && full.endsWith("**")) {
      nodes.push(
        <strong key={key++} className="font-semibold text-slate-950">
          {full.slice(2, -2)}
        </strong>,
      );
    } else if (full.startsWith("`") && full.endsWith("`")) {
      nodes.push(
        <code
          key={key++}
          className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[0.88em] text-slate-800"
        >
          {full.slice(1, -1)}
        </code>,
      );
    } else if (match[2]) {
      const idx = Number(match[2]) - 1;
      const cited = citations?.[idx];
      if (cited && onOpenCitation) {
        const isCurrent = Boolean(activeSectionId && cited.sectionId === activeSectionId);
        nodes.push(
          <button
            key={key++}
            type="button"
            onClick={(e) => onOpenCitation(cited, e.currentTarget)}
            aria-current={isCurrent || undefined}
            aria-label={`${cited.docTitle} ${cited.sectionHeading} 원문 열기`}
            style={{
              backgroundColor: accentSoftColor,
              color: accentColor,
              borderColor: isCurrent ? accentColor : "transparent",
            }}
            className="mx-0.5 inline-flex min-h-[22px] min-w-[24px] cursor-pointer items-center justify-center rounded-md border px-1.5 align-middle text-[11px] font-bold leading-none transition-colors hover:opacity-85 focus-visible:outline-2 focus-visible:outline-offset-2"
          >
            {idx + 1}
          </button>,
        );
      } else if (citations && citations.length > 0) {
        nodes.push(
          <span
            key={key++}
            style={{ backgroundColor: accentSoftColor, color: accentColor }}
            className="mx-0.5 inline-flex min-h-[20px] min-w-[22px] items-center justify-center rounded-md px-1.5 align-middle text-[11px] font-bold leading-none"
          >
            {match[2]}
          </span>,
        );
      } else {
        nodes.push(full);
      }
    }
    lastIdx = match.index + full.length;
  }

  if (lastIdx < line.length) {
    nodes.push(line.slice(lastIdx));
  }
  return nodes;
}

function parseTableRow(line: string): string[] {
  return line
    .trim()
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((cell) => cell.trim());
}

function isTableSeparator(line: string): boolean {
  const trimmed = line.trim();
  if (!trimmed.includes("|")) return false;
  const cells = parseTableRow(trimmed);
  return cells.length > 0 && cells.every((c) => /^:?-{2,}:?$/.test(c));
}

function parseTableAlignments(line: string): Array<"left" | "center" | "right"> {
  return parseTableRow(line).map((cell) => {
    const trimmed = cell.trim();
    if (trimmed.startsWith(":") && trimmed.endsWith(":")) return "center";
    if (trimmed.endsWith(":")) return "right";
    return "left";
  });
}

function renderFlowBlocks(
  lines: string[],
  citations: RagCitation[] | undefined,
  activeSectionId: string | null | undefined,
  onOpenCitation: RagMarkdownProps["onOpenCitation"],
  accentColor: string,
  accentSoftColor: string,
  baseTextSize = "text-[15px]",
  lineOffset = 1,
  highlightLineSpan?: number[] | null,
  lineTargets?: NormalizedLineTarget[],
): React.ReactNode[] {
  const blocks: React.ReactNode[] = [];
  const effectiveTargets: NormalizedLineTarget[] =
    lineTargets && lineTargets.length > 0
      ? lineTargets
      : (() => {
          const single = normalizeLineSpan(highlightLineSpan);
          return single ? [{ id: "default", span: single, active: true }] : [];
        })();
  const shownBadgeTargetIds = new Set<string>();
  let i = 0;
  let key = 0;

  const findMatchedTarget = (
    blockStart: number,
    blockEnd: number,
  ): NormalizedLineTarget | null => {
    if (effectiveTargets.length === 0) return null;
    const matching = effectiveTargets.filter((target) =>
      isLineRangeOverlapping(blockStart, blockEnd, target.span),
    );
    if (matching.length === 0) return null;
    return matching.find((t) => t.active) ?? matching[0] ?? null;
  };

  const takeTargetBadge = (target: NormalizedLineTarget): string | null => {
    if (!target.label || shownBadgeTargetIds.has(target.id)) return null;
    shownBadgeTargetIds.add(target.id);
    return target.label;
  };

  const wrapIfHighlighted = (
    node: React.ReactNode,
    blockStart: number,
    blockEnd: number,
  ): React.ReactNode => {
    const matched = findMatchedTarget(blockStart, blockEnd);
    if (!matched) {
      return node;
    }
    const badgeLabel = takeTargetBadge(matched);
    const isActive = matched.active;
    return (
      <div
        key={`hl-${key++}`}
        data-highlighted="true"
        data-active-highlight={isActive ? "true" : undefined}
        style={
          isActive
            ? {
                backgroundColor: accentSoftColor,
                borderColor: accentColor,
              }
            : undefined
        }
        className={
          isActive
            ? "rounded-lg border-l-[3px] px-3 py-2 transition-colors"
            : "rounded-lg border-l-2 border-slate-300 bg-slate-50/90 px-3 py-2 transition-colors"
        }
      >
        {badgeLabel ? (
          <div className="mb-1.5 flex items-center gap-1.5">
            <span
              style={
                isActive
                  ? { backgroundColor: accentColor, color: "#ffffff" }
                  : { backgroundColor: "#e2e8f0", color: "#334155" }
              }
              className="inline-flex h-5 items-center rounded-md px-1.5 text-[10px] font-bold tabular-nums"
            >
              {badgeLabel}
            </span>
          </div>
        ) : null}
        {node}
      </div>
    );
  };

  while (i < lines.length) {
    const trimmed = lines[i].trim();
    if (!trimmed) {
      i += 1;
      continue;
    }

    const blockStartLine = lineOffset + i;

    // Markdown table: header row + separator row
    if (
      trimmed.includes("|") &&
      i + 1 < lines.length &&
      isTableSeparator(lines[i + 1])
    ) {
      const headers = parseTableRow(lines[i]);
      const alignments = parseTableAlignments(lines[i + 1]);
      const rows: Array<{ cells: string[]; lineNum: number }> = [];
      i += 2;
      while (i < lines.length) {
        const nextLine = lines[i].trim();
        if (!nextLine || !nextLine.includes("|")) break;
        const parsedCells = parseTableRow(lines[i]);
        if (parsedCells.length < 2 && headers.length >= 2) break;
        rows.push({ cells: parsedCells, lineNum: lineOffset + i });
        i += 1;
      }
      const blockEndLine = lineOffset + i - 1;
      const tableTarget = findMatchedTarget(blockStartLine, blockEndLine);
      const tableBadge = tableTarget ? takeTargetBadge(tableTarget) : null;
      const alignClass = (idx: number) =>
        alignments[idx] === "center"
          ? "text-center"
          : alignments[idx] === "right"
            ? "text-right"
            : "text-left";
      blocks.push(
        <div
          key={key++}
          data-highlighted={tableTarget ? "true" : undefined}
          data-active-highlight={tableTarget?.active ? "true" : undefined}
          style={
            tableTarget?.active
              ? { borderColor: accentColor }
              : undefined
          }
          className={
            tableTarget && !tableTarget.active
              ? "max-w-full overflow-x-auto rounded-xl border border-slate-300 bg-white"
              : "max-w-full overflow-x-auto rounded-xl border border-slate-200 bg-white"
          }
        >
          {tableBadge ? (
            <div className="border-b border-slate-100 bg-slate-50/70 px-3 py-1.5">
              <span
                style={
                  tableTarget?.active
                    ? { backgroundColor: accentColor, color: "#ffffff" }
                    : { backgroundColor: "#e2e8f0", color: "#334155" }
                }
                className="inline-flex h-5 items-center rounded-md px-1.5 text-[10px] font-bold tabular-nums"
              >
                {tableBadge}
              </span>
            </div>
          ) : null}
          <table className="w-full min-w-[380px] border-collapse text-left text-[13px]">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50/90 text-xs font-bold text-slate-700">
                {headers.map((h, hIdx) => (
                  <th
                    key={hIdx}
                    scope="col"
                    className={`px-3 py-2.5 whitespace-nowrap tabular-nums ${alignClass(hIdx)}`}
                  >
                    {renderInline(
                      h,
                      citations,
                      activeSectionId,
                      onOpenCitation,
                      accentColor,
                      accentSoftColor,
                    )}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((row, rIdx) => {
                const rowTarget = findMatchedTarget(row.lineNum, row.lineNum);
                return (
                  <tr
                    key={rIdx}
                    style={
                      rowTarget?.active
                        ? { backgroundColor: accentSoftColor }
                        : undefined
                    }
                    className={
                      rowTarget && !rowTarget.active
                        ? "border-b border-slate-100 bg-slate-50/80 last:border-b-0"
                        : "border-b border-slate-100 last:border-b-0"
                    }
                  >
                    {headers.map((_, cIdx) => (
                      <td
                        key={cIdx}
                        className={`px-3 py-2 align-top text-slate-700 leading-relaxed tabular-nums ${alignClass(cIdx)}`}
                      >
                        {renderInline(
                          row.cells[cIdx] ?? "",
                          citations,
                          activeSectionId,
                          onOpenCitation,
                          accentColor,
                          accentSoftColor,
                        )}
                      </td>
                    ))}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>,
      );
      continue;
    }

    // Bullet list
    if (/^[-*•]\s+/.test(trimmed)) {
      const items: string[] = [];
      while (i < lines.length && /^[-*•]\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^[-*•]\s+/, ""));
        i += 1;
      }
      const blockEndLine = lineOffset + i - 1;
      blocks.push(
        wrapIfHighlighted(
          <ul key={key++} className={`list-disc space-y-1.5 pl-5 leading-[1.7] ${baseTextSize}`}>
            {items.map((item, idx) => (
              <li key={idx}>
                {renderInline(
                  item,
                  citations,
                  activeSectionId,
                  onOpenCitation,
                  accentColor,
                  accentSoftColor,
                )}
              </li>
            ))}
          </ul>,
          blockStartLine,
          blockEndLine,
        ),
      );
      continue;
    }

    // Ordered list
    if (/^\d+[.)]\s+/.test(trimmed)) {
      const items: string[] = [];
      while (i < lines.length && /^\d+[.)]\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^\d+[.)]\s+/, ""));
        i += 1;
      }
      const blockEndLine = lineOffset + i - 1;
      blocks.push(
        wrapIfHighlighted(
          <ol key={key++} className={`list-decimal space-y-1.5 pl-5 leading-[1.7] ${baseTextSize}`}>
            {items.map((item, idx) => (
              <li key={idx}>
                {renderInline(
                  item,
                  citations,
                  activeSectionId,
                  onOpenCitation,
                  accentColor,
                  accentSoftColor,
                )}
              </li>
            ))}
          </ol>,
          blockStartLine,
          blockEndLine,
        ),
      );
      continue;
    }

    // Blockquote
    if (trimmed.startsWith("> ")) {
      const quotes: string[] = [];
      while (i < lines.length && lines[i].trim().startsWith("> ")) {
        quotes.push(lines[i].trim().slice(2));
        i += 1;
      }
      const blockEndLine = lineOffset + i - 1;
      blocks.push(
        wrapIfHighlighted(
          <blockquote
            key={key++}
            style={{ borderColor: accentColor }}
            className="border-l-[3px] pl-3.5 text-[13.5px] leading-relaxed text-slate-600"
          >
            {quotes.join(" ")}
          </blockquote>,
          blockStartLine,
          blockEndLine,
        ),
      );
      continue;
    }

    // Headings inside general chat responses
    const hMatch = /^(#{1,3})\s+(.+)$/.exec(trimmed);
    if (hMatch) {
      const level = hMatch[1].length;
      const Tag = level === 1 ? "h2" : level === 2 ? "h3" : "h4";
      blocks.push(
        wrapIfHighlighted(
          <Tag
            key={key++}
            className={
              level === 1
                ? "mt-1 text-lg font-bold tracking-tight text-slate-950"
                : "mt-3 text-[15px] font-bold leading-snug text-slate-900"
            }
          >
            {hMatch[2].trim()}
          </Tag>,
          blockStartLine,
          blockStartLine,
        ),
      );
      i += 1;
      continue;
    }

    // Paragraph
    const paraLines: string[] = [trimmed];
    i += 1;
    while (
      i < lines.length &&
      lines[i].trim() &&
      !/^(#{1,3}\s+|[-*•]\s+|\d+[.)]\s+|>\s+)/.test(lines[i].trim()) &&
      !(lines[i].trim().includes("|") && i + 1 < lines.length && isTableSeparator(lines[i + 1]))
    ) {
      paraLines.push(lines[i].trim());
      i += 1;
    }
    const blockEndLine = lineOffset + i - 1;
    blocks.push(
      wrapIfHighlighted(
        <p key={key++} className={`leading-[1.75] text-slate-800 ${baseTextSize}`}>
          {renderInline(
            paraLines.join(" "),
            citations,
            activeSectionId,
            onOpenCitation,
            accentColor,
            accentSoftColor,
          )}
        </p>,
        blockStartLine,
        blockEndLine,
      ),
    );
  }

  return blocks;
}

export function RagMarkdown({
  text,
  citations,
  activeSectionId,
  onOpenCitation,
  highlightHeading,
  highlightLineSpan,
  highlightTargets,
  accentColor = "#1d4354",
  accentSoftColor = "#e9f2f6",
}: RagMarkdownProps) {
  const lines = text.split(/\r?\n/);

  const normalizedLineTargets: NormalizedLineTarget[] = (highlightTargets ?? []).flatMap(
    (target): NormalizedLineTarget[] => {
      const span = normalizeLineSpan(target.lineSpan);
      if (!span) return [];
      return [
        {
          id: target.id,
          label: target.label,
          span,
          active: Boolean(target.active),
        },
      ];
    },
  );

  // 라인 범위 하이라이트 모드: 공시 원문 전체를 블록 단위로 렌더링하며 활성/형제 발췌 구간을 강조한다.
  if (normalizedLineTargets.length > 0 || highlightLineSpan !== undefined) {
    return (
      <div className="grid gap-3 break-words [overflow-wrap:anywhere]">
        {renderFlowBlocks(
          lines,
          citations,
          activeSectionId,
          onOpenCitation,
          accentColor,
          accentSoftColor,
          "text-[13.5px]",
          1,
          highlightLineSpan,
          normalizedLineTargets,
        )}
      </div>
    );
  }

  const headingTargets = (highlightTargets ?? []).filter((t) => Boolean(t.heading));

  // Document viewer / studio preview mode: group ## headings into highlightable section cards
  if (highlightHeading !== undefined || headingTargets.length > 0) {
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

    return (
      <div className="grid gap-3 break-words [overflow-wrap:anywhere]">
        {sections.map((sec, idx) => {
          if (!sec.heading) {
            return (
              <div key={idx} className="grid gap-2.5">
                {renderFlowBlocks(
                  sec.bodyLines,
                  citations,
                  activeSectionId,
                  onOpenCitation,
                  accentColor,
                  accentSoftColor,
                  "text-[13.5px]",
                )}
              </div>
            );
          }

          const matchedTargets = headingTargets.filter(
            (target) =>
              target.heading &&
              (sec.heading === target.heading || sec.heading!.includes(target.heading)),
          );
          const matchedTarget =
            matchedTargets.find((t) => t.active) ?? matchedTargets[0] ?? null;
          const legacyHighlighted = Boolean(
            highlightHeading &&
              (sec.heading === highlightHeading || sec.heading.includes(highlightHeading)),
          );
          const isHighlighted = Boolean(matchedTarget || legacyHighlighted);
          const isActive = Boolean(matchedTarget?.active || (!matchedTarget && legacyHighlighted));
          return (
            <section
              key={idx}
              data-highlighted={isHighlighted ? "true" : undefined}
              data-active-highlight={isActive ? "true" : undefined}
              style={
                isActive
                  ? {
                      backgroundColor: accentSoftColor,
                      borderColor: accentColor,
                    }
                  : undefined
              }
              className={
                isActive
                  ? "rounded-xl border p-4 transition-colors"
                  : isHighlighted
                    ? "rounded-xl border border-slate-300 bg-slate-50/90 p-4 transition-colors"
                    : "rounded-xl border border-slate-200/80 bg-white p-4"
              }
            >
              <div className="flex items-center gap-2">
                {matchedTarget?.label ? (
                  <span
                    style={
                      isActive
                        ? { backgroundColor: accentColor, color: "#ffffff" }
                        : { backgroundColor: "#e2e8f0", color: "#334155" }
                    }
                    className="inline-flex h-5 shrink-0 items-center rounded-md px-1.5 text-[10px] font-bold tabular-nums"
                  >
                    {matchedTarget.label}
                  </span>
                ) : null}
                <h3
                  style={isActive ? { color: accentColor } : undefined}
                  className="text-[14px] font-bold leading-snug text-slate-900"
                >
                  {sec.heading}
                </h3>
              </div>
              <div className="mt-2.5 grid gap-2.5 text-slate-700">
                {renderFlowBlocks(
                  sec.bodyLines,
                  citations,
                  activeSectionId,
                  onOpenCitation,
                  accentColor,
                  accentSoftColor,
                  "text-[13.5px]",
                )}
              </div>
            </section>
          );
        })}
      </div>
    );
  }

  // Standard chat message rendering
  return (
    <div className="grid gap-3 break-words [overflow-wrap:anywhere]">
      {renderFlowBlocks(
        lines,
        citations,
        activeSectionId,
        onOpenCitation,
        accentColor,
        accentSoftColor,
        "text-[15px]",
      )}
    </div>
  );
}
