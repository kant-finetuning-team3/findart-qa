import * as React from "react";
import { isLineRangeOverlapping, normalizeLineSpan } from "@/lib/rag-api";
import type { RagCitation } from "./types";

interface RagMarkdownProps {
  text: string;
  citations?: RagCitation[];
  activeSectionId?: string | null;
  onOpenCitation?: (citation: RagCitation, trigger: HTMLButtonElement) => void;
  highlightHeading?: string | null;
  highlightLineSpan?: number[] | null;
  accentColor?: string;
  accentSoftColor?: string;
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
): React.ReactNode[] {
  const blocks: React.ReactNode[] = [];
  const normalizedSpan = normalizeLineSpan(highlightLineSpan);
  let i = 0;
  let key = 0;

  const wrapIfHighlighted = (
    node: React.ReactNode,
    blockStart: number,
    blockEnd: number,
  ): React.ReactNode => {
    if (!normalizedSpan || !isLineRangeOverlapping(blockStart, blockEnd, normalizedSpan)) {
      return node;
    }
    return (
      <div
        key={`hl-${key++}`}
        data-highlighted="true"
        style={{
          backgroundColor: accentSoftColor,
          borderColor: accentColor,
        }}
        className="rounded-lg border-l-[3px] px-3 py-2 transition-colors"
      >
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
      const tableOverlaps = isLineRangeOverlapping(blockStartLine, blockEndLine, normalizedSpan);
      const alignClass = (idx: number) =>
        alignments[idx] === "center"
          ? "text-center"
          : alignments[idx] === "right"
            ? "text-right"
            : "text-left";
      blocks.push(
        <div
          key={key++}
          data-highlighted={tableOverlaps ? "true" : undefined}
          style={tableOverlaps ? { borderColor: accentColor } : undefined}
          className="max-w-full overflow-x-auto rounded-xl border border-slate-200 bg-white"
        >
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
                const rowHighlighted = isLineRangeOverlapping(
                  row.lineNum,
                  row.lineNum,
                  normalizedSpan,
                );
                return (
                  <tr
                    key={rIdx}
                    style={rowHighlighted ? { backgroundColor: accentSoftColor } : undefined}
                    className="border-b border-slate-100 last:border-b-0"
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
  accentColor = "#1d4354",
  accentSoftColor = "#e9f2f6",
}: RagMarkdownProps) {
  const lines = text.split(/\r?\n/);

  // 라인 범위 하이라이트 모드: 공시 원문 전체를 블록 단위로 렌더링하며 line_span 구간을 강조한다.
  if (highlightLineSpan !== undefined) {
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
        )}
      </div>
    );
  }

  // Document viewer / studio preview mode: group ## headings into highlightable section cards
  if (highlightHeading !== undefined) {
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

          const isHighlighted = Boolean(
            highlightHeading &&
              (sec.heading === highlightHeading || sec.heading.includes(highlightHeading)),
          );
          return (
            <section
              key={idx}
              data-highlighted={isHighlighted ? "true" : undefined}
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
                  ? "rounded-xl border p-4 transition-colors"
                  : "rounded-xl border border-slate-200/80 bg-white p-4"
              }
            >
              <h3
                style={isHighlighted ? { color: accentColor } : undefined}
                className="text-[14px] font-bold leading-snug text-slate-900"
              >
                {sec.heading}
              </h3>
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
