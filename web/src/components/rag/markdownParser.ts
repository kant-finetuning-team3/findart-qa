import type { RagHighlightTarget } from "./types";

export const DEFAULT_SOURCE_PANEL_WIDTH = 540;
export const MIN_SOURCE_PANEL_WIDTH = 380;
export const MAX_SOURCE_PANEL_WIDTH = 780;
const MIN_CHAT_MAIN_WIDTH = 360;

const ASCII_PUNCTUATION = new Set(
  "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~".split(""),
);

const COMMONMARK_ESCAPE_RE = /\\([!"#$%&'()*+,\-./:;<=>?@[\\\]^_`{|}~])/g;
const BR_TAG_RE = /<br\s*\/?>/gi;
const TRAILING_BROKEN_BR_RE = /<br\s*\/?$/gi;
const CONSECUTIVE_BR_RE = /^(?:<br\s*\/?>)(?:\s*<br\s*\/?>)*/i;
const SAFE_AUTOLINK_RE = /^<((?:https?:\/\/|mailto:)[^\s<>]+)>/i;
const CITATION_TOKEN_RE = /^\[(?:S)?(\d+)\]/;

export type RagInlineToken =
  | { type: "text"; value: string }
  | { type: "strong"; children: RagInlineToken[] }
  | { type: "em"; children: RagInlineToken[] }
  | { type: "code"; value: string }
  | { type: "link"; href: string; label: string; children: RagInlineToken[] }
  | { type: "citation"; raw: string; index: number }
  | { type: "break" };

export interface RagMarkdownListItem {
  text: string;
  depth: number;
  startLine: number;
  endLine: number;
}

export type RagTableAlignment = "left" | "center" | "right";

export interface RagMarkdownTableRow {
  cells: string[];
  line: number;
}

export type RagMarkdownBlock =
  | {
      type: "heading";
      level: 1 | 2 | 3 | 4 | 5 | 6;
      text: string;
      startLine: number;
      endLine: number;
    }
  | {
      type: "table";
      hasHeader: boolean;
      headers: string[];
      headerLine: number | null;
      alignments: RagTableAlignment[];
      rows: RagMarkdownTableRow[];
      startLine: number;
      endLine: number;
    }
  | {
      type: "list";
      ordered: boolean;
      items: RagMarkdownListItem[];
      startLine: number;
      endLine: number;
    }
  | {
      type: "blockquote";
      lines: string[];
      startLine: number;
      endLine: number;
    }
  | {
      type: "paragraph";
      text: string;
      startLine: number;
      endLine: number;
    };

export interface HighlightedBlockGroup {
  target: RagHighlightTarget | null;
  blocks: RagMarkdownBlock[];
  startLine: number;
  endLine: number;
}

export function normalizeLineSpan(
  lineSpan?: [number, number] | number[] | null,
): [number, number] | null {
  if (!lineSpan || lineSpan.length === 0) return null;
  const rawStart = Number(lineSpan[0]);
  const rawEnd = lineSpan.length >= 2 ? Number(lineSpan[1]) : rawStart;
  if (!Number.isFinite(rawStart) || !Number.isFinite(rawEnd)) return null;
  const start = Math.trunc(Math.min(rawStart, rawEnd));
  const end = Math.trunc(Math.max(rawStart, rawEnd));
  if (end < 1) return null;
  return [Math.max(1, start), end];
}

export function isLineRangeOverlapping(
  blockStart: number,
  blockEnd: number,
  targetSpan?: [number, number] | number[] | null,
): boolean {
  const normalized = normalizeLineSpan(targetSpan);
  if (!normalized) return false;
  const [spanStart, spanEnd] = normalized;
  return blockStart <= spanEnd && blockEnd >= spanStart;
}

export function unescapeMarkdownText(text: string): string {
  if (!text) return "";
  return text.replace(COMMONMARK_ESCAPE_RE, "$1");
}

export function sanitizeInlineLabel(text: string): string {
  if (!text) return "";
  const withoutBr = text.replace(BR_TAG_RE, " ").replace(TRAILING_BROKEN_BR_RE, " ");
  return unescapeMarkdownText(withoutBr).replace(/\s+/g, " ").trim();
}

export function formatSnippetPreview(snippet: string): string {
  if (!snippet) return "";
  // 1. <br>/<br/> 및 잘린 끝단 <br 조각을 먼저 공백으로 치환
  let out = snippet.replace(BR_TAG_RE, " ").replace(TRAILING_BROKEN_BR_RE, " ");
  // 2. 마크다운 링크 [text](url) 및 CommonMark [text](<url>) -> text
  out = out.replace(
    /\[([^\]]+)\]\((?:<[^>\r\n]+>|[^)\s]+)(?:\s+"[^"]*")?\)/g,
    "$1",
  );
  // 3. 자동 링크 <https?://...> / <mailto:...> -> URL / 이메일 텍스트
  out = out.replace(/<(https?:\/\/[^\s<>]+)>/gi, "$1");
  out = out.replace(/<mailto:([^\s<>]+)>/gi, "$1");
  // 4. 표 구분선 행 및 인라인 구분자(| --- |) 제거
  out = out
    .split(/\r?\n/)
    .filter((line) => !isTableSeparator(line))
    .join(" ");
  out = out.replace(/\|(?:\s*:?-{1,}:?\s*\|)+/g, " ");
  // 5. 헤딩 해시(#) 및 인용구(>) 접두사 제거
  out = out.replace(/(?:^|\s)#{1,6}\s+/g, " ");
  out = out.replace(/^\s*>\s?/gm, "");
  // 6. 이스케이프되지 않은 마크다운 서식 기호(*, `, |)만 제거
  out = stripUnescapedMarkdownMarkers(out);
  // 7. CommonMark ASCII 구두점 이스케이프 해제 (\80,000 등 원화 숫자 표기 보존)
  out = unescapeMarkdownText(out);
  // 8. 공백 정규화
  return out.replace(/\s+/g, " ").trim();
}

function stripUnescapedMarkdownMarkers(text: string): string {
  let result = "";
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    if (ch === "\\" && i + 1 < text.length && ASCII_PUNCTUATION.has(text[i + 1])) {
      result += ch + text[i + 1];
      i += 1;
      continue;
    }
    if (ch === "*" || ch === "`") {
      continue;
    }
    if (ch === "|") {
      result += " ";
      continue;
    }
    result += ch;
  }
  return result;
}

function isSafeLinkHref(rawHref: string): boolean {
  const trimmed = rawHref.trim();
  if (!trimmed) return false;
  const lower = trimmed.toLowerCase();
  return (
    lower.startsWith("http://") ||
    lower.startsWith("https://") ||
    lower.startsWith("mailto:")
  );
}

function extractLinkHref(rawTarget: string): string {
  const trimmed = rawTarget.trim();
  if (trimmed.startsWith("<")) {
    const closeAngle = trimmed.indexOf(">");
    if (closeAngle > 1) {
      return trimmed.slice(1, closeAngle).trim();
    }
  }
  return trimmed.split(/\s+/)[0] ?? "";
}

function unwrapAngleUrlLabel(rawLabel: string): string | null {
  const match = /^<((?:https?:\/\/|mailto:)[^\s<>]+)>$/i.exec(rawLabel.trim());
  if (!match) return null;
  const inner = match[1];
  return inner.toLowerCase().startsWith("mailto:") ? inner.slice(7) : inner;
}

function findUnescapedChar(text: string, target: string, startIdx: number): number {
  for (let i = startIdx; i < text.length; i += 1) {
    if (text[i] === "\\" && i + 1 < text.length && ASCII_PUNCTUATION.has(text[i + 1])) {
      i += 1;
      continue;
    }
    if (text[i] === target) return i;
  }
  return -1;
}

function findClosingLinkParen(text: string, startIdx: number): number {
  let depth = 0;
  for (let i = startIdx; i < text.length; i += 1) {
    if (text[i] === "\\" && i + 1 < text.length && ASCII_PUNCTUATION.has(text[i + 1])) {
      i += 1;
      continue;
    }
    if (text[i] === "(") {
      depth += 1;
    } else if (text[i] === ")") {
      if (depth === 0) return i;
      depth -= 1;
    }
  }
  return -1;
}

function findClosingDoubleAsterisk(text: string, startIdx: number): number {
  for (let i = startIdx; i < text.length - 1; i += 1) {
    if (text[i] === "\\" && i + 1 < text.length && ASCII_PUNCTUATION.has(text[i + 1])) {
      i += 1;
      continue;
    }
    if (text[i] === "*" && text[i + 1] === "*") {
      return i;
    }
  }
  return -1;
}

function findClosingSingleAsterisk(text: string, startIdx: number): number {
  for (let i = startIdx; i < text.length; i += 1) {
    if (text[i] === "\\" && i + 1 < text.length && ASCII_PUNCTUATION.has(text[i + 1])) {
      i += 1;
      continue;
    }
    if (text[i] === "*") {
      if (text[i + 1] === "*") {
        i += 1;
        continue;
      }
      if (i > startIdx && text[i - 1] !== " ") {
        return i;
      }
    }
  }
  return -1;
}

export function parseInlineTokens(text: string): RagInlineToken[] {
  if (!text) return [];
  const tokens: RagInlineToken[] = [];
  let textBuf = "";
  let i = 0;

  const flushText = () => {
    if (textBuf) {
      tokens.push({ type: "text", value: textBuf });
      textBuf = "";
    }
  };

  while (i < text.length) {
    const ch = text[i];

    // 1. CommonMark ASCII 구두점 이스케이프
    if (ch === "\\" && i + 1 < text.length && ASCII_PUNCTUATION.has(text[i + 1])) {
      textBuf += text[i + 1];
      i += 2;
      continue;
    }

    // 2. <br> / <br/> 태그 및 안전한 자동 링크
    if (ch === "<") {
      const rest = text.slice(i);
      const brMatch = CONSECUTIVE_BR_RE.exec(rest);
      if (brMatch) {
        flushText();
        tokens.push({ type: "break" });
        i += brMatch[0].length;
        continue;
      }

      const autoMatch = SAFE_AUTOLINK_RE.exec(rest);
      if (autoMatch && isSafeLinkHref(autoMatch[1])) {
        const href = autoMatch[1];
        const label = href.toLowerCase().startsWith("mailto:")
          ? href.slice(7)
          : href;
        flushText();
        tokens.push({
          type: "link",
          href,
          label,
          children: [{ type: "text", value: label }],
        });
        i += autoMatch[0].length;
        continue;
      }
    }

    // 3. 인라인 코드 `...`
    if (ch === "`") {
      const closeIdx = text.indexOf("`", i + 1);
      if (closeIdx > i + 1) {
        flushText();
        tokens.push({ type: "code", value: text.slice(i + 1, closeIdx) });
        i = closeIdx + 1;
        continue;
      }
    }

    // 4. 굵게 **...**
    if (ch === "*" && text[i + 1] === "*") {
      const closeIdx = findClosingDoubleAsterisk(text, i + 2);
      if (closeIdx > i + 2) {
        const inner = text.slice(i + 2, closeIdx);
        if (inner.trim().length > 0) {
          flushText();
          tokens.push({
            type: "strong",
            children: parseInlineTokens(inner),
          });
          i = closeIdx + 2;
          continue;
        }
      }
    }

    // 5. 기울임 *...*
    if (ch === "*" && text[i + 1] !== "*" && text[i + 1] !== " " && i + 1 < text.length) {
      const closeIdx = findClosingSingleAsterisk(text, i + 1);
      if (closeIdx > i + 1) {
        const inner = text.slice(i + 1, closeIdx);
        if (inner.trim().length > 0) {
          flushText();
          tokens.push({
            type: "em",
            children: parseInlineTokens(inner),
          });
          i = closeIdx + 1;
          continue;
        }
      }
    }

    // 6. 마크다운 링크 [label](href) 또는 인용 토큰 [1] / [S1]
    if (ch === "[") {
      const closeBracket = findUnescapedChar(text, "]", i + 1);
      if (closeBracket > i + 1 && text[closeBracket + 1] === "(") {
        const closeParen = findClosingLinkParen(text, closeBracket + 2);
        if (closeParen > closeBracket + 2) {
          const rawLabel = text.slice(i + 1, closeBracket);
          const rawTarget = text.slice(closeBracket + 2, closeParen).trim();
          const href = extractLinkHref(rawTarget);
          const unwrappedUrlLabel = unwrapAngleUrlLabel(rawLabel);
          if (isSafeLinkHref(href)) {
            flushText();
            if (unwrappedUrlLabel !== null) {
              tokens.push({
                type: "link",
                href,
                label: unwrappedUrlLabel,
                children: [{ type: "text", value: unwrappedUrlLabel }],
              });
            } else {
              tokens.push({
                type: "link",
                href,
                label: unescapeMarkdownText(rawLabel),
                children: parseInlineTokens(rawLabel),
              });
            }
            i = closeParen + 1;
            continue;
          }
          // 안전하지 않은 스킴(javascript:, data:, vbscript: 등)은 일반 텍스트로 차단
          textBuf += unwrappedUrlLabel ?? unescapeMarkdownText(rawLabel);
          i = closeParen + 1;
          continue;
        }
      }

      const citeMatch = CITATION_TOKEN_RE.exec(text.slice(i));
      if (citeMatch) {
        flushText();
        tokens.push({
          type: "citation",
          raw: citeMatch[0],
          index: Number(citeMatch[1]),
        });
        i += citeMatch[0].length;
        continue;
      }
    }

    textBuf += ch;
    i += 1;
  }

  flushText();
  return tokens;
}

function splitTableRow(line: string): string[] {
  let trimmed = line.trim();
  if (trimmed.startsWith("|")) {
    trimmed = trimmed.slice(1);
  }
  if (trimmed.endsWith("|") && !trimmed.endsWith("\\|")) {
    trimmed = trimmed.slice(0, -1);
  }

  const cells: string[] = [];
  let buf = "";
  for (let i = 0; i < trimmed.length; i += 1) {
    if (
      trimmed[i] === "\\" &&
      i + 1 < trimmed.length &&
      trimmed[i + 1] === "|"
    ) {
      buf += "\\|";
      i += 1;
      continue;
    }
    if (trimmed[i] === "|") {
      cells.push(buf.trim());
      buf = "";
      continue;
    }
    buf += trimmed[i];
  }
  cells.push(buf.trim());
  return cells;
}

function isTableSeparator(line: string): boolean {
  const trimmed = line.trim();
  if (!trimmed.includes("|")) return false;
  const cells = splitTableRow(trimmed);
  return cells.length > 0 && cells.every((c) => /^:?-{1,}:?$/.test(c));
}

function parseTableAlignments(line: string): RagTableAlignment[] {
  return splitTableRow(line).map((cell) => {
    const trimmed = cell.trim();
    if (trimmed.startsWith(":") && trimmed.endsWith(":")) return "center";
    if (trimmed.endsWith(":")) return "right";
    return "left";
  });
}

function isPipeTableRow(line: string): boolean {
  const trimmed = line.trim();
  if (!trimmed.startsWith("|") || !trimmed.endsWith("|") || trimmed.endsWith("\\|")) {
    return false;
  }
  if (isTableSeparator(trimmed)) return false;
  return splitTableRow(trimmed).length >= 2;
}

function getIndentWidth(rawLine: string): number {
  let width = 0;
  for (let i = 0; i < rawLine.length; i += 1) {
    if (rawLine[i] === " ") {
      width += 1;
    } else if (rawLine[i] === "\t") {
      width += 2;
    } else {
      break;
    }
  }
  return width;
}

function matchListLine(
  rawLine: string,
): { ordered: boolean; indent: number; text: string } | null {
  const ulMatch = /^(\s*)[-*•]\s+(.+)$/.exec(rawLine);
  if (ulMatch) {
    return {
      ordered: false,
      indent: getIndentWidth(ulMatch[1]),
      text: ulMatch[2].replace(/^\\-\s+/, ""),
    };
  }
  const olMatch = /^(\s*)\d+[.)]\s+(.+)$/.exec(rawLine);
  if (olMatch) {
    return {
      ordered: true,
      indent: getIndentWidth(olMatch[1]),
      text: olMatch[2],
    };
  }
  return null;
}

function startsHeaderlessTable(lines: string[], startIdx: number): number {
  if (!isPipeTableRow(lines[startIdx])) return 0;
  const colCount = splitTableRow(lines[startIdx]).length;
  let endIdx = startIdx + 1;
  while (endIdx < lines.length && isPipeTableRow(lines[endIdx])) {
    if (splitTableRow(lines[endIdx]).length !== colCount) break;
    endIdx += 1;
  }
  const rowCount = endIdx - startIdx;
  return rowCount >= 2 ? rowCount : 0;
}

export function parseMarkdownBlocks(
  text: string,
  lineOffset = 1,
): RagMarkdownBlock[] {
  if (!text) return [];
  const lines = text.split(/\r?\n/);
  const blocks: RagMarkdownBlock[] = [];
  let i = 0;

  while (i < lines.length) {
    const rawLine = lines[i];
    const trimmed = rawLine.trim();
    if (!trimmed) {
      i += 1;
      continue;
    }

    // 1. 표준 GFM 표 (헤더 + 구분선)
    if (
      trimmed.includes("|") &&
      i + 1 < lines.length &&
      isTableSeparator(lines[i + 1])
    ) {
      const startLine = lineOffset + i;
      const headers = splitTableRow(rawLine);
      const alignments = parseTableAlignments(lines[i + 1]);
      const rows: RagMarkdownTableRow[] = [];
      let endLine = lineOffset + i + 1;
      i += 2;

      while (i < lines.length) {
        const nextTrimmed = lines[i].trim();
        if (!nextTrimmed || !nextTrimmed.includes("|")) break;
        if (/^#{1,6}\s+/.test(nextTrimmed) || nextTrimmed.startsWith(">")) break;
        const parsedCells = splitTableRow(lines[i]);
        if (parsedCells.length < 2 && headers.length >= 2) break;
        rows.push({ cells: parsedCells, line: lineOffset + i });
        endLine = lineOffset + i;
        i += 1;
      }

      blocks.push({
        type: "table",
        hasHeader: true,
        headers,
        headerLine: startLine,
        alignments,
        rows,
        startLine,
        endLine,
      });
      continue;
    }

    // 2. 헤더 없는 표 조각 폴백 (열 수가 일치하는 2행 이상의 파이프 행)
    const headerlessCount = startsHeaderlessTable(lines, i);
    if (headerlessCount >= 2) {
      const startLine = lineOffset + i;
      const rows: RagMarkdownTableRow[] = [];
      const colCount = splitTableRow(lines[i]).length;
      for (let offset = 0; offset < headerlessCount; offset += 1) {
        rows.push({
          cells: splitTableRow(lines[i + offset]),
          line: lineOffset + i + offset,
        });
      }
      const endLine = lineOffset + i + headerlessCount - 1;
      blocks.push({
        type: "table",
        hasHeader: false,
        headers: [],
        headerLine: null,
        alignments: Array.from({ length: colCount }, () => "left"),
        rows,
        startLine,
        endLine,
      });
      i += headerlessCount;
      continue;
    }

    // 3. 헤딩 (H1-H6)
    const hMatch = /^(#{1,6})\s+(.+)$/.exec(trimmed);
    if (hMatch) {
      const level = hMatch[1].length as 1 | 2 | 3 | 4 | 5 | 6;
      const lineNum = lineOffset + i;
      blocks.push({
        type: "heading",
        level,
        text: hMatch[2].trim(),
        startLine: lineNum,
        endLine: lineNum,
      });
      i += 1;
      continue;
    }

    // 4. 목록 (들여쓰기 깊이 보존)
    const firstList = matchListLine(rawLine);
    if (firstList) {
      const startLine = lineOffset + i;
      const ordered = firstList.ordered;
      const baseIndent = firstList.indent;
      const items: RagMarkdownListItem[] = [];
      let endLine = startLine;

      while (i < lines.length) {
        const matched = matchListLine(lines[i]);
        if (!matched) break;
        if (matched.indent <= baseIndent && matched.ordered !== ordered) break;
        const depth = Math.floor(Math.max(0, matched.indent - baseIndent) / 2);
        const lineNum = lineOffset + i;
        items.push({
          text: matched.text,
          depth,
          startLine: lineNum,
          endLine: lineNum,
        });
        endLine = lineNum;
        i += 1;
      }

      blocks.push({
        type: "list",
        ordered,
        items,
        startLine,
        endLine,
      });
      continue;
    }

    // 5. 인용구
    if (/^>\s?/.test(trimmed)) {
      const startLine = lineOffset + i;
      const quoteLines: string[] = [];
      let endLine = startLine;
      while (i < lines.length && /^>\s?/.test(lines[i].trim())) {
        quoteLines.push(lines[i].trim().replace(/^>\s?/, ""));
        endLine = lineOffset + i;
        i += 1;
      }
      blocks.push({
        type: "blockquote",
        lines: quoteLines,
        startLine,
        endLine,
      });
      continue;
    }

    // 6. 일반 문단
    const startLine = lineOffset + i;
    const paraLines: string[] = [trimmed];
    let endLine = startLine;
    i += 1;
    while (i < lines.length) {
      const nextRaw = lines[i];
      const nextTrimmed = nextRaw.trim();
      if (!nextTrimmed) break;
      if (/^#{1,6}\s+/.test(nextTrimmed)) break;
      if (/^>\s?/.test(nextTrimmed)) break;
      if (matchListLine(nextRaw)) break;
      if (
        nextTrimmed.includes("|") &&
        i + 1 < lines.length &&
        isTableSeparator(lines[i + 1])
      ) {
        break;
      }
      if (startsHeaderlessTable(lines, i) >= 2) break;
      paraLines.push(nextTrimmed);
      endLine = lineOffset + i;
      i += 1;
    }

    blocks.push({
      type: "paragraph",
      text: paraLines.join(" "),
      startLine,
      endLine,
    });
  }

  return blocks;
}

export function groupHighlightedBlocks(
  blocks: RagMarkdownBlock[],
  targets: RagHighlightTarget[],
): HighlightedBlockGroup[] {
  if (blocks.length === 0) return [];
  const validTargets = targets.flatMap((target) => {
    const normalized = normalizeLineSpan(target.span ?? target.lineSpan);
    if (!normalized) return [];
    return [{ ...target, span: normalized }];
  });
  const groups: HighlightedBlockGroup[] = [];

  for (const block of blocks) {
    let matchedTarget: RagHighlightTarget | null = null;
    for (const target of validTargets) {
      if (isLineRangeOverlapping(block.startLine, block.endLine, target.span)) {
        if (!matchedTarget || (target.active && !matchedTarget.active)) {
          matchedTarget = target;
        }
      }
    }

    const prev = groups[groups.length - 1];
    if (matchedTarget && prev?.target && prev.target.id === matchedTarget.id) {
      prev.blocks.push(block);
      prev.endLine = Math.max(prev.endLine, block.endLine);
    } else {
      groups.push({
        target: matchedTarget,
        blocks: [block],
        startLine: block.startLine,
        endLine: block.endLine,
      });
    }
  }

  return groups;
}

export function clampSourcePanelWidth(
  width: number,
  viewportWidth?: number,
): number {
  const safeWidth = Number.isFinite(width) ? width : DEFAULT_SOURCE_PANEL_WIDTH;
  let effectiveMax = MAX_SOURCE_PANEL_WIDTH;
  if (
    typeof viewportWidth === "number" &&
    Number.isFinite(viewportWidth) &&
    viewportWidth > 0
  ) {
    const maxForViewport = Math.floor(viewportWidth - MIN_CHAT_MAIN_WIDTH);
    effectiveMax = Math.max(
      MIN_SOURCE_PANEL_WIDTH,
      Math.min(MAX_SOURCE_PANEL_WIDTH, maxForViewport),
    );
  }
  return Math.round(
    Math.min(effectiveMax, Math.max(MIN_SOURCE_PANEL_WIDTH, safeWidth)),
  );
}

export interface DedupeCitationMetaInput {
  docTitle?: string | null;
  headingLabel?: string | null;
  spanText?: string | null;
  metaBadge?: string | null;
}

export interface DedupeCitationMetaResult {
  headingLabel: string | null;
  spanText: string | null;
  metaBadge: string | null;
}

function normalizeMetaForCompare(value?: string | null): string {
  if (!value) return "";
  return sanitizeInlineLabel(value).replace(/\s+/g, "").toLowerCase();
}

export function dedupeCitationMeta(
  input: DedupeCitationMetaInput,
): DedupeCitationMetaResult {
  const cleanDocTitle = input.docTitle ? sanitizeInlineLabel(input.docTitle) : "";
  const cleanHeading = input.headingLabel ? sanitizeInlineLabel(input.headingLabel) : "";
  const cleanSpan = input.spanText ? sanitizeInlineLabel(input.spanText) : "";
  const cleanMetaBadge = input.metaBadge ? sanitizeInlineLabel(input.metaBadge) : "";

  const normDocTitle = normalizeMetaForCompare(cleanDocTitle);
  const normHeading = normalizeMetaForCompare(cleanHeading);
  const normSpan = normalizeMetaForCompare(cleanSpan);
  const normMetaBadge = normalizeMetaForCompare(cleanMetaBadge);

  const headingLabel =
    !cleanHeading || (normDocTitle && normDocTitle.includes(normHeading))
      ? null
      : cleanHeading;

  const visibleNormHeading = headingLabel ? normHeading : "";
  const spanText =
    !cleanSpan || (visibleNormHeading && visibleNormHeading.includes(normSpan))
      ? null
      : cleanSpan;

  const metaBadge =
    !cleanMetaBadge || (normDocTitle && normDocTitle.includes(normMetaBadge))
      ? null
      : cleanMetaBadge;

  return { headingLabel, spanText, metaBadge };
}
