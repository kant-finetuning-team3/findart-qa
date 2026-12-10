import test from "node:test";
import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import {
  DEFAULT_SOURCE_PANEL_WIDTH,
  MAX_SOURCE_PANEL_WIDTH,
  MIN_SOURCE_PANEL_WIDTH,
  clampSourcePanelWidth,
  dedupeCitationMeta,
  formatSnippetPreview,
  groupHighlightedBlocks,
  isLineRangeOverlapping,
  normalizeLineSpan,
  parseInlineTokens,
  parseMarkdownBlocks,
  sanitizeInlineLabel,
  unescapeMarkdownText,
  type RagInlineToken,
} from "@/components/rag/markdownParser";
import type { RagHighlightTarget } from "@/components/rag/types";

function collectText(tokens: RagInlineToken[]): string {
  return tokens
    .map((t) => {
      if (t.type === "text" || t.type === "code") return t.value;
      if (t.type === "break") return "\n";
      if (t.type === "citation") return t.raw;
      return collectText(t.children);
    })
    .join("");
}

test("parseMarkdownBlocks parses H4-H6 headings with escaped punctuation", () => {
  const md = [
    "#### 1\\. 정정대상 공시서류 :",
    "##### 가. 권유기간",
    "###### 확인서",
  ].join("\n");

  const blocks = parseMarkdownBlocks(md, 1);
  assert.equal(blocks.length, 3);

  assert.equal(blocks[0]?.type, "heading");
  if (blocks[0]?.type === "heading") {
    assert.equal(blocks[0].level, 4);
    assert.equal(collectText(parseInlineTokens(blocks[0].text)), "1. 정정대상 공시서류 :");
  }

  assert.equal(blocks[1]?.type, "heading");
  if (blocks[1]?.type === "heading") {
    assert.equal(blocks[1].level, 5);
    assert.equal(collectText(parseInlineTokens(blocks[1].text)), "가. 권유기간");
  }

  assert.equal(blocks[2]?.type, "heading");
  if (blocks[2]?.type === "heading") {
    assert.equal(blocks[2].level, 6);
    assert.equal(collectText(parseInlineTokens(blocks[2].text)), "확인서");
  }
});

test("unescapeMarkdownText and parseInlineTokens handle CommonMark escapes while preserving currency backslash+digit", () => {
  const escaped =
    "항목 \\- 1\\. 기간 2024\\~2025 \\* 주석\\) A\\&B \\[참고\\] \\`코드\\` \\<비고\\> \\+10% \\_합계";
  const expected =
    "항목 - 1. 기간 2024~2025 * 주석) A&B [참고] `코드` <비고> +10% _합계";
  assert.equal(unescapeMarkdownText(escaped), expected);
  assert.equal(collectText(parseInlineTokens(escaped)), expected);

  // 원화 표기(\80,000,000,000)처럼 백슬래시 뒤에 숫자가 오는 경우는 보존한다.
  const currency = "발행총액 \\80,000,000,000 (액면가 \\5,000)";
  assert.equal(unescapeMarkdownText(currency), currency);
  assert.equal(collectText(parseInlineTokens(currency)), currency);
});

test("parseInlineTokens converts <br>/<br/> to break tokens while preserving Korean and non-tag angle brackets", () => {
  const brTokens = parseInlineTokens("첫째 줄<br>둘째 줄<br/><br />셋째 줄");
  assert.equal(
    brTokens.filter((t) => t.type === "break").length,
    2,
    "연속된 <br/><br />는 단일 break 토큰으로 병합되어야 한다",
  );
  assert.equal(collectText(brTokens), "첫째 줄\n둘째 줄\n셋째 줄");

  const koreanBrackets = "<주요 원재료 등의 가격변동 추이> 및 <IR> 자료 참고";
  const bracketTokens = parseInlineTokens(koreanBrackets);
  assert.equal(bracketTokens.some((t) => t.type === "break" || t.type === "link"), false);
  assert.equal(collectText(bracketTokens), koreanBrackets);
});

test("parseInlineTokens allows safe http/https/mailto links and blocks javascript: schemes", () => {
  const safe = parseInlineTokens(
    "공시 원문 <https://dart.fss.or.kr/dsaf001/main.do> 및 [전자공시](https://dart.fss.or.kr) / <mailto:ir@example.com>",
  );
  const links = safe.filter((t) => t.type === "link");
  assert.equal(links.length, 3);
  if (links[0]?.type === "link") {
    assert.equal(links[0].href, "https://dart.fss.or.kr/dsaf001/main.do");
  }
  if (links[1]?.type === "link") {
    assert.equal(links[1].href, "https://dart.fss.or.kr");
    assert.equal(links[1].label, "전자공시");
  }
  if (links[2]?.type === "link") {
    assert.equal(links[2].href, "mailto:ir@example.com");
  }

  const unsafe = parseInlineTokens("위험 [클릭](javascript:alert(1)) 및 [데이터](data:text/html,hi)");
  assert.equal(unsafe.some((t) => t.type === "link"), false);
  assert.equal(collectText(unsafe), "위험 클릭 및 데이터");
});

test("parseInlineTokens and formatSnippetPreview handle CommonMark angle-bracketed URLs and block unsafe schemes", () => {
  const skUrl = "https://www.skhynix.com/ir/UI-FR-IR12_T6";
  const angleLinkMd = `참고: [<${skUrl}>](<${skUrl}>) 확인`;
  const tokens = parseInlineTokens(angleLinkMd);
  const linkToken = tokens.find((t) => t.type === "link");
  assert.ok(linkToken && linkToken.type === "link");
  assert.equal(linkToken.href, skUrl);
  assert.equal(linkToken.label, skUrl);
  assert.equal(collectText(tokens), `참고: ${skUrl} 확인`);

  const snippet = formatSnippetPreview(angleLinkMd);
  assert.equal(snippet, `참고: ${skUrl} 확인`);

  const unsafeAngle = parseInlineTokens(
    "차단 [<javascript:alert(1)>](<javascript:alert(1)>) 및 [링크](<javascript:void(0)>)",
  );
  assert.equal(unsafeAngle.some((t) => t.type === "link"), false);
  assert.equal(collectText(unsafeAngle), "차단 <javascript:alert(1)> 및 링크");
});

test("parseMarkdownBlocks strips redundant double bullets '- \\-' while preserving inline escaped hyphens", () => {
  const md = [
    "- \\- SK하이닉스 이사회 내 위원회 구성 현황",
    "- **※ 관련공시**: \\-",
  ].join("\n");

  const blocks = parseMarkdownBlocks(md, 1);
  assert.equal(blocks.length, 1);
  assert.equal(blocks[0]?.type, "list");
  if (blocks[0]?.type === "list") {
    assert.equal(blocks[0].items.length, 2);
    assert.equal(blocks[0].items[0]?.text, "SK하이닉스 이사회 내 위원회 구성 현황");
    assert.equal(blocks[0].items[1]?.text, "**※ 관련공시**: \\-");
    assert.equal(collectText(parseInlineTokens(blocks[0].items[1]!.text)), "※ 관련공시: -");
  }
});

test("parseMarkdownBlocks preserves nested indented bullet depths", () => {
  const md = [
    "- 1단계 항목",
    "  - 2단계 하위 항목",
    "    - 3단계 세부 항목",
    "- 다시 1단계 항목",
  ].join("\n");

  const blocks = parseMarkdownBlocks(md, 1);
  assert.equal(blocks.length, 1);
  assert.equal(blocks[0]?.type, "list");
  if (blocks[0]?.type === "list") {
    assert.equal(blocks[0].ordered, false);
    assert.deepEqual(
      blocks[0].items.map((item) => ({ depth: item.depth, text: item.text })),
      [
        { depth: 0, text: "1단계 항목" },
        { depth: 1, text: "2단계 하위 항목" },
        { depth: 2, text: "3단계 세부 항목" },
        { depth: 0, text: "다시 1단계 항목" },
      ],
    );
  }
});

test("parseMarkdownBlocks supports single-dash table dividers and headerless fallback for truncated pipe-row excerpts", () => {
  const singleDashTable = [
    "| 구분 | 제56기 | 제55기 |",
    "| - | -: | :-: |",
    "| 매출액 | \\80,000,000,000 | \\72,000,000,000 |",
  ].join("\n");

  const stdBlocks = parseMarkdownBlocks(singleDashTable, 1);
  assert.equal(stdBlocks.length, 1);
  assert.equal(stdBlocks[0]?.type, "table");
  if (stdBlocks[0]?.type === "table") {
    assert.equal(stdBlocks[0].hasHeader, true);
    assert.deepEqual(stdBlocks[0].headers, ["구분", "제56기", "제55기"]);
    assert.deepEqual(stdBlocks[0].alignments, ["left", "right", "center"]);
    assert.equal(stdBlocks[0].rows.length, 1);
    assert.equal(stdBlocks[0].rows[0]?.cells[1], "\\80,000,000,000");
  }

  // 헤더가 잘린 채 본문 행만 발췌된 공시 표 조각
  const headerlessExcerpt = [
    "| 당기순이익 | 12,345 | 11,200 |",
    "| 영업이익 | 18,900 | 16,400 |",
    "| 현금배당성향 | 25.4% | 23.1% |",
  ].join("\n");

  const headlessBlocks = parseMarkdownBlocks(headerlessExcerpt, 40);
  assert.equal(headlessBlocks.length, 1);
  assert.equal(headlessBlocks[0]?.type, "table");
  if (headlessBlocks[0]?.type === "table") {
    assert.equal(headlessBlocks[0].hasHeader, false);
    assert.deepEqual(headlessBlocks[0].headers, []);
    assert.equal(headlessBlocks[0].headerLine, null);
    assert.equal(headlessBlocks[0].rows.length, 3);
    assert.equal(headlessBlocks[0].startLine, 40);
    assert.equal(headlessBlocks[0].endLine, 42);
  }
});

test("formatSnippetPreview and sanitizeInlineLabel remove broken <br, ---, and escaped markers", () => {
  const rawSnippet = [
    "#### 1\\. **배당 정책**<br/>",
    "| 구분 | 금액 |",
    "| --- | --- |",
    "| 현금배당 \\- 보통주 | \\80,000,000,000<br",
  ].join("\n");

  const preview = formatSnippetPreview(rawSnippet);
  assert.equal(preview.includes("<br"), false);
  assert.equal(preview.includes("---"), false);
  assert.equal(preview.includes("\\-"), false);
  assert.equal(preview.includes("**"), false);
  assert.equal(preview.includes("\\80,000,000,000"), true);
  assert.equal(preview.includes("1. 배당 정책"), true);
  assert.equal(preview.includes("현금배당 - 보통주"), true);

  assert.equal(
    sanitizeInlineLabel("#### 1\\. 주요<br/>원재료 \\- 추이"),
    "#### 1. 주요 원재료 - 추이",
  );
});

test("groupHighlightedBlocks merges contiguous multi-block+table spans and separates inactive siblings", () => {
  const md = [
    "# 사업보고서",
    "",
    "#### 1\\. 배당 정책",
    "",
    "회사는 주주가치 제고를 위해 현금배당을 실시합니다.",
    "",
    "| 구분 | 2024년 |",
    "| - | -: |",
    "| 현금배당 | 1,000 |",
    "",
    "중간 일반 본문 문단입니다.",
    "",
    "#### 2\\. 자사주 매입",
    "",
    "자사주 매입 소각을 병행합니다.",
  ].join("\n");

  const blocks = parseMarkdownBlocks(md, 1);
  const targets: RagHighlightTarget[] = [
    { id: "t-active", span: [3, 9], active: true, label: "1-1" },
    { id: "t-sibling", lineSpan: [13, 15], active: false, label: "1-2" },
  ];

  const groups = groupHighlightedBlocks(blocks, targets);
  // 그룹 구성: [plain(#사업보고서), active(heading+para+table), plain(중간 본문), sibling(heading+para)]
  assert.equal(groups.length, 4);
  assert.equal(groups[0]?.target, null);
  assert.equal(groups[1]?.target?.id, "t-active");
  assert.equal(groups[1]?.target?.active, true);
  assert.equal(groups[1]?.blocks.length, 3);
  assert.deepEqual(
    groups[1]?.blocks.map((b) => b.type),
    ["heading", "paragraph", "table"],
  );
  assert.equal(groups[2]?.target, null);
  assert.equal(groups[3]?.target?.id, "t-sibling");
  assert.equal(groups[3]?.target?.active, false);
  assert.equal(groups[3]?.blocks.length, 2);

  // line span 정규화 및 겹침 유틸 검증
  assert.deepEqual(normalizeLineSpan([9, 3]), [3, 9]);
  assert.equal(isLineRangeOverlapping(3, 9, [9, 12]), true);
  assert.equal(isLineRangeOverlapping(3, 8, [9, 12]), false);
});

test("clampSourcePanelWidth enforces updated 540 default, 380~780 bounds, and 360px chat headroom", () => {
  assert.equal(DEFAULT_SOURCE_PANEL_WIDTH, 540);
  assert.equal(MIN_SOURCE_PANEL_WIDTH, 380);
  assert.equal(MAX_SOURCE_PANEL_WIDTH, 780);
  assert.equal(clampSourcePanelWidth(Number.NaN), 540);
  assert.equal(clampSourcePanelWidth(120), 380);
  assert.equal(clampSourcePanelWidth(1200), 780);
  // 좁은 뷰포트(900px)에서는 채팅 본문 최소폭(360px)을 남겨 540px 이하로 제한
  assert.equal(clampSourcePanelWidth(700, 900), 540);
  // 매우 좁은 뷰포트에서도 최소 패널폭(380px) 하한 유지
  assert.equal(clampSourcePanelWidth(500, 600), 380);
});

test("dedupeCitationMeta suppresses redundant heading, line span, and docTitle-contained meta badges", () => {
  // 1. headingLabel === spanText ('1~2행' / '1~2행') -> spanText 숨김
  assert.deepEqual(
    dedupeCitationMeta({
      docTitle: "SK하이닉스 2024 사업보고서",
      headingLabel: "1~2행",
      spanText: "1~2행",
    }),
    {
      headingLabel: "1~2행",
      spanText: null,
      metaBadge: null,
    },
  );

  // 2. headingLabel이 spanText를 포함 ('배당 정책 (10~20행)' / '10~20행') -> spanText 숨김
  assert.deepEqual(
    dedupeCitationMeta({
      docTitle: "HMM 2024 사업보고서",
      headingLabel: "배당 정책 (10~20행)",
      spanText: "10~20행",
    }),
    {
      headingLabel: "배당 정책 (10~20행)",
      spanText: null,
      metaBadge: null,
    },
  );

  // 3. docTitle이 metaBadge를 포함 ('SK하이닉스 사업보고서' / 'SK하이닉스') -> metaBadge 숨김
  assert.deepEqual(
    dedupeCitationMeta({
      docTitle: "SK하이닉스 사업보고서",
      headingLabel: "이사회 현황",
      spanText: "30~45행",
      metaBadge: "SK하이닉스",
    }),
    {
      headingLabel: "이사회 현황",
      spanText: "30~45행",
      metaBadge: null,
    },
  );
});

test("web/src/components/rag/*.tsx에서 Tailwind v4 line-clamp-*와 block 클래스를 같은 className에 동시 사용하지 않는다", () => {
  const ragDir = join(process.cwd(), "src", "components", "rag");
  const tsxFiles = readdirSync(ragDir).filter((name) => name.endsWith(".tsx"));
  assert.ok(tsxFiles.includes("RagDocumentStudio.tsx"));

  const violations: string[] = [];
  const classAttrRegex = /className=(?:"([^"]*)"|\{`([^`]*)`\})/g;

  for (const file of tsxFiles) {
    const content = readFileSync(join(ragDir, file), "utf8");
    for (const match of content.matchAll(classAttrRegex)) {
      const rawClass = match[1] ?? match[2] ?? "";
      const tokens = rawClass.split(/\s+/).filter(Boolean);
      const hasLineClamp = tokens.some((t) => /(?:^|:)line-clamp-\d+$/.test(t));
      const hasBlock = tokens.some((t) => /(?:^|:)block$/.test(t));
      if (hasLineClamp && hasBlock) {
        violations.push(`${file}: ${rawClass}`);
      }
    }
  }

  assert.deepEqual(violations, []);
});
