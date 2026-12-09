import test from "node:test";
import assert from "node:assert/strict";
import {
  buildSourceHighlightTargets,
  formatSiblingChipLabel,
} from "@/lib/source-panel";
import type { RagCitation, RagNumberedCitation } from "@/components/rag/types";

function makeCitation(overrides: Partial<RagCitation> & { id: string; docId: string }): RagCitation {
  return {
    docTitle: "삼성전자 2024 사업보고서",
    sectionId: `${overrides.docId}:${overrides.id}`,
    sectionHeading: "삼성전자 · 사업보고서 · 10~20행",
    snippet: "요약 발췌",
    company: "삼성전자",
    docType: "사업보고서",
    ...overrides,
  };
}

test("buildSourceHighlightTargets includes all same-docId siblings with active flag and labels", () => {
  const c1 = makeCitation({
    id: "S1",
    docId: "doc-a",
    sectionId: "doc-a:42-68:1",
    lineSpan: [42, 68],
    excerptIndex: 1,
    excerptLabel: "배당 정책 요약",
  });
  const c2 = makeCitation({
    id: "S2",
    docId: "doc-a",
    sectionId: "doc-a:180-215:2",
    lineSpan: [180, 215],
    excerptIndex: 2,
    excerptLabel: "현금배당 상세",
  });
  const c3 = makeCitation({
    id: "S3",
    docId: "doc-b",
    sectionId: "doc-b:10-20:3",
    lineSpan: [10, 20],
  });

  const siblings: RagNumberedCitation[] = [
    { citation: c1, globalIndex: 1, groupIndex: 1, itemIndex: 1, displayNumber: "1-1" },
    { citation: c2, globalIndex: 2, groupIndex: 1, itemIndex: 2, displayNumber: "1-2" },
    { citation: c3, globalIndex: 3, groupIndex: 1, itemIndex: 3, displayNumber: "1-3" },
  ];

  const targets = buildSourceHighlightTargets(c2, siblings);
  assert.equal(targets.length, 2);
  assert.deepEqual(targets, [
    {
      id: "doc-a:42-68:1",
      label: "1-1",
      heading: c1.sectionHeading,
      lineSpan: [42, 68],
      active: false,
    },
    {
      id: "doc-a:180-215:2",
      label: "1-2",
      heading: c2.sectionHeading,
      lineSpan: [180, 215],
      active: true,
    },
  ]);
});

test("buildSourceHighlightTargets falls back to active citation when siblings are empty", () => {
  const c1 = makeCitation({
    id: "S1",
    docId: "doc-a",
    sectionId: "doc-a:42-68:1",
    lineSpan: [42, 68],
  });

  const targets = buildSourceHighlightTargets(c1, []);
  assert.deepEqual(targets, [
    {
      id: "doc-a:42-68:1",
      heading: c1.sectionHeading,
      lineSpan: [42, 68],
      active: true,
    },
  ]);
});

test("formatSiblingChipLabel prefers lineSpan, then excerptLabel, then sectionHeading", () => {
  assert.equal(
    formatSiblingChipLabel(
      makeCitation({
        id: "S1",
        docId: "doc-a",
        lineSpan: [42, 68],
        excerptLabel: "배당 정책 요약",
      }),
    ),
    "42~68행",
  );

  assert.equal(
    formatSiblingChipLabel(
      makeCitation({
        id: "S2",
        docId: "doc-a",
        lineSpan: [215, 180],
      }),
    ),
    "180~215행",
  );

  assert.equal(
    formatSiblingChipLabel(
      makeCitation({
        id: "S3",
        docId: "doc-a",
        lineSpan: [],
        excerptLabel: "현금배당 상세",
      }),
    ),
    "현금배당 상세",
  );

  assert.equal(
    formatSiblingChipLabel(
      makeCitation({
        id: "S4",
        docId: "doc-a",
        lineSpan: undefined,
        excerptLabel: undefined,
        sectionHeading: "배당 관련 사항",
      }),
    ),
    "배당 관련 사항",
  );
});

test("formatSiblingChipLabel sanitizes escaped punctuation and <br> tags in excerptLabel and sectionHeading", () => {
  assert.equal(
    formatSiblingChipLabel(
      makeCitation({
        id: "S5",
        docId: "doc-a",
        lineSpan: undefined,
        excerptLabel: "1\\. 정정대상 공시서류<br/>R\\&D 투자\\(원\\)",
      }),
    ),
    "1. 정정대상 공시서류 R&D 투자(원)",
  );

  assert.equal(
    formatSiblingChipLabel(
      makeCitation({
        id: "S6",
        docId: "doc-a",
        lineSpan: [],
        excerptLabel: "<br>  <br/>",
        sectionHeading: "#### 2\\. 주요 원재료<br>가격변동 \\~ 2024\\.",
      }),
    ),
    "#### 2. 주요 원재료 가격변동 ~ 2024.",
  );

  assert.equal(
    formatSiblingChipLabel(
      makeCitation({
        id: "S7",
        docId: "doc-a",
        lineSpan: undefined,
        excerptLabel: "발행가액 \\80,000,000,000<br>",
      }),
    ),
    "발행가액 \\80,000,000,000",
  );
});

test("buildSourceHighlightTargets sanitizes escaped punctuation and <br> tags in heading and label", () => {
  const c1 = makeCitation({
    id: "S1",
    docId: "doc-a",
    sectionId: "doc-a:10-25:1",
    lineSpan: [10, 25],
    sectionHeading: "1\\. 정정대상<br/>공시서류 \\(요약\\)",
  });
  const c2 = makeCitation({
    id: "S2",
    docId: "doc-a",
    sectionId: "doc-a:40-55:2",
    lineSpan: [40, 55],
    sectionHeading: "2\\. 주요 원재료<br>가격변동 \\- 2024",
  });

  const siblings: RagNumberedCitation[] = [
    { citation: c1, globalIndex: 1, groupIndex: 1, itemIndex: 1, displayNumber: "1\\-1" },
    { citation: c2, globalIndex: 2, groupIndex: 1, itemIndex: 2, displayNumber: "1-2<br>" },
  ];

  const targets = buildSourceHighlightTargets(c1, siblings);
  assert.deepEqual(targets, [
    {
      id: "doc-a:10-25:1",
      label: "1-1",
      heading: "1. 정정대상 공시서류 (요약)",
      lineSpan: [10, 25],
      active: true,
    },
    {
      id: "doc-a:40-55:2",
      label: "1-2",
      heading: "2. 주요 원재료 가격변동 - 2024",
      lineSpan: [40, 55],
      active: false,
    },
  ]);

  const fallbackTargets = buildSourceHighlightTargets(c2, []);
  assert.deepEqual(fallbackTargets, [
    {
      id: "doc-a:40-55:2",
      heading: "2. 주요 원재료 가격변동 - 2024",
      lineSpan: [40, 55],
      active: true,
    },
  ]);
});
