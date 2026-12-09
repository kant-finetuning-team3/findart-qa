import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import {
  findSiblingCitations,
  groupCitations,
  resolveCitationGroupKey,
} from "@/components/rag/citationGrouping";
import type { RagCitation } from "@/components/rag/types";

function makeCitation(overrides: Partial<RagCitation> & { id: string; docId: string }): RagCitation {
  return {
    docTitle: "HMM 2024 사업보고서",
    sectionId: `${overrides.docId}:${overrides.id}`,
    sectionHeading: "HMM · 사업보고서 · 10~20행",
    snippet: "요약 발췌 내용입니다.",
    company: "HMM",
    docType: "사업보고서",
    ...overrides,
  };
}

test("groupCitations groups same-docId multi-excerpts and keeps single-excerpt docs flat", () => {
  const citations: RagCitation[] = [
    makeCitation({
      id: "S1",
      docId: "doc-hmm-1",
      docTitle: "HMM 2024 사업보고서",
      sectionId: "doc-hmm-1:5-12:1",
      lineSpan: [5, 12],
      excerptIndex: 1,
      excerptLabel: "연결재무제표 요약",
    }),
    makeCitation({
      id: "S2",
      docId: "doc-hmm-1",
      docTitle: "HMM 2024 사업보고서",
      sectionId: "doc-hmm-1:80-95:2",
      lineSpan: [80, 95],
      excerptIndex: 2,
      excerptLabel: "배당 정책 주석",
    }),
    makeCitation({
      id: "S3",
      docId: "doc-sec-1",
      docTitle: "삼성전자 2024 사업보고서",
      sectionId: "doc-sec-1:30-42:3",
      company: "삼성전자",
      lineSpan: [30, 42],
    }),
  ];

  const groups = groupCitations(citations, { groupBy: "docId", numbering: "hierarchical" });
  assert.equal(groups.length, 2);

  assert.equal(groups[0]?.groupIndex, 1);
  assert.equal(groups[0]?.docId, "doc-hmm-1");
  assert.equal(groups[0]?.items.length, 2);
  assert.equal(groups[0]?.items[0]?.globalIndex, 1);
  assert.equal(groups[0]?.items[0]?.itemIndex, 1);
  assert.equal(groups[0]?.items[0]?.displayNumber, "1-1");
  assert.equal(groups[0]?.items[1]?.globalIndex, 2);
  assert.equal(groups[0]?.items[1]?.itemIndex, 2);
  assert.equal(groups[0]?.items[1]?.displayNumber, "1-2");

  assert.equal(groups[1]?.groupIndex, 2);
  assert.equal(groups[1]?.docId, "doc-sec-1");
  assert.equal(groups[1]?.items.length, 1);
  assert.equal(groups[1]?.items[0]?.globalIndex, 3);
  assert.equal(groups[1]?.items[0]?.itemIndex, 1);
  assert.equal(groups[1]?.items[0]?.displayNumber, "2");
});

test("groupCitations merges same-docTitle different-docId excerpts when groupBy='docTitle'", () => {
  const citations: RagCitation[] = [
    makeCitation({
      id: "S1",
      docId: "doc-hmm-a",
      docTitle: "HMM 2024 사업보고서",
      sectionId: "doc-hmm-a:10-20:1",
      lineSpan: [10, 20],
    }),
    makeCitation({
      id: "S2",
      docId: "doc-hmm-a",
      docTitle: "HMM 2024 사업보고서",
      sectionId: "doc-hmm-a:90-105:2",
      lineSpan: [90, 105],
    }),
    makeCitation({
      id: "S3",
      docId: "doc-sec-1",
      docTitle: "삼성전자 2024 사업보고서",
      sectionId: "doc-sec-1:12-24:3",
      company: "삼성전자",
      lineSpan: [12, 24],
    }),
    makeCitation({
      id: "S4",
      docId: "doc-hmm-b",
      docTitle: "HMM 2024 사업보고서",
      sectionId: "doc-hmm-b:40-55:4",
      lineSpan: [40, 55],
    }),
  ];

  // docTitle 모드에서는 doc-hmm-a 2건 + doc-hmm-b 1건이 첫 등장 위치(그룹 1)에 묶인다.
  const byTitle = groupCitations(citations, { groupBy: "docTitle", numbering: "hierarchical" });
  assert.equal(byTitle.length, 2);
  assert.equal(byTitle[0]?.docTitle, "HMM 2024 사업보고서");
  assert.deepEqual(
    byTitle[0]?.items.map((item) => ({
      id: item.citation.id,
      globalIndex: item.globalIndex,
      displayNumber: item.displayNumber,
    })),
    [
      { id: "S1", globalIndex: 1, displayNumber: "1-1" },
      { id: "S2", globalIndex: 2, displayNumber: "1-2" },
      { id: "S4", globalIndex: 4, displayNumber: "1-3" },
    ],
  );
  assert.equal(byTitle[1]?.items[0]?.displayNumber, "2");
  assert.equal(byTitle[1]?.items[0]?.globalIndex, 3);

  // docId 모드에서는 doc-hmm-a, doc-sec-1, doc-hmm-b 3개 그룹으로 분리된다.
  const byId = groupCitations(citations, { groupBy: "docId", numbering: "hierarchical" });
  assert.equal(byId.length, 3);
  assert.equal(byId[0]?.items.length, 2);
  assert.equal(byId[1]?.items.length, 1);
  assert.equal(byId[2]?.items.length, 1);
});

test("groupCitations supports global numbering, custom groupBy, and empty input", () => {
  assert.deepEqual(groupCitations([]), []);

  const citations: RagCitation[] = [
    makeCitation({ id: "S1", docId: "d1", docTitle: "공시 A", company: "현대차" }),
    makeCitation({ id: "S2", docId: "d2", docTitle: "공시 B", company: "현대차" }),
  ];

  const globalGroups = groupCitations(citations, {
    groupBy: (c) => c.company || c.docId,
    numbering: "global",
  });
  assert.equal(globalGroups.length, 1);
  assert.deepEqual(
    globalGroups[0]?.items.map((item) => item.displayNumber),
    ["1", "2"],
  );
  assert.equal(resolveCitationGroupKey(citations[0]!, (c) => c.company || c.docId), "현대차");
});

test("findSiblingCitations returns numbered sibling list for active citation", () => {
  const citations: RagCitation[] = [
    makeCitation({ id: "S1", docId: "doc-1", docTitle: "SK하이닉스 사업보고서", sectionId: "doc-1:5-12:1" }),
    makeCitation({ id: "S2", docId: "doc-1", docTitle: "SK하이닉스 사업보고서", sectionId: "doc-1:80-95:2" }),
    makeCitation({ id: "S3", docId: "doc-2", docTitle: "삼성전자 사업보고서", sectionId: "doc-2:10-20:3" }),
  ];

  const siblings = findSiblingCitations(citations, citations[1], {
    groupBy: "docTitle",
    numbering: "hierarchical",
  });
  assert.equal(siblings.length, 2);
  assert.deepEqual(
    siblings.map((item) => item.displayNumber),
    ["1-1", "1-2"],
  );

  assert.deepEqual(findSiblingCitations(citations, null), []);
});

test("RagCitationTree and RagChatWorkspace have zero Tailwind v4 line-clamp + block conflicts", () => {
  const filesToCheck = [
    "src/components/rag/RagCitationTree.tsx",
    "src/components/rag/RagChatWorkspace.tsx",
  ];

  for (const relPath of filesToCheck) {
    const src = readFileSync(resolve(process.cwd(), relPath), "utf8");
    const classMatches = [...src.matchAll(/className="([^"]+)"/g)].map((m) => m[1]);

    for (const cls of classMatches) {
      const tokens = cls.split(/\s+/);
      const hasLineClamp = tokens.some((t) => /^line-clamp-\d+$/.test(t));
      const hasBlock = tokens.includes("block");
      assert.equal(
        hasLineClamp && hasBlock,
        false,
        `Tailwind v4 conflict in ${relPath}: 'block' overrides 'line-clamp-*' display:-webkit-box in "${cls}"`,
      );
    }
  }

  const treeSrc = readFileSync(
    resolve(process.cwd(), "src/components/rag/RagCitationTree.tsx"),
    "utf8",
  );
  const previewTagMatches = [
    ...treeSrc.matchAll(/<span\s+className="([^"]+)"[^>]*>\s*\{preview\}\s*<\/span>/g),
  ];
  assert.ok(
    previewTagMatches.length >= 2,
    "Expected preview spans for single and multi-excerpt rows",
  );
  for (const match of previewTagMatches) {
    const tokens = match[1].split(/\s+/);
    assert.ok(
      tokens.includes("block") && tokens.includes("truncate"),
      `Preview span must use 'block truncate', got "${match[1]}"`,
    );
  }
});
