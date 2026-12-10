import assert from "node:assert/strict";
import test from "node:test";
import { isValidElement, type ReactElement, type ReactNode } from "react";
import { LatencyDetails } from "./LatencyDetails";
import { RagMarkdown } from "./rag/RagMarkdown";

type Element = ReactElement<{ children?: ReactNode }>;

function find(node: ReactNode, tag: string): Element[] {
  if (Array.isArray(node)) return node.flatMap((child) => find(child, tag));
  if (!isValidElement<{ children?: ReactNode }>(node)) return [];
  return [...(node.type === tag ? [node] : []), ...find(node.props.children, tag)];
}

function text(node: ReactNode): string {
  if (Array.isArray(node)) return node.map(text).join("");
  if (isValidElement<{ children?: ReactNode }>(node)) return text(node.props.children);
  return typeof node === "string" ? node : "";
}

test("latency details nest Luna under retrieval and derive decode from generation minus TTFT", () => {
  const tree = LatencyDetails({ totalMs: 52684, breakdown: {
    total_ms: 52684, retrieval_ms: 2868, luna_ms: 2635, generation_ms: 49813, ttft_ms: 33479,
  } });
  assert.match(text(tree), /52,684 ms \(100%\)/);
  const [retrieval, generation] = find(tree, "li").filter((item) => find(item, "ul").length > 0);
  assert.match(text(retrieval), /검색.*2,868 ms \(5\.4%\)/);
  assert.deepEqual(find(retrieval, "li").slice(1).map(text), ["Luna2,635 ms"]);
  assert.match(text(generation), /답변 생성.*49,813 ms \(94\.6%\)/);
  assert.deepEqual(find(generation, "li").slice(1).map(text), [
    "TTFT · 첫 답변 토큰까지33,479 ms", "Decode · 첫 답변 토큰 이후16,334 ms",
  ]);
  assert.match(text(tree), /기타 처리.*3 ms/);
});

test("missing TTFT and zero total do not report an invented decode or share", () => {
  const tree = LatencyDetails({ totalMs: 0, breakdown: { total_ms: 0, generation_ms: 0 } });
  assert.doesNotMatch(text(tree), /TTFT|Decode|Luna|질의 분석|기타 처리|NaN|Infinity|%/);
});

test("latency details nest routing_ms under retrieval without distorting other latency", () => {
  // 1) routing_ms와 luna_ms가 모두 있을 때 검색 하위 항목에 함께 표시하고 other는 total - retrieval - generation 유지
  const treeBoth = LatencyDetails({
    totalMs: 10000,
    breakdown: {
      total_ms: 10000,
      routing_ms: 350,
      retrieval_ms: 2000,
      luna_ms: 1400,
      generation_ms: 7900,
      ttft_ms: 1200,
    },
  });
  const [retrievalBoth] = find(treeBoth, "li").filter((item) => find(item, "ul").length > 0);
  assert.deepEqual(find(retrievalBoth, "li").slice(1).map(text), [
    "질의 분석(라우팅)350 ms",
    "Luna1,400 ms",
  ]);
  assert.match(text(treeBoth), /기타 처리.*100 ms \(1%\)/);

  // 2) routing_ms만 있고 luna_ms가 없을 때도 검색 하위에 질의 분석(라우팅) 행 표시
  const treeRoutingOnly = LatencyDetails({
    totalMs: 600,
    breakdown: {
      total_ms: 600,
      routing_ms: 420,
      retrieval_ms: 580,
      generation_ms: 0,
    },
  });
  const [retrievalOnly] = find(treeRoutingOnly, "li").filter((item) => find(item, "ul").length > 0);
  assert.deepEqual(find(retrievalOnly, "li").slice(1).map(text), ["질의 분석(라우팅)420 ms"]);
  assert.match(text(treeRoutingOnly), /기타 처리.*20 ms/);
});

test("empty Markdown tables keep headers and show a neutral no-rows note", () => {
  const header = "| 회사 | 날짜 |\n| --- | --- |";
  for (const body of ["", "\n|  |  |"]) {
    const tree = RagMarkdown({ text: header + body });
    assert.deepEqual(find(tree, "caption").map(text), ["표시할 데이터 행이 없습니다."]);
    assert.deepEqual(find(tree, "th").map(text), ["회사", "날짜"]);
  }
  const tree = RagMarkdown({ text: header + "\n| 해당사항 없음 |  |" });
  assert.match(text(tree), /해당사항 없음/);
  assert.equal(find(tree, "caption").length, 0);
});
