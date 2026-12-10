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
  assert.doesNotMatch(text(tree), /TTFT|Decode|Luna|기타 처리|NaN|Infinity|%/);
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
