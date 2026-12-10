import assert from "node:assert/strict";
import test from "node:test";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import type { RagAnswerStatus } from "@/components/rag/types";
import { ChatDiagnosticsSchema, type ChatDiagnostics } from "@/lib/rag-api";
import { DiagnosticsDrawer } from "./DiagnosticsDrawer";

const SAMPLE_DIAGNOSTICS: ChatDiagnostics = ChatDiagnosticsSchema.parse({
  trace_id: "trace-diag-001",
  profile: "adaptive_crag",
  routing_action: "search",
  adaptive_skip: false,
  crag_action: "accept",
  margin_gap: 0.1234,
  model_version: "qwen3-14b-mock",
  latency_breakdown: { total_ms: 1250 },
});

test("DiagnosticsDrawer 요약 헤더는 응답 판정 상태 배지를 렌더링한다", () => {
  const cases: Array<{ status: RagAnswerStatus; label: string }> = [
    { status: "answered", label: "근거 충족" },
    { status: "insufficient", label: "근거 부족" },
    { status: "general", label: "안내" },
    { status: "needs_clarification", label: "추가 확인 필요" },
  ];

  for (const { status, label } of cases) {
    const html = renderToStaticMarkup(
      createElement(DiagnosticsDrawer, {
        diagnostics: SAMPLE_DIAGNOSTICS,
        answerStatus: status,
        statusLabel: label,
      }),
    );

    assert.match(html, /aria-label="점검 진단 정보"/);
    assert.match(html, /진단 정보/);
    assert.ok(html.includes(`data-answer-status="${status}"`), `${status} 속성 누락`);
    assert.ok(html.includes(label), `${label} 배지 텍스트 누락`);
  }
});

test("DiagnosticsDrawer는 diagnostics가 없어도 statusLabel이 있으면 요약 헤더를 안전하게 렌더링한다", () => {
  const html = renderToStaticMarkup(
    createElement(DiagnosticsDrawer, {
      diagnostics: null,
      diagnosticsStatus: "unavailable",
      answerStatus: "insufficient",
      statusLabel: "근거 부족",
    }),
  );

  assert.match(html, /aria-label="점검 진단 정보"/);
  assert.match(html, /진단 정보/);
  assert.ok(html.includes('data-answer-status="insufficient"'));
  assert.ok(html.includes("근거 부족"));

  const loadingHtml = renderToStaticMarkup(
    createElement(DiagnosticsDrawer, {
      diagnostics: null,
      diagnosticsStatus: "loading",
      answerStatus: "answered",
      statusLabel: "근거 충족",
    }),
  );

  assert.ok(loadingHtml.includes("근거 충족"));
  assert.ok(loadingHtml.includes("불러오는 중"));
});

test("DiagnosticsDrawer는 진단·추론·추적·오류·상태 라벨이 모두 비어 있으면 렌더링하지 않는다", () => {
  const html = renderToStaticMarkup(
    createElement(DiagnosticsDrawer, {
      diagnostics: null,
      statusLabel: "   ",
    }),
  );
  assert.equal(html, "");
});
