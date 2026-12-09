import test from "node:test";
import assert from "node:assert/strict";
import {
  ChatDiagnosticsSchema,
  DocumentResponseSchema,
  HealthResponseSchema,
  ThinkingModeSchema,
  applyStreamEvent,
  buildChatStreamRequest,
  createInitialStreamState,
  decodeSseEvent,
  isLineRangeOverlapping,
  mapSourcesToCitations,
  normalizeLineSpan,
  parseSseFrame,
  streamChat,
  type ChatStreamEvent,
  type SourceCitation,
  type ThinkingMode,
} from "./rag-api";

test("parseSseFrame parses multi-line data and ignores comments", () => {
  const frame = [
    ": keep-alive",
    "event: delta",
    'data: {"delta":"삼성전자의 "}',
  ].join("\n");
  const parsed = parseSseFrame(frame);
  assert.deepEqual(parsed, {
    event: "delta",
    data: '{"delta":"삼성전자의 "}',
  });

  assert.equal(parseSseFrame(": ping only"), null);
});

test("decodeSseEvent decodes sources and diagnostics payloads strictly", () => {
  const sourcesEvent = decodeSseEvent(
    "sources",
    JSON.stringify({
      sources: [
        {
          source_id: "S1",
          rank: 1,
          document_id: "0123456789abcdef0123456789abcdef",
          company: "삼성전자",
          doc_type: "사업보고서",
          title: "2024년 사업보고서",
          excerpt: "| 구분 | 2024년 |\n| --- | ---: |\n| 매출액 | 300조 |",
          line_span: [120, 145],
          score: 0.9123,
        },
      ],
    }),
  );
  assert.ok(sourcesEvent);
  assert.equal(sourcesEvent.event, "sources");
  assert.equal(sourcesEvent.data.sources.length, 1);
  assert.deepEqual(sourcesEvent.data.sources[0].line_span, [120, 145]);

  const diagEvent = decodeSseEvent(
    "diagnostics",
    JSON.stringify({
      profile: "adaptive_crag",
      routing_action: "search",
      tracked_slots: { company: "삼성전자", year: "2024" },
      standalone_query: "삼성전자 2024년 배당 정책",
      candidates: [
        {
          rank: 1,
          document_id: "0123456789abcdef",
          company: "삼성전자",
          doc_type: "사업보고서",
          title: "2024년 사업보고서",
          rrf_score: 0.0321,
          bm25_rank: 1,
          dense_rank: 2,
          selected: true,
        },
      ],
      margin_gap: 0.014,
      adaptive_skip: true,
      crag_action: "sufficient",
      hop_count: 0,
      fallback_used: false,
      model_version: "qwen3-14b-sft-v1",
      latency_breakdown: {
        total_ms: 1420,
        retrieval_ms: 85,
        luna_ms: 120,
        ttft_ms: 310,
        generation_ms: 1100,
      },
      thinking_text: "공시 배당 표를 확인합니다.",
      trace_id: "tr_abc123",
      langfuse_trace_url: "https://langfuse.example.com/project/p1/traces/tr_abc123",
    }),
  );
  assert.ok(diagEvent);
  assert.equal(diagEvent.event, "diagnostics");
  assert.equal(diagEvent.data.adaptive_skip, true);
  assert.equal(diagEvent.data.candidates[0]?.rrf_score, 0.0321);
  assert.equal(
    diagEvent.data.langfuse_trace_url,
    "https://langfuse.example.com/project/p1/traces/tr_abc123",
  );
});

test("thinking_delta and delta stay strictly separated in stream accumulator", () => {
  let state = createInitialStreamState();
  const events: ChatStreamEvent[] = [
    { event: "thinking_delta", data: { delta: "먼저 배당" } },
    { event: "thinking_delta", data: { delta: " 정책을 확인한다." } },
    { event: "delta", data: { delta: "삼성전자는 " } },
    { event: "delta", data: { delta: "현금배당을 실시합니다." } },
  ];

  for (const ev of events) {
    state = applyStreamEvent(state, ev);
  }

  assert.equal(state.thinking, "먼저 배당 정책을 확인한다.");
  assert.equal(state.answer, "삼성전자는 현금배당을 실시합니다.");
  assert.equal(state.answer.includes("먼저 배당"), false);
});

test("streamChat parses chunked SSE stream and forwards X-Debug-Pin header", async () => {
  const originalFetch = globalThis.fetch;
  let capturedHeaders: Record<string, string> | undefined;
  let capturedBody: Record<string, unknown> | undefined;

  const chunks = [
    'event: status\ndata: {"stage":"retrieving","message":"검색 중","thread_id":"th-1","trace_id":"tr-1"}\n\n',
    'event: sources\ndata: {"sources":[{"document_id":"doc-1","company":"삼성전자","doc_type":"사업보고서","title":"사업보고서","excerpt":"내용","line_span":[10,20]}]}\n\n',
    'event: thinking_delta\ndata: {"delta":"내부 추론"}\n\n',
    'event: delta\ndata: {"delta":"최종 답변"}\n\n',
    'event: done\ndata: {"answer":"최종 답변","sources":[],"model_version":"mock-14b","latency_ms":210,"trace_id":"tr-1","status":"sufficient","thread_id":"th-1","profile":"hybrid_no_luna","thinking":"내부 추론"}\n\n',
  ];

  globalThis.fetch = (async (_input: string | URL | Request, init?: RequestInit) => {
    capturedHeaders = init?.headers as Record<string, string>;
    capturedBody = JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>;
    const encoder = new TextEncoder();
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        // 임의의 바이트 경계로 분할해 스트리밍 파싱 안정성을 검증한다.
        const full = chunks.join("");
        for (let i = 0; i < full.length; i += 17) {
          controller.enqueue(encoder.encode(full.slice(i, i + 17)));
        }
        controller.close();
      },
    });
    return new Response(stream, {
      status: 200,
      headers: { "Content-Type": "text/event-stream" },
    });
  }) as typeof fetch;

  try {
    const received: string[] = [];
    const finalResp = await streamChat({
      question: "삼성전자 배당?",
      profile: "hybrid_no_luna",
      includeDiagnostics: true,
      includeThinking: true,
      debugPin: "1234",
      onEvent: (ev) => received.push(ev.event),
    });

    assert.equal(capturedHeaders?.["X-Debug-Pin"], "1234");
    assert.equal(capturedBody?.profile, "hybrid_no_luna");
    assert.equal(capturedBody?.include_diagnostics, true);
    assert.equal(capturedBody?.include_thinking, true);
    assert.deepEqual(received, ["status", "sources", "thinking_delta", "delta", "done"]);
    assert.equal(finalResp?.answer, "최종 답변");
    assert.equal(finalResp?.thinking, "내부 추론");
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("DocumentResponseSchema and line-span overlap helpers work correctly", () => {
  const doc = DocumentResponseSchema.parse({
    document_id: "abcdef0123456789",
    company: "현대자동차",
    doc_type: "사업보고서",
    title: "현대자동차 2024 사업보고서",
    text: "# 제목\n\n본문 1\n본문 2",
    line_count: 4,
    outline: [
      { section_id: 1, title: "제목", level: 1, start_line: 1, end_line: 4 },
    ],
  });
  assert.equal(doc.company, "현대자동차");
  assert.equal(doc.outline[0]?.start_line, 1);

  assert.deepEqual(normalizeLineSpan([25, 18]), [18, 25]);
  assert.equal(normalizeLineSpan([]), null);
  assert.equal(isLineRangeOverlapping(10, 20, [18, 25]), true);
  assert.equal(isLineRangeOverlapping(10, 17, [18, 25]), false);
  assert.equal(isLineRangeOverlapping(26, 30, [18, 25]), false);

  const diag = ChatDiagnosticsSchema.parse({ profile: "bm25_top3" });
  assert.equal(diag.profile, "bm25_top3");
  assert.deepEqual(diag.candidates, []);
  assert.equal(diag.max_tokens_clamped, false);
  assert.equal(diag.cold_start_retries, 0);
});

test("ThinkingModeSchema and buildChatStreamRequest serialize thinking_mode properly", async () => {
  const validModes: ThinkingMode[] = [
    "postthink_b512g",
    "adaptive_postthink",
    "b512g",
    "p0lock",
    "endpoint_default",
  ];
  for (const mode of validModes) {
    assert.equal(ThinkingModeSchema.parse(mode), mode);
  }
  assert.equal(ThinkingModeSchema.safeParse("invalid_mode").success, false);

  const reqWithMode = buildChatStreamRequest({
    question: "삼성전자 배당?",
    threadId: "th-1",
    profile: "adaptive_crag",
    thinkingMode: "adaptive_postthink",
    includeDiagnostics: true,
    includeThinking: true,
  });
  assert.equal(reqWithMode.thinking_mode, "adaptive_postthink");
  assert.equal(reqWithMode.profile, "adaptive_crag");
  assert.equal(reqWithMode.thread_id, "th-1");

  const reqWithoutMode = buildChatStreamRequest({
    question: "삼성전자 배당?",
  });
  assert.equal("thinking_mode" in reqWithoutMode, false);

  // streamChat이 실제로 thinking_mode를 POST body에 직렬화하는지 검증한다.
  const originalFetch = globalThis.fetch;
  let capturedBody: Record<string, unknown> | undefined;
  globalThis.fetch = (async (_input: string | URL | Request, init?: RequestInit) => {
    capturedBody = JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>;
    const encoder = new TextEncoder();
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(
          encoder.encode(
            'event: status\ndata: {"stage":"warming_up","message":"추론 서버를 깨우고 있습니다…"}\n\n' +
              'event: status\ndata: {"stage":"thinking","message":"공시 근거를 검산하고 있습니다…"}\n\n' +
              'event: done\ndata: {"answer":"확인됨","sources":[],"model_version":"qwen3-14b","latency_ms":100,"trace_id":"tr-2","status":"sufficient","thread_id":"th-2","profile":"adaptive_crag"}\n\n',
          ),
        );
        controller.close();
      },
    });
    return new Response(stream, {
      status: 200,
      headers: { "Content-Type": "text/event-stream" },
    });
  }) as typeof fetch;

  try {
    const stages: string[] = [];
    await streamChat({
      question: "배당금?",
      thinkingMode: "p0lock",
      debugPin: "9999",
      onEvent: (ev) => {
        if (ev.event === "status") stages.push(ev.data.stage);
      },
    });
    assert.equal(capturedBody?.thinking_mode, "p0lock");
    assert.deepEqual(stages, ["warming_up", "thinking"]);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("extended diagnostics and health schemas decode thinking, clamping, and cold-start fields", () => {
  const diagEvent = decodeSseEvent(
    "diagnostics",
    JSON.stringify({
      profile: "adaptive_crag",
      thinking_mode_requested: "postthink_b512g",
      effective_thinking_mode: "b512g_fallback",
      thinking_fallback_reason: "base_model_unavailable",
      max_tokens_clamped: true,
      effective_max_tokens: 612,
      cold_start_retries: 2,
      latency_breakdown: { total_ms: 4820 },
    }),
  );
  assert.ok(diagEvent);
  assert.equal(diagEvent.event, "diagnostics");
  assert.equal(diagEvent.data.thinking_mode_requested, "postthink_b512g");
  assert.equal(diagEvent.data.effective_thinking_mode, "b512g_fallback");
  assert.equal(diagEvent.data.thinking_fallback_reason, "base_model_unavailable");
  assert.equal(diagEvent.data.max_tokens_clamped, true);
  assert.equal(diagEvent.data.effective_max_tokens, 612);
  assert.equal(diagEvent.data.cold_start_retries, 2);

  const health = HealthResponseSchema.parse({
    status: "ready",
    ready: true,
    default_profile: "adaptive_crag",
    available_profiles: ["adaptive_crag", "hybrid_no_luna"],
    default_thinking_mode: "postthink_b512g",
    tutor_endpoint_host: "https://example.endpoints.huggingface.cloud",
  });
  assert.equal(health.default_thinking_mode, "postthink_b512g");
  assert.equal(health.tutor_endpoint_host, "https://example.endpoints.huggingface.cloud");

  const healthFallback = HealthResponseSchema.parse({
    status: "ready",
    ready: true,
    default_profile: "adaptive_crag",
  });
  assert.equal(healthFallback.default_thinking_mode, "postthink_b512g");
});

test("SourceCitationSchema decodes optional excerpt_index/excerpt_label and mapSourcesToCitations creates unique sectionIds", () => {
  const sourcesEvent = decodeSseEvent(
    "sources",
    JSON.stringify({
      sources: [
        {
          source_id: "S1",
          rank: 1,
          document_id: "doc-hmm-1",
          company: "HMM",
          doc_type: "사업보고서",
          title: "HMM 2024 사업보고서",
          excerpt: "재무제표 본문",
          line_span: [5, 12],
          score: 0.91,
          excerpt_index: 1,
          excerpt_label: "요약 재무정보",
        },
        {
          source_id: "S2",
          rank: 2,
          document_id: "doc-hmm-1",
          company: "HMM",
          doc_type: "사업보고서",
          title: "HMM 2024 사업보고서",
          excerpt: "주석 배당 정책",
          line_span: [80, 95],
          score: 0.91,
          excerpt_index: 2,
          excerpt_label: "배당 주석",
        },
        {
          source_id: "S3",
          rank: 3,
          document_id: "doc-sec-1",
          company: "삼성전자",
          doc_type: "사업보고서",
          title: "삼성전자 2024 사업보고서",
          excerpt: "단일 발췌",
          line_span: [30, 42],
          score: 0.85,
        },
      ],
    }),
  );

  assert.ok(sourcesEvent);
  assert.equal(sourcesEvent.event, "sources");
  const sources: SourceCitation[] = sourcesEvent.data.sources;
  assert.equal(sources[0]?.excerpt_index, 1);
  assert.equal(sources[0]?.excerpt_label, "요약 재무정보");
  assert.equal(sources[1]?.excerpt_index, 2);
  assert.equal(sources[1]?.excerpt_label, "배당 주석");
  assert.equal(sources[2]?.excerpt_index, undefined);
  assert.equal(sources[2]?.excerpt_label, undefined);

  const mapped = mapSourcesToCitations(sources);
  assert.equal(mapped.length, 3);
  assert.equal(mapped[0]?.sectionId, "doc-hmm-1:5-12:1");
  assert.equal(mapped[1]?.sectionId, "doc-hmm-1:80-95:2");
  assert.notEqual(mapped[0]?.sectionId, mapped[1]?.sectionId);
  assert.equal(mapped[0]?.excerptIndex, 1);
  assert.equal(mapped[0]?.excerptLabel, "요약 재무정보");
  assert.equal(mapped[1]?.excerptIndex, 2);
  assert.equal(mapped[1]?.excerptLabel, "배당 주석");
  assert.equal(mapped[2]?.excerptIndex, undefined);
  assert.equal(mapped[2]?.excerptLabel, undefined);
});
