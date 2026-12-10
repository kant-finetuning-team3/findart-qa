import test from "node:test";
import assert from "node:assert/strict";
import {
  ChatDiagnosticsSchema,
  ChatResponseSchema,
  ChatRunCancelResponseSchema,
  ChatRunCreateResponseSchema,
  ChatStatusSchema,
  ClarificationOptionSchema,
  DEFAULT_PUBLIC_THINKING_PRESET,
  DocumentResponseSchema,
  HEALTH_POLL_INTERVAL_MS,
  HealthResponseSchema,
  PUBLIC_THINKING_PRESETS,
  QueryNoticeSchema,
  RunStatusSchema,
  SSECancelledPayloadSchema,
  ThinkingModeSchema,
  ThreadDiagnosticsResponseSchema,
  ThreadListResponseSchema,
  ThreadResponseSchema,
  ThreadSummaryRecordSchema,
  ThreadTurnRecordSchema,
  applyStreamEvent,
  buildChatStreamRequest,
  buildFriendlyHttpError,
  cancelChatRun,
  createInitialStreamState,
  decodeSseEvent,
  deleteThread,
  deriveServiceReadiness,
  fetchThread,
  fetchThreadDiagnostics,
  fetchThreads,
  findRecoveredThreadTurn,
  formatUserFacingStreamError,
  getHealthRefetchInterval,
  isLineRangeOverlapping,
  isPublicThinkingPreset,
  mapChatStatusToRagStatus,
  mapClarificationOptionsToRagOptions,
  mapQueryNoticeToRagQueryNotice,
  mapSourcesToCitations,
  mapThreadTurnToRagChatTurn,
  mergeThreadDiagnosticsIntoTurns,
  normalizeLineSpan,
  parseSseFrame,
  resolveRequestThinkingMode,
  resolveThinkingModeOnDebugExit,
  startChatRun,
  streamChat,
  subscribeChatRun,
  type ChatStreamEvent,
  type SourceCitation,
  type ThinkingMode,
} from "./rag-api";
import { RagRunStreamError } from "@/components/rag/resumableStream";
import type { RagChatTurn } from "@/components/rag/types";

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

test("resumable run and thread Zod schemas decode payloads and cancelled SSE event", () => {
  assert.equal(RunStatusSchema.parse("running"), "running");
  assert.equal(RunStatusSchema.parse("cancelled"), "cancelled");

  const created = ChatRunCreateResponseSchema.parse({
    run_id: "run_001",
    run_token: "tok_001",
    thread_id: "thread_001",
    status: "running",
    created_at: "2026-12-09T06:00:00Z",
  });
  assert.equal(created.run_id, "run_001");

  const cancelled = ChatRunCancelResponseSchema.parse({
    run_id: "run_001",
    status: "cancelled",
    cancelled: true,
  });
  assert.equal(cancelled.cancelled, true);

  const turnRec = ThreadTurnRecordSchema.parse({
    turn_index: 1,
    question: "2024년 매출은?",
    answer: "300조원입니다.",
    status: "sufficient",
    trace_id: "tr_1",
    sources: [],
    created_at: "2026-12-09T06:00:10Z",
  });
  assert.equal(turnRec.profile, "adaptive_crag");

  const thread = ThreadResponseSchema.parse({
    thread_id: "thread_001",
    turns: [turnRec],
    created_at: "2026-12-09T06:00:00Z",
    updated_at: "2026-12-09T06:00:10Z",
    expires_at: "2026-12-10T06:00:00Z",
  });
  assert.equal(thread.turns.length, 1);

  const cancelledPayload = SSECancelledPayloadSchema.parse({
    run_id: "run_001",
    thread_id: "thread_001",
    trace_id: "tr_1",
    status: "cancelled",
    answer: "부분 답변",
    sources: [],
  });
  assert.equal(cancelledPayload.answer, "부분 답변");

  const decodedCancelled = decodeSseEvent(
    "cancelled",
    JSON.stringify({
      run_id: "run_001",
      thread_id: "thread_001",
      trace_id: "tr_cancel",
      status: "cancelled",
      answer: "부분 생성됨",
      sources: [],
    }),
  );
  assert.ok(decodedCancelled);
  assert.equal(decodedCancelled.event, "cancelled");
  assert.equal(decodedCancelled.data.answer, "부분 생성됨");

  let acc = createInitialStreamState();
  acc = applyStreamEvent(acc, { event: "thinking_delta", data: { delta: "검토 중" } });
  acc = applyStreamEvent(acc, { event: "delta", data: { delta: "초기 " } });
  acc = applyStreamEvent(acc, decodedCancelled);
  assert.equal(acc.thinking, "검토 중");
  assert.equal(acc.answer, "부분 생성됨");
  assert.equal(acc.traceId, "tr_cancel");
});

test("startChatRun, subscribeChatRun, and cancelChatRun handle FinDart SSE events, seq, reconnect, and 404/410 expired", async () => {
  const startCalls: Array<{ url: string; headers: Headers; body: string }> = [];
  const startFetch: typeof fetch = async (input, init) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
    startCalls.push({
      url,
      headers: new Headers(init?.headers),
      body: String(init?.body ?? ""),
    });
    return new Response(
      JSON.stringify({
        run_id: "run_fd_1",
        run_token: "tok_fd_1",
        thread_id: "thread_fd_1",
        status: "running",
        created_at: "2026-12-09T06:00:00Z",
      }),
      { status: 202, headers: { "Content-Type": "application/json" } },
    );
  };

  const started = await startChatRun({
    question: "삼성전자 배당금은?",
    threadId: "thread_fd_1",
    profile: "adaptive_crag",
    thinkingMode: "postthink_b512g",
    includeDiagnostics: true,
    includeThinking: true,
    debugPin: "1234",
    fetchImpl: startFetch,
  });
  assert.equal(started.run_id, "run_fd_1");
  assert.equal(startCalls[0]?.url, "/api/v1/chat/runs");
  assert.equal(startCalls[0]?.headers.get("X-Debug-Pin"), "1234");

  const encoder = new TextEncoder();
  let subAttempt = 0;
  const subFetch: typeof fetch = async () => {
    subAttempt += 1;
    if (subAttempt === 1) {
      let sent = false;
      const stream = new ReadableStream<Uint8Array>({
        pull(controller) {
          if (!sent) {
            sent = true;
            controller.enqueue(
              encoder.encode(
                [
                  ": ping\n\n",
                  'id: 1\nevent: thinking_delta\ndata: {"delta":"공시 확인"}\n\n',
                  'id: 2\nevent: delta\ndata: {"delta":"배당금은 "}\n\n',
                ].join(""),
              ),
            );
            return;
          }
          controller.error(new TypeError("connection reset"));
        },
      });
      return new Response(stream, {
        status: 200,
        headers: { "Content-Type": "text/event-stream" },
      });
    }

    const donePayload = {
      answer: "배당금은 주당 1,444원입니다.",
      sources: [],
      model_version: "qwen3-14b",
      latency_ms: 820,
      trace_id: "tr_fd_1",
      status: "sufficient",
      thread_id: "thread_fd_1",
      profile: "adaptive_crag",
      thinking: "공시 확인",
    };
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(
          encoder.encode(
            [
              'id: 2\nevent: delta\ndata: {"delta":"배당금은 "}\n\n',
              'id: 3\nevent: delta\ndata: {"delta":"주당 1,444원입니다."}\n\n',
              `id: 4\nevent: done\ndata: ${JSON.stringify(donePayload)}\n\n`,
            ].join(""),
          ),
        );
        controller.close();
      },
    });
    return new Response(stream, {
      status: 200,
      headers: { "Content-Type": "text/event-stream" },
    });
  };

  const seen: Array<{ seq: number | null; event: ChatStreamEvent["event"] }> = [];
  const subResult = await subscribeChatRun({
    runId: started.run_id,
    runToken: started.run_token,
    baseRetryDelayMs: 5,
    maxReconnectAttempts: 2,
    fetchImpl: subFetch,
    onEvent: (event, seq) => {
      seen.push({ seq, event: event.event });
    },
  });

  assert.equal(subResult.terminated, true);
  assert.equal(subResult.terminalEvent, "done");
  assert.equal(subResult.lastSeq, 4);
  assert.equal(subResult.finalResponse?.answer, "배당금은 주당 1,444원입니다.");
  assert.deepEqual(seen, [
    { seq: 1, event: "thinking_delta" },
    { seq: 2, event: "delta" },
    { seq: 3, event: "delta" },
    { seq: 4, event: "done" },
  ]);

  // 404/410 expired error bubbles as RagRunStreamError(code="expired")
  await assert.rejects(
    () =>
      subscribeChatRun({
        runId: "run_expired",
        runToken: "tok_expired",
        baseRetryDelayMs: 1,
        fetchImpl: async () => new Response(null, { status: 404 }),
        onEvent: () => {},
      }),
    (err: unknown) => err instanceof RagRunStreamError && err.code === "expired" && err.status === 404,
  );

  // cancelChatRun sends X-Run-Token and parses response
  let cancelTokenHeader: string | null = null;
  const cancelRes = await cancelChatRun({
    runId: "run_fd_1",
    runToken: "tok_fd_1",
    fetchImpl: async (_input, init) => {
      cancelTokenHeader = new Headers(init?.headers).get("X-Run-Token");
      return new Response(
        JSON.stringify({ run_id: "run_fd_1", status: "cancelled", cancelled: true }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    },
  });
  assert.equal(cancelTokenHeader, "tok_fd_1");
  assert.equal(cancelRes.status, "cancelled");
  assert.equal(cancelRes.cancelled, true);
});

test("fetchThread returns ThreadResponse on 200 and null on 404", async () => {
  const okThread = await fetchThread("thread_sqlite_1", {
    fetchImpl: async (input) => {
      assert.equal(input, "/api/v1/threads/thread_sqlite_1");
      return new Response(
        JSON.stringify({
          thread_id: "thread_sqlite_1",
          slot_state: { company: "삼성전자" },
          turn_history: [],
          turn_summaries: [],
          turns: [
            {
              turn_index: 1,
              question: "매출은?",
              answer: "300조원",
              status: "sufficient",
              trace_id: "tr_sql_1",
              profile: "adaptive_crag",
              sources: [],
              created_at: "2026-12-09T06:00:00Z",
            },
          ],
          created_at: "2026-12-09T06:00:00Z",
          updated_at: "2026-12-09T06:00:01Z",
          expires_at: "2026-12-10T06:00:00Z",
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    },
  });
  assert.ok(okThread);
  assert.equal(okThread.thread_id, "thread_sqlite_1");
  assert.equal(okThread.turns[0]?.answer, "300조원");

  const missingThread = await fetchThread("thread_missing", {
    fetchImpl: async () => new Response(JSON.stringify({ detail: "not found" }), { status: 404 }),
  });
  assert.equal(missingThread, null);
});

test("findRecoveredThreadTurn matches traceId first, then latest matching question, or returns null", () => {
  const thread = ThreadResponseSchema.parse({
    thread_id: "thread_rec_1",
    turns: [
      {
        turn_index: 1,
        question: "HMM 매출액은?",
        answer: "1차 답변",
        status: "sufficient",
        trace_id: "tr_1",
        profile: "adaptive_crag",
        sources: [],
        created_at: "2026-12-09T06:00:00Z",
      },
      {
        turn_index: 2,
        question: "HMM 매출액은?",
        answer: "최신 완료 답변",
        status: "sufficient",
        trace_id: "tr_2",
        profile: "adaptive_crag",
        sources: [],
        created_at: "2026-12-09T06:01:00Z",
      },
    ],
    created_at: "2026-12-09T06:00:00Z",
    updated_at: "2026-12-09T06:01:00Z",
    expires_at: "2026-12-10T06:00:00Z",
  });

  // 1. Exact traceId match wins over latest question
  const byTrace = findRecoveredThreadTurn(thread, {
    question: "HMM 매출액은?",
    traceId: "tr_1",
  });
  assert.equal(byTrace?.answer, "1차 답변");

  // 2. Without traceId (or unmatched traceId), latest matching question wins
  const byQuestion = findRecoveredThreadTurn(thread, {
    question: "  HMM 매출액은?  ",
  });
  assert.equal(byQuestion?.answer, "최신 완료 답변");
  assert.equal(byQuestion?.trace_id, "tr_2");

  // 3. Unmatched question or null thread returns null
  assert.equal(
    findRecoveredThreadTurn(thread, { question: "존재하지 않는 질문" }),
    null,
  );
  assert.equal(findRecoveredThreadTurn(null, { question: "HMM 매출액은?" }), null);
});

test("deriveServiceReadiness and getHealthRefetchInterval handle startup 503, reconnect, and ready transitions", () => {
  const notReady = HealthResponseSchema.parse({
    status: "not_ready",
    ready: false,
    default_profile: "adaptive_crag",
    reason: "공시 코퍼스·검색 인덱스를 초기화하고 있습니다. 잠시 후 다시 시도해 주세요.",
  });
  const ready = HealthResponseSchema.parse({
    status: "ready",
    ready: true,
    default_profile: "adaptive_crag",
    document_count: 905,
  });

  // 1. 초기 확인 전에는 배너를 깜빡이지 않고 폴링을 시작하지 않는다.
  const checking = deriveServiceReadiness({});
  assert.equal(checking.phase, "checking");
  assert.equal(checking.canSubmit, true);
  assert.equal(checking.bannerText, null);
  assert.equal(getHealthRefetchInterval(undefined, "pending"), false);

  // 2. 503 not_ready 수신 시 초기화 배너·전송 차단·주기적 재조회를 활성화한다.
  const initializing = deriveServiceReadiness({ data: notReady });
  assert.equal(initializing.phase, "initializing");
  assert.equal(initializing.canSubmit, false);
  assert.match(initializing.bannerText ?? "", /초기화/);
  assert.equal(getHealthRefetchInterval(notReady, "success"), HEALTH_POLL_INTERVAL_MS);

  // 3. 200 ready 도달 시 배너를 숨기고 전송을 허용하며 폴링을 중단한다.
  const readyState = deriveServiceReadiness({ data: ready });
  assert.equal(readyState.phase, "ready");
  assert.equal(readyState.canSubmit, true);
  assert.equal(readyState.bannerText, null);
  assert.equal(getHealthRefetchInterval(ready, "success"), false);

  // 4. 네트워크 오류(재기동 등)는 기존 stale ready 데이터보다 우선해 재연결 폴링을 유지한다.
  const reconnecting = deriveServiceReadiness({ data: ready, isError: true });
  assert.equal(reconnecting.phase, "reconnecting");
  assert.equal(reconnecting.canSubmit, false);
  assert.match(reconnecting.bannerText ?? "", /연결/);
  assert.equal(getHealthRefetchInterval(ready, "error"), HEALTH_POLL_INTERVAL_MS);
});

test("buildFriendlyHttpError and formatUserFacingStreamError hide internal details and upstream HTTP codes", () => {
  const err500 = buildFriendlyHttpError(500, "Traceback: /opt/findart-qa/src/service/app.py");
  assert.equal(err500.status, 500);
  assert.doesNotMatch(err500.message, /Traceback|\/opt\//);
  assert.match(err500.message, /일시적인 서버 오류/);

  const err422 = buildFriendlyHttpError(422, "field required");
  assert.equal(err422.status, 422);
  assert.doesNotMatch(err422.message, /field required/);
  assert.match(err422.message, /요청 내용/);

  const err429 = buildFriendlyHttpError(429, "요청이 너무 많습니다. 잠시 후 다시 시도해 주세요.");
  assert.equal(err429.message, "요청이 너무 많습니다. 잠시 후 다시 시도해 주세요.");

  const err503Leaky = buildFriendlyHttpError(503, "코퍼스 없음: /opt/findart-qa/data/x.jsonl");
  assert.doesNotMatch(err503Leaky.message, /\/opt\//);

  // 업스트림 HTTP 400 및 내부 용어("튜터 모델")는 사용자 친화적 재시도 안내로 정규화되어야 한다.
  const msg400 = formatUserFacingStreamError(
    "http_400",
    "튜터 모델 엔드포인트가 HTTP 400 오류를 반환했습니다.",
  );
  assert.doesNotMatch(msg400, /HTTP 400|튜터 모델|엔드포인트/);
  assert.match(msg400, /일시적인 서버 오류/);
  assert.match(msg400, /다시 답변/);

  const msgCtx = formatUserFacingStreamError("context_overflow", "raw vllm overflow");
  assert.match(msgCtx, /공시 내용/);
  assert.doesNotMatch(msgCtx, /raw vllm/);

  const msgTimeout = formatUserFacingStreamError("timeout", "ReadTimeout");
  assert.match(msgTimeout, /시간이 초과/);
  assert.match(msgTimeout, /다시 답변/);

  const msgLeakyFallback = formatUserFacingStreamError(null, "Traceback: /home/jake/secret");
  assert.doesNotMatch(msgLeakyFallback, /Traceback|\/home\//);
  assert.match(msgLeakyFallback, /다시 답변/);
});

test("fetchThreadDiagnostics decodes 200 with X-Debug-Pin, returns null on 404, and throws RagApiError on 403/429", async () => {
  let capturedUrl = "";
  let capturedPin: string | null = null;
  const payload = {
    thread_id: "thread_diag_1",
    diagnostics_by_trace: {
      tr_norm_1: {
        profile: "adaptive_crag",
        routing_action: "search",
        tracked_slots: { company: "삼성전자" },
        standalone_query: "삼성전자 배당 정책",
        candidates: [
          {
            rank: 1,
            document_id: "doc_sec_1",
            company: "삼성전자",
            doc_type: "사업보고서",
            title: "삼성전자 사업보고서",
            rrf_score: 0.016,
            bm25_rank: 1,
            dense_rank: 2,
            selected: true,
          },
        ],
        margin_gap: 0.021,
        adaptive_skip: true,
        crag_action: "accept",
        model_version: "qwen3-14b-postthink-v14",
        effective_thinking_mode: "postthink_b512g",
        effective_max_tokens: 768,
        latency_breakdown: {
          total_ms: 1400,
          retrieval_ms: 120,
          luna_ms: 40,
          ttft_ms: 300,
          generation_ms: 940,
        },
        thinking_text: "배당 공시 원문 확인",
        trace_id: "tr_norm_1",
        langfuse_trace_url: "https://us.cloud.langfuse.com/trace/tr_norm_1",
      },
    },
    updated_at: "2026-12-09T10:00:00+00:00",
    expires_at: "2026-12-10T10:00:00+00:00",
  };

  assert.equal(ThreadDiagnosticsResponseSchema.parse(payload).thread_id, "thread_diag_1");

  const okRes = await fetchThreadDiagnostics("thread_diag_1", {
    debugPin: "9988",
    fetchImpl: async (input, init) => {
      capturedUrl = String(input);
      capturedPin = new Headers(init?.headers).get("X-Debug-Pin");
      return new Response(JSON.stringify(payload), {
        status: 200,
        headers: { "Content-Type": "application/json", "Cache-Control": "no-store" },
      });
    },
  });
  assert.equal(capturedUrl, "/api/v1/threads/thread_diag_1/diagnostics");
  assert.equal(capturedPin, "9988");
  assert.equal(okRes?.diagnostics_by_trace.tr_norm_1?.routing_action, "search");
  assert.equal(okRes?.diagnostics_by_trace.tr_norm_1?.thinking_text, "배당 공시 원문 확인");

  const missing = await fetchThreadDiagnostics("thread_expired", {
    fetchImpl: async () => new Response(null, { status: 404 }),
  });
  assert.equal(missing, null);

  await assert.rejects(
    () =>
      fetchThreadDiagnostics("thread_diag_1", {
        fetchImpl: async () =>
          new Response(JSON.stringify({ detail: "점검 모드 비밀번호 인증이 필요합니다." }), {
            status: 403,
            headers: { "Content-Type": "application/json" },
          }),
      }),
    (err: unknown) => err instanceof Error && "status" in err && (err as { status: number }).status === 403,
  );

  await assert.rejects(
    () =>
      fetchThreadDiagnostics("thread_diag_1", {
        fetchImpl: async () =>
          new Response(JSON.stringify({ detail: "시도 횟수 초과" }), {
            status: 429,
            headers: { "Content-Type": "application/json" },
          }),
      }),
    (err: unknown) => err instanceof Error && "status" in err && (err as { status: number }).status === 429,
  );
});

test("mergeThreadDiagnosticsIntoTurns hydrates missing finished turns while preserving existing and skipping running turns", () => {
  const existingDiag = ChatDiagnosticsSchema.parse({
    profile: "bm25_top3",
    routing_action: "existing_keep",
    trace_id: "tr_existing",
  });
  const fetchedDiag = ChatDiagnosticsSchema.parse({
    profile: "adaptive_crag",
    routing_action: "search",
    model_version: "qwen3-14b-postthink-v14",
    latency_breakdown: { total_ms: 910, retrieval_ms: 42, ttft_ms: 120, generation_ms: 748 },
    thinking_text: "배당 기준일 검산",
    trace_id: "tr_normal",
    langfuse_trace_url: "https://us.cloud.langfuse.com/trace/tr_normal",
  });

  const turns: RagChatTurn[] = [
    {
      id: "turn-1",
      question: "일반 모드 완료 턴",
      answer: "답변 1",
      status: "answered",
      statusLabel: "근거 충족",
      running: false,
      citations: [],
      escalation: null,
      traceId: "tr_normal",
    },
    {
      id: "turn-2",
      question: "이미 진단이 있는 턴",
      answer: "답변 2",
      status: "answered",
      statusLabel: "근거 충족",
      running: false,
      citations: [],
      escalation: null,
      traceId: "tr_existing",
      diagnostics: existingDiag as unknown as Record<string, unknown>,
    },
    {
      id: "turn-3",
      question: "서버에 없는 과거 턴",
      answer: "답변 3",
      status: "answered",
      statusLabel: "근거 충족",
      running: false,
      citations: [],
      escalation: null,
      traceId: "tr_missing",
    },
    {
      id: "turn-4",
      question: "아직 실행 중인 턴",
      answer: "",
      status: "answered",
      statusLabel: "검색 중",
      running: true,
      citations: [],
      escalation: null,
      traceId: "tr_running",
    },
  ];

  const merged = mergeThreadDiagnosticsIntoTurns(turns, {
    tr_normal: fetchedDiag,
    tr_existing: fetchedDiag,
    tr_running: fetchedDiag,
  });

  assert.equal(merged.updatedCount, 1);
  assert.deepEqual(merged.hydratedTraceIds, ["tr_normal"]);
  assert.deepEqual(merged.missingTraceIds, ["tr_missing"]);

  const hydratedTurn = merged.turns[0];
  assert.equal(
    (hydratedTurn?.diagnostics as { routing_action?: string } | null)?.routing_action,
    "search",
  );
  assert.equal(hydratedTurn?.thinking, "배당 기준일 검산");
  assert.equal(
    hydratedTurn?.langfuseTraceUrl,
    "https://us.cloud.langfuse.com/trace/tr_normal",
  );
  assert.equal(hydratedTurn?.modelVersion, "qwen3-14b-postthink-v14");
  assert.equal(hydratedTurn?.latencyMs, 910);
  assert.equal(hydratedTurn?.profile, "adaptive_crag");

  // 기존 진단이 있는 턴은 덮어쓰지 않는다.
  assert.equal(
    (merged.turns[1]?.diagnostics as { routing_action?: string } | null)?.routing_action,
    "existing_keep",
  );
  // 미존재 턴과 실행 중인 턴은 변경되지 않는다.
  assert.equal(merged.turns[2]?.diagnostics, undefined);
  assert.equal(merged.turns[3]?.diagnostics, undefined);
});

test("public thinking presets serialize without X-Debug-Pin and recover safely on debug exit", async () => {
  assert.deepEqual(PUBLIC_THINKING_PRESETS, ["postthink_b512g", "p0lock"]);
  assert.equal(DEFAULT_PUBLIC_THINKING_PRESET, "postthink_b512g");

  assert.equal(isPublicThinkingPreset("postthink_b512g"), true);
  assert.equal(isPublicThinkingPreset("p0lock"), true);
  assert.equal(isPublicThinkingPreset("adaptive_postthink"), false);
  assert.equal(isPublicThinkingPreset("b512g"), false);
  assert.equal(isPublicThinkingPreset("endpoint_default"), false);

  // 점검 모드 종료 시 비공개 모드는 직전 공개 프리셋으로 안전 복귀한다.
  assert.equal(
    resolveThinkingModeOnDebugExit("adaptive_postthink", "p0lock"),
    "p0lock",
  );
  assert.equal(
    resolveThinkingModeOnDebugExit("b512g", "postthink_b512g"),
    "postthink_b512g",
  );
  assert.equal(
    resolveThinkingModeOnDebugExit("endpoint_default", "postthink_b512g"),
    "postthink_b512g",
  );
  // 점검 모드에서 공개 프리셋을 선택한 경우 그대로 유지한다.
  assert.equal(
    resolveThinkingModeOnDebugExit("p0lock", "postthink_b512g"),
    "p0lock",
  );
  assert.equal(
    resolveThinkingModeOnDebugExit("postthink_b512g", "p0lock"),
    "postthink_b512g",
  );

  // 요청 시 일반 모드에서는 안전 프리셋만 허용하고, 점검 모드에서는 선택 모드를 그대로 전달한다.
  assert.equal(
    resolveRequestThinkingMode({
      debugMode: false,
      selectedThinkingMode: "p0lock",
      lastPublicPreset: "p0lock",
    }),
    "p0lock",
  );
  assert.equal(
    resolveRequestThinkingMode({
      debugMode: false,
      selectedThinkingMode: "adaptive_postthink",
      lastPublicPreset: "postthink_b512g",
    }),
    "postthink_b512g",
  );
  assert.equal(
    resolveRequestThinkingMode({
      debugMode: true,
      selectedThinkingMode: "adaptive_postthink",
      lastPublicPreset: "postthink_b512g",
    }),
    "adaptive_postthink",
  );

  // 일반 모드에서 startChatRun이 X-Debug-Pin 없이 공개 프리셋(p0lock)을 직렬화하는지 검증한다.
  const captured: Array<{ headers: Headers; body: Record<string, unknown> }> = [];
  await startChatRun({
    question: "삼성전자 2024년 매출액은?",
    thinkingMode: resolveRequestThinkingMode({
      debugMode: false,
      selectedThinkingMode: "p0lock",
      lastPublicPreset: "p0lock",
    }),
    includeDiagnostics: false,
    includeThinking: false,
    fetchImpl: async (_input, init) => {
      captured.push({
        headers: new Headers(init?.headers),
        body: JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>,
      });
      return new Response(
        JSON.stringify({
          run_id: "run_pub_1",
          run_token: "tok_pub_1",
          thread_id: "thread_pub_1",
          status: "running",
          created_at: "2026-12-10T01:00:00Z",
        }),
        { status: 202, headers: { "Content-Type": "application/json" } },
      );
    },
  });

  const firstCall = captured[0];
  assert.ok(firstCall);
  assert.equal(firstCall.headers.get("X-Debug-Pin"), null);
  assert.equal(firstCall.body.thinking_mode, "p0lock");
  assert.equal(firstCall.body.include_diagnostics, false);
  assert.equal(firstCall.body.include_thinking, false);
  assert.equal("profile" in firstCall.body, false);
});

test("DB SSOT API calls send credentials same-origin, support cookie-only runs, and serialize retry_turn_id", async () => {
  const newReq = buildChatStreamRequest({
    question: "삼성전자 배당?",
    threadId: null,
  });
  assert.equal("thread_id" in newReq, false);
  assert.equal("retry_turn_id" in newReq, false);

  const retryReq = buildChatStreamRequest({
    question: "삼성전자 배당?",
    threadId: "th_srv_1",
    retryTurnId: "turn_srv_1",
  });
  assert.equal(retryReq.thread_id, "th_srv_1");
  assert.equal(retryReq.retry_turn_id, "turn_srv_1");

  const calls: Array<{
    url: string;
    method?: string;
    credentials?: RequestCredentials;
    headers: Headers;
    body?: Record<string, unknown>;
  }> = [];

  const fetchImpl: typeof fetch = async (input, init) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
    calls.push({
      url,
      method: init?.method,
      credentials: init?.credentials,
      headers: new Headers(init?.headers),
      body: init?.body ? (JSON.parse(String(init.body)) as Record<string, unknown>) : undefined,
    });

    if (url === "/api/v1/threads" && init?.method === "GET") {
      return new Response(
        JSON.stringify({
          threads: [
            {
              thread_id: "th_srv_1",
              title: "삼성전자 배당?",
              turn_count: 2,
              has_running_turn: true,
              created_at: "2026-12-10T01:00:00Z",
              updated_at: "2026-12-10T01:05:00Z",
              expires_at: "2026-12-17T01:05:00Z",
            },
          ],
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    }
    if (url === "/api/v1/chat/runs" && init?.method === "POST") {
      return new Response(
        JSON.stringify({
          run_id: "run_srv_1",
          thread_id: "th_srv_1",
          turn_id: "turn_srv_1",
          status: "running",
          created_at: "2026-12-10T01:05:00Z",
        }),
        { status: 202, headers: { "Content-Type": "application/json" } },
      );
    }
    if (url.startsWith("/api/v1/chat/runs/run_srv_1/stream")) {
      const encoder = new TextEncoder();
      const body = new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(
            encoder.encode(
              `id: 1\nevent: done\ndata: ${JSON.stringify({
                answer: "완료 답변",
                sources: [],
                model_version: "qwen",
                latency_ms: 120,
                trace_id: "trace_srv_1",
                status: "sufficient",
                thread_id: "th_srv_1",
                profile: "adaptive_crag",
              })}\n\n`,
            ),
          );
          controller.close();
        },
      });
      return new Response(body, { status: 200, headers: { "Content-Type": "text/event-stream" } });
    }
    if (url === "/api/v1/chat/runs/run_srv_1/cancel" && init?.method === "POST") {
      return new Response(
        JSON.stringify({ run_id: "run_srv_1", status: "cancelled", cancelled: true }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    }
    if (url === "/api/v1/threads/th_srv_1" && init?.method === "DELETE") {
      return new Response(
        JSON.stringify({ deleted: true, thread_id: "th_srv_1" }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    }
    return new Response(JSON.stringify({ detail: "not found" }), { status: 404 });
  };

  const list = await fetchThreads({ fetchImpl });
  assert.equal(list.length, 1);
  assert.equal(ThreadSummaryRecordSchema.parse(list[0]).has_running_turn, true);
  assert.equal(ThreadListResponseSchema.parse({ threads: list }).threads[0]?.turn_count, 2);

  const started = await startChatRun({
    question: "삼성전자 배당?",
    threadId: "th_srv_1",
    retryTurnId: "turn_srv_1",
    fetchImpl,
  });
  assert.equal(started.run_id, "run_srv_1");
  assert.equal(started.turn_id, "turn_srv_1");
  assert.equal(started.run_token, undefined);

  const sub = await subscribeChatRun({
    runId: "run_srv_1",
    fetchImpl,
    onEvent: () => {},
  });
  assert.equal(sub.terminated, true);
  assert.equal(sub.finalResponse?.answer, "완료 답변");

  const cancelled = await cancelChatRun({
    runId: "run_srv_1",
    fetchImpl,
  });
  assert.equal(cancelled.cancelled, true);

  const deleted = await deleteThread("th_srv_1", { fetchImpl });
  assert.equal(deleted.deleted, true);

  assert.equal(calls.length, 5);
  for (const call of calls) {
    assert.equal(call.credentials, "same-origin");
    assert.equal(call.headers.get("X-Run-Token"), null);
  }
  assert.equal(calls[1]?.body?.thread_id, "th_srv_1");
  assert.equal(calls[1]?.body?.retry_turn_id, "turn_srv_1");
});

test("mapThreadTurnToRagChatTurn maps finished, running, cancelled, error, and feedback states without runToken or diagnostics", () => {
  const finished = mapThreadTurnToRagChatTurn(
    ThreadTurnRecordSchema.parse({
      turn_id: "turn_1",
      turn_index: 1,
      question: "삼성전자 배당은?",
      answer: "분기 배당을 실시합니다.",
      status: "sufficient",
      run_id: "run_1",
      running: false,
      cancelled: false,
      trace_id: "trace_1",
      profile: "adaptive_crag",
      sources: [],
      model_version: "qwen3-14b",
      latency_ms: 420,
      error_code: null,
      error_message: null,
      feedback_rating: "up",
      created_at: "2026-12-10T01:00:00Z",
    }),
  );
  assert.equal(finished.id, "turn_1");
  assert.equal(finished.status, "answered");
  assert.equal(finished.statusLabel, "근거 충족");
  assert.equal(finished.running, false);
  assert.equal(finished.feedbackGiven, "helpful");
  assert.equal(finished.modelVersion, "qwen3-14b");
  assert.equal(finished.latencyMs, 420);
  assert.equal("runToken" in finished, false);
  assert.equal("diagnostics" in finished, false);

  const running = mapThreadTurnToRagChatTurn(
    ThreadTurnRecordSchema.parse({
      turn_id: "turn_2",
      turn_index: 2,
      question: "진행 중 질문",
      answer: "",
      status: "sufficient",
      run_id: "run_active_2",
      running: true,
      cancelled: false,
      trace_id: "",
      profile: "adaptive_crag",
      sources: [],
      created_at: "2026-12-10T01:01:00Z",
    }),
  );
  assert.equal(running.running, true);
  assert.equal(running.runId, "run_active_2");
  assert.equal(running.statusLabel, "답변 생성 중");

  const cancelled = mapThreadTurnToRagChatTurn(
    ThreadTurnRecordSchema.parse({
      turn_id: "turn_3",
      turn_index: 3,
      question: "취소 질문",
      answer: "부분 답변",
      status: "sufficient",
      run_id: "run_3",
      running: false,
      cancelled: true,
      trace_id: "trace_3",
      profile: "adaptive_crag",
      sources: [],
      feedback_rating: "down",
      created_at: "2026-12-10T01:02:00Z",
    }),
  );
  assert.equal(cancelled.cancelled, true);
  assert.equal(cancelled.status, "answered");
  assert.equal(cancelled.statusLabel, "응답 중단");
  assert.equal(cancelled.feedbackGiven, "needs_improvement");
  assert.ok(cancelled.errorMessage?.includes("중단"));

  const failed = mapThreadTurnToRagChatTurn(
    ThreadTurnRecordSchema.parse({
      turn_id: "turn_4",
      turn_index: 4,
      question: "실패 질문",
      answer: "",
      status: "model_call_failed",
      run_id: "run_4",
      running: false,
      cancelled: false,
      trace_id: "trace_4",
      profile: "adaptive_crag",
      sources: [],
      error_code: "timeout",
      error_message: "HTTP 504 timeout",
      created_at: "2026-12-10T01:03:00Z",
    }),
  );
  assert.equal(failed.status, "error");
  assert.equal(failed.statusLabel, "답변 생성 실패");
  assert.ok(failed.errorMessage?.includes("초과"));
  assert.equal(failed.errorMessage?.includes("HTTP 504"), false);
});

test("ChatStatusSchema and mapChatStatusToRagStatus support general status", () => {
  assert.equal(ChatStatusSchema.parse("general"), "general");
  assert.deepEqual(mapChatStatusToRagStatus("general"), {
    status: "general",
    label: "안내",
  });

  const generalTurn = mapThreadTurnToRagChatTurn(
    ThreadTurnRecordSchema.parse({
      turn_id: "turn_general",
      turn_index: 5,
      question: "안녕하세요",
      answer: "안녕하세요! FinDart 공시 질의응답 도우미입니다.",
      status: "general",
      run_id: "run_general",
      running: false,
      cancelled: false,
      trace_id: "trace_general",
      profile: "adaptive_crag",
      sources: [],
      created_at: "2026-12-10T01:04:00Z",
    }),
  );
  assert.equal(generalTurn.status, "general");
  assert.equal(generalTurn.statusLabel, "안내");
  assert.deepEqual(generalTurn.citations, []);
});

test("applyStreamEvent done overwrites sources with empty array or narrowed attribution list", () => {
  const initialSources: SourceCitation[] = [
    {
      source_id: "S1",
      rank: 1,
      document_id: "doc-a",
      company: "삼성전자",
      doc_type: "사업보고서",
      title: "삼성전자 사업보고서",
      excerpt: "후보 발췌 A",
      line_span: [10, 20],
    },
    {
      source_id: "S2",
      rank: 2,
      document_id: "doc-b",
      company: "SK하이닉스",
      doc_type: "사업보고서",
      title: "SK하이닉스 사업보고서",
      excerpt: "후보 발췌 B",
      line_span: [30, 40],
    },
  ];

  // 1) 근거 부재 사후 보정 시 done.sources=[]가 기존 후보 sources를 반드시 비워야 한다.
  let stateEmpty = createInitialStreamState();
  stateEmpty = applyStreamEvent(stateEmpty, {
    event: "sources",
    data: { sources: initialSources },
  });
  assert.equal(stateEmpty.sources.length, 2);
  stateEmpty = applyStreamEvent(stateEmpty, {
    event: "done",
    data: {
      answer: "문서에 근거가 없습니다. 발행사와 공시 항목을 구체적으로 입력해 주세요.",
      sources: [],
      model_version: "qwen3-14b",
      latency_ms: 150,
      trace_id: "trace-empty",
      status: "evidence_insufficient",
      thread_id: "th-empty",
      profile: "adaptive_crag",
      clarification_options: [],
    },
  });
  assert.equal(stateEmpty.status, "evidence_insufficient");
  assert.deepEqual(stateEmpty.sources, []);
  assert.deepEqual(mapSourcesToCitations(stateEmpty.sources), []);

  // 2) 사후 근거 귀속으로 2건 -> 1건 축소 선별 시 done.sources로 덮어쓰기되어야 한다.
  const narrowed: SourceCitation[] = [
    {
      source_id: "S1",
      rank: 1,
      document_id: "doc-b",
      company: "SK하이닉스",
      doc_type: "사업보고서",
      title: "SK하이닉스 사업보고서",
      excerpt: "후보 발췌 B",
      line_span: [30, 40],
    },
  ];
  let stateNarrowed = createInitialStreamState();
  stateNarrowed = applyStreamEvent(stateNarrowed, {
    event: "sources",
    data: { sources: initialSources },
  });
  stateNarrowed = applyStreamEvent(stateNarrowed, {
    event: "done",
    data: {
      answer: "SK하이닉스의 관련 공시 내용입니다.",
      sources: narrowed,
      model_version: "qwen3-14b",
      latency_ms: 180,
      trace_id: "trace-narrow",
      status: "sufficient",
      thread_id: "th-narrow",
      profile: "adaptive_crag",
      clarification_options: [],
    },
  });
  assert.equal(stateNarrowed.status, "sufficient");
  assert.equal(stateNarrowed.sources.length, 1);
  assert.equal(stateNarrowed.sources[0]?.document_id, "doc-b");
  assert.equal(stateNarrowed.sources[0]?.source_id, "S1");
});

test("QueryNoticeSchema, ClarificationOptionSchema, ChatResponseSchema, and ThreadTurnRecordSchema parse guardrail fields with backward compatibility", () => {
  // 1) 신규 필드가 포함된 응답 및 스레드 턴 파싱
  const notice = QueryNoticeSchema.parse({
    kind: "corrected",
    text: "입력하신 '심숭전자'를 '삼성전자'(으)로 해석해 검색했습니다.",
    original_text: "심숭전자",
    resolved_label: "삼성전자",
  });
  assert.equal(notice.kind, "corrected");
  assert.equal(notice.resolved_label, "삼성전자");

  const option = ClarificationOptionSchema.parse({
    label: "SK하이닉스",
    value: "SK하이닉스",
    description: "반도체 제조",
  });
  assert.equal(option.value, "SK하이닉스");

  const doneEvent = decodeSseEvent(
    "done",
    JSON.stringify({
      answer: "삼성전자의 2024년 매출액은 300조원입니다.",
      sources: [],
      model_version: "qwen3-14b",
      latency_ms: 420,
      trace_id: "tr_guard_1",
      status: "sufficient",
      thread_id: "th_guard_1",
      profile: "adaptive_crag",
      query_notice: {
        kind: "corrected",
        text: "입력하신 '심숭전자'를 '삼성전자'(으)로 해석해 검색했습니다.",
        original_text: "심숭전자",
        resolved_label: "삼성전자",
      },
      clarification_options: [
        { label: "삼성전자", value: "삼성전자" },
        { label: "SK하이닉스", value: "SK하이닉스", description: "메모리" },
      ],
    }),
  );
  assert.ok(doneEvent);
  assert.equal(doneEvent.event, "done");
  assert.equal(doneEvent.data.query_notice?.kind, "corrected");
  assert.equal(doneEvent.data.query_notice?.original_text, "심숭전자");
  assert.equal(doneEvent.data.clarification_options.length, 2);

  let streamAcc = createInitialStreamState();
  streamAcc = applyStreamEvent(streamAcc, doneEvent);
  assert.equal(streamAcc.queryNotice?.kind, "corrected");
  assert.equal(streamAcc.clarificationOptions.length, 2);

  // 2) 기존 응답(신규 필드 누락) 하위 호환 파싱
  const legacyResp = ChatResponseSchema.parse({
    answer: "기존 응답",
    sources: [],
    model_version: "qwen3-14b",
    latency_ms: 100,
    trace_id: "tr_legacy",
    status: "sufficient",
    thread_id: "th_legacy",
  });
  assert.equal(legacyResp.query_notice, undefined);
  assert.deepEqual(legacyResp.clarification_options, []);

  // 3) 스레드 복원 레코드 파싱 및 RagChatTurn 매핑
  const restoredRecord = ThreadTurnRecordSchema.parse({
    turn_id: "turn_guard_1",
    turn_index: 1,
    question: "매출 알려줘",
    answer: "어느 기업의 매출을 찾으시나요?",
    status: "clarify",
    trace_id: "tr_clarify_1",
    profile: "adaptive_crag",
    sources: [],
    query_notice: {
      kind: "info",
      text: "이전 질문을 이어서 확인합니다.",
      original_text: null,
      resolved_label: null,
    },
    clarification_options: [
      { label: "삼성전자", value: "삼성전자" },
      { label: "SK하이닉스", value: "SK하이닉스", description: "후보 2" },
    ],
    created_at: "2026-12-10T10:00:00Z",
  });
  const mappedTurn = mapThreadTurnToRagChatTurn(restoredRecord);
  assert.deepEqual(mappedTurn.queryNotice, {
    kind: "info",
    text: "이전 질문을 이어서 확인합니다.",
    originalText: undefined,
    resolvedLabel: undefined,
  });
  assert.deepEqual(mappedTurn.clarificationOptions, [
    { label: "삼성전자", value: "삼성전자", description: undefined },
    { label: "SK하이닉스", value: "SK하이닉스", description: "후보 2" },
  ]);

  // 4) 스레드 레코드 누락 하위 호환 매핑
  const legacyRecord = ThreadTurnRecordSchema.parse({
    turn_index: 2,
    question: "배당금은?",
    answer: "1,444원입니다.",
    status: "sufficient",
    trace_id: "tr_legacy_2",
    sources: [],
    created_at: "2026-12-10T10:01:00Z",
  });
  const legacyTurn = mapThreadTurnToRagChatTurn(legacyRecord);
  assert.equal(legacyTurn.queryNotice, null);
  assert.deepEqual(legacyTurn.clarificationOptions, []);

  // 5) 개별 매퍼 null/undefined 안전 처리
  assert.equal(mapQueryNoticeToRagQueryNotice(null), null);
  assert.deepEqual(mapClarificationOptionsToRagOptions(undefined), []);
});
