import test from "node:test";
import assert from "node:assert/strict";
import {
  RagRunStreamError,
  parseSseFrame,
  subscribeRagRun,
} from "@/components/rag/resumableStream";
import { shouldFinalizeUnterminatedStream } from "@/lib/rag-api";
import {
  loadActiveRagThreadId,
  loadStoredRagThreads,
  saveActiveRagThreadId,
  saveStoredRagThreads,
  type StorageLike,
} from "@/components/rag/threadStorage";
import type { RagConversationThread } from "@/components/rag/types";

function createMemoryStorage(): StorageLike {
  const map = new Map<string, string>();
  return {
    getItem: (key) => map.get(key) ?? null,
    setItem: (key, value) => {
      map.set(key, value);
    },
    removeItem: (key) => {
      map.delete(key);
    },
  };
}

function makeSseStream(chunks: string[], failAfter = false): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder();
  let index = 0;
  return new ReadableStream<Uint8Array>({
    pull(controller) {
      if (index < chunks.length) {
        controller.enqueue(encoder.encode(chunks[index]));
        index += 1;
        return;
      }
      if (failAfter) {
        controller.error(new TypeError("network stream dropped"));
      } else {
        controller.close();
      }
    },
  });
}

test("resumableStream parseSseFrame parses id, event, multi-line data, and ignores heartbeats", () => {
  const frame = parseSseFrame(
    [
      "id: 7",
      "event: delta",
      'data: {"delta":"라인1"}',
    ].join("\r\n"),
  );
  assert.deepEqual(frame, {
    id: 7,
    event: "delta",
    data: '{"delta":"라인1"}',
  });

  // Heartbeat comment returns null
  assert.equal(parseSseFrame(": ping"), null);
  assert.equal(parseSseFrame(": keep-alive\n"), null);
  assert.equal(parseSseFrame(""), null);
});

test("subscribeRagRun deduplicates seq and auto-reconnects after transient drop", async () => {
  const requests: Array<{ url: string; headers: Headers }> = [];
  let callIndex = 0;

  const fetchImpl: typeof fetch = async (input, init) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
    requests.push({ url, headers: new Headers(init?.headers) });
    callIndex += 1;

    if (callIndex === 1) {
      return new Response(
        makeSseStream(
          [
            ": ping\n\n",
            'id: 1\nevent: delta\ndata: {"delta":"첫째"}\n\n',
            'id: 2\nevent: delta\ndata: {"delta":"둘째"}\n\n',
          ],
          true,
        ),
        { status: 200, headers: { "Content-Type": "text/event-stream" } },
      );
    }

    // Reconnect replays seq 2 (duplicate) + seq 3 + seq 4 (done)
    return new Response(
      makeSseStream([
        'id: 2\nevent: delta\ndata: {"delta":"둘째"}\n\n',
        'id: 3\nevent: delta\ndata: {"delta":"셋째"}\n\n',
        'id: 4\nevent: done\ndata: {"ok":true}\n\n',
      ]),
      { status: 200, headers: { "Content-Type": "text/event-stream" } },
    );
  };

  const received: Array<{ seq: number | null; event: string; data: string }> = [];
  const reconnectEvents: string[] = [];

  const result = await subscribeRagRun({
    runsEndpoint: "/api/v1/chat/runs",
    runId: "run_abc",
    runToken: "tok_secret",
    baseRetryDelayMs: 5,
    maxReconnectAttempts: 2,
    fetchImpl,
    onFrame: (frame, seq) => {
      received.push({ seq, event: frame.event, data: frame.data });
    },
    onReconnecting: (attempt, _max, lastSeq) => {
      reconnectEvents.push(`reconnecting:${attempt}:${lastSeq}`);
    },
    onReconnected: (attempt, lastSeq) => {
      reconnectEvents.push(`reconnected:${attempt}:${lastSeq}`);
    },
  });

  assert.equal(result.terminated, true);
  assert.equal(result.terminalEvent, "done");
  assert.equal(result.lastSeq, 4);

  // seq 2 must not be delivered twice
  assert.deepEqual(
    received.map((r) => `${r.seq}:${r.event}`),
    ["1:delta", "2:delta", "3:delta", "4:done"],
  );

  assert.equal(requests.length, 2);
  assert.equal(requests[0]?.url, "/api/v1/chat/runs/run_abc/stream?after=0");
  assert.equal(requests[0]?.headers.get("X-Run-Token"), "tok_secret");
  assert.equal(requests[0]?.headers.get("Last-Event-ID"), null);

  assert.equal(requests[1]?.url, "/api/v1/chat/runs/run_abc/stream?after=2");
  assert.equal(requests[1]?.headers.get("Last-Event-ID"), "2");
  assert.equal(requests[1]?.headers.get("X-Run-Token"), "tok_secret");
  assert.deepEqual(reconnectEvents, ["reconnecting:1:2", "reconnected:1:2"]);
});

test("subscribeRagRun surfaces 404 and 410 immediately as expired RagRunStreamError without retrying", async () => {
  for (const status of [404, 410]) {
    let attempts = 0;
    const fetchImpl: typeof fetch = async () => {
      attempts += 1;
      return new Response(JSON.stringify({ detail: "expired" }), { status });
    };

    await assert.rejects(
      () =>
        subscribeRagRun({
          runsEndpoint: "/api/v1/chat/runs",
          runId: "run_gone",
          runToken: "tok_gone",
          baseRetryDelayMs: 1,
          maxReconnectAttempts: 3,
          fetchImpl,
          onFrame: () => {},
        }),
      (err: unknown) => {
        assert.ok(err instanceof RagRunStreamError);
        assert.equal(err.code, "expired");
        assert.equal(err.status, status);
        return true;
      },
    );
    assert.equal(attempts, 1);
  }
});

test("threadStorage scrubs runToken on terminal turns while preserving running+runId turns", () => {
  const storage = createMemoryStorage();
  const threads: RagConversationThread[] = [
    {
      id: "thread-1",
      title: "삼성전자 배당",
      updatedAt: "2026-12-09T06:00:00.000Z",
      turns: [
        {
          id: "turn-done",
          question: "2024년 배당?",
          answer: "배당 완료",
          status: "answered",
          statusLabel: "답변 완료",
          running: false,
          citations: [],
          escalation: null,
          runId: "run_done",
          runToken: "secret_should_be_scrubbed",
          lastEventSeq: 12,
        },
        {
          id: "turn-running",
          question: "2024년 매출?",
          answer: "매출은 ",
          status: "answered",
          statusLabel: "답변 생성 중",
          running: true,
          reconnecting: true,
          citations: [],
          escalation: null,
          runId: "run_active",
          runToken: "secret_must_stay_for_resume",
          lastEventSeq: 5,
        },
        {
          id: "turn-legacy",
          question: "이전 중단 질문",
          answer: "",
          status: "answered",
          statusLabel: "답변 생성 중",
          running: true,
          citations: [],
          escalation: null,
          runToken: "legacy_secret_scrub",
        },
      ],
    },
  ];

  saveStoredRagThreads("findart:threads", threads, storage);

  // Verify raw serialized JSON scrubbed terminal & legacy tokens but kept active running+runId token
  const rawSaved = JSON.parse(storage.getItem("findart:threads") ?? "[]") as RagConversationThread[];
  assert.equal("runToken" in rawSaved[0].turns[0], false);
  assert.equal(rawSaved[0].turns[1].runToken, "secret_must_stay_for_resume");
  assert.equal("runToken" in rawSaved[0].turns[2], false);

  // Verify load behavior
  const loaded = loadStoredRagThreads("findart:threads", storage);
  assert.equal(loaded.length, 1);
  assert.equal(loaded[0].turns[0].running, false);
  assert.equal("runToken" in loaded[0].turns[0], false);

  // Running turn with runId is preserved for resume, with reconnecting reset to false
  assert.equal(loaded[0].turns[1].running, true);
  assert.equal(loaded[0].turns[1].runId, "run_active");
  assert.equal(loaded[0].turns[1].runToken, "secret_must_stay_for_resume");
  assert.equal(loaded[0].turns[1].reconnecting, false);

  // Legacy running turn without runId is safely finalized
  assert.equal(loaded[0].turns[2].running, false);
  assert.equal(loaded[0].turns[2].status, "error");
  assert.equal(loaded[0].turns[2].statusLabel, "연결 중단");
  assert.equal("runToken" in loaded[0].turns[2], false);

  // Active thread id round-trip
  saveActiveRagThreadId("findart:active", "thread-1", storage);
  assert.equal(loadActiveRagThreadId("findart:active", storage), "thread-1");
  saveActiveRagThreadId("findart:active", null, storage);
  assert.equal(loadActiveRagThreadId("findart:active", storage), null);
});

test("aborting subscribeRagRun during unmount/StrictMode must not finalize turn as failed", async () => {
  const controller = new AbortController();

  const fetchImpl: typeof fetch = async (_input, init) => {
    const encoder = new TextEncoder();
    const stream = new ReadableStream<Uint8Array>({
      start(streamController) {
        streamController.enqueue(
          encoder.encode('id: 1\nevent: status\ndata: {"stage":"retrieving"}\n\n'),
        );
        init?.signal?.addEventListener(
          "abort",
          () => {
            streamController.error(new DOMException("Aborted", "AbortError"));
          },
          { once: true },
        );
      },
    });
    return new Response(stream, {
      status: 200,
      headers: { "Content-Type": "text/event-stream" },
    });
  };

  const result = await subscribeRagRun({
    runsEndpoint: "/api/v1/chat/runs",
    runId: "run_reload_test",
    runToken: "tok_reload_test",
    signal: controller.signal,
    fetchImpl,
    onFrame: () => {
      // Simulate React StrictMode / page-unload cleanup aborting the reader mid-stream
      controller.abort();
    },
  });

  assert.equal(result.terminated, false);
  assert.equal(controller.signal.aborted, true);
  assert.equal(shouldFinalizeUnterminatedStream(result, controller.signal), false);

  // Genuine unexpected EOF without abort should still finalize
  const activeController = new AbortController();
  assert.equal(
    shouldFinalizeUnterminatedStream({ terminated: false }, activeController.signal),
    true,
  );
  assert.equal(
    shouldFinalizeUnterminatedStream({ terminated: true }, activeController.signal),
    false,
  );
});
