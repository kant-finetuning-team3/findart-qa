import test from "node:test";
import assert from "node:assert/strict";
import {
  RagRunStreamError,
  cancelRagRun,
  parseSseFrame,
  startRagRun,
  subscribeRagRun,
} from "@/components/rag/resumableStream";
import {
  clearLegacyRagThreadStorage,
  readThreadIdFromUrl,
  writeThreadIdToUrl,
  type UrlWindowLike,
} from "@/components/rag/threadClient";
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

test("threadStorage legacy shim never writes to localStorage and clears legacy keys", () => {
  const storage = createMemoryStorage();
  storage.setItem("findart:threads", '[{"id":"legacy"}]');
  storage.setItem("findart:active", "legacy");

  const threads: RagConversationThread[] = [
    {
      id: "thread-1",
      title: "삼성전자 배당",
      updatedAt: "2026-12-09T06:00:00.000Z",
      turns: [],
    },
  ];

  // Legacy load helpers always return empty/null (server is SSOT)
  assert.deepEqual(loadStoredRagThreads("findart:threads", storage), []);
  assert.equal(loadActiveRagThreadId("findart:active", storage), null);

  // Legacy save helpers remove any leftover key instead of writing
  saveStoredRagThreads("findart:threads", threads, storage);
  saveActiveRagThreadId("findart:active", "thread-1", storage);
  assert.equal(storage.getItem("findart:threads"), null);
  assert.equal(storage.getItem("findart:active"), null);
});

test("startRagRun, subscribeRagRun, and cancelRagRun support cookie-only auth with credentials same-origin", async () => {
  const calls: Array<{ url: string; method?: string; credentials?: RequestCredentials; headers: Headers }> = [];
  const fetchImpl: typeof fetch = async (input, init) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
    calls.push({
      url,
      method: init?.method,
      credentials: init?.credentials,
      headers: new Headers(init?.headers),
    });

    if (url.endsWith("/api/v1/chat/runs")) {
      return new Response(
        JSON.stringify({
          run_id: "run_cookie_1",
          thread_id: "thread_cookie_1",
          turn_id: "turn_cookie_1",
          status: "running",
          created_at: "2026-12-10T03:00:00Z",
        }),
        { status: 202, headers: { "Content-Type": "application/json" } },
      );
    }
    if (url.includes("/stream")) {
      return new Response(
        makeSseStream(['id: 1\nevent: done\ndata: {"ok":true}\n\n']),
        { status: 200, headers: { "Content-Type": "text/event-stream" } },
      );
    }
    return new Response(
      JSON.stringify({ run_id: "run_cookie_1", status: "cancelled", cancelled: true }),
      { status: 200, headers: { "Content-Type": "application/json" } },
    );
  };

  const started = await startRagRun({
    endpoint: "/api/v1/chat/runs",
    body: { question: "삼성전자 배당?" },
    fetchImpl,
  });
  assert.equal(started.run_id, "run_cookie_1");
  assert.equal(started.turn_id, "turn_cookie_1");

  const sub = await subscribeRagRun({
    runsEndpoint: "/api/v1/chat/runs",
    runId: "run_cookie_1",
    fetchImpl,
    onFrame: () => {},
  });
  assert.equal(sub.terminated, true);

  const cancelled = await cancelRagRun({
    runsEndpoint: "/api/v1/chat/runs",
    runId: "run_cookie_1",
    fetchImpl,
  });
  assert.equal(cancelled.cancelled, true);

  assert.equal(calls.length, 3);
  for (const call of calls) {
    assert.equal(call.credentials, "same-origin");
    assert.equal(call.headers.get("X-Run-Token"), null);
  }
});

test("readThreadIdFromUrl, writeThreadIdToUrl, and clearLegacyRagThreadStorage manage URL and legacy keys cleanly", () => {
  assert.equal(readThreadIdFromUrl("thread", { search: "?thread=th_123&foo=bar" }), "th_123");
  assert.equal(readThreadIdFromUrl("thread", { search: "?foo=bar" }), null);
  assert.equal(readThreadIdFromUrl("thread", { search: "?thread=   " }), null);

  const replaced: string[] = [];
  const win: UrlWindowLike = {
    location: { pathname: "/", search: "?foo=1", hash: "#top" },
    history: {
      replaceState: (_data, _unused, url) => {
        const str = String(url ?? "");
        replaced.push(str);
        const [pathAndSearch, hashPart] = str.split("#");
        const qIdx = pathAndSearch.indexOf("?");
        win.location.pathname = qIdx >= 0 ? pathAndSearch.slice(0, qIdx) : pathAndSearch;
        win.location.search = qIdx >= 0 ? pathAndSearch.slice(qIdx) : "";
        win.location.hash = hashPart ? `#${hashPart}` : "";
      },
    },
  };

  writeThreadIdToUrl("th_abc", { windowLike: win });
  assert.equal(win.location.search, "?foo=1&thread=th_abc");
  assert.equal(win.location.hash, "#top");
  assert.equal(replaced.length, 1);

  // Writing the same thread id again is a no-op
  writeThreadIdToUrl("th_abc", { windowLike: win });
  assert.equal(replaced.length, 1);

  // Clearing thread id removes only the thread param while preserving other params & hash
  writeThreadIdToUrl(null, { windowLike: win });
  assert.equal(win.location.search, "?foo=1");
  assert.equal(win.location.hash, "#top");
  assert.equal(replaced.length, 2);

  const storage = createMemoryStorage();
  storage.setItem("findart:chat:threads:v1", "old-threads");
  storage.setItem("findart:chat:active-thread:v1", "old-active");
  storage.setItem("unrelated:key", "keep");

  clearLegacyRagThreadStorage(
    ["findart:chat:threads:v1", "findart:chat:active-thread:v1", "findart:chat:threads:v1", "  "],
    storage,
  );
  assert.equal(storage.getItem("findart:chat:threads:v1"), null);
  assert.equal(storage.getItem("findart:chat:active-thread:v1"), null);
  assert.equal(storage.getItem("unrelated:key"), "keep");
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
