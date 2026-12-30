import test from "node:test";
import assert from "node:assert/strict";

import {
  cancelRepo,
  deleteSession,
  fetchFile,
  fetchFileSummary,
  fetchGraph,
  fetchRepos,
  fetchSessionMessages,
  fetchSessions,
  fetchStatus,
  fetchTreeList,
  ingestRepo,
  streamChat,
  type ChatEvent,
} from "../src/app/lib/api.ts";

function makeJsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function makeSseStream(chunks: string[]): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder();
  return new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) {
        controller.enqueue(encoder.encode(chunk));
      }
      controller.close();
    },
  });
}

test("API client builds expected endpoints, methods, and query encodings", async () => {
  const calls: { url: string; init?: RequestInit }[] = [];
  const originalFetch = globalThis.fetch;

  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    calls.push({ url: String(input), init });
    return makeJsonResponse({ ok: true });
  }) as typeof fetch;

  try {
    await fetchRepos();
    await fetchTreeList("my-repo");
    await fetchGraph("my-repo");
    await fetchFile("my-repo", "app/sub dir/main.py");
    await fetchFileSummary("my-repo", "app/main.py");
    await fetchStatus("my-repo");
    await ingestRepo("https://github.com/user/my-repo");
    await cancelRepo("my-repo");
    await fetchSessions("my-repo");
    await fetchSessionMessages("my-repo", "sess-123");
    await deleteSession("my-repo", "sess-123");

    const ac = new AbortController();
    await fetchSessionMessages("my-repo", "sess-123", ac.signal);

    assert.equal(calls.length, 12);
    assert.ok(calls[0].url.endsWith("/api/v1/repos"));
    assert.ok(calls[1].url.endsWith("/api/v1/treelist/my-repo"));
    assert.ok(calls[2].url.endsWith("/api/v1/graph/my-repo"));
    assert.ok(calls[3].url.endsWith("/api/v1/file/my-repo/app/sub%20dir/main.py"));
    assert.ok(calls[4].url.endsWith("/api/v1/summary/my-repo/file?file_path=app%2Fmain.py"));
    assert.ok(calls[5].url.endsWith("/api/v1/status/my-repo"));
    assert.equal(calls[6].init?.method, "POST");
    assert.equal(calls[6].init?.body, JSON.stringify({ github_url: "https://github.com/user/my-repo" }));
    assert.equal(calls[7].init?.method, "POST");
    assert.ok(calls[8].url.endsWith("/api/v1/sessions/my-repo"));
    assert.ok(calls[9].url.endsWith("/api/v1/sessions/my-repo/sess-123"));
    assert.equal(calls[10].init?.method, "DELETE");
    assert.equal(calls[11].init?.signal, ac.signal);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("fetchJson surfaces backend detail error messages", async () => {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = (async () => makeJsonResponse({ detail: "Invalid file path" }, 400)) as typeof fetch;

  try {
    await assert.rejects(() => fetchFile("demo", "../secret"), /Invalid file path/);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("streamChat parses fragmented SSE chunks, CRLF boundaries, and double-encoded JSON", async () => {
  const originalFetch = globalThis.fetch;
  const sseChunks = [
    "event: session_created\r\ndata: {\"type\":\"session_created\",\"session_id\":\"s1\",\"name\":\"hi\"}\r\n\r\n",
    "event: tool_call\ndata: {\"type\":\"tool_call\",",
    "\"tool\":\"search_code\",\"args\":{\"query\":\"auth\"}}\n\nevent: answer\ndata: " +
      JSON.stringify(JSON.stringify({ type: "answer", content: "Done", iterations: 2, session_id: "s1" })) +
      "\n\n",
  ];

  let capturedSignal: AbortSignal | undefined;
  globalThis.fetch = (async (_input: RequestInfo | URL, init?: RequestInit) => {
    capturedSignal = init?.signal ?? undefined;
    return new Response(makeSseStream(sseChunks), {
      status: 200,
      headers: { "Content-Type": "text/event-stream" },
    });
  }) as typeof fetch;

  const controller = new AbortController();
  try {
    const events: ChatEvent[] = [];
    for await (const ev of streamChat("demo", "how does auth work?", null, controller.signal)) {
      events.push(ev);
    }

    assert.equal(capturedSignal, controller.signal);
    assert.equal(events.length, 3);
    assert.deepEqual(events[0], { type: "session_created", session_id: "s1", name: "hi" });
    assert.deepEqual(events[1], { type: "tool_call", tool: "search_code", args: { query: "auth" } });
    assert.deepEqual(events[2], { type: "answer", content: "Done", iterations: 2, session_id: "s1" });
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("streamChat throws backend detail on non-OK HTTP response", async () => {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = (async () => makeJsonResponse({ detail: "Repo 'missing' not found" }, 404)) as typeof fetch;

  try {
    await assert.rejects(async () => {
      for await (const _ of streamChat("missing", "hi")) {
        // should throw before yielding
      }
    }, /Repo 'missing' not found/);
  } finally {
    globalThis.fetch = originalFetch;
  }
});
