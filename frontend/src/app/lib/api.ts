const BASE_URL = (typeof import.meta !== "undefined" && import.meta.env?.VITE_API_BASE_URL) || "http://localhost:8000/api/v1";

function encodePathSegments(filePath: string): string {
  return filePath.split("/").map(encodeURIComponent).join("/");
}

async function fetchJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE_URL}${path}`, init);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || res.statusText);
  }
  return res.json();
}

// --- Types ---

export interface TreeNode {
  name: string;
  path: string;
  type: "file" | "directory";
  children: TreeNode[];
}

export interface GraphEdge {
  source: string;
  target: string;
}

export interface FileData {
  file_path: string;
  language: string;
  content: string;
  lines: number;
  dependencies: string[];
  dependents: string[];
}

export interface RepoStatus {
  repo_id: string;
  status: string;
  progress: number;
  total_chunks: number;
  indexed_chunks: number;
  total_batches: number;
  current_batch: number;
  eta_seconds: number;
  message: string;
}

export interface Repo {
  repo_id: string;
  chunks: number;
}

export interface ChatEvent {
  type: "tool_call" | "answer" | "error" | "session_created";
  tool?: string;
  args?: Record<string, unknown>;
  content?: string;
  iterations?: number;
  session_id?: string;
  name?: string;
}

export interface SessionItem {
  id: string;
  repo_id: string;
  name: string;
  created_at: string;
  updated_at: string;
}

export interface MessageItem {
  id: string;
  role: string;
  content: string;
  tool_calls: { tool: string; args: Record<string, unknown>; result: string }[] | null;
  created_at: string;
}

// --- Repos ---

export function fetchRepos(): Promise<{ repos: Repo[] }> {
  return fetchJson("/repos");
}

// --- Tree & Graph ---

export function fetchTreeList(repoId: string): Promise<{ repo_id: string; tree: TreeNode[] }> {
  return fetchJson(`/treelist/${encodeURIComponent(repoId)}`);
}

export function fetchGraph(repoId: string): Promise<{ repo_id: string; nodes: number; edges: number; graph: GraphEdge[] }> {
  return fetchJson(`/graph/${encodeURIComponent(repoId)}`);
}

// --- File ---

export function fetchFile(repoId: string, filePath: string): Promise<FileData> {
  return fetchJson(`/file/${encodeURIComponent(repoId)}/${encodePathSegments(filePath)}`);
}

export interface FileSummary {
  file_path: string;
  language: string;
  summary: string;
  dependencies: string[];
  dependents: string[];
}

export function fetchFileSummary(repoId: string, filePath: string): Promise<FileSummary> {
  return fetchJson(`/summary/${encodeURIComponent(repoId)}/file?file_path=${encodeURIComponent(filePath)}`);
}

// --- Indexing ---

export function fetchStatus(repoId: string): Promise<RepoStatus> {
  return fetchJson(`/status/${encodeURIComponent(repoId)}`);
}

export function ingestRepo(githubUrl: string): Promise<{ repo_id: string; status: string; message: string }> {
  return fetchJson("/repo", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ github_url: githubUrl }),
  });
}

export function cancelRepo(repoId: string): Promise<{ repo_id: string; status: string; message: string }> {
  return fetchJson(`/cancel/${encodeURIComponent(repoId)}`, { method: "POST" });
}

// --- Sessions ---

export function fetchSessions(repoId: string): Promise<{ sessions: SessionItem[] }> {
  return fetchJson(`/sessions/${encodeURIComponent(repoId)}`);
}

export function fetchSessionMessages(
  repoId: string,
  sessionId: string,
  signal?: AbortSignal,
): Promise<{ session: SessionItem; messages: MessageItem[] }> {
  return fetchJson(`/sessions/${encodeURIComponent(repoId)}/${encodeURIComponent(sessionId)}`, { signal });
}

export function deleteSession(repoId: string, sessionId: string): Promise<{ status: string }> {
  return fetchJson(`/sessions/${encodeURIComponent(repoId)}/${encodeURIComponent(sessionId)}`, { method: "DELETE" });
}

// --- Chat SSE ---

export async function* streamChat(
  repoId: string,
  question: string,
  sessionId?: string | null,
  signal?: AbortSignal,
): AsyncGenerator<ChatEvent> {
  const res = await fetch(`${BASE_URL}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      repo_id: repoId,
      question,
      session_id: sessionId || null,
    }),
    signal,
  });

  if (!res.ok || !res.body) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || "Chat request failed");
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });

    const events = buffer.split(/\r?\n\r?\n/);
    buffer = events.pop() || "";

    for (const eventBlock of events) {
      if (!eventBlock.trim()) continue;

      const dataLines: string[] = [];
      for (const line of eventBlock.split(/\r?\n/)) {
        if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trimStart());
        }
      }

      const data = dataLines.join("\n").trim();
      if (data) {
        try {
          let parsed = JSON.parse(data);
          if (typeof parsed === "string") parsed = JSON.parse(parsed);
          yield parsed as ChatEvent;
        } catch {
          // skip malformed
        }
      }
    }
  }
}
