const BASE_URL = "http://localhost:8000/api/v1";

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
  message: string;
}

export interface Repo {
  repo_id: string;
  chunks: number;
}

export interface ChatEvent {
  type: "tool_call" | "answer" | "error";
  tool?: string;
  args?: Record<string, unknown>;
  content?: string;
  iterations?: number;
}

// --- API functions ---

export function fetchRepos(): Promise<{ repos: Repo[] }> {
  return fetchJson("/repos");
}

export function fetchTreeList(repoId: string): Promise<{ repo_id: string; tree: TreeNode[] }> {
  return fetchJson(`/treelist/${repoId}`);
}

export function fetchGraph(repoId: string): Promise<{ repo_id: string; nodes: number; edges: number; graph: GraphEdge[] }> {
  return fetchJson(`/graph/${repoId}`);
}

export function fetchFile(repoId: string, filePath: string): Promise<FileData> {
  return fetchJson(`/file/${repoId}/${filePath}`);
}

export function fetchStatus(repoId: string): Promise<RepoStatus> {
  return fetchJson(`/status/${repoId}`);
}

export function ingestRepo(githubUrl: string): Promise<{ repo_id: string; status: string; message: string }> {
  return fetchJson("/repo", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ github_url: githubUrl }),
  });
}

export function cancelRepo(repoId: string): Promise<{ repo_id: string; status: string; message: string }> {
  return fetchJson(`/cancel/${repoId}`, { method: "POST" });
}

export async function* streamChat(repoId: string, question: string): AsyncGenerator<ChatEvent> {
  const res = await fetch(`${BASE_URL}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ repo_id: repoId, question }),
  });

  if (!res.ok || !res.body) {
    throw new Error("Chat request failed");
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });

    // SSE format: "event: xxx\ndata: yyy\n\n"
    // Split on double newline to get complete events
    const events = buffer.split("\n\n");
    buffer = events.pop() || "";

    for (const eventBlock of events) {
      if (!eventBlock.trim()) continue;

      let data = "";
      for (const line of eventBlock.split("\n")) {
        if (line.startsWith("data: ")) {
          data = line.slice(6).trim();
        }
      }

      if (data) {
        try {
          yield JSON.parse(data) as ChatEvent;
        } catch {
          // skip malformed events
        }
      }
    }
  }
}
