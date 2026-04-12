# RepoMind AI — Frontend

4-panel React UI for the RepoMind AI code understanding agent.

## Panels

- **Sessions Sidebar** — chat sessions grouped by repo, collapsible, new chat per repo
- **File Explorer** — file tree with language-specific devicons, repo info
- **Chat** — SSE streaming chat with markdown rendering, syntax highlighting, clickable file references
- **Context** — Monaco code editor (read-only), file dependencies (clickable), AI-generated file summary

## Stack

- React 18 + TypeScript + Vite
- Tailwind CSS v4 + shadcn/ui
- TanStack Query v5 (data fetching + caching)
- React Router v7 (URL-based navigation)
- Monaco Editor (code display)
- react-markdown + rehype-highlight (chat rendering)
- cmdk (Cmd+K command palette with fuzzy search)
- devicons-react (language file icons)
- Sonner (toast notifications)

## Setup

```bash
pnpm install
pnpm dev
```

Runs on `http://localhost:5173`. Requires backend running on `http://localhost:8000`.

## Routes

```
/                           → redirects to first indexed repo
/:repoId                   → repo view with new chat
/:repoId/chat/:sessionId   → repo view with specific session
```
