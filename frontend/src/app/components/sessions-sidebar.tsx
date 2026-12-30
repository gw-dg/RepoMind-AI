import { useState, useEffect } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { ChevronRight, ChevronDown, MessageSquare, Plus, Trash2, PanelLeftClose, PanelLeft } from "lucide-react";
import { cn } from "./ui/utils";
import { Button } from "./ui/button";
import { toast } from "sonner";
import { fetchRepos, fetchSessions, deleteSession, type SessionItem, type Repo } from "../lib/api";

// --- Child component for each repo group (owns its own useQuery) ---

interface RepoGroupProps {
  repo: Repo;
  isExpanded: boolean;
  onToggle: () => void;
  onChatSelect: (repoId: string, sessionId: string) => void;
  onNewChat: (repoId: string) => void;
  onSessionDeleted?: (repoId: string, sessionId: string) => void;
  selectedSessionId?: string | null;
}

function RepoGroup({ repo, isExpanded, onToggle, onChatSelect, onNewChat, onSessionDeleted, selectedSessionId }: RepoGroupProps) {
  const queryClient = useQueryClient();

  const { data: sessionsData, isLoading: isLoadingSessions } = useQuery({
    queryKey: ["sessions", repo.repo_id],
    queryFn: () => fetchSessions(repo.repo_id),
    enabled: isExpanded,
  });

  const sessions = sessionsData?.sessions || [];

  const handleDelete = async (sessionId: string) => {
    try {
      await deleteSession(repo.repo_id, sessionId);
      queryClient.invalidateQueries({ queryKey: ["sessions", repo.repo_id] });
      onSessionDeleted?.(repo.repo_id, sessionId);
      toast.success("Session deleted");
    } catch {
      toast.error("Failed to delete session");
    }
  };

  return (
    <div>
      <div
        className="flex items-center gap-1.5 px-3 py-2 hover:bg-zinc-100 dark:hover:bg-zinc-800 cursor-pointer group"
        onClick={onToggle}
      >
        <div className="w-4 h-4 flex items-center justify-center">
          {isExpanded ? (
            <ChevronDown className="w-3.5 h-3.5 text-zinc-500" />
          ) : (
            <ChevronRight className="w-3.5 h-3.5 text-zinc-500" />
          )}
        </div>
        <span className="flex-1 text-sm font-medium text-zinc-700 dark:text-zinc-300 truncate">
          {repo.repo_id}
        </span>
        <Button
          size="icon"
          variant="ghost"
          className="h-6 w-6 opacity-0 group-hover:opacity-100"
          onClick={(e) => {
            e.stopPropagation();
            onNewChat(repo.repo_id);
          }}
          title={`New chat in ${repo.repo_id}`}
        >
          <Plus className="h-3.5 w-3.5" />
        </Button>
      </div>

      {isExpanded && (
        <div className="ml-4 space-y-0.5">
          {isLoadingSessions && (
            <div className="px-3 py-2 text-xs text-zinc-400">Loading chats...</div>
          )}
          {!isLoadingSessions && sessions.length === 0 && (
            <div className="px-3 py-2 text-xs text-zinc-400">No chats yet</div>
          )}
          {sessions.map((session) => (
            <div
              key={session.id}
              className={cn(
                "flex items-center gap-2 px-3 py-1.5 mx-1 hover:bg-zinc-100 dark:hover:bg-zinc-800 cursor-pointer group rounded-sm",
                selectedSessionId === session.id && "bg-zinc-100 dark:bg-zinc-800"
              )}
              onClick={() => onChatSelect(repo.repo_id, session.id)}
            >
              <MessageSquare className="w-3.5 h-3.5 text-zinc-400 shrink-0" />
              <div className="flex-1 min-w-0">
                <div className="text-xs text-zinc-700 dark:text-zinc-300 truncate">
                  {session.name}
                </div>
                <div className="text-xs text-zinc-400">
                  {formatTimeAgo(session.updated_at)}
                </div>
              </div>
              <Button
                size="icon"
                variant="ghost"
                className="h-5 w-5 opacity-0 group-hover:opacity-100 hover:text-red-600"
                onClick={(e) => {
                  e.stopPropagation();
                  handleDelete(session.id);
                }}
              >
                <Trash2 className="h-3 w-3" />
              </Button>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

// --- Collapsed view: shows first char of each session as icon ---

function CollapsedRepoGroup({
  repo,
  isActive,
  onChatSelect,
  selectedSessionId,
}: {
  repo: Repo;
  isActive: boolean;
  onChatSelect: (repoId: string, sessionId: string) => void;
  selectedSessionId?: string | null;
}) {
  const { data: sessionsData } = useQuery({
    queryKey: ["sessions", repo.repo_id],
    queryFn: () => fetchSessions(repo.repo_id),
    enabled: isActive,
  });

  const sessions = sessionsData?.sessions || [];

  if (sessions.length === 0) return null;

  return (
    <>
      {sessions.map((session) => (
        <Button
          key={session.id}
          size="icon"
          variant="ghost"
          onClick={() => onChatSelect(repo.repo_id, session.id)}
          className={cn(
            "h-9 w-9 rounded-lg text-xs font-semibold",
            selectedSessionId === session.id
              ? "bg-zinc-200 dark:bg-zinc-700 text-zinc-900 dark:text-zinc-100"
              : "text-zinc-500 dark:text-zinc-400"
          )}
          title={`${repo.repo_id}: ${session.name}`}
        >
          {session.name.charAt(0).toUpperCase()}
        </Button>
      ))}
    </>
  );
}

// --- Main sidebar ---

interface SessionsSidebarProps {
  currentRepoId: string;
  onChatSelect: (repoId: string, sessionId: string) => void;
  onNewChat: (repoId?: string) => void;
  onSessionDeleted?: (repoId: string, sessionId: string) => void;
  selectedSessionId?: string | null;
  isCollapsed: boolean;
  onToggleCollapse: () => void;
}

export function SessionsSidebar({
  currentRepoId,
  onChatSelect,
  onNewChat,
  onSessionDeleted,
  selectedSessionId,
  isCollapsed,
  onToggleCollapse,
}: SessionsSidebarProps) {
  const [expandedRepos, setExpandedRepos] = useState<Set<string>>(new Set([currentRepoId]));

  const { data: reposData } = useQuery({
    queryKey: ["repos"],
    queryFn: fetchRepos,
  });

  const repos = reposData?.repos || [];

  const toggleRepo = (repoId: string) => {
    setExpandedRepos((prev) => {
      const next = new Set(prev);
      if (next.has(repoId)) {
        next.delete(repoId);
      } else {
        next.add(repoId);
      }
      return next;
    });
  };

  // Auto-expand current repo when it changes
  useEffect(() => {
    if (currentRepoId) {
      setExpandedRepos((prev) => {
        if (prev.has(currentRepoId)) return prev;
        return new Set(prev).add(currentRepoId);
      });
    }
  }, [currentRepoId]);

  if (isCollapsed) {
    return (
      <div className="h-full flex flex-col bg-white dark:bg-zinc-950 border-r border-zinc-200 dark:border-zinc-800">
        <div className="px-2 py-3 border-b border-zinc-200 dark:border-zinc-800 flex items-center justify-center">
          <Button size="icon" variant="ghost" onClick={onToggleCollapse} className="h-8 w-8">
            <PanelLeft className="h-4 w-4" />
          </Button>
        </div>
        <div className="flex-1 overflow-auto py-2">
          <div className="flex flex-col items-center gap-1">
            {repos.map((repo) => (
              <CollapsedRepoGroup
                key={repo.repo_id}
                repo={repo}
                isActive={repo.repo_id === currentRepoId || expandedRepos.has(repo.repo_id)}
                onChatSelect={onChatSelect}
                selectedSessionId={selectedSessionId}
              />
            ))}
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="h-full flex flex-col bg-white dark:bg-zinc-950 border-r border-zinc-200 dark:border-zinc-800">
      <div className="px-3 py-3 border-b border-zinc-200 dark:border-zinc-800 flex items-center justify-between">
        <h2 className="font-semibold text-sm text-zinc-900 dark:text-zinc-100">Sessions</h2>
        <Button size="icon" variant="ghost" onClick={onToggleCollapse} className="h-6 w-6">
          <PanelLeftClose className="h-4 w-4" />
        </Button>
      </div>

      <div className="flex-1 overflow-auto">
        <div className="py-2">
          {repos.length === 0 && (
            <div className="px-3 py-4 text-xs text-zinc-500 text-center">
              No repos indexed yet.
            </div>
          )}

          {repos.map((repo) => (
            <RepoGroup
              key={repo.repo_id}
              repo={repo}
              isExpanded={expandedRepos.has(repo.repo_id)}
              onToggle={() => toggleRepo(repo.repo_id)}
              onChatSelect={onChatSelect}
              onNewChat={(rid) => {
                onNewChat(rid);
              }}
              onSessionDeleted={onSessionDeleted}
              selectedSessionId={selectedSessionId}
            />
          ))}
        </div>
      </div>
    </div>
  );
}

function formatTimeAgo(dateStr: string): string {
  const normalized = /(?:Z|[+-]\d{2}:\d{2})$/.test(dateStr) ? dateStr : `${dateStr}Z`;
  const now = Date.now();
  const then = new Date(normalized).getTime();
  const diffMs = Math.max(0, now - then);
  const diffMin = Math.floor(diffMs / 60000);
  const diffHr = Math.floor(diffMin / 60);
  const diffDay = Math.floor(diffHr / 24);

  if (diffMin < 1) return "just now";
  if (diffMin < 60) return `${diffMin}m ago`;
  if (diffHr < 24) return `${diffHr}h ago`;
  if (diffDay < 7) return `${diffDay}d ago`;
  return new Date(dateStr).toLocaleDateString();
}
