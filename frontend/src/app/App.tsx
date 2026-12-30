import { useState, useEffect, useMemo } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useParams, useNavigate } from "react-router";
import { Plus, X, AlertCircle, RefreshCw } from "lucide-react";
import { ResizablePanelGroup, ResizablePanel, ResizableHandle } from "./components/ui/resizable";
import { FileExplorer } from "./components/file-explorer";
import { ChatPanel } from "./components/chat-panel";
import { ContextPanel } from "./components/context-panel";
import { SessionsSidebar } from "./components/sessions-sidebar";
import { FileExplorerSkeleton, ChatPanelSkeleton, ContextPanelSkeleton } from "./components/skeleton-panels";
import { AddRepoDialog } from "./components/add-repo-dialog";
import { Progress } from "./components/ui/progress";
import { Button } from "./components/ui/button";
import { Skeleton } from "./components/ui/skeleton";
import { CommandPalette, SearchTrigger } from "./components/command-palette";
import { toast } from "sonner";
import { fetchRepos, fetchTreeList, ingestRepo, fetchStatus, cancelRepo, type TreeNode } from "./lib/api";

function collectFilePaths(nodes: TreeNode[]): Set<string> {
  const paths = new Set<string>();
  for (const node of nodes) {
    if (node.type === "file") {
      paths.add(node.path);
    } else if (node.children) {
      for (const childPath of collectFilePaths(node.children)) {
        paths.add(childPath);
      }
    }
  }
  return paths;
}

export default function App() {
  const { repoId: urlRepoId, sessionId: urlSessionId } = useParams();
  const navigate = useNavigate();

  const [selectedFile, setSelectedFile] = useState<string>();
  const [isDialogOpen, setIsDialogOpen] = useState(false);
  const [isAddingRepo, setIsAddingRepo] = useState(false);
  const [loadingProgress, setLoadingProgress] = useState(0);
  const [loadingMessage, setLoadingMessage] = useState("");
  const [loadingEta, setLoadingEta] = useState(0);
  const [pendingRepoName, setPendingRepoName] = useState("");
  const [isSidebarCollapsed, setIsSidebarCollapsed] = useState(false);
  const [commandOpen, setCommandOpen] = useState(false);
  const queryClient = useQueryClient();

  // Ctrl+K / Cmd+K to open command palette
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key === "k") {
        e.preventDefault();
        setCommandOpen((prev) => !prev);
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, []);

  const {
    data: reposData,
    isLoading: isReposLoading,
    isError: isReposError,
    error: reposError,
    refetch: refetchRepos,
  } = useQuery({
    queryKey: ["repos"],
    queryFn: fetchRepos,
  });

  const repos = reposData?.repos || [];

  // Derive repoId and sessionId from URL
  const repoId = urlRepoId || "";
  const sessionId = urlSessionId || null;

  const { data: treeData } = useQuery({
    queryKey: ["treelist", repoId],
    queryFn: () => fetchTreeList(repoId),
    enabled: !!repoId,
  });

  const knownFiles = useMemo(
    () => (treeData?.tree ? collectFilePaths(treeData.tree) : new Set<string>()),
    [treeData]
  );

  const showWorkspaceSkeleton = isAddingRepo && !repoId;

  // Auto-redirect to first repo if at root
  useEffect(() => {
    if (!urlRepoId && repos.length > 0) {
      navigate(`/${repos[0].repo_id}`, { replace: true });
    }
  }, [urlRepoId, repos, navigate]);

  // Poll status while adding a repo
  useEffect(() => {
    if (!isAddingRepo || !pendingRepoName) return;

    let cancelled = false;
    const poll = async () => {
      if (cancelled) return;
      try {
        const status = await fetchStatus(pendingRepoName);
        if (cancelled) return;
        setLoadingProgress(status.progress);
        setLoadingMessage(status.message);
        setLoadingEta(status.eta_seconds || 0);

        if (status.status === "done") {
          setIsAddingRepo(false);
          setLoadingProgress(100);
          setPendingRepoName("");
          setSelectedFile(undefined);
          queryClient.invalidateQueries({ queryKey: ["repos"] });
          navigate(`/${pendingRepoName}`);
          toast.success(`Repository "${pendingRepoName}" indexed successfully!`);

          setTimeout(() => {
            setLoadingProgress(0);
            setLoadingMessage("");
            setLoadingEta(0);
          }, 500);
        } else if (status.status === "failed" || status.status === "cancelled") {
          setIsAddingRepo(false);
          setPendingRepoName("");
          if (status.status === "failed") {
            toast.error(`Indexing failed: ${status.message}`);
          } else {
            toast.info("Indexing cancelled");
          }
          setTimeout(() => {
            setLoadingProgress(0);
            setLoadingMessage("");
            setLoadingEta(0);
          }, 3000);
        }
      } catch {
        // ignore transient poll errors
      }
    };

    poll();
    const interval = setInterval(poll, 1500);

    return () => {
      cancelled = true;
      clearInterval(interval);
    };
  }, [isAddingRepo, pendingRepoName, queryClient, navigate]);

  const handleAddRepo = async (repoUrl: string) => {
    const name = repoUrl.trim().replace(/\/$/, "").split("/").pop()?.replace(/\.git$/, "") || "";
    setPendingRepoName(name);
    setIsAddingRepo(true);
    setLoadingProgress(0);
    setLoadingMessage("Starting pipeline...");

    try {
      await ingestRepo(repoUrl);
    } catch (err) {
      setIsAddingRepo(false);
      setPendingRepoName("");
      const msg = err instanceof Error ? err.message : "Unknown error";
      toast.error(`Failed to start indexing: ${msg}`);
      setTimeout(() => {
        setLoadingProgress(0);
        setLoadingMessage("");
      }, 3000);
    }
  };

  const handleCancelAnalysis = async () => {
    if (pendingRepoName) {
      try {
        await cancelRepo(pendingRepoName);
      } catch {
        // ignore
      }
    }
    setIsAddingRepo(false);
    setLoadingProgress(0);
    setLoadingMessage("");
    setLoadingEta(0);
    setPendingRepoName("");
  };

  const handleRepoChange = (newRepoId: string) => {
    setSelectedFile(undefined);
    navigate(`/${newRepoId}`);
  };

  const handleChatSelect = (rid: string, sid: string) => {
    if (sid) {
      navigate(`/${rid}/chat/${sid}`);
    } else {
      navigate(`/${rid}`);
    }
    if (rid !== repoId) {
      setSelectedFile(undefined);
    }
  };

  const handleNewChat = (forRepoId?: string) => {
    const targetRepo = forRepoId || repoId;
    if (targetRepo !== repoId) {
      setSelectedFile(undefined);
    }
    navigate(`/${targetRepo}`);
  };

  const handleSessionDeleted = (deletedRepoId: string, deletedSessionId: string) => {
    if (deletedRepoId === repoId && deletedSessionId === sessionId) {
      navigate(`/${repoId}`, { replace: true });
    }
  };

  const handleSessionCreated = (newSessionId: string) => {
    navigate(`/${repoId}/chat/${newSessionId}`, { replace: true });
  };

  return (
    <div className="size-full bg-zinc-50 dark:bg-zinc-900">
      <header className="border-b border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-950 flex flex-col">
        <div className="flex items-center px-4 h-12">
          <div className="flex items-center gap-2">
            <svg className="h-5 w-5 text-orange-500" viewBox="0 0 24 24" fill="currentColor">
              <path d="M23.955 13.587l-1.342-4.135-2.664-8.189a.455.455 0 00-.867 0L16.418 9.45H7.582L4.918 1.263a.455.455 0 00-.867 0L1.387 9.452.045 13.587a.924.924 0 00.331 1.023L12 23.054l11.624-8.443a.92.92 0 00.331-1.024" />
            </svg>
            <h1 className="text-base font-semibold text-zinc-900 dark:text-zinc-100">RepoMind</h1>
          </div>
          <div className="flex-1 flex justify-center px-4">
            <SearchTrigger onClick={() => setCommandOpen(true)} />
          </div>
          <div className="flex items-center gap-2">
            {!isAddingRepo ? (
              <>
                <select
                  value={repoId}
                  onChange={(e) => handleRepoChange(e.target.value)}
                  className="text-sm px-3 py-1 bg-white dark:bg-zinc-950 border border-zinc-200 dark:border-zinc-800 rounded text-zinc-700 dark:text-zinc-300 focus:outline-none focus:ring-2 focus:ring-zinc-400 dark:focus:ring-zinc-600"
                >
                  {repos.length === 0 && (
                    <option value="">
                      {isReposError
                        ? "Failed to load repos"
                        : isReposLoading
                        ? "Loading repos..."
                        : "No repos indexed"}
                    </option>
                  )}
                  {repos.map((r) => (
                    <option key={r.repo_id} value={r.repo_id}>
                      {r.repo_id} ({r.chunks} chunks)
                    </option>
                  ))}
                </select>
                <Button
                  size="icon"
                  variant="outline"
                  onClick={() => setIsDialogOpen(true)}
                  className="h-8 w-8"
                >
                  <Plus className="h-4 w-4" />
                </Button>
              </>
            ) : (
              <Button
                size="sm"
                variant="destructive"
                onClick={handleCancelAnalysis}
                className="gap-1.5"
              >
                <X className="h-4 w-4" />
                Cancel
              </Button>
            )}
          </div>
        </div>
        {isReposError && (
          <div
            role="alert"
            className="px-4 py-1.5 bg-red-50 dark:bg-red-950/60 border-t border-red-200 dark:border-red-900 flex items-center justify-between gap-2 text-xs text-red-700 dark:text-red-300"
          >
            <div className="flex items-center gap-1.5 truncate">
              <AlertCircle className="h-3.5 w-3.5 shrink-0" />
              <span className="truncate">
                Failed to load repositories:{" "}
                {reposError instanceof Error ? reposError.message : "Backend unavailable"}
              </span>
            </div>
            <Button
              size="sm"
              variant="outline"
              onClick={() => refetchRepos()}
              className="h-6 px-2 text-xs gap-1 shrink-0 border-red-300 dark:border-red-800 hover:bg-red-100 dark:hover:bg-red-900"
            >
              <RefreshCw className="h-3 w-3" />
              Retry
            </Button>
          </div>
        )}
        {isAddingRepo && (
          <div className="px-4 pb-2 space-y-1">
            <Progress value={Math.max(loadingProgress, 5)} className="h-1" />
            <div className="flex items-center justify-between">
              {loadingMessage && (
                <p className="text-xs text-zinc-500">{loadingMessage}</p>
              )}
              {loadingEta > 0 && (
                <p className="text-xs text-zinc-400">
                  ETA: {loadingEta >= 60 ? `${Math.floor(loadingEta / 60)}m ${Math.floor(loadingEta % 60)}s` : `${Math.floor(loadingEta)}s`}
                </p>
              )}
            </div>
          </div>
        )}
      </header>

      <div className={isAddingRepo ? "h-[calc(100vh-4rem)]" : "h-[calc(100vh-3rem)]"}>
        <ResizablePanelGroup direction="horizontal">
          {/* Sessions sidebar */}
          <ResizablePanel
            defaultSize={isSidebarCollapsed ? 4 : 14}
            minSize={isSidebarCollapsed ? 4 : 10}
            maxSize={isSidebarCollapsed ? 4 : 20}
          >
            {showWorkspaceSkeleton ? (
              <div className="h-full flex flex-col bg-white dark:bg-zinc-950 border-r border-zinc-200 dark:border-zinc-800">
                <div className="px-3 py-3 border-b border-zinc-200 dark:border-zinc-800">
                  <Skeleton className="h-4 w-16" />
                </div>
                <div className="flex-1 p-3 space-y-2">
                  {Array.from({ length: 5 }).map((_, i) => (
                    <Skeleton key={i} className="h-8 w-full" />
                  ))}
                </div>
              </div>
            ) : (
              <SessionsSidebar
                currentRepoId={repoId}
                onChatSelect={handleChatSelect}
                onNewChat={handleNewChat}
                onSessionDeleted={handleSessionDeleted}
                selectedSessionId={sessionId}
                isCollapsed={isSidebarCollapsed}
                onToggleCollapse={() => setIsSidebarCollapsed(!isSidebarCollapsed)}
              />
            )}
          </ResizablePanel>

          <ResizableHandle withHandle />

          {/* File explorer */}
          <ResizablePanel defaultSize={17} minSize={12} maxSize={25}>
            {showWorkspaceSkeleton ? (
              <FileExplorerSkeleton />
            ) : (
              <FileExplorer
                repoId={repoId}
                onFileSelect={setSelectedFile}
                selectedPath={selectedFile}
              />
            )}
          </ResizablePanel>

          <ResizableHandle withHandle />

          {/* Chat */}
          <ResizablePanel defaultSize={42} minSize={30}>
            {showWorkspaceSkeleton ? (
              <ChatPanelSkeleton />
            ) : (
              <ChatPanel
                repoId={repoId}
                sessionId={sessionId}
                onSessionCreated={handleSessionCreated}
                onFileClick={setSelectedFile}
                knownFiles={knownFiles}
              />
            )}
          </ResizablePanel>

          <ResizableHandle withHandle />

          {/* Context */}
          <ResizablePanel defaultSize={25} minSize={18} maxSize={35}>
            {showWorkspaceSkeleton ? (
              <ContextPanelSkeleton />
            ) : (
              <ContextPanel
                repoId={repoId}
                selectedFile={selectedFile}
                onFileClick={setSelectedFile}
                knownFiles={knownFiles}
              />
            )}
          </ResizablePanel>
        </ResizablePanelGroup>
      </div>

      <AddRepoDialog
        open={isDialogOpen}
        onOpenChange={setIsDialogOpen}
        onSubmit={handleAddRepo}
      />

      <CommandPalette
        open={commandOpen}
        onOpenChange={setCommandOpen}
        currentRepoId={repoId}
        onFileSelect={setSelectedFile}
        onRepoSelect={handleRepoChange}
        onSessionSelect={handleChatSelect}
      />
    </div>
  );
}
