import { useState, useEffect } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Plus } from "lucide-react";
import { ResizablePanelGroup, ResizablePanel, ResizableHandle } from "./components/ui/resizable";
import { FileExplorer } from "./components/file-explorer";
import { ChatPanel } from "./components/chat-panel";
import { ContextPanel } from "./components/context-panel";
import { FileExplorerSkeleton, ChatPanelSkeleton, ContextPanelSkeleton } from "./components/skeleton-panels";
import { AddRepoDialog } from "./components/add-repo-dialog";
import { Progress } from "./components/ui/progress";
import { Button } from "./components/ui/button";
import { fetchRepos, ingestRepo, fetchStatus } from "./lib/api";

export default function App() {
  const [selectedFile, setSelectedFile] = useState<string>();
  const [repoId, setRepoId] = useState<string>("");
  const [isDialogOpen, setIsDialogOpen] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [loadingProgress, setLoadingProgress] = useState(0);
  const [loadingMessage, setLoadingMessage] = useState("");
  const [pendingRepoName, setPendingRepoName] = useState("");
  const queryClient = useQueryClient();

  const { data: reposData } = useQuery({
    queryKey: ["repos"],
    queryFn: fetchRepos,
  });

  const repos = reposData?.repos || [];

  // Auto-select first repo if none selected
  if (!repoId && repos.length > 0) {
    setRepoId(repos[0].repo_id);
  }

  // Poll status while loading
  useEffect(() => {
    if (!isLoading || !pendingRepoName) return;

    const interval = setInterval(async () => {
      try {
        const status = await fetchStatus(pendingRepoName);
        setLoadingProgress(status.progress);
        setLoadingMessage(status.message);

        if (status.status === "done") {
          setIsLoading(false);
          setLoadingProgress(100);
          setPendingRepoName("");
          setRepoId(pendingRepoName);
          setSelectedFile(undefined);
          queryClient.invalidateQueries({ queryKey: ["repos"] });

          setTimeout(() => {
            setLoadingProgress(0);
            setLoadingMessage("");
          }, 500);
        } else if (status.status === "failed") {
          setIsLoading(false);
          setLoadingMessage(`Failed: ${status.message}`);
          setTimeout(() => {
            setLoadingProgress(0);
            setLoadingMessage("");
          }, 3000);
        }
      } catch {
        // ignore polling errors
      }
    }, 30000);

    return () => clearInterval(interval);
  }, [isLoading, pendingRepoName, queryClient]);

  const handleAddRepo = async (repoUrl: string) => {
    const name = repoUrl.replace(/\/$/, "").split("/").pop() || "";
    setPendingRepoName(name);
    setIsLoading(true);
    setLoadingProgress(0);
    setLoadingMessage("Starting pipeline...");

    try {
      await ingestRepo(repoUrl);
    } catch (err) {
      setIsLoading(false);
      setLoadingMessage(`Error: ${err instanceof Error ? err.message : "Unknown error"}`);
      setTimeout(() => {
        setLoadingProgress(0);
        setLoadingMessage("");
      }, 3000);
    }
  };

  return (
    <div className="size-full bg-zinc-50 dark:bg-zinc-900">
      <header className="border-b border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-950 flex flex-col">
        <div className="flex items-center px-4 h-12">
          <h1 className="text-base font-semibold text-zinc-900 dark:text-zinc-100">RepoMind</h1>
          <div className="ml-auto flex items-center gap-2">
            <select
              value={repoId}
              onChange={(e) => {
                setRepoId(e.target.value);
                setSelectedFile(undefined);
              }}
              className="text-sm px-3 py-1 bg-white dark:bg-zinc-950 border border-zinc-200 dark:border-zinc-800 rounded text-zinc-700 dark:text-zinc-300 focus:outline-none focus:ring-2 focus:ring-zinc-400 dark:focus:ring-zinc-600"
            >
              {repos.length === 0 && <option value="">No repos indexed</option>}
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
          </div>
        </div>
        {isLoading && (
          <div className="px-4 pb-2 space-y-1">
            <Progress value={Math.max(loadingProgress, 5)} className="h-1" />
            {loadingMessage && (
              <p className="text-xs text-zinc-500">{loadingMessage}</p>
            )}
          </div>
        )}
      </header>

      <div className={isLoading ? "h-[calc(100vh-4rem)]" : "h-[calc(100vh-3rem)]"}>
        <ResizablePanelGroup direction="horizontal">
          <ResizablePanel defaultSize={20} minSize={15} maxSize={30}>
            {isLoading ? (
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

          <ResizablePanel defaultSize={50} minSize={30}>
            {isLoading ? <ChatPanelSkeleton /> : <ChatPanel repoId={repoId} />}
          </ResizablePanel>

          <ResizableHandle withHandle />

          <ResizablePanel defaultSize={30} minSize={20} maxSize={40}>
            {isLoading ? (
              <ContextPanelSkeleton />
            ) : (
              <ContextPanel repoId={repoId} selectedFile={selectedFile} />
            )}
          </ResizablePanel>
        </ResizablePanelGroup>
      </div>

      <AddRepoDialog
        open={isDialogOpen}
        onOpenChange={setIsDialogOpen}
        onSubmit={handleAddRepo}
      />
    </div>
  );
}
