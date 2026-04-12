import { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Command, CommandDialog, CommandEmpty, CommandGroup, CommandInput, CommandItem, CommandList, CommandSeparator } from "./ui/command";
import { FileCode, MessageSquare, Package, Search } from "lucide-react";
import { fetchRepos, fetchTreeList, fetchSessions, type TreeNode, type Repo, type SessionItem } from "../lib/api";

interface CommandPaletteProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  currentRepoId: string;
  onFileSelect: (path: string) => void;
  onRepoSelect: (repoId: string) => void;
  onSessionSelect: (repoId: string, sessionId: string) => void;
}

function flattenTree(nodes: TreeNode[], prefix = ""): { name: string; path: string }[] {
  const result: { name: string; path: string }[] = [];
  for (const node of nodes) {
    if (node.type === "file") {
      result.push({ name: node.name, path: node.path });
    }
    if (node.type === "directory" && node.children) {
      result.push(...flattenTree(node.children, node.path + "/"));
    }
  }
  return result;
}

export function CommandPalette({
  open,
  onOpenChange,
  currentRepoId,
  onFileSelect,
  onRepoSelect,
  onSessionSelect,
}: CommandPaletteProps) {
  const { data: reposData } = useQuery({
    queryKey: ["repos"],
    queryFn: fetchRepos,
    enabled: open,
  });

  const { data: treeData } = useQuery({
    queryKey: ["treelist", currentRepoId],
    queryFn: () => fetchTreeList(currentRepoId),
    enabled: open && !!currentRepoId,
  });

  const { data: sessionsData } = useQuery({
    queryKey: ["sessions", currentRepoId],
    queryFn: () => fetchSessions(currentRepoId),
    enabled: open && !!currentRepoId,
  });

  const repos = reposData?.repos || [];
  const files = treeData?.tree ? flattenTree(treeData.tree) : [];
  const sessions = sessionsData?.sessions || [];

  return (
    <CommandDialog open={open} onOpenChange={onOpenChange} filter={(value, search) => {
      // Fuzzy match: check if all search chars appear in order in the value
      const v = value.toLowerCase();
      const s = search.toLowerCase();

      // Exact substring match scores highest
      if (v.includes(s)) return 1;

      // Check if all words in search appear somewhere in value
      const words = s.split(/\s+/);
      if (words.every(w => v.includes(w))) return 0.8;

      // Fuzzy: all chars appear in order
      let vi = 0;
      for (const ch of s) {
        vi = v.indexOf(ch, vi);
        if (vi === -1) return 0;
        vi++;
      }
      return 0.5;
    }}>
      <CommandInput placeholder="Search files, sessions, repos..." />
      <CommandList>
        <CommandEmpty>No results found.</CommandEmpty>

        {files.length > 0 && (
          <CommandGroup heading="Files">
            {files.map((file) => (
              <CommandItem
                key={file.path}
                value={`${file.name} ${file.path} ${file.path.replace(/\//g, " ")}`}
                onSelect={() => {
                  onFileSelect(file.path);
                  onOpenChange(false);
                }}
              >
                <FileCode className="mr-2 h-4 w-4 text-zinc-500 shrink-0" />
                <div className="flex flex-col min-w-0">
                  <span className="text-sm font-medium truncate">{file.name}</span>
                  <span className="text-xs text-zinc-400 truncate">{file.path}</span>
                </div>
              </CommandItem>
            ))}
          </CommandGroup>
        )}

        {sessions.length > 0 && (
          <>
            <CommandSeparator />
            <CommandGroup heading="Sessions">
              {sessions.map((session) => (
                <CommandItem
                  key={session.id}
                  value={`${session.name} ${currentRepoId}`}
                  onSelect={() => {
                    onSessionSelect(currentRepoId, session.id);
                    onOpenChange(false);
                  }}
                >
                  <MessageSquare className="mr-2 h-4 w-4 text-zinc-500 shrink-0" />
                  <span className="text-sm">{session.name}</span>
                </CommandItem>
              ))}
            </CommandGroup>
          </>
        )}

        {repos.length > 1 && (
          <>
            <CommandSeparator />
            <CommandGroup heading="Repositories">
              {repos.map((repo) => (
                <CommandItem
                  key={repo.repo_id}
                  value={`${repo.repo_id} repository`}
                  onSelect={() => {
                    onRepoSelect(repo.repo_id);
                    onOpenChange(false);
                  }}
                >
                  <Package className="mr-2 h-4 w-4 text-zinc-500 shrink-0" />
                  <span className="text-sm">{repo.repo_id}</span>
                  <span className="ml-auto text-xs text-zinc-400">{repo.chunks} chunks</span>
                </CommandItem>
              ))}
            </CommandGroup>
          </>
        )}
      </CommandList>
    </CommandDialog>
  );
}

export function SearchTrigger({ onClick }: { onClick: () => void }) {
  return (
    <button
      onClick={onClick}
      className="flex items-center gap-2 px-3 py-1.5 text-sm text-zinc-500 bg-zinc-100 dark:bg-zinc-800 border border-zinc-200 dark:border-zinc-700 rounded-md hover:bg-zinc-200 dark:hover:bg-zinc-700 transition-colors min-w-[200px]"
    >
      <Search className="h-3.5 w-3.5" />
      <span>Search...</span>
      <kbd className="ml-auto text-xs bg-zinc-200 dark:bg-zinc-700 px-1.5 py-0.5 rounded">⌘K</kbd>
    </button>
  );
}
