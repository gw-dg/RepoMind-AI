import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { ChevronRight, ChevronDown, Folder, FileText, Package } from "lucide-react";
import { FileIcon } from "./file-icon";
import { cn } from "./ui/utils";
import { fetchTreeList, fetchGraph, type TreeNode as ApiTreeNode } from "../lib/api";

interface TreeNodeProps {
  node: ApiTreeNode;
  level: number;
  onSelect: (path: string) => void;
  selectedPath?: string;
}

function TreeNode({ node, level, onSelect, selectedPath }: TreeNodeProps) {
  const [isExpanded, setIsExpanded] = useState(level < 1);
  const isSelected = selectedPath === node.path;

  return (
    <div>
      <div
        className={cn(
          "flex items-center gap-1.5 px-2 py-1 text-sm cursor-pointer hover:bg-zinc-100 dark:hover:bg-zinc-800",
          isSelected && "bg-zinc-100 dark:bg-zinc-800"
        )}
        style={{ paddingLeft: `${level * 12 + 8}px` }}
        onClick={() => {
          if (node.type === "directory") {
            setIsExpanded(!isExpanded);
          } else {
            onSelect(node.path);
          }
        }}
      >
        {node.type === "directory" && (
          <div className="w-4 h-4 flex items-center justify-center">
            {isExpanded ? (
              <ChevronDown className="w-3.5 h-3.5 text-zinc-500" />
            ) : (
              <ChevronRight className="w-3.5 h-3.5 text-zinc-500" />
            )}
          </div>
        )}
        {node.type === "directory" ? (
          <Folder className="w-4 h-4 text-zinc-500" />
        ) : (
          <FileIcon fileName={node.name} />
        )}
        <span className={cn(
          "text-zinc-700 dark:text-zinc-300",
          node.type === "directory" && "font-medium"
        )}>
          {node.name}
        </span>
      </div>
      {node.type === "directory" && isExpanded && node.children && (
        <div>
          {node.children.map((child) => (
            <TreeNode
              key={child.path}
              node={child}
              level={level + 1}
              onSelect={onSelect}
              selectedPath={selectedPath}
            />
          ))}
        </div>
      )}
    </div>
  );
}

interface FileExplorerProps {
  repoId: string;
  onFileSelect: (path: string) => void;
  selectedPath?: string;
}

export function FileExplorer({ repoId, onFileSelect, selectedPath }: FileExplorerProps) {
  const { data: treeData, isLoading: treeLoading } = useQuery({
    queryKey: ["treelist", repoId],
    queryFn: () => fetchTreeList(repoId),
    enabled: !!repoId,
  });

  const { data: graphData } = useQuery({
    queryKey: ["graph", repoId],
    queryFn: () => fetchGraph(repoId),
    enabled: !!repoId,
  });

  const tree = treeData?.tree || [];
  const fileCount = graphData?.nodes || 0;

  return (
    <div className="h-full flex flex-col bg-white dark:bg-zinc-950 border-r border-zinc-200 dark:border-zinc-800">
      <div className="px-4 py-3 border-b border-zinc-200 dark:border-zinc-800">
        <h2 className="font-semibold text-sm text-zinc-900 dark:text-zinc-100">Files</h2>
      </div>

      <div className="flex-1 overflow-auto">
        <div className="py-2">
          {treeLoading && (
            <div className="px-4 py-2 text-sm text-zinc-500">Loading...</div>
          )}
          {!treeLoading && tree.length === 0 && (
            <div className="px-4 py-2 text-sm text-zinc-500">No files found</div>
          )}
          {tree.map((node) => (
            <TreeNode
              key={node.path}
              node={node}
              level={0}
              onSelect={onFileSelect}
              selectedPath={selectedPath}
            />
          ))}
        </div>
      </div>

      <div className="border-t border-zinc-200 dark:border-zinc-800 p-4 space-y-3">
        <div className="text-xs font-semibold text-zinc-600 dark:text-zinc-400 mb-2">
          Repo Info
        </div>
        <div className="space-y-2">
          <div className="flex items-center gap-2 text-xs text-zinc-700 dark:text-zinc-300">
            <FileText className="w-3.5 h-3.5 text-zinc-500" />
            <span>{fileCount} files</span>
          </div>
          <div className="flex items-center gap-2 text-xs text-zinc-700 dark:text-zinc-300">
            <Package className="w-3.5 h-3.5 text-zinc-500" />
            <span>{repoId || "No repo selected"}</span>
          </div>
        </div>
      </div>
    </div>
  );
}
