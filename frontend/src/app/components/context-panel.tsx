import { useQuery } from "@tanstack/react-query";
import Editor from "@monaco-editor/react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import rehypeHighlight from "rehype-highlight";
import { ArrowRight, ArrowLeft, Sparkles, Loader2 } from "lucide-react";
import { fetchFile, fetchFileSummary } from "../lib/api";
import { Skeleton } from "./ui/skeleton";

// Map language names to Monaco language IDs
const LANG_MAP: Record<string, string> = {
  python: "python",
  javascript: "javascript",
  typescript: "typescript",
  java: "java",
  go: "go",
  rust: "rust",
  c: "c",
  cpp: "cpp",
  csharp: "csharp",
  ruby: "ruby",
  php: "php",
  kotlin: "kotlin",
  swift: "swift",
  bash: "shell",
  sql: "sql",
  css: "css",
  html: "html",
  json: "json",
  yaml: "yaml",
  markdown: "markdown",
  text: "plaintext",
};

interface ContextPanelProps {
  repoId: string;
  selectedFile?: string;
  onFileClick?: (path: string) => void;
  knownFiles?: Set<string>;
}

export function ContextPanel({ repoId, selectedFile, onFileClick, knownFiles }: ContextPanelProps) {
  const { data: fileData, isLoading } = useQuery({
    queryKey: ["file", repoId, selectedFile],
    queryFn: () => fetchFile(repoId, selectedFile!),
    enabled: !!repoId && !!selectedFile,
  });

  const { data: summaryData, isLoading: summaryLoading } = useQuery({
    queryKey: ["fileSummary", repoId, selectedFile],
    queryFn: () => fetchFileSummary(repoId, selectedFile!),
    enabled: !!repoId && !!selectedFile,
    staleTime: Infinity, // cached forever — backend stores in Qdrant
    retry: 1,
  });

  const monacoLang = fileData ? (LANG_MAP[fileData.language] || "plaintext") : "plaintext";

  const FILE_PATH_RE = /^[\w\-./]+\.\w{1,10}$/;
  const isFilePath = (text: string) => {
    const trimmed = text.trim().replace(/\\/g, "/");
    if (knownFiles && knownFiles.size > 0) {
      return knownFiles.has(trimmed);
    }
    return FILE_PATH_RE.test(trimmed) && trimmed.includes("/");
  };

  const markdownComponents = {
    code({ className, children, ...props }: any) {
      const isInline = !className;
      const text = String(children).replace(/\n$/, "");

      if (isInline && isFilePath(text)) {
        return (
          <code
            className="px-1.5 py-0.5 bg-blue-50 dark:bg-blue-950 rounded text-xs font-mono text-blue-600 dark:text-blue-400 cursor-pointer hover:underline hover:bg-blue-100 dark:hover:bg-blue-900 transition-colors"
            onClick={() => onFileClick?.(text)}
            title={`Open ${text}`}
            {...props}
          >
            {children}
          </code>
        );
      }

      if (isInline) {
        return (
          <code className="px-1.5 py-0.5 bg-zinc-100 dark:bg-zinc-800 rounded text-xs font-mono text-pink-600 dark:text-pink-400" {...props}>
            {children}
          </code>
        );
      }
      return <code className={className} {...props}>{children}</code>;
    },
  };

  return (
    <div className="h-full flex flex-col bg-white dark:bg-zinc-950 border-l border-zinc-200 dark:border-zinc-800">
      <div className="px-4 py-3 border-b border-zinc-200 dark:border-zinc-800">
        <h2 className="font-semibold text-sm text-zinc-900 dark:text-zinc-100">Context</h2>
      </div>

      <div className="flex-1 overflow-auto">
        <div className="p-4 space-y-4">
          {!selectedFile && (
            <div className="text-sm text-zinc-500">Click a file to view it</div>
          )}

          {selectedFile && isLoading && (
            <div className="text-sm text-zinc-500">Loading...</div>
          )}

          {fileData && (
            <>
              <div>
                <div className="text-xs text-zinc-500 dark:text-zinc-500 mb-2">Currently viewing</div>
                <div className="text-sm font-medium text-zinc-900 dark:text-zinc-100">
                  {fileData.file_path}
                </div>
                <div className="text-xs text-zinc-500 dark:text-zinc-500 mt-1">
                  {fileData.language} | {fileData.lines} lines
                </div>
              </div>

              <div className="rounded overflow-hidden border border-zinc-200 dark:border-zinc-800">
                <Editor
                  height="400px"
                  language={monacoLang}
                  value={fileData.content}
                  theme="vs-dark"
                  options={{
                    readOnly: true,
                    minimap: { enabled: false },
                    fontSize: 13,
                    lineNumbers: "on",
                    scrollBeyondLastLine: false,
                    automaticLayout: true,
                  }}
                />
              </div>

              <div className="space-y-3 pt-2">
                {fileData.dependencies.length > 0 && (
                  <div>
                    <div className="text-xs text-zinc-500 dark:text-zinc-500 mb-2">Dependencies</div>
                    <div className="space-y-1.5">
                      {fileData.dependencies.map((dep) => (
                        <div
                          key={dep}
                          className="flex items-center gap-2 text-sm text-blue-600 dark:text-blue-400 hover:underline cursor-pointer"
                          onClick={() => onFileClick?.(dep)}
                        >
                          <ArrowRight className="w-3.5 h-3.5 text-blue-400" />
                          <span>{dep}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {fileData.dependents.length > 0 && (
                  <div>
                    <div className="text-xs text-zinc-500 dark:text-zinc-500 mb-2">Imported by</div>
                    <div className="space-y-1.5">
                      {fileData.dependents.map((dep) => (
                        <div
                          key={dep}
                          className="flex items-center gap-2 text-sm text-blue-600 dark:text-blue-400 hover:underline cursor-pointer"
                          onClick={() => onFileClick?.(dep)}
                        >
                          <ArrowLeft className="w-3.5 h-3.5 text-blue-400" />
                          <span>{dep}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {fileData.dependencies.length === 0 && fileData.dependents.length === 0 && (
                  <div className="text-sm text-zinc-500">No dependencies found</div>
                )}

                {/* File Summary */}
                <div className="pt-2 border-t border-zinc-200 dark:border-zinc-800">
                  <div className="flex items-center gap-1.5 text-xs text-zinc-500 dark:text-zinc-500 mb-2">
                    <Sparkles className="w-3.5 h-3.5" />
                    <span>AI Summary</span>
                  </div>

                  {summaryLoading && (
                    <div className="space-y-2">
                      <div className="flex items-center gap-2 text-xs text-zinc-400">
                        <Loader2 className="w-3 h-3 animate-spin" />
                        <span>Generating summary...</span>
                      </div>
                      <Skeleton className="h-4 w-full" />
                      <Skeleton className="h-4 w-4/5" />
                      <Skeleton className="h-4 w-3/5" />
                    </div>
                  )}

                  {summaryData && !summaryLoading && (
                    <div className="text-sm text-zinc-700 dark:text-zinc-300 prose prose-sm dark:prose-invert prose-pre:bg-zinc-900 prose-pre:border prose-pre:border-zinc-700 prose-code:before:content-none prose-code:after:content-none max-w-none">
                      <ReactMarkdown remarkPlugins={[remarkGfm]} rehypePlugins={[rehypeHighlight]} components={markdownComponents}>
                        {summaryData.summary}
                      </ReactMarkdown>
                    </div>
                  )}

                  {!summaryData && !summaryLoading && (
                    <div className="text-xs text-zinc-400">Summary not available</div>
                  )}
                </div>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
