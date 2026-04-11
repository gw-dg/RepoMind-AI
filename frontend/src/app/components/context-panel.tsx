import { useQuery } from "@tanstack/react-query";
import Editor from "@monaco-editor/react";
import { ArrowRight, ArrowLeft } from "lucide-react";
import { ScrollArea } from "./ui/scroll-area";
import { fetchFile } from "../lib/api";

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
}

export function ContextPanel({ repoId, selectedFile }: ContextPanelProps) {
  const { data: fileData, isLoading } = useQuery({
    queryKey: ["file", repoId, selectedFile],
    queryFn: () => fetchFile(repoId, selectedFile!),
    enabled: !!repoId && !!selectedFile,
  });

  const monacoLang = fileData ? (LANG_MAP[fileData.language] || "plaintext") : "plaintext";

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
                        <div key={dep} className="flex items-center gap-2 text-sm text-zinc-700 dark:text-zinc-300">
                          <ArrowRight className="w-3.5 h-3.5 text-zinc-400" />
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
                        <div key={dep} className="flex items-center gap-2 text-sm text-zinc-700 dark:text-zinc-300">
                          <ArrowLeft className="w-3.5 h-3.5 text-zinc-400" />
                          <span>{dep}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {fileData.dependencies.length === 0 && fileData.dependents.length === 0 && (
                  <div className="text-sm text-zinc-500">No dependencies found</div>
                )}
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
