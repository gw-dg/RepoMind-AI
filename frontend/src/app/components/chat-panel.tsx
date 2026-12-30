import { useState, useRef, useEffect } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { Send, FileSearch, GitFork, Loader2 } from "lucide-react";
import { toast } from "sonner";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import rehypeHighlight from "rehype-highlight";
import "highlight.js/styles/github-dark.css";
import { Badge } from "./ui/badge";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "./ui/collapsible";
import { fetchSessionMessages, streamChat } from "../lib/api";

interface ToolCall {
  name: string;
  args?: string;
}

interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  toolCalls?: ToolCall[];
}

function ToolCallBadge({ toolCall }: { toolCall: ToolCall }) {
  const [isOpen, setIsOpen] = useState(false);
  const icon = toolCall.name.includes("search") ? FileSearch : GitFork;
  const Icon = icon;

  return (
    <Collapsible open={isOpen} onOpenChange={setIsOpen}>
      <CollapsibleTrigger asChild>
        <Badge
          variant="outline"
          className="cursor-pointer hover:bg-zinc-100 dark:hover:bg-zinc-800 gap-1.5 font-normal"
        >
          <Icon className="w-3 h-3" />
          {toolCall.name}
        </Badge>
      </CollapsibleTrigger>
      {toolCall.args && (
        <CollapsibleContent className="mt-2">
          <div className="text-xs bg-zinc-50 dark:bg-zinc-900 rounded p-2 border border-zinc-200 dark:border-zinc-800">
            <code className="text-zinc-600 dark:text-zinc-400">{toolCall.args}</code>
          </div>
        </CollapsibleContent>
      )}
    </Collapsible>
  );
}

interface ChatPanelProps {
  repoId: string;
  sessionId: string | null;
  onSessionCreated: (sessionId: string) => void;
  onFileClick?: (path: string) => void;
  knownFiles?: Set<string>;
}

const FILE_PATH_RE = /^[\w\-./]+\.\w{1,10}$/;

function isValidKnownFilePath(text: string, knownFiles?: Set<string>): boolean {
  const trimmed = text.trim().replace(/\\/g, "/");
  if (knownFiles && knownFiles.size > 0) {
    return knownFiles.has(trimmed);
  }
  return FILE_PATH_RE.test(trimmed) && trimmed.includes("/");
}

export function ChatPanel({ repoId, sessionId, onSessionCreated, onFileClick, knownFiles }: ChatPanelProps) {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [isLoadingHistory, setIsLoadingHistory] = useState(false);
  const scrollRef = useRef<HTMLDivElement>(null);
  const botMessageIdRef = useRef<string | null>(null);
  const abortControllerRef = useRef<AbortController | null>(null);
  const justCreatedSessionRef = useRef<string | null>(null);
  const currentSessionId = useRef<string | null>(sessionId);
  const queryClient = useQueryClient();

  useEffect(() => {
    return () => {
      abortControllerRef.current?.abort();
    };
  }, []);

  // Keep ref in sync
  useEffect(() => {
    currentSessionId.current = sessionId;
  }, [sessionId]);

  // Load messages when session changes, cancelling stale in-flight fetches cleanly
  useEffect(() => {
    if (!sessionId || !repoId) {
      setIsLoadingHistory(false);
      setMessages([]);
      return;
    }

    if (justCreatedSessionRef.current === sessionId) {
      justCreatedSessionRef.current = null;
      return;
    }

    let cancelled = false;
    const historyController = new AbortController();
    setIsLoadingHistory(true);

    fetchSessionMessages(repoId, sessionId, historyController.signal)
      .then((data) => {
        if (cancelled) return;
        const loaded: Message[] = data.messages.map((m) => ({
          id: m.id,
          role: m.role as "user" | "assistant",
          content: m.content,
          toolCalls: m.tool_calls?.map((tc) => ({
            name: tc.tool,
            args: tc.args ? JSON.stringify(tc.args) : undefined,
          })),
        }));
        setMessages(loaded);
      })
      .catch((err) => {
        if (cancelled || (err instanceof DOMException && err.name === "AbortError")) {
          return;
        }
        setMessages([]);
      })
      .finally(() => {
        if (!cancelled) {
          setIsLoadingHistory(false);
        }
      });

    return () => {
      cancelled = true;
      historyController.abort();
    };
  }, [sessionId, repoId]);

  // Auto-scroll
  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollIntoView({ behavior: "smooth" });
    }
  }, [messages]);

  const handleSend = async () => {
    if (!input.trim() || !repoId || isLoading) return;

    const question = input.trim();
    setInput("");

    const userMsg: Message = {
      id: Date.now().toString(),
      role: "user",
      content: question,
    };

    const botMsgId = (Date.now() + 1).toString();
    const botMsg: Message = {
      id: botMsgId,
      role: "assistant",
      content: "",
      toolCalls: [],
    };

    setMessages((prev) => [...prev, userMsg, botMsg]);
    setIsLoading(true);
    botMessageIdRef.current = botMsgId;
    abortControllerRef.current?.abort();
    const controller = new AbortController();
    abortControllerRef.current = controller;

    try {
      const toolCalls: ToolCall[] = [];
      let answer = "";

      for await (const parsed of streamChat(repoId, question, currentSessionId.current, controller.signal)) {
        if (parsed.type === "session_created" && parsed.session_id) {
          currentSessionId.current = parsed.session_id;
          justCreatedSessionRef.current = parsed.session_id;
          onSessionCreated(parsed.session_id);
          queryClient.invalidateQueries({ queryKey: ["sessions", repoId] });
        } else if (parsed.type === "tool_call") {
          toolCalls.push({
            name: parsed.tool || "unknown",
            args: parsed.args ? JSON.stringify(parsed.args) : undefined,
          });
          setMessages((prev) =>
            prev.map((msg) =>
              msg.id === botMsgId
                ? { ...msg, toolCalls: [...toolCalls] }
                : msg
            )
          );
        } else if (parsed.type === "answer") {
          answer = parsed.content || "";
          setMessages((prev) =>
            prev.map((msg) =>
              msg.id === botMsgId
                ? { ...msg, content: answer, toolCalls: toolCalls.length > 0 ? [...toolCalls] : undefined }
                : msg
            )
          );
        } else if (parsed.type === "error") {
          if (!answer) {
            setMessages((prev) =>
              prev.map((msg) =>
                msg.id === botMsgId
                  ? { ...msg, content: `Error: ${parsed.content}` }
                  : msg
              )
            );
          }
        }
      }

      if (!answer && toolCalls.length === 0) {
        setMessages((prev) =>
          prev.map((msg) =>
            msg.id === botMsgId
              ? { ...msg, content: "No response received." }
              : msg
          )
        );
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        return;
      }
      const errorMsg = err instanceof Error ? err.message : "Unknown error";
      toast.error(`Chat error: ${errorMsg}`);
      setMessages((prev) =>
        prev.map((msg) =>
          msg.id === botMsgId
            ? { ...msg, content: `Something went wrong. Please try again.` }
            : msg
        )
      );
    } finally {
      setIsLoading(false);
      botMessageIdRef.current = null;
      if (abortControllerRef.current === controller) {
        abortControllerRef.current = null;
      }
    }
  };

  return (
    <div className="h-full flex flex-col bg-white dark:bg-zinc-950">
      <div className="px-6 py-3 border-b border-zinc-200 dark:border-zinc-800">
        <h1 className="font-semibold text-base text-zinc-900 dark:text-zinc-100">Chat</h1>
      </div>

      <div className="flex-1 overflow-auto">
        <div className="px-6 py-4 space-y-6">
          {messages.length === 0 && !isLoadingHistory && (
            <div className="text-sm text-zinc-400 text-center py-12">
              Ask anything about this repo...
            </div>
          )}

          {isLoadingHistory && messages.length === 0 && (
            <div className="flex items-center justify-center gap-2 text-sm text-zinc-400 py-12">
              <Loader2 className="w-4 h-4 animate-spin" />
              <span>Loading session...</span>
            </div>
          )}

          {messages.map((message) => (
            <div key={message.id} className="space-y-2">
              <div className="flex items-baseline gap-2">
                <span className="text-sm font-medium text-zinc-900 dark:text-zinc-100">
                  {message.role === "user" ? "You" : "RepoMind"}
                </span>
              </div>
              {message.content && (
                <div className="text-sm text-zinc-700 dark:text-zinc-300 leading-relaxed prose prose-sm dark:prose-invert prose-pre:bg-zinc-900 prose-pre:border prose-pre:border-zinc-700 prose-code:before:content-none prose-code:after:content-none max-w-none">
                  {message.role === "user" ? (
                    <p>{message.content}</p>
                  ) : (
                    <ReactMarkdown
                      remarkPlugins={[remarkGfm]}
                      rehypePlugins={[rehypeHighlight]}
                      components={{
                        code({ className, children, ...props }) {
                          const isInline = !className;
                          const text = String(children).replace(/\n$/, "");

                          if (isInline && isValidKnownFilePath(text, knownFiles)) {
                            return (
                              <code
                                className="px-1.5 py-0.5 bg-blue-50 dark:bg-blue-950 rounded text-xs font-mono text-blue-600 dark:text-blue-400 cursor-pointer hover:underline hover:bg-blue-100 dark:hover:bg-blue-900 transition-colors"
                                onClick={() => onFileClick?.(text.trim().replace(/\\/g, "/"))}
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
                          return (
                            <code className={className} {...props}>
                              {children}
                            </code>
                          );
                        },
                      }}
                    >
                      {message.content}
                    </ReactMarkdown>
                  )}
                </div>
              )}
              {message.toolCalls && message.toolCalls.length > 0 && (
                <div className="flex flex-wrap gap-2 mt-3">
                  {message.toolCalls.map((toolCall, idx) => (
                    <ToolCallBadge key={idx} toolCall={toolCall} />
                  ))}
                </div>
              )}
            </div>
          ))}

          {isLoading && botMessageIdRef.current && (
            <div className="flex items-center gap-2 text-sm text-zinc-500">
              <Loader2 className="w-4 h-4 animate-spin" />
              <span>Agent working...</span>
            </div>
          )}

          <div ref={scrollRef} />
        </div>
      </div>

      <div className="border-t border-zinc-200 dark:border-zinc-800 p-4">
        <div className="flex gap-2">
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                handleSend();
              }
            }}
            placeholder={repoId ? "Ask about this repo..." : "Select a repo first"}
            disabled={!repoId || isLoading}
            className="flex-1 px-3 py-2 text-sm bg-white dark:bg-zinc-950 border border-zinc-200 dark:border-zinc-800 rounded focus:outline-none focus:ring-2 focus:ring-zinc-400 dark:focus:ring-zinc-600 disabled:opacity-50"
          />
          <button
            onClick={handleSend}
            disabled={!repoId || isLoading || !input.trim()}
            className="px-4 py-2 bg-zinc-900 dark:bg-zinc-100 text-white dark:text-zinc-900 rounded hover:bg-zinc-800 dark:hover:bg-zinc-200 transition-colors disabled:opacity-50"
          >
            <Send className="w-4 h-4" />
          </button>
        </div>
      </div>
    </div>
  );
}
