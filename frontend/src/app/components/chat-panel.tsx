import { useState, useRef, useEffect } from "react";
import { Send, FileSearch, GitFork, Loader2 } from "lucide-react";
import { ScrollArea } from "./ui/scroll-area";
import { Badge } from "./ui/badge";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "./ui/collapsible";

const BASE_URL = "http://localhost:8000/api/v1";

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
}

export function ChatPanel({ repoId }: ChatPanelProps) {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const scrollRef = useRef<HTMLDivElement>(null);
  const botMessageIdRef = useRef<string | null>(null);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollIntoView({ behavior: "smooth" });
    }
  }, [messages]);

  const handleSend = async () => {
    if (!input.trim() || !repoId || isLoading) return;

    const question = input.trim();
    setInput("");

    // Add user message
    const userMsg: Message = {
      id: Date.now().toString(),
      role: "user",
      content: question,
    };

    // Create empty bot message that will be updated in place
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

    try {
      const response = await fetch(`${BASE_URL}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ repo_id: repoId, question }),
      });

      if (!response.ok || !response.body) {
        throw new Error("Chat request failed");
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      const toolCalls: ToolCall[] = [];
      let answer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        const chunk = decoder.decode(value, { stream: true });
        console.log("Raw SSE chunk:", JSON.stringify(chunk));
        buffer += chunk;

        // Split on double newline (SSE event boundary)
        const events = buffer.split("\n\n");
        buffer = events.pop() || "";
        console.log("Events found:", events.length, "Buffer remaining:", JSON.stringify(buffer));

        for (const eventBlock of events) {
          if (!eventBlock.trim()) continue;

          // Extract data line from the event block
          let data = "";
          for (const line of eventBlock.split("\n")) {
            if (line.startsWith("data: ")) {
              data = line.substring(6).trim();
            }
          }

          if (!data) continue;

          try {
            let parsed = JSON.parse(data);
            if (typeof parsed === "string") parsed = JSON.parse(parsed);
            console.log("Parsed SSE event:", parsed, "typeof:", typeof parsed, "type field:", parsed.type);

            if (parsed.type === "tool_call") {
              toolCalls.push({
                name: parsed.tool || "unknown",
                args: parsed.args ? JSON.stringify(parsed.args) : undefined,
              });

              // Update bot message with tool calls
              setMessages((prev) =>
                prev.map((msg) =>
                  msg.id === botMsgId
                    ? { ...msg, content: "Thinking...", toolCalls: [...toolCalls] }
                    : msg
                )
              );
            } else if (parsed.type === "answer") {
              answer = parsed.content || "";

              // Update bot message with final answer
              setMessages((prev) =>
                prev.map((msg) =>
                  msg.id === botMsgId
                    ? { ...msg, content: answer, toolCalls: toolCalls.length > 0 ? [...toolCalls] : undefined }
                    : msg
                )
              );
            } else if (parsed.type === "error") {
              // Only show error if we don't already have an answer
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
          } catch {
            console.error("Failed to parse SSE data:", data);
          }
        }
      }

      // If no answer was received, show error
      console.log("After loop - answer:", answer ? answer.substring(0, 50) : "EMPTY", "toolCalls:", toolCalls.length);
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
      const errorMsg = err instanceof Error ? err.message : "Unknown error";
      setMessages((prev) =>
        prev.map((msg) =>
          msg.id === botMsgId
            ? { ...msg, content: `Error: ${errorMsg}` }
            : msg
        )
      );
    } finally {
      setIsLoading(false);
      botMessageIdRef.current = null;
    }
  };

  return (
    <div className="h-full flex flex-col bg-white dark:bg-zinc-950">
      <div className="px-6 py-3 border-b border-zinc-200 dark:border-zinc-800">
        <h1 className="font-semibold text-base text-zinc-900 dark:text-zinc-100">Chat</h1>
      </div>

      <div className="flex-1 overflow-auto">
        <div className="px-6 py-4 space-y-6">
          {messages.length === 0 && (
            <div className="text-sm text-zinc-400 text-center py-12">
              Ask anything about this repo...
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
                <div className="text-sm text-zinc-700 dark:text-zinc-300 leading-relaxed whitespace-pre-wrap">
                  {message.content}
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
