import { Skeleton } from "./ui/skeleton";

export function FileExplorerSkeleton() {
  return (
    <div className="h-full flex flex-col bg-white dark:bg-zinc-950 border-r border-zinc-200 dark:border-zinc-800">
      <div className="px-4 py-3 border-b border-zinc-200 dark:border-zinc-800">
        <Skeleton className="h-4 w-12" />
      </div>

      <div className="flex-1 overflow-auto">
        <div className="py-2 px-2 space-y-2">
          {Array.from({ length: 8 }).map((_, i) => (
            <Skeleton key={i} className="h-6 w-full" style={{ width: `${60 + Math.random() * 30}%` }} />
          ))}
        </div>
      </div>

      <div className="border-t border-zinc-200 dark:border-zinc-800 p-4 space-y-3">
        <Skeleton className="h-4 w-16" />
        <div className="space-y-1">
          <Skeleton className="h-3 w-20" />
          <Skeleton className="h-3 w-20" />
        </div>
      </div>
    </div>
  );
}

export function ChatPanelSkeleton() {
  return (
    <div className="h-full flex flex-col bg-white dark:bg-zinc-950">
      <div className="px-6 py-3 border-b border-zinc-200 dark:border-zinc-800">
        <Skeleton className="h-4 w-12" />
      </div>

      <div className="flex-1 overflow-auto">
        <div className="px-6 py-4 space-y-6">
          {Array.from({ length: 3 }).map((_, i) => (
            <div key={i} className="space-y-2">
              <Skeleton className="h-4 w-16" />
              <Skeleton className="h-16 w-full" />
              <div className="flex gap-2">
                <Skeleton className="h-6 w-24" />
                <Skeleton className="h-6 w-32" />
              </div>
            </div>
          ))}
        </div>
      </div>

      <div className="border-t border-zinc-200 dark:border-zinc-800 p-4">
        <Skeleton className="h-10 w-full" />
      </div>
    </div>
  );
}

export function ContextPanelSkeleton() {
  return (
    <div className="h-full flex flex-col bg-white dark:bg-zinc-950 border-l border-zinc-200 dark:border-zinc-800">
      <div className="px-4 py-3 border-b border-zinc-200 dark:border-zinc-800">
        <Skeleton className="h-4 w-16" />
      </div>

      <div className="flex-1 overflow-auto">
        <div className="p-4 space-y-4">
          <div>
            <Skeleton className="h-3 w-32 mb-2" />
            <Skeleton className="h-4 w-40" />
            <Skeleton className="h-3 w-16 mt-1" />
          </div>

          <Skeleton className="h-[400px] w-full rounded" />

          <div className="space-y-3 pt-2">
            <div>
              <Skeleton className="h-3 w-24 mb-2" />
              <div className="space-y-1.5">
                <Skeleton className="h-4 w-32" />
                <Skeleton className="h-4 w-28" />
                <Skeleton className="h-4 w-24" />
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
