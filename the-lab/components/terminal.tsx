"use client";

import { useEffect, useRef, useCallback } from "react";
import { Trash2, X } from "lucide-react";
import type { OperationalLogEntry } from "@/components/app-state";

interface TerminalProps {
  entries: OperationalLogEntry[];
  isVisible: boolean;
  onClose: () => void;
  onClear?: () => void;
}

const COLORS = {
  INFO: "#88ccff",
  SUCCESS: "#00ff88",
  WARN: "#ffcc44",
  ERROR: "#ff4466",
} as const;

export default function Terminal({ entries, isVisible, onClose, onClear }: TerminalProps) {
  const scrollRef = useRef<HTMLDivElement>(null);
  const userScrolledUpRef = useRef(false);
  const closeButtonRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!isVisible) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [isVisible, onClose]);

  useEffect(() => {
    if (!isVisible || userScrolledUpRef.current) return;
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: "auto" });
  }, [isVisible, entries.length]);

  const handleScroll = useCallback(() => {
    const el = scrollRef.current;
    if (!el) return;
    userScrolledUpRef.current = el.scrollHeight - el.scrollTop - el.clientHeight > 30;
  }, []);

  if (!isVisible) return null;

  return (
    <aside
      role="region"
      aria-label="Client activity log"
      className="fixed bottom-0 left-0 right-0 z-40 flex h-[260px] flex-col border-t-2 border-[#111] bg-[#111] shadow-[0_-4px_0px_0px_rgba(17,17,17,1)]"
    >
      {/* Header */}
      <div className="flex shrink-0 items-center justify-between border-b border-[#333] px-4 py-2.5">
        <div className="flex items-center gap-3">
          <div className="flex gap-[5px]" aria-hidden="true">
            <span className="h-[10px] w-[10px] rounded-full bg-[#ff5f57]" />
            <span className="h-[10px] w-[10px] rounded-full bg-[#ffbd2e]" />
            <span className="h-[10px] w-[10px] rounded-full bg-[#28c840]" />
          </div>
          <span className="font-mono text-[11px] text-[#ccc]">
            activity.log ({entries.length})
          </span>
        </div>
        <div className="flex items-center gap-2">
          {onClear && entries.length > 0 && (
            <button
              type="button"
              onClick={onClear}
              className="inline-flex cursor-pointer items-center gap-1 border border-[#444] px-2 py-1 font-mono text-[10px] uppercase tracking-wider text-[#ccc] transition-colors hover:border-[#888] hover:text-white"
            >
              <Trash2 className="size-3" />
              Clear
            </button>
          )}
          <button
            ref={closeButtonRef}
            type="button"
            onClick={onClose}
            className="flex size-7 cursor-pointer items-center justify-center text-[#ccc] transition-colors hover:text-white"
            aria-label="Close activity terminal"
          >
            <X size={14} />
          </button>
        </div>
      </div>

      {/* Log area */}
      <div
        ref={scrollRef}
        onScroll={handleScroll}
        role="log"
        aria-live="polite"
        aria-relevant="additions"
        className="flex-1 overflow-y-auto p-4 font-mono text-[12px] leading-[1.7]"
      >
        {entries.length === 0 ? (
          <p className="text-[#999]">
            No client events recorded yet. API capability checks, uploads, cancellations, and errors
            appear here (raw JDs, resumes, and API keys are never logged).
          </p>
        ) : (
          entries.map((entry) => (
            <div key={entry.id} className="break-words" style={{ color: COLORS[entry.level] }}>
              <span className="text-[#888]">{entry.timestamp}</span>{" "}
              <span className="font-semibold">[{entry.level}]</span>{" "}
              <span>{entry.message}</span>
            </div>
          ))
        )}
      </div>
    </aside>
  );
}
