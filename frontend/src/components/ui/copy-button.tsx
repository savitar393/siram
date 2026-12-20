import { Check, Copy, X } from "lucide-react";
import * as React from "react";

import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

let lastCopyAnnouncement = "";

interface CopyButtonProps {
  text: string;
  label: string;
  compact?: boolean;
  className?: string;
}

export function CopyButton({ text, label, compact = false, className }: CopyButtonProps) {
  const [state, setState] = React.useState<"idle" | "copied" | "failed">("idle");
  const [statusMessage, setStatusMessage] = React.useState("");
  const timerRef = React.useRef<number | null>(null);

  React.useEffect(() => {
    return () => {
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
      }
    };
  }, []);

  const announce = (msg: string) => {
    const next = msg === lastCopyAnnouncement ? `${msg}\u00A0` : msg;
    lastCopyAnnouncement = next;
    setStatusMessage("");
    window.requestAnimationFrame(() => setStatusMessage(next));
  };

  const handleCopy = async () => {
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
    }
    try {
      await navigator.clipboard.writeText(text);
      setState("copied");
      announce("Tersalin");
    } catch {
      setState("failed");
      announce("Gagal menyalin");
    }
    timerRef.current = window.setTimeout(() => {
      setState("idle");
      setStatusMessage("");
    }, 2000);
  };

  return (
    <span className={cn("inline-flex items-center gap-1.5", className)}>
      <Button
        variant="ghost"
        size="sm"
        onClick={handleCopy}
        aria-label={compact ? label : undefined}
        className="h-7 px-2 text-xs"
      >
        {state === "copied" ? (
          <Check className="h-3.5 w-3.5 text-[var(--status-ok-fg)]" aria-hidden="true" />
        ) : state === "failed" ? (
          <X className="h-3.5 w-3.5 text-[var(--status-err-fg)]" aria-hidden="true" />
        ) : (
          <Copy className="h-3.5 w-3.5" aria-hidden="true" />
        )}
        {!compact && <span>{state === "copied" ? "Tersalin" : label}</span>}
      </Button>
      <span
        role="status"
        className={cn(
          "text-xs text-[var(--ink-muted)] transition-opacity duration-150",
          statusMessage ? "opacity-100" : "opacity-0 pointer-events-none select-none"
        )}
      >
        {statusMessage}
      </span>
    </span>
  );
}
