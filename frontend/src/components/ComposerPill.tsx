import { ArrowUp, ChevronDown, Plus, ShieldAlert, SlidersHorizontal, X } from "lucide-react";
import * as React from "react";

import { cn } from "@/lib/utils";
import type { BudgetLevel, ConfigName, SimulateFallback } from "@/types/api";

interface ComposerPillProps {
  value: string;
  onChange: (value: string) => void;
  onSubmit: () => void;
  loading: boolean;
  inputError: string;
  config: ConfigName;
  onConfigChange: (value: ConfigName) => void;
  budget: BudgetLevel;
  onBudgetChange: (value: BudgetLevel) => void;
  simulateFallback: SimulateFallback;
  onSimulateFallbackChange: (value: SimulateFallback) => void;
  textareaRef: React.RefObject<HTMLTextAreaElement | null>;
  centered?: boolean;
}

const MODE_LABELS: Record<ConfigName, { short: string; full: string }> = {
  b4: { short: "B4", full: "B4 Adaptive" },
  b5: { short: "B5", full: "B5 LoRA" },
  b6: { short: "B6", full: "B6 Agent" },
};

const BUDGET_LABELS: Record<BudgetLevel, string> = {
  low: "Rendah (3)",
  mid: "Sedang (5)",
  high: "Tinggi (8)",
};

const FALLBACK_LABELS: Record<SimulateFallback, string> = {
  none: "Normal",
  tool_budget: "Fallback: Budget Tool B6",
  verifier_abstain: "Fallback: Verifier 0 Klaim",
  llm_timeout: "Fallback: LLM Timeout",
};

export function ComposerPill({
  value,
  onChange,
  onSubmit,
  loading,
  inputError,
  config,
  onConfigChange,
  budget,
  onBudgetChange,
  simulateFallback,
  onSimulateFallbackChange,
  textareaRef,
  centered = false,
}: ComposerPillProps) {
  const [plusOpen, setPlusOpen] = React.useState(false);
  const [modeOpen, setModeOpen] = React.useState(false);
  const plusRef = React.useRef<HTMLDivElement | null>(null);
  const modeRef = React.useRef<HTMLDivElement | null>(null);

  React.useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    const nextHeight = Math.min(160, Math.max(24, el.scrollHeight));
    el.style.height = `${nextHeight}px`;
    el.style.overflowY = el.scrollHeight > 160 ? "auto" : "hidden";
  }, [value, textareaRef]);

  React.useEffect(() => {
    if (!plusOpen && !modeOpen) return;
    const onPointerDown = (e: MouseEvent) => {
      if (plusRef.current && !plusRef.current.contains(e.target as Node)) {
        setPlusOpen(false);
      }
      if (modeRef.current && !modeRef.current.contains(e.target as Node)) {
        setModeOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setPlusOpen(false);
        setModeOpen(false);
      }
    };
    document.addEventListener("mousedown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [plusOpen, modeOpen]);

  const handleKeyDown = (event: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      if (!loading) {
        onSubmit();
      }
    }
  };

  const canSend = value.trim().length > 0 && !loading;
  const hasActiveOverrides = budget !== "mid" || simulateFallback !== "none";

  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        onSubmit();
      }}
      className="w-full space-y-2"
    >
      {/* Active non-default pills (keeps default ChatGPT bar spotless) */}
      {hasActiveOverrides && (
        <div className="flex flex-wrap items-center gap-1.5 px-2">
          {budget !== "mid" && (
            <span className="inline-flex items-center gap-1 rounded-full border border-[var(--citation-border)] bg-[var(--citation-bg)] px-2.5 py-0.5 text-[11px] font-medium text-[var(--citation-gold)]">
              <SlidersHorizontal className="h-3 w-3" aria-hidden="true" />
              <span>Top-k: {BUDGET_LABELS[budget]}</span>
              <button
                type="button"
                aria-label="Reset Top-k ke Sedang (5)"
                onClick={() => onBudgetChange("mid")}
                className="ml-0.5 cursor-pointer hover:opacity-75"
              >
                <X className="h-3 w-3" aria-hidden="true" />
              </button>
            </span>
          )}
          {simulateFallback !== "none" && (
            <span className="inline-flex items-center gap-1 rounded-full border border-[var(--status-warn-border)] bg-[var(--status-warn-bg)] px-2.5 py-0.5 text-[11px] font-medium text-[var(--status-warn-fg)]">
              <ShieldAlert className="h-3 w-3" aria-hidden="true" />
              <span>{FALLBACK_LABELS[simulateFallback]}</span>
              <button
                type="button"
                aria-label="Matikan simulasi fallback"
                onClick={() => onSimulateFallbackChange("none")}
                className="ml-0.5 cursor-pointer hover:opacity-75"
              >
                <X className="h-3 w-3" aria-hidden="true" />
              </button>
            </span>
          )}
        </div>
      )}

      {/* Iconic single-row ChatGPT Rounded Pill Input (DOM order == visual focus order) */}
      <div className="composer-shadow relative flex items-end gap-2 rounded-[28px] border border-[var(--border-strong)] bg-[var(--surface-card)] px-3 py-2 transition-colors focus-within:border-[var(--brand-navy)]/70">
        {/* Left '+' Settings & Fallback Simulation Menu */}
        <div ref={plusRef} className="relative shrink-0">
          <button
            type="button"
            aria-label="Pengaturan Top-k dan simulasi fallback"
            aria-expanded={plusOpen}
            aria-haspopup="menu"
            onClick={() => {
              setPlusOpen((v) => !v);
              setModeOpen(false);
            }}
            className={cn(
              "inline-flex h-8 w-8 cursor-pointer items-center justify-center rounded-full text-[var(--ink-secondary)] transition-colors hover:bg-[var(--surface-subtle)] hover:text-[var(--ink-primary)]",
              plusOpen && "bg-[var(--surface-subtle)] text-[var(--ink-primary)]"
            )}
          >
            <Plus className="h-4.5 w-4.5" aria-hidden="true" />
          </button>

          {plusOpen && (
            <div
              role="menu"
              aria-label="Pengaturan retrieval dan uji fallback"
              className={cn(
                "enterprise-elevated absolute left-0 z-40 w-72 rounded-2xl border border-[var(--border-subtle)] bg-[var(--surface-card)] p-3 space-y-3",
                centered ? "top-full mt-2" : "bottom-full mb-2"
              )}
            >
              <div className="space-y-1.5">
                <p className="text-[11px] font-semibold uppercase tracking-wide text-[var(--ink-muted)]">
                  Anggaran Passage (Top-k)
                </p>
                <div className="grid grid-cols-3 gap-1">
                  {(["low", "mid", "high"] as BudgetLevel[]).map((lvl) => (
                    <button
                      key={lvl}
                      type="button"
                      aria-pressed={budget === lvl}
                      onClick={() => onBudgetChange(lvl)}
                      className={cn(
                        "cursor-pointer rounded-lg border px-2 py-1.5 text-xs font-medium transition-colors min-h-8",
                        budget === lvl
                          ? "border-[var(--brand-navy)] bg-[var(--citation-bg)] text-[var(--brand-navy)]"
                          : "border-[var(--border-subtle)] text-[var(--ink-secondary)] hover:bg-[var(--surface-subtle)]"
                      )}
                    >
                      {BUDGET_LABELS[lvl]}
                    </button>
                  ))}
                </div>
              </div>

              <div className="space-y-1 border-t border-[var(--border-subtle)] pt-2.5">
                <p className="text-[11px] font-semibold uppercase tracking-wide text-[var(--ink-muted)]">
                  Simulasi 3 Jalur Fallback (Demo)
                </p>
                {(["none", "tool_budget", "verifier_abstain", "llm_timeout"] as SimulateFallback[]).map(
                  (fb) => (
                    <button
                      key={fb}
                      type="button"
                      role="menuitemradio"
                      aria-checked={simulateFallback === fb}
                      onClick={() => {
                        onSimulateFallbackChange(fb);
                        if (fb === "tool_budget") {
                          onConfigChange("b6");
                        }
                        setPlusOpen(false);
                      }}
                      className={cn(
                        "flex w-full cursor-pointer items-center justify-between rounded-lg px-2.5 py-1.5 text-left text-xs transition-colors min-h-8",
                        simulateFallback === fb
                          ? fb === "none"
                            ? "bg-[var(--surface-subtle)] font-semibold text-[var(--ink-primary)]"
                            : "bg-[var(--status-warn-bg)] font-semibold text-[var(--status-warn-fg)]"
                          : "text-[var(--ink-secondary)] hover:bg-[var(--surface-subtle)] hover:text-[var(--ink-primary)]"
                      )}
                    >
                      <span>{FALLBACK_LABELS[fb]}</span>
                      {simulateFallback === fb && (
                        <span className="font-code text-[10px]">aktif</span>
                      )}
                    </button>
                  )
                )}
              </div>
            </div>
          )}
        </div>

        {/* Center Auto-Growing Input */}
        <div className="min-w-0 flex-1 py-1">
          <label htmlFor="siram-query-input" className="sr-only">
            Tanyakan isi RPS mata kuliah UNS
          </label>
          <textarea
            ref={textareaRef}
            id="siram-query-input"
            rows={1}
            value={value}
            onChange={(e) => onChange(e.target.value)}
            onKeyDown={handleKeyDown}
            aria-invalid={inputError ? "true" : undefined}
            aria-describedby={inputError ? "siram-query-error" : undefined}
            placeholder="Tanyakan SIRAM..."
            className="block w-full resize-none overflow-y-hidden bg-transparent text-[15px] leading-6 text-[var(--ink-primary)] placeholder:text-[var(--ink-muted)] focus:outline-none"
          />
        </div>

        {/* Right: Mode Selector (like ChatGPT's "Instant") + Circular Blue Send Button */}
        <div className="flex shrink-0 items-center gap-1">
          <div ref={modeRef} className="relative">
            <button
              type="button"
              aria-expanded={modeOpen}
              aria-haspopup="menu"
              onClick={() => {
                setModeOpen((v) => !v);
                setPlusOpen(false);
              }}
              className="inline-flex h-8 cursor-pointer items-center gap-1 rounded-full px-2 text-xs font-medium text-[var(--ink-secondary)] transition-colors hover:bg-[var(--surface-subtle)] hover:text-[var(--ink-primary)] sm:px-2.5"
            >
              <span className="sm:hidden">{MODE_LABELS[config].short}</span>
              <span className="hidden sm:inline">{MODE_LABELS[config].full}</span>
              <ChevronDown className="h-3 w-3 opacity-70" aria-hidden="true" />
            </button>

            {modeOpen && (
              <div
                role="menu"
                aria-label="Pilih mode generasi"
                className={cn(
                  "enterprise-elevated absolute right-0 z-40 w-44 rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-card)] p-1",
                  centered ? "top-full mt-2" : "bottom-full mb-2"
                )}
              >
                {(["b4", "b5", "b6"] as ConfigName[]).map((key) => (
                  <button
                    key={key}
                    type="button"
                    role="menuitemradio"
                    aria-checked={config === key}
                    onClick={() => {
                      onConfigChange(key);
                      setModeOpen(false);
                    }}
                    className={cn(
                      "flex w-full cursor-pointer items-center justify-between rounded-lg px-2.5 py-1.5 text-xs transition-colors min-h-8",
                      config === key
                        ? "bg-[var(--citation-bg)] font-semibold text-[var(--brand-navy)]"
                        : "text-[var(--ink-secondary)] hover:bg-[var(--surface-subtle)] hover:text-[var(--ink-primary)]"
                    )}
                  >
                    <span>{MODE_LABELS[key].full}</span>
                    {config === key && <span className="font-code text-[10px]">●</span>}
                  </button>
                ))}
              </div>
            )}
          </div>

          <button
            type="submit"
            disabled={!canSend}
            aria-label={loading ? "Sedang memproses" : "Kirim pertanyaan"}
            className={cn(
              "inline-flex h-8 w-8 items-center justify-center rounded-full text-white transition-colors",
              canSend
                ? "cursor-pointer bg-[var(--brand-navy)] hover:bg-[var(--brand-navy-hover)]"
                : "cursor-not-allowed bg-[var(--brand-soft)]"
            )}
          >
            <ArrowUp className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>
      </div>

      {inputError && (
        <p
          id="siram-query-error"
          role="alert"
          className="px-4 text-xs text-[var(--status-err-fg)]"
        >
          {inputError}
        </p>
      )}
    </form>
  );
}
