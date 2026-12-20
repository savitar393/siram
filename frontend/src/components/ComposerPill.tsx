import {
  ArrowUp,
  ChevronDown,
  Cpu,
  Database,
  Plus,
  ShieldAlert,
  SlidersHorizontal,
  Snowflake,
  Sparkles,
  Wind,
  X,
} from "lucide-react";
import * as React from "react";

import type { UserRole } from "@/components/SidebarNav";
import {
  WinterFrostCorners,
  WinterSnowCanopy,
  WinterSnowCap,
} from "@/components/WinterSnowLayer";
import { cn } from "@/lib/utils";
import type { BudgetLevel, ConfigName, SimulateFallback } from "@/types/api";

interface ComposerPillProps {
  role: UserRole;
  theme: "light" | "dark";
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
  showSnow?: boolean;
  showSnowToggle?: boolean;
  onToggleSnow?: () => void;
}

const ADMIN_MODE_LABELS: Record<ConfigName, { short: string; full: string; desc: string }> = {
  b4: {
    short: "B4",
    full: "B4 Adaptive (Utama)",
    desc: "Pemenang ablasi dev: section_aware + hybrid_rerank + NLI tau=0,50",
  },
  b6: {
    short: "B6",
    full: "B6 Agent (v1 A5.1)",
    desc: "Induk B4 + 4 alat read-only inti, resolusi temporal & guard RT04",
  },
  b5: {
    short: "B5",
    full: "B5 LoRA (Eksperimental)",
    desc: "Adapter LoRA c0 pembanding (pada dev over-abstain vs B4)",
  },
};

const USER_MODEL_LABELS: Record<
  ConfigName,
  { name: string; tag: string; desc: string }
> = {
  b4: {
    name: "SIRAM Frost",
    tag: "Rekomendasi",
    desc: "Model utama hasil ablasi dengan sitasi verbatim & verifikasi NLI",
  },
  b6: {
    name: "SIRAM Aurora",
    tag: "Agen 4 Alat",
    desc: "Penelusuran bertahap, cek versi efektif RPS & guard keamanan",
  },
  b5: {
    name: "SIRAM Glacier",
    tag: "Eksperimental",
    desc: "Varian adapter LoRA khusus pembanding evaluasi akademik",
  },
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

function ModelIcon({ config }: { config: ConfigName }) {
  if (config === "b4") {
    return <Snowflake className="h-3.5 w-3.5 text-[var(--brand-sky)]" aria-hidden="true" />;
  }
  if (config === "b5") {
    return <Wind className="h-3.5 w-3.5 text-[#60a5fa]" aria-hidden="true" />;
  }
  return <Sparkles className="h-3.5 w-3.5 text-[#38bdf8]" aria-hidden="true" />;
}

export function ComposerPill({
  role,
  theme,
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
  showSnow = true,
  showSnowToggle = false,
  onToggleSnow,
}: ComposerPillProps) {
  const isAdmin = role === "admin";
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
  const hasActiveOverrides = isAdmin && (budget !== "mid" || simulateFallback !== "none");

  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        onSubmit();
      }}
      className="w-full"
    >
      {/* Animated Canvas Winter Snow Canopy + Hide/Show Toggle */}
      {showSnowToggle && onToggleSnow && (
        <WinterSnowCanopy visible={showSnow} onToggle={onToggleSnow} theme={theme} />
      )}

      {/* Active Admin Override Chips */}
      {hasActiveOverrides && (
        <div className="mb-2 flex flex-wrap items-center gap-1.5 px-2">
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

      {/* Frosted Winter Composer Dock — ZERO harsh blue focus ring on click */}
      <div className="composer-shadow relative rounded-[22px] border border-[var(--border-strong)] bg-[var(--surface-dock)] p-1.5">
        {showSnow && <WinterSnowCap />}

        {/* Sleek top metadata bar strictly for Admin Console */}
        {isAdmin && (
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 px-3 pb-1.5 pt-1 text-[11.5px] text-[var(--ink-muted)]">
            <span className="inline-flex items-center gap-1.5">
              <Database className="h-3.5 w-3.5 opacity-80" aria-hidden="true" />
              <span>Korpus RPS UNS v1.1</span>
            </span>
            <span className="inline-flex items-center gap-1.5">
              <Cpu className="h-3.5 w-3.5 opacity-80" aria-hidden="true" />
              <span>Top-k: {BUDGET_LABELS[budget]}</span>
            </span>
          </div>
        )}

        {/* Inner Frosted Glass Input Box with Photorealistic Organic Windowpane Frost */}
        <div className="relative rounded-[16px] border border-[var(--border-frost)] bg-[var(--surface-composer-inner)] px-3.5 pb-2.5 pt-3">
          {showSnow && <WinterFrostCorners theme={theme} />}

          {/* Auto-growing Textarea (zero focus outline on click) */}
          <div className="relative z-10">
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
              placeholder={
                isAdmin
                  ? "Uji kueri evaluasi RPS UNS..."
                  : "Tanyakan mata kuliah, SKS, CPL, atau kurikulum RPS UNS..."
              }
              className="block w-full resize-none overflow-y-hidden bg-transparent text-[15px] leading-6 text-[var(--ink-primary)] placeholder:text-[var(--ink-muted)] focus:outline-none focus-visible:outline-none"
            />
          </div>

          {/* Bottom Controls Row inside Frosted Card */}
          <div className="relative z-10 mt-2.5 flex items-center justify-between gap-2">
            <div className="flex items-center gap-1">
              {/* Admin-only '+' Top-k & 3 Fallback Simulation Menu */}
              {isAdmin && (
                <div ref={plusRef} className="relative">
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
                      "inline-flex h-7 w-7 cursor-pointer items-center justify-center rounded-lg text-[var(--ink-secondary)] transition-colors hover:bg-[var(--surface-subtle)] hover:text-[var(--ink-primary)]",
                      plusOpen && "bg-[var(--surface-subtle)] text-[var(--ink-primary)]"
                    )}
                  >
                    <Plus className="h-4 w-4" aria-hidden="true" />
                  </button>

                  {plusOpen && (
                    <div
                      role="menu"
                      aria-label="Pengaturan retrieval dan uji fallback"
                      className="enterprise-elevated absolute bottom-full left-0 z-40 mb-2 w-72 rounded-2xl border border-[var(--border-subtle)] bg-[var(--surface-card)] p-3 space-y-3"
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
                          Simulasi 3 Jalur Fallback (Evaluasi)
                        </p>
                        {(
                          [
                            "none",
                            "tool_budget",
                            "verifier_abstain",
                            "llm_timeout",
                          ] as SimulateFallback[]
                        ).map((fb) => (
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
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}

              {/* Model Selector: Creative SIRAM Frost/Glacier/Aurora for User, B4/B5/B6 for Admin */}
              <div ref={modeRef} className="relative">
                <button
                  type="button"
                  aria-expanded={modeOpen}
                  aria-haspopup="menu"
                  onClick={() => {
                    setModeOpen((v) => !v);
                    setPlusOpen(false);
                  }}
                  className="inline-flex h-7 cursor-pointer items-center gap-1.5 rounded-lg px-2 text-xs font-medium text-[var(--ink-secondary)] transition-colors hover:bg-[var(--surface-subtle)] hover:text-[var(--ink-primary)]"
                >
                  <ModelIcon config={config} />
                  <span>
                    {isAdmin ? ADMIN_MODE_LABELS[config].full : USER_MODEL_LABELS[config].name}
                  </span>
                  {!isAdmin && (
                    <span className="text-[11px] font-normal text-[var(--ink-muted)]">
                      {USER_MODEL_LABELS[config].tag}
                    </span>
                  )}
                  <ChevronDown className="h-3 w-3 opacity-70" aria-hidden="true" />
                </button>

                {modeOpen && (
                  <div
                    role="menu"
                    aria-label="Pilih model SIRAM"
                    className="enterprise-elevated absolute bottom-full left-0 z-40 mb-2 w-72 rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-card)] p-1.5"
                  >
                    {(["b4", "b6", "b5"] as ConfigName[]).map((key) => {
                      const active = config === key;
                      return (
                        <button
                          key={key}
                          type="button"
                          role="menuitemradio"
                          aria-checked={active}
                          onClick={() => {
                            onConfigChange(key);
                            setModeOpen(false);
                          }}
                          className={cn(
                            "flex w-full cursor-pointer items-start gap-2.5 rounded-lg px-2.5 py-2 text-left transition-colors",
                            active
                              ? "bg-[var(--citation-bg)] text-[var(--ink-primary)]"
                              : "text-[var(--ink-secondary)] hover:bg-[var(--surface-subtle)] hover:text-[var(--ink-primary)]"
                          )}
                        >
                          <span className="mt-0.5 shrink-0">
                            <ModelIcon config={key} />
                          </span>
                          <span className="min-w-0 flex-1">
                            <span className="flex items-center justify-between gap-2 text-xs font-semibold">
                              <span>
                                {isAdmin
                                  ? ADMIN_MODE_LABELS[key].full
                                  : USER_MODEL_LABELS[key].name}
                              </span>
                              <span className="text-[10px] font-medium text-[var(--ink-muted)]">
                                {active
                                  ? "aktif"
                                  : isAdmin
                                    ? ""
                                    : USER_MODEL_LABELS[key].tag}
                              </span>
                            </span>
                            <span className="mt-0.5 block text-[11px] leading-snug text-[var(--ink-muted)]">
                              {isAdmin
                                ? ADMIN_MODE_LABELS[key].desc
                                : USER_MODEL_LABELS[key].desc}
                            </span>
                          </span>
                        </button>
                      );
                    })}
                  </div>
                )}
              </div>
            </div>

            {/* Right: Crisp Circular Send Button */}
            <button
              type="submit"
              disabled={!canSend}
              aria-label={loading ? "Sedang memproses pertanyaan" : "Kirim pertanyaan"}
              className={cn(
                "inline-flex h-8 w-8 items-center justify-center rounded-full transition-colors",
                canSend
                  ? "cursor-pointer bg-[var(--brand-navy)] text-white hover:bg-[var(--brand-navy-hover)]"
                  : "cursor-not-allowed bg-[var(--border-strong)]/80 text-[var(--surface-card)]"
              )}
            >
              <ArrowUp className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>
        </div>
      </div>

      {inputError && (
        <p
          id="siram-query-error"
          role="alert"
          className="mt-2 px-3 text-xs text-[var(--status-err-fg)]"
        >
          {inputError}
        </p>
      )}
    </form>
  );
}
