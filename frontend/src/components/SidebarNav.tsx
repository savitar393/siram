import {
  Activity,
  BookOpen,
  CalendarClock,
  ChevronDown,
  ExternalLink,
  GitCompareArrows,
  HelpCircle,
  LayoutGrid,
  MessageSquare,
  Moon,
  PanelLeftClose,
  Search,
  ShieldCheck,
  SquarePen,
  Sun,
  UserRound,
  X,
} from "lucide-react";
import * as React from "react";

import { cn } from "@/lib/utils";
import type { ConfigName, HealthResponse, SampleQueryItem, TraceSummaryItem } from "@/types/api";

export type UserRole = "user" | "admin";

interface SidebarNavProps {
  role: UserRole;
  onRoleChange: (next: UserRole) => void;
  onOpenOverview: () => void;
  config: ConfigName;
  onConfigChange: (value: ConfigName) => void;
  health: HealthResponse | null;
  healthError: string;
  examples: SampleQueryItem[];
  recentTraces: TraceSummaryItem[];
  activeTraceId: string | null;
  theme: "light" | "dark";
  onToggleTheme: () => void;
  onNewChat: () => void;
  onSelectExample: (example: SampleQueryItem) => void;
  onSelectTrace: (traceId: string) => void;
  onOpenStatus: () => void;
  onCollapse: () => void;
}

const CONFIG_LABELS: Record<ConfigName, { title: string; subtitle: string }> = {
  b4: { title: "B4 · Adaptive + NLI", subtitle: "Parameter beku 5.3 (section_aware)" },
  b5: { title: "B5 · LoRA Adapter", subtitle: "Slot preview fine-tuned v4" },
  b6: { title: "B6 · Guarded Agent", subtitle: "4 tool read-only & budget guard" },
};

function sliceIcon(slice: string) {
  switch (slice) {
    case "multi_hop":
      return <GitCompareArrows className="h-3.5 w-3.5 shrink-0 text-[#2563eb]" aria-hidden="true" />;
    case "temporal_conflict":
      return <CalendarClock className="h-3.5 w-3.5 shrink-0 text-[#0284c7]" aria-hidden="true" />;
    case "unanswerable":
      return <HelpCircle className="h-3.5 w-3.5 shrink-0 text-[var(--ink-muted)]" aria-hidden="true" />;
    default:
      return <BookOpen className="h-3.5 w-3.5 shrink-0 text-[#047857]" aria-hidden="true" />;
  }
}

export function SidebarNav({
  role,
  onRoleChange,
  onOpenOverview,
  config,
  onConfigChange,
  health,
  healthError,
  examples,
  recentTraces,
  activeTraceId,
  theme,
  onToggleTheme,
  onNewChat,
  onSelectExample,
  onSelectTrace,
  onOpenStatus,
  onCollapse,
}: SidebarNavProps) {
  const isAdmin = role === "admin";
  const [modelMenuOpen, setModelMenuOpen] = React.useState(false);
  const [searchOpen, setSearchOpen] = React.useState(false);
  const [searchTerm, setSearchTerm] = React.useState("");
  const menuRef = React.useRef<HTMLDivElement | null>(null);

  React.useEffect(() => {
    if (!modelMenuOpen) return;
    const onPointerDown = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setModelMenuOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setModelMenuOpen(false);
    };
    document.addEventListener("mousedown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [modelMenuOpen]);

  const queryNorm = searchTerm.trim().toLowerCase();
  const filteredExamples = queryNorm
    ? examples.filter(
        (ex) =>
          ex.query.toLowerCase().includes(queryNorm) || ex.label.toLowerCase().includes(queryNorm)
      )
    : examples;
  const filteredTraces = queryNorm
    ? recentTraces.filter(
        (tr) =>
          tr.query.toLowerCase().includes(queryNorm) ||
          (isAdmin && tr.trace_id.toLowerCase().includes(queryNorm))
      )
    : recentTraces;

  const healthDotColor = healthError
    ? "bg-red-500"
    : !health
      ? "bg-slate-400"
      : health.status === "ok"
        ? "bg-emerald-500"
        : "bg-amber-500";

  return (
    <div className="flex h-full w-full flex-col bg-[var(--surface-sidebar)] text-[var(--ink-primary)] select-none">
      {/* Top Row: Brand (+ Model Switcher only for Admin) + Search + Collapse */}
      <div className="flex items-center justify-between gap-1 px-2.5 py-2.5">
        {isAdmin ? (
          <div ref={menuRef} className="relative">
            <button
              type="button"
              aria-expanded={modelMenuOpen}
              aria-haspopup="menu"
              onClick={() => setModelMenuOpen((v) => !v)}
              className="inline-flex cursor-pointer items-center gap-2 rounded-lg px-2 py-1.5 text-sm font-semibold text-[var(--ink-primary)] transition-colors hover:bg-[var(--surface-subtle)] min-h-9"
            >
              <img
                src="/brand/siram_app_icon.png"
                alt=""
                aria-hidden="true"
                className="h-6 w-6 rounded-md object-contain"
              />
              <span className="font-editorial font-bold tracking-tight">SIRAM</span>
              <span className="rounded-md border border-[var(--citation-border)] bg-[var(--citation-bg)] px-1.5 py-0.5 text-[10px] font-semibold text-[var(--citation-gold)]">
                Admin
              </span>
              <ChevronDown className="h-3.5 w-3.5 text-[var(--ink-muted)]" aria-hidden="true" />
            </button>

            {modelMenuOpen && (
              <div
                role="menu"
                aria-label="Pilih konfigurasi pipeline SIRAM"
                className="enterprise-elevated absolute left-0 top-full z-40 mt-1 w-64 rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-card)] p-1.5"
              >
                {(Object.keys(CONFIG_LABELS) as ConfigName[]).map((key) => {
                  const active = config === key;
                  return (
                    <button
                      key={key}
                      type="button"
                      role="menuitemradio"
                      aria-checked={active}
                      onClick={() => {
                        onConfigChange(key);
                        setModelMenuOpen(false);
                      }}
                      className={cn(
                        "flex w-full cursor-pointer flex-col rounded-lg px-2.5 py-2 text-left transition-colors",
                        active
                          ? "bg-[var(--citation-bg)] text-[var(--ink-primary)]"
                          : "hover:bg-[var(--surface-subtle)]"
                      )}
                    >
                      <span className="flex items-center justify-between text-xs font-semibold">
                        <span>{CONFIG_LABELS[key].title}</span>
                        {active && (
                          <span className="font-code text-[10px] text-[var(--brand-navy)]">aktif</span>
                        )}
                      </span>
                      <span className="mt-0.5 text-[11px] text-[var(--ink-muted)]">
                        {CONFIG_LABELS[key].subtitle}
                      </span>
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        ) : (
          <button
            type="button"
            onClick={onNewChat}
            className="inline-flex cursor-pointer items-center gap-2 rounded-lg px-2 py-1.5 text-sm font-semibold text-[var(--ink-primary)] transition-colors hover:bg-[var(--surface-subtle)] min-h-9"
          >
            <img
              src="/brand/siram_app_icon.png"
              alt=""
              aria-hidden="true"
              className="h-6 w-6 rounded-md object-contain"
            />
            <span className="font-editorial font-bold tracking-tight">SIRAM</span>
          </button>
        )}

        <div className="flex items-center gap-0.5">
          <button
            type="button"
            onClick={() => {
              setSearchOpen((v) => !v);
              if (searchOpen) setSearchTerm("");
            }}
            aria-label={isAdmin ? "Cari contoh dan riwayat trace" : "Cari riwayat percakapan"}
            aria-pressed={searchOpen}
            className="inline-flex h-8 w-8 cursor-pointer items-center justify-center rounded-lg text-[var(--ink-secondary)] transition-colors hover:bg-[var(--surface-subtle)] hover:text-[var(--ink-primary)]"
          >
            <Search className="h-4 w-4" aria-hidden="true" />
          </button>
          <button
            type="button"
            onClick={onCollapse}
            aria-label="Tutup bilah samping"
            className="inline-flex h-8 w-8 cursor-pointer items-center justify-center rounded-lg text-[var(--ink-secondary)] transition-colors hover:bg-[var(--surface-subtle)] hover:text-[var(--ink-primary)]"
          >
            <PanelLeftClose className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>
      </div>

      {/* Inline Search Filter */}
      {searchOpen && (
        <div className="px-2.5 pb-2">
          <div className="flex items-center gap-1.5 rounded-lg border border-[var(--border-strong)] bg-[var(--surface-card)] px-2.5 py-1.5">
            <Search className="h-3.5 w-3.5 text-[var(--ink-muted)]" aria-hidden="true" />
            <label htmlFor="sidebar-search" className="sr-only">
              {isAdmin ? "Filter contoh dan trace" : "Cari riwayat percakapan"}
            </label>
            <input
              id="sidebar-search"
              type="text"
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              placeholder={isAdmin ? "Cari contoh atau trace..." : "Cari percakapan..."}
              className="w-full bg-transparent text-xs text-[var(--ink-primary)] placeholder:text-[var(--ink-muted)] focus:outline-none"
              autoFocus
            />
            {searchTerm && (
              <button
                type="button"
                onClick={() => setSearchTerm("")}
                aria-label="Hapus pencarian"
                className="cursor-pointer text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
              >
                <X className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
            )}
          </div>
        </div>
      )}

      {/* Primary Action: New Chat */}
      <div className="px-2.5 pb-1.5">
        <button
          type="button"
          onClick={onNewChat}
          className={cn(
            "flex w-full cursor-pointer items-center gap-2.5 rounded-lg px-2.5 py-2 text-[13px] font-medium transition-colors min-h-9",
            !activeTraceId
              ? "bg-[var(--surface-subtle)] text-[var(--ink-primary)]"
              : "text-[var(--ink-primary)] hover:bg-[var(--surface-subtle)]"
          )}
        >
          <SquarePen className="h-4 w-4 shrink-0 text-[var(--brand-navy)]" aria-hidden="true" />
          <span>{isAdmin ? "Sesi evaluasi baru" : "Percakapan baru"}</span>
        </button>
      </div>

      {/* Scrollable Sidebar Body */}
      <div className="scroll-pane flex-1 space-y-5 px-2.5 py-2">
        {/* Admin-Only Operational Shortcuts */}
        {isAdmin && (
          <nav aria-label="Operasional Admin SIRAM" className="space-y-0.5">
            <p className="px-2.5 pb-1 text-[11px] font-medium text-[var(--ink-muted)]">
              Operasional
            </p>
            <button
              type="button"
              onClick={onOpenStatus}
              className="flex w-full cursor-pointer items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-[13px] text-[var(--ink-secondary)] transition-colors hover:bg-[var(--surface-subtle)] hover:text-[var(--ink-primary)] min-h-8"
            >
              <span className="inline-flex items-center gap-2.5">
                <Activity className="h-4 w-4 shrink-0" aria-hidden="true" />
                <span>Status Layanan</span>
              </span>
              <span className="inline-flex items-center gap-1.5 text-[11px] text-[var(--ink-muted)]">
                <span className={cn("h-2 w-2 rounded-full", healthDotColor)} aria-hidden="true" />
                <span>{healthError ? "Offline" : health?.status === "ok" ? "Sehat" : "..."}</span>
              </span>
            </button>

            <a
              href="/docs"
              target="_blank"
              rel="noreferrer"
              className="flex w-full items-center gap-2.5 rounded-lg px-2.5 py-1.5 text-[13px] text-[var(--ink-secondary)] transition-colors hover:bg-[var(--surface-subtle)] hover:text-[var(--ink-primary)] min-h-8"
            >
              <ExternalLink className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span>Swagger API /docs</span>
            </a>

            <button
              type="button"
              onClick={onOpenOverview}
              className="flex w-full cursor-pointer items-center gap-2.5 rounded-lg px-2.5 py-1.5 text-[13px] text-[var(--ink-secondary)] transition-colors hover:bg-[var(--surface-subtle)] hover:text-[var(--ink-primary)] min-h-8"
            >
              <LayoutGrid className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span>Halaman Ikhtisar</span>
            </button>
          </nav>
        )}

        {/* Admin-Only Pinned Benchmark RPS Examples */}
        {isAdmin && filteredExamples.length > 0 && (
          <div className="space-y-1">
            <p className="px-2.5 text-[11px] font-medium text-[var(--ink-muted)]">
              Contoh Benchmark RPS
            </p>
            <ul className="space-y-0.5">
              {filteredExamples.map((ex) => (
                <li key={ex.query_id}>
                  <button
                    type="button"
                    onClick={() => onSelectExample(ex)}
                    className="flex w-full cursor-pointer items-center gap-2 rounded-lg px-2.5 py-1.5 text-left text-[13px] text-[var(--ink-primary)] transition-colors hover:bg-[var(--surface-subtle)] min-h-8"
                  >
                    {sliceIcon(ex.slice)}
                    <span className="truncate">
                      {ex.label}: {ex.query}
                    </span>
                  </button>
                </li>
              ))}
            </ul>
          </div>
        )}

        {/* Conversation / Trace History */}
        <div className="space-y-1">
          <p className="px-2.5 text-[11px] font-medium text-[var(--ink-muted)]">
            {isAdmin ? "Riwayat Trace" : "Riwayat Percakapan"}
          </p>
          {filteredTraces.length === 0 ? (
            <p className="px-2.5 py-1 text-xs text-[var(--ink-muted)]">
              {queryNorm ? "Tidak ada hasil cocok." : "Belum ada percakapan tersimpan."}
            </p>
          ) : (
            <ul className="space-y-0.5">
              {filteredTraces.slice(0, 14).map((tr) => {
                const isSelected = tr.trace_id === activeTraceId;
                return (
                  <li key={tr.trace_id}>
                    <button
                      type="button"
                      onClick={() => onSelectTrace(tr.trace_id)}
                      className={cn(
                        "flex w-full cursor-pointer items-center gap-2 rounded-lg px-2.5 py-1.5 text-left text-[13px] transition-colors min-h-8",
                        isSelected
                          ? "bg-[var(--surface-subtle)] font-medium text-[var(--ink-primary)]"
                          : "text-[var(--ink-secondary)] hover:bg-[var(--surface-subtle)] hover:text-[var(--ink-primary)]"
                      )}
                    >
                      <MessageSquare
                        className="h-3.5 w-3.5 shrink-0 text-[var(--ink-muted)]"
                        aria-hidden="true"
                      />
                      <span className="truncate">{tr.query}</span>
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      </div>

      {/* Bottom Footer: Clean Role Switcher + Theme Toggle */}
      <div className="space-y-2 border-t border-[var(--border-subtle)] px-2.5 py-2.5">
        <div className="flex items-center justify-between gap-1.5">
          <button
            type="button"
            onClick={() => onRoleChange(isAdmin ? "user" : "admin")}
            className="inline-flex min-w-0 flex-1 cursor-pointer items-center gap-2 rounded-lg px-2 py-1.5 text-left text-xs font-medium text-[var(--ink-secondary)] transition-colors hover:bg-[var(--surface-subtle)] hover:text-[var(--ink-primary)] min-h-8"
          >
            {isAdmin ? (
              <>
                <UserRound className="h-3.5 w-3.5 shrink-0 text-[var(--brand-navy)]" aria-hidden="true" />
                <span className="truncate">Tampilan Pengguna</span>
              </>
            ) : (
              <>
                <ShieldCheck className="h-3.5 w-3.5 shrink-0 text-[var(--brand-navy)]" aria-hidden="true" />
                <span className="truncate">Konsol Admin</span>
              </>
            )}
          </button>

          {!isAdmin && (
            <button
              type="button"
              onClick={onOpenOverview}
              title="Buka halaman ikhtisar SIRAM"
              aria-label="Buka halaman ikhtisar SIRAM"
              className="inline-flex h-8 w-8 shrink-0 cursor-pointer items-center justify-center rounded-lg text-[var(--ink-secondary)] transition-colors hover:bg-[var(--surface-subtle)] hover:text-[var(--ink-primary)]"
            >
              <LayoutGrid className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          )}

          <button
            type="button"
            onClick={onToggleTheme}
            aria-label={theme === "dark" ? "Ubah ke tema terang" : "Ubah ke tema gelap"}
            className="inline-flex h-8 w-8 shrink-0 cursor-pointer items-center justify-center rounded-lg text-[var(--ink-secondary)] transition-colors hover:bg-[var(--surface-subtle)] hover:text-[var(--ink-primary)]"
          >
            {theme === "dark" ? (
              <Sun className="h-4 w-4" aria-hidden="true" />
            ) : (
              <Moon className="h-4 w-4" aria-hidden="true" />
            )}
          </button>
        </div>

        {isAdmin && (
          <div className="flex items-center justify-between px-2 text-[10px] text-[var(--ink-muted)]">
            <span className="truncate">
              {health?.corpus_docs
                ? `${health.corpus_docs.toLocaleString("id-ID")} RPS UNS v1.1`
                : "6.291 RPS UNS v1.1"}
            </span>
            <span className="font-code uppercase">
              {health?.serving_mode === "live" ? "Live" : "Replay · 0 PII"}
            </span>
          </div>
        )}
      </div>
    </div>
  );
}
