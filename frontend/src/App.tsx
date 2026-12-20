import {
  Activity,
  AlertCircle,
  BookOpen,
  PanelLeftOpen,
  PanelRightOpen,
  Sparkles,
} from "lucide-react";
import * as React from "react";

import { AnswerCard, citationKey } from "@/components/AnswerCard";
import { ComposerPill } from "@/components/ComposerPill";
import { InspectorPanel, type InspectorTab } from "@/components/InspectorPanel";
import { OverviewPage } from "@/components/OverviewPage";
import { type ActiveView, SidebarNav } from "@/components/SidebarNav";
import { StatusModal } from "@/components/StatusModal";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import {
  fetchExamples,
  fetchHealth,
  fetchRecentTraces,
  fetchTrace,
  submitQuery,
} from "@/lib/api";
import { cn } from "@/lib/utils";
import type {
  BudgetLevel,
  CitationItem,
  ConfigName,
  HealthResponse,
  QueryResponse,
  SampleQueryItem,
  SimulateFallback,
  TraceSummaryItem,
} from "@/types/api";

function getInitialTheme(): "light" | "dark" {
  const saved = window.localStorage.getItem("siram_theme");
  if (saved === "light" || saved === "dark") {
    return saved;
  }
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

export function App() {
  const [activeView, setActiveView] = React.useState<ActiveView>("workspace");
  const [theme, setTheme] = React.useState<"light" | "dark">(getInitialTheme);
  const [sidebarOpen, setSidebarOpen] = React.useState(true);
  const [mobileSidebarOpen, setMobileSidebarOpen] = React.useState(false);
  const [statusModalOpen, setStatusModalOpen] = React.useState(false);

  const [config, setConfig] = React.useState<ConfigName>("b4");
  const [budget, setBudget] = React.useState<BudgetLevel>("mid");
  const [simulateFallback, setSimulateFallback] = React.useState<SimulateFallback>("none");

  const [health, setHealth] = React.useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = React.useState("");
  const [examples, setExamples] = React.useState<SampleQueryItem[]>([]);
  const [recentTraces, setRecentTraces] = React.useState<TraceSummaryItem[]>([]);

  const [messages, setMessages] = React.useState<QueryResponse[]>([]);
  const [input, setInput] = React.useState("");
  const [inputError, setInputError] = React.useState("");
  const [requestError, setRequestError] = React.useState("");
  const [loading, setLoading] = React.useState(false);

  const [activeTraceId, setActiveTraceId] = React.useState<string | null>(null);
  const [inspectorOpen, setInspectorOpen] = React.useState(false);
  const [inspectorTab, setInspectorTab] = React.useState<InspectorTab>("citations");
  const [selectedCitationIndex, setSelectedCitationIndex] = React.useState<number>(0);
  const [mobileInspectorOpen, setMobileInspectorOpen] = React.useState(false);
  const [liveStatus, setLiveStatus] = React.useState("");

  const threadEndRef = React.useRef<HTMLDivElement | null>(null);
  const textareaRef = React.useRef<HTMLTextAreaElement | null>(null);

  React.useEffect(() => {
    document.documentElement.dataset.theme = theme;
    window.localStorage.setItem("siram_theme", theme);
  }, [theme]);

  React.useEffect(() => {
    let active = true;
    fetchHealth()
      .then((data) => {
        if (active) {
          setHealth(data);
          setHealthError("");
        }
      })
      .catch((err: unknown) => {
        if (active) {
          setHealthError(
            err instanceof Error ? err.message : "Backend API SIRAM belum terjangkau di /v1/health."
          );
        }
      });

    fetchExamples()
      .then((rows) => {
        if (active) setExamples(rows);
      })
      .catch(() => {});

    fetchRecentTraces(15)
      .then((rows) => {
        if (active) setRecentTraces(rows);
      })
      .catch(() => {});

    return () => {
      active = false;
    };
  }, []);

  React.useEffect(() => {
    if (activeView === "workspace" && (messages.length > 0 || loading)) {
      threadEndRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
    }
  }, [activeView, messages.length, loading]);

  const activeTrace = React.useMemo(() => {
    if (!activeTraceId) return null;
    return messages.find((m) => m.trace_id === activeTraceId) ?? null;
  }, [messages, activeTraceId]);

  const selectedCitKey =
    activeTrace && selectedCitationIndex >= 0
      ? citationKey(activeTrace.trace_id, selectedCitationIndex)
      : null;

  const runQuery = async (
    rawQuery: string,
    overrideConfig?: ConfigName,
    overrideFallback?: SimulateFallback
  ) => {
    const trimmed = rawQuery.trim();
    if (!trimmed) {
      setInputError("Masukkan pertanyaan mengenai RPS mata kuliah UNS sebelum mengirim.");
      textareaRef.current?.focus();
      return;
    }

    const effectiveConfig = overrideConfig ?? config;
    const effectiveFallback = overrideFallback ?? simulateFallback;

    setActiveView("workspace");
    setMobileSidebarOpen(false);
    setInputError("");
    setRequestError("");
    setLoading(true);
    setLiveStatus("Memproses pertanyaan pada pipeline SIRAM.");

    try {
      const result = await submitQuery({
        query: trimmed,
        config: effectiveConfig,
        budget,
        simulate_fallback: effectiveFallback === "none" ? undefined : effectiveFallback,
      });
      setMessages((prev) => [...prev, result]);
      setActiveTraceId(result.trace_id);
      setSelectedCitationIndex(0);
      setInspectorTab(result.citations.length > 0 ? "citations" : "verification");
      setInput("");
      setLiveStatus(
        result.verdict === "supported"
          ? `Jawaban terverifikasi dengan ${result.citations.length} sitasi.`
          : "Sistem memilih abstain terstruktur."
      );
      fetchRecentTraces(15)
        .then(setRecentTraces)
        .catch(() => {});
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : "Gagal menghubungi layanan SIRAM.";
      setRequestError(msg);
      setLiveStatus("");
    } finally {
      setLoading(false);
    }
  };

  const openInspector = (tab: InspectorTab) => {
    setInspectorTab(tab);
    if (window.innerWidth < 1024) {
      setMobileInspectorOpen(true);
    } else {
      setInspectorOpen(true);
    }
  };

  const handleSelectCitation = (
    response: QueryResponse,
    _citation: CitationItem,
    index: number
  ) => {
    setActiveTraceId(response.trace_id);
    setSelectedCitationIndex(index);
    openInspector("citations");
  };

  const handleInspectTrace = (response: QueryResponse, tab: InspectorTab) => {
    setActiveTraceId(response.trace_id);
    openInspector(tab);
  };

  const handleLoadTraceById = async (traceId: string) => {
    try {
      const loaded = await fetchTrace(traceId);
      setMessages((prev) =>
        prev.some((item) => item.trace_id === loaded.trace_id) ? prev : [...prev, loaded]
      );
      setActiveTraceId(loaded.trace_id);
      setSelectedCitationIndex(0);
      setActiveView("workspace");
      setMobileSidebarOpen(false);
      openInspector("trace");
    } catch (err: unknown) {
      setRequestError(err instanceof Error ? err.message : "Gagal memuat trace.");
    }
  };

  const handleNewChat = () => {
    setMessages([]);
    setActiveTraceId(null);
    setSelectedCitationIndex(0);
    setInspectorOpen(false);
    setRequestError("");
    setInputError("");
    setSimulateFallback("none");
    setActiveView("workspace");
    setMobileSidebarOpen(false);
    window.requestAnimationFrame(() => textareaRef.current?.focus());
  };

  const handleSelectExample = (ex: SampleQueryItem) => {
    setConfig(ex.recommended_config);
    void runQuery(ex.query, ex.recommended_config);
  };

  const featuredExample = examples[0] ?? null;
  const isEmptyWorkspace = activeView === "workspace" && messages.length === 0 && !loading;
  const healthDot = healthError
    ? "bg-red-500"
    : !health
      ? "bg-slate-400"
      : health.status === "ok"
        ? "bg-emerald-500"
        : "bg-amber-500";

  const sidebarProps = {
    activeView,
    onViewChange: (view: ActiveView) => {
      setActiveView(view);
      setMobileSidebarOpen(false);
    },
    config,
    onConfigChange: (next: ConfigName) => {
      setConfig(next);
      if (next !== "b6" && simulateFallback === "tool_budget") {
        setSimulateFallback("none");
      }
    },
    health,
    healthError,
    examples,
    recentTraces,
    activeTraceId,
    theme,
    onToggleTheme: () => setTheme((t) => (t === "dark" ? "light" : "dark")),
    onNewChat: handleNewChat,
    onSelectExample: handleSelectExample,
    onSelectTrace: (tid: string) => void handleLoadTraceById(tid),
    onOpenStatus: () => {
      setStatusModalOpen(true);
      setMobileSidebarOpen(false);
    },
  };

  return (
    <div className="flex h-dvh w-full overflow-hidden bg-[var(--surface-canvas)] text-[var(--ink-primary)]">
      <a href="#main-content" className="skip-link">
        Langsung ke konten utama
      </a>

      <div aria-live="polite" className="sr-only">
        {liveStatus}
      </div>

      {/* Desktop Left Sidebar (260px, ChatGPT style) */}
      {sidebarOpen && (
        <aside
          aria-label="Navigasi dan riwayat SIRAM"
          className="hidden h-full w-[260px] shrink-0 border-r border-[var(--border-subtle)] md:block"
        >
          <SidebarNav {...sidebarProps} onCollapse={() => setSidebarOpen(false)} />
        </aside>
      )}

      {/* Center Content Column + Optional Right Sources Panel */}
      <div className="flex min-w-0 flex-1 overflow-hidden">
        <div className="flex min-w-0 flex-1 flex-col overflow-hidden">
          {/* Minimal Transparent Top Bar (ChatGPT style) */}
          <header className="flex h-12 shrink-0 items-center justify-between gap-2 px-3 sm:px-4">
            <div className="flex items-center gap-1.5 min-w-0">
              {/* Mobile Sidebar Trigger */}
              <button
                type="button"
                onClick={() => setMobileSidebarOpen(true)}
                aria-label="Buka bilah samping navigasi"
                className="inline-flex h-9 w-9 cursor-pointer items-center justify-center rounded-lg text-[var(--ink-secondary)] transition-colors hover:bg-[var(--surface-subtle)] hover:text-[var(--ink-primary)] md:hidden"
              >
                <PanelLeftOpen className="h-4.5 w-4.5" aria-hidden="true" />
              </button>

              {/* Desktop Collapsed Sidebar Trigger */}
              {!sidebarOpen && (
                <button
                  type="button"
                  onClick={() => setSidebarOpen(true)}
                  aria-label="Buka bilah samping navigasi"
                  className="hidden h-9 w-9 cursor-pointer items-center justify-center rounded-lg text-[var(--ink-secondary)] transition-colors hover:bg-[var(--surface-subtle)] hover:text-[var(--ink-primary)] md:inline-flex"
                >
                  <PanelLeftOpen className="h-4.5 w-4.5" aria-hidden="true" />
                </button>
              )}

              {/* Compact Brand shown only when sidebar is collapsed or on mobile */}
              <button
                type="button"
                onClick={() => setActiveView("workspace")}
                className={cn(
                  "cursor-pointer items-center gap-2 rounded-lg px-2 py-1 text-sm font-bold text-[var(--ink-primary)] transition-colors hover:bg-[var(--surface-subtle)]",
                  sidebarOpen ? "inline-flex md:hidden" : "inline-flex"
                )}
              >
                <img
                  src="/brand/siram_app_icon.svg"
                  alt=""
                  aria-hidden="true"
                  className="h-6 w-6 rounded-md shadow-2xs"
                />
                <span className="font-editorial tracking-tight">SIRAM</span>
              </button>
            </div>

            {/* Quiet Top-Right Utility Icons */}
            <div className="flex items-center gap-1.5">
              {activeView === "workspace" && activeTrace && (!inspectorOpen || window.innerWidth < 1024) && (
                <button
                  type="button"
                  onClick={() => openInspector(inspectorTab)}
                  className="inline-flex h-8 cursor-pointer items-center gap-1.5 rounded-full border border-[var(--border-subtle)] bg-[var(--surface-card)] px-3 text-xs font-medium text-[var(--ink-secondary)] transition-colors hover:bg-[var(--surface-subtle)] hover:text-[var(--ink-primary)]"
                >
                  <PanelRightOpen className="h-3.5 w-3.5 text-[var(--brand-navy)]" aria-hidden="true" />
                  <span>Sumber &amp; Trace</span>
                </button>
              )}

              <button
                type="button"
                onClick={() => setStatusModalOpen(true)}
                aria-label="Buka status layanan SIRAM"
                className="relative inline-flex h-9 w-9 cursor-pointer items-center justify-center rounded-lg text-[var(--ink-secondary)] transition-colors hover:bg-[var(--surface-subtle)] hover:text-[var(--ink-primary)]"
              >
                <Activity className="h-4 w-4" aria-hidden="true" />
                <span
                  className={cn(
                    "absolute right-1.5 top-1.5 h-2 w-2 rounded-full ring-2 ring-[var(--surface-canvas)]",
                    healthDot
                  )}
                  aria-hidden="true"
                />
              </button>
            </div>
          </header>

          {/* Main Area */}
          {activeView === "overview" ? (
            <main id="main-content" tabIndex={-1} className="scroll-pane flex-1">
              <OverviewPage
                health={health}
                onOpenWorkspace={() => {
                  setActiveView("workspace");
                  window.requestAnimationFrame(() => textareaRef.current?.focus());
                }}
              />
            </main>
          ) : isEmptyWorkspace ? (
            /* Pure ChatGPT Centered Empty State */
            <main
              id="main-content"
              tabIndex={-1}
              className="flex flex-1 flex-col items-center justify-center overflow-y-auto px-4 pb-16 pt-6"
            >
              <div className="flex w-full max-w-[700px] flex-col items-center">
                {requestError && (
                  <div
                    role="alert"
                    className="mb-5 flex w-full items-start gap-2.5 rounded-xl border border-[var(--status-err-border)] bg-[var(--status-err-bg)] px-4 py-3 text-sm text-[var(--status-err-fg)]"
                  >
                    <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                    <p className="text-xs">{requestError}</p>
                  </div>
                )}

                {/* Official SIRAM Vector Logo (crisp 2:1 mark centered cleanly) */}
                <div className="mb-4 rounded-2xl bg-white p-1.5 shadow-2xs ring-1 ring-[var(--border-subtle)]/70">
                  <img
                    src="/brand/siram_vector_logo.svg"
                    alt="Logo resmi SIRAM — Sistem Informasi Rencana Akademik"
                    className="block h-[76px] w-[152px] rounded-xl object-contain sm:h-[86px] sm:w-[172px]"
                  />
                </div>

                <h1 className="font-editorial text-center text-[24px] font-semibold tracking-tight text-[var(--ink-primary)] sm:text-[28px]">
                  Ada yang bisa SIRAM bantu hari ini?
                </h1>

                <div className="mt-6 w-full">
                  <ComposerPill
                    value={input}
                    onChange={(next) => {
                      setInput(next);
                      if (inputError) setInputError("");
                    }}
                    onSubmit={() => void runQuery(input)}
                    loading={loading}
                    inputError={inputError}
                    config={config}
                    onConfigChange={(next) => {
                      setConfig(next);
                      if (next !== "b6" && simulateFallback === "tool_budget") {
                        setSimulateFallback("none");
                      }
                    }}
                    budget={budget}
                    onBudgetChange={setBudget}
                    simulateFallback={simulateFallback}
                    onSimulateFallbackChange={setSimulateFallback}
                    textareaRef={textareaRef}
                    centered
                  />
                </div>

                {/* Single Quiet Featured Prompt Hint (like ChatGPT's subtle line below pill) */}
                {featuredExample && (
                  <button
                    type="button"
                    onClick={() => handleSelectExample(featuredExample)}
                    className="mt-4 inline-flex max-w-full cursor-pointer items-center gap-2 rounded-full px-3.5 py-1.5 text-left text-xs text-[var(--ink-muted)] transition-colors hover:bg-[var(--surface-subtle)] hover:text-[var(--ink-primary)]"
                  >
                    <BookOpen className="h-3.5 w-3.5 shrink-0 text-[var(--brand-navy)]" aria-hidden="true" />
                    <span className="truncate">{featuredExample.query}</span>
                  </button>
                )}

                {/* Ultra-clean Quick Slice Chips (especially handy on mobile) */}
                {examples.length > 1 && (
                  <div className="mt-3 flex flex-wrap items-center justify-center gap-1.5">
                    {examples.map((ex) => (
                      <button
                        key={ex.query_id}
                        type="button"
                        onClick={() => handleSelectExample(ex)}
                        className="cursor-pointer rounded-full border border-[var(--border-subtle)] bg-[var(--surface-canvas)] px-3 py-1 text-[11px] font-medium text-[var(--ink-secondary)] transition-colors hover:border-[var(--border-strong)] hover:bg-[var(--surface-subtle)] hover:text-[var(--ink-primary)] min-h-7"
                      >
                        {ex.label}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            </main>
          ) : (
            /* Active ChatGPT Conversation Thread */
            <main id="main-content" tabIndex={-1} className="flex min-h-0 flex-1 flex-col">
              <div className="scroll-pane flex-1 px-4 py-4 sm:px-6">
                <div className="mx-auto max-w-[740px] space-y-8 pb-6">
                  {requestError && (
                    <div
                      role="alert"
                      className="flex items-start gap-2.5 rounded-xl border border-[var(--status-err-border)] bg-[var(--status-err-bg)] px-4 py-3 text-sm text-[var(--status-err-fg)]"
                    >
                      <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                      <div>
                        <p className="font-semibold">Permintaan tidak dapat diproses</p>
                        <p className="mt-0.5 text-xs">{requestError}</p>
                      </div>
                    </div>
                  )}

                  {messages.map((item) => (
                    <AnswerCard
                      key={item.trace_id}
                      response={item}
                      isSelectedTrace={item.trace_id === activeTraceId}
                      selectedCitationKey={selectedCitKey}
                      onSelectCitation={handleSelectCitation}
                      onInspectTrace={handleInspectTrace}
                    />
                  ))}

                  {loading && (
                    <div aria-busy="true" className="flex items-start gap-3.5">
                      <img
                        src="/brand/siram_app_icon.svg"
                        alt=""
                        aria-hidden="true"
                        className="mt-0.5 h-7 w-7 shrink-0 rounded-lg border border-[var(--border-subtle)] bg-white"
                      />
                      <div className="flex-1 space-y-2.5 pt-1">
                        <div className="flex items-center gap-2 text-xs text-[var(--ink-secondary)]">
                          <Sparkles
                            className="h-3.5 w-3.5 animate-pulse text-[var(--brand-navy)]"
                            aria-hidden="true"
                          />
                          <span>
                            Menelusuri korpus RPS (top-
                            {budget === "low" ? 3 : budget === "high" ? 8 : 5}) dan memverifikasi
                            klaim NLI...
                          </span>
                        </div>
                        <div className="space-y-2">
                          <div className="h-3 w-3/4 rounded bg-[var(--surface-subtle)]" />
                          <div className="h-3 w-full rounded bg-[var(--surface-subtle)]" />
                          <div className="h-3 w-2/3 rounded bg-[var(--surface-subtle)]" />
                        </div>
                      </div>
                    </div>
                  )}

                  <div ref={threadEndRef} />
                </div>
              </div>

              {/* Docked Bottom Pill Composer */}
              <div className="shrink-0 bg-[var(--surface-canvas)] px-4 pb-3 pt-2 sm:px-6">
                <div className="mx-auto max-w-[740px]">
                  <ComposerPill
                    value={input}
                    onChange={(next) => {
                      setInput(next);
                      if (inputError) setInputError("");
                    }}
                    onSubmit={() => void runQuery(input)}
                    loading={loading}
                    inputError={inputError}
                    config={config}
                    onConfigChange={(next) => {
                      setConfig(next);
                      if (next !== "b6" && simulateFallback === "tool_budget") {
                        setSimulateFallback("none");
                      }
                    }}
                    budget={budget}
                    onBudgetChange={setBudget}
                    simulateFallback={simulateFallback}
                    onSimulateFallbackChange={setSimulateFallback}
                    textareaRef={textareaRef}
                  />
                  <p className="mt-2 text-center text-[11px] text-[var(--ink-muted)]">
                    SIRAM memverifikasi klaim terhadap korpus 6.291 RPS UNS v1.1. Klik sitasi untuk
                    memeriksa kutipan verbatim asli.
                  </p>
                </div>
              </div>
            </main>
          )}
        </div>

        {/* Desktop On-Demand Right Sources & Trace Panel (ChatGPT Sources Drawer style) */}
        {activeView === "workspace" && inspectorOpen && activeTrace && (
          <aside
            aria-label="Inspektor Sumber dan Trace"
            className="hidden h-full w-[390px] shrink-0 border-l border-[var(--border-subtle)] bg-[var(--surface-card)] lg:block"
          >
            <InspectorPanel
              activeTrace={activeTrace}
              activeTab={inspectorTab}
              onTabChange={setInspectorTab}
              selectedCitationIndex={selectedCitationIndex}
              onSelectCitationIndex={setSelectedCitationIndex}
              recentTraces={recentTraces}
              onLoadTraceById={(tid) => void handleLoadTraceById(tid)}
              onClose={() => setInspectorOpen(false)}
            />
          </aside>
        )}
      </div>

      {/* Mobile Left Sidebar Drawer */}
      <Dialog open={mobileSidebarOpen} onOpenChange={setMobileSidebarOpen}>
        <DialogContent
          variant="sheet"
          hideCloseButton
          className="left-0 right-auto w-[min(86vw,290px)] border-l-0 border-r p-0"
        >
          <DialogTitle className="sr-only">Navigasi SIRAM</DialogTitle>
          <DialogDescription className="sr-only">
            Pilih mode, buka percakapan baru, lihat contoh RPS, atau muat riwayat trace.
          </DialogDescription>
          <SidebarNav {...sidebarProps} onCollapse={() => setMobileSidebarOpen(false)} />
        </DialogContent>
      </Dialog>

      {/* Mobile Right Sources & Trace Sheet */}
      <Dialog open={mobileInspectorOpen} onOpenChange={setMobileInspectorOpen}>
        <DialogContent variant="sheet">
          <DialogTitle className="sr-only">Sumber dan Trace</DialogTitle>
          <DialogDescription className="sr-only">
            Detail sitasi verbatim, skor verifier NLI, guardrails, dan JSON trace.
          </DialogDescription>
          <InspectorPanel
            activeTrace={activeTrace}
            activeTab={inspectorTab}
            onTabChange={setInspectorTab}
            selectedCitationIndex={selectedCitationIndex}
            onSelectCitationIndex={setSelectedCitationIndex}
            recentTraces={recentTraces}
            inSheet
            onLoadTraceById={(tid) => {
              void handleLoadTraceById(tid);
              setMobileInspectorOpen(false);
            }}
          />
        </DialogContent>
      </Dialog>

      {/* Health / Status Modal */}
      <StatusModal
        open={statusModalOpen}
        onOpenChange={setStatusModalOpen}
        health={health}
        healthError={healthError}
      />
    </div>
  );
}
export default App;
