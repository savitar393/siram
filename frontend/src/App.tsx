import {
  Activity,
  AlertCircle,
  PanelLeftOpen,
  PanelRightOpen,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import * as React from "react";

import { AnswerCard, citationKey } from "@/components/AnswerCard";
import { ComposerPill } from "@/components/ComposerPill";
import { InspectorPanel, type InspectorTab } from "@/components/InspectorPanel";
import { OverviewPage } from "@/components/OverviewPage";
import { SidebarNav, type UserRole } from "@/components/SidebarNav";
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

type PageRoute = "chat" | "overview";

function parseHashRoute(): { page: PageRoute; role: UserRole } {
  const hash = window.location.hash.replace(/^#/, "").toLowerCase();
  if (hash === "/ikhtisar" || hash === "/overview") {
    return { page: "overview", role: "user" };
  }
  if (hash === "/admin") {
    return { page: "chat", role: "admin" };
  }
  return { page: "chat", role: "user" };
}

function getInitialTheme(): "light" | "dark" {
  const saved = window.localStorage.getItem("siram_theme");
  if (saved === "light" || saved === "dark") {
    return saved;
  }
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function getInitialSnow(): boolean {
  const saved = window.localStorage.getItem("siram_snow");
  return saved === null ? true : saved === "1";
}

export function App() {
  const initialRoute = React.useMemo(parseHashRoute, []);
  const [page, setPage] = React.useState<PageRoute>(initialRoute.page);
  const [role, setRole] = React.useState<UserRole>(initialRoute.role);
  const [theme, setTheme] = React.useState<"light" | "dark">(getInitialTheme);
  const [snowEnabled, setSnowEnabled] = React.useState<boolean>(getInitialSnow);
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
  const isAdmin = role === "admin";

  // Sync theme with root attribute + respond to OS preference changes when not manually pinned
  React.useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);

  React.useEffect(() => {
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const onChange = (e: MediaQueryListEvent) => {
      if (!window.localStorage.getItem("siram_theme")) {
        setTheme(e.matches ? "dark" : "light");
      }
    };
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  // Sync hash navigation (#/, #/admin, #/ikhtisar)
  React.useEffect(() => {
    const onHashChange = () => {
      const next = parseHashRoute();
      setPage(next.page);
      if (next.page === "chat") {
        setRole(next.role);
        if (next.role === "user") {
          setInspectorTab("citations");
          setSimulateFallback("none");
          setStatusModalOpen(false);
        }
      }
    };
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  const navigateTo = (nextPage: PageRoute, nextRole?: UserRole) => {
    const resolvedRole = nextRole ?? role;
    setPage(nextPage);
    if (nextRole) {
      setRole(nextRole);
      if (nextRole === "user") {
        setInspectorTab("citations");
        setSimulateFallback("none");
        setStatusModalOpen(false);
      }
    }
    const targetHash =
      nextPage === "overview" ? "#/ikhtisar" : resolvedRole === "admin" ? "#/admin" : "#/";
    if (window.location.hash !== targetHash) {
      window.history.pushState(null, "", targetHash);
    }
    setMobileSidebarOpen(false);
  };

  const handleToggleTheme = () => {
    setTheme((prev) => {
      const next = prev === "dark" ? "light" : "dark";
      window.localStorage.setItem("siram_theme", next);
      return next;
    });
  };

  const handleToggleSnow = () => {
    setSnowEnabled((prev) => {
      const next = !prev;
      window.localStorage.setItem("siram_snow", next ? "1" : "0");
      return next;
    });
  };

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
    if (page === "chat" && (messages.length > 0 || loading)) {
      threadEndRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
    }
  }, [page, messages.length, loading]);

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

    // Both User & Admin can pick model (Frost/Glacier/Aurora <-> B4/B5/B6); non-admin keeps budget/fallback locked safely
    const effectiveConfig: ConfigName = overrideConfig ?? config;
    const effectiveBudget: BudgetLevel = isAdmin ? budget : "mid";
    const effectiveFallback: SimulateFallback = isAdmin
      ? (overrideFallback ?? simulateFallback)
      : "none";

    setPage("chat");
    setMobileSidebarOpen(false);
    setInputError("");
    setRequestError("");
    setLoading(true);
    setLiveStatus("Memproses pertanyaan pada layanan SIRAM.");

    try {
      const result = await submitQuery({
        query: trimmed,
        config: effectiveConfig,
        budget: effectiveBudget,
        simulate_fallback: effectiveFallback === "none" ? undefined : effectiveFallback,
      });
      setMessages((prev) => [...prev, result]);
      setActiveTraceId(result.trace_id);
      setSelectedCitationIndex(0);
      setInspectorTab(result.citations.length > 0 || !isAdmin ? "citations" : "verification");
      setInput("");
      setLiveStatus(
        result.verdict === "supported"
          ? `Jawaban tersedia dengan ${result.citations.length} referensi RPS.`
          : "Informasi tidak ditemukan pada dokumen RPS."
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
    setInspectorTab(isAdmin ? tab : "citations");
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
      setPage("chat");
      setMobileSidebarOpen(false);
      if (isAdmin) {
        openInspector("trace");
      }
    } catch (err: unknown) {
      setRequestError(err instanceof Error ? err.message : "Gagal memuat riwayat percakapan.");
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
    setPage("chat");
    setMobileSidebarOpen(false);
    window.requestAnimationFrame(() => textareaRef.current?.focus());
  };

  const handleSelectExample = (ex: SampleQueryItem) => {
    setConfig(ex.recommended_config);
    void runQuery(ex.query, ex.recommended_config);
  };

  // Separate standalone Ikhtisar page (#/ikhtisar)
  if (page === "overview") {
    return (
      <OverviewPage
        health={health}
        onOpenWorkspace={() => {
          navigateTo("chat", "user");
          window.requestAnimationFrame(() => textareaRef.current?.focus());
        }}
        onOpenAdmin={() => {
          navigateTo("chat", "admin");
          window.requestAnimationFrame(() => textareaRef.current?.focus());
        }}
      />
    );
  }

  const isEmptyChat = messages.length === 0 && !loading;
  const healthDot = healthError
    ? "bg-red-500"
    : !health
      ? "bg-slate-400"
      : health.status === "ok"
        ? "bg-emerald-500"
        : "bg-amber-500";

  const sidebarProps = {
    role,
    onRoleChange: (nextRole: UserRole) => navigateTo("chat", nextRole),
    onOpenOverview: () => navigateTo("overview"),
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
    onToggleTheme: handleToggleTheme,
    onNewChat: handleNewChat,
    onSelectExample: handleSelectExample,
    onSelectTrace: (tid: string) => void handleLoadTraceById(tid),
    onOpenStatus: () => {
      setStatusModalOpen(true);
      setMobileSidebarOpen(false);
    },
  };

  return (
    <div className="icy-canvas flex h-dvh w-full overflow-hidden text-[var(--ink-primary)]">
      <a href="#main-content" className="skip-link">
        Langsung ke konten utama
      </a>

      <div aria-live="polite" className="sr-only">
        {liveStatus}
      </div>

      {/* Desktop Left Sidebar (260px) */}
      {sidebarOpen && (
        <aside
          aria-label={isAdmin ? "Navigasi Konsol Admin SIRAM" : "Navigasi dan riwayat percakapan SIRAM"}
          className="hidden h-full w-[260px] shrink-0 border-r border-[var(--border-subtle)] md:block"
        >
          <SidebarNav {...sidebarProps} onCollapse={() => setSidebarOpen(false)} />
        </aside>
      )}

      {/* Center Content Column + Optional Right Panel */}
      <div className="flex min-w-0 flex-1 overflow-hidden">
        <div className="flex min-w-0 flex-1 flex-col overflow-hidden">
          {/* Minimal Transparent Top Bar */}
          <header className="flex h-12 shrink-0 items-center justify-between gap-2 px-3 sm:px-4">
            <div className="flex min-w-0 items-center gap-1.5">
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
                onClick={handleNewChat}
                className={cn(
                  "cursor-pointer items-center gap-2 rounded-lg px-2 py-1 text-sm font-bold text-[var(--ink-primary)] transition-colors hover:bg-[var(--surface-subtle)]",
                  sidebarOpen ? "inline-flex md:hidden" : "inline-flex"
                )}
              >
                <img
                  src="/brand/siram_app_icon.png"
                  alt=""
                  aria-hidden="true"
                  className="h-6 w-6 rounded-md object-contain"
                />
                <span className="font-editorial tracking-tight">SIRAM</span>
              </button>

              {/* Subtle Role Indicator Pill strictly in Admin Console */}
              {isAdmin && (
                <span className="inline-flex items-center gap-1 rounded-full border border-[var(--citation-border)] bg-[var(--citation-bg)] px-2.5 py-0.5 text-[11px] font-semibold text-[var(--citation-gold)]">
                  <ShieldCheck className="h-3 w-3" aria-hidden="true" />
                  <span>Konsol Admin</span>
                </span>
              )}
            </div>

            {/* Quiet Top-Right Utilities */}
            <div className="flex items-center gap-1.5">
              {activeTrace && (!inspectorOpen || window.innerWidth < 1024) && (
                <button
                  type="button"
                  onClick={() => openInspector(isAdmin ? inspectorTab : "citations")}
                  className="inline-flex h-8 cursor-pointer items-center gap-1.5 rounded-full border border-[var(--border-subtle)] bg-[var(--surface-card)]/85 px-3 text-xs font-medium text-[var(--ink-secondary)] backdrop-blur-xs transition-colors hover:border-[var(--citation-border)] hover:bg-[var(--citation-bg)]/70 hover:text-[var(--ink-primary)]"
                >
                  <PanelRightOpen className="h-3.5 w-3.5 text-[var(--brand-navy)]" aria-hidden="true" />
                  <span>{isAdmin ? "Sumber & Trace" : "Sumber RPS"}</span>
                </button>
              )}

              {/* Service Health Trigger — Admin Only */}
              {isAdmin && (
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
              )}
            </div>
          </header>

          {/* Main Workspace */}
          {isEmptyChat ? (
            /* Antigravity Winter Spatial Composition: Serene Upper-Center Hero + Bottom-Docked Frosted Composer */
            <main id="main-content" tabIndex={-1} className="flex min-h-0 flex-1 flex-col">
              <div className="flex flex-1 flex-col items-center justify-center px-4 pb-6 pt-4">
                {requestError && (
                  <div
                    role="alert"
                    className="mb-6 flex w-full max-w-[680px] items-start gap-2.5 rounded-xl border border-[var(--status-err-border)] bg-[var(--status-err-bg)] px-4 py-3 text-sm text-[var(--status-err-fg)]"
                  >
                    <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                    <p className="text-xs">{requestError}</p>
                  </div>
                )}

                <img
                  src={theme === "dark" ? "/brand/siram_logo_dark.png" : "/brand/siram_logo.png"}
                  alt="SIRAM — Sistem Informasi Rencana Akademik"
                  className="mb-5 block h-[50px] w-auto select-none object-contain sm:h-[58px]"
                />

                <h1 className="font-editorial text-center text-[22px] font-medium tracking-tight text-[var(--ink-secondary)] sm:text-[26px]">
                  {isAdmin
                    ? "Konsol Evaluasi & Audit SIRAM"
                    : "Ada yang bisa SIRAM bantu hari ini?"}
                </h1>
              </div>

              {/* Lower-Docked Winter Frosted Composer */}
              <div className="shrink-0 px-4 pb-7 pt-2 sm:px-6 sm:pb-10">
                <div className="mx-auto w-full max-w-[740px]">
                  <ComposerPill
                    role={role}
                    theme={theme}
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
                    showSnow={snowEnabled}
                    showSnowToggle
                    onToggleSnow={handleToggleSnow}
                  />
                </div>
              </div>
            </main>
          ) : (
            /* Active Conversation Thread */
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
                      role={role}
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
                        src="/brand/siram_app_icon.png"
                        alt=""
                        aria-hidden="true"
                        className="mt-0.5 h-7 w-7 shrink-0 rounded-lg object-contain"
                      />
                      <div className="flex-1 space-y-2.5 pt-1">
                        <div className="flex items-center gap-2 text-xs text-[var(--ink-secondary)]">
                          <Sparkles
                            className="h-3.5 w-3.5 animate-pulse text-[var(--brand-navy)]"
                            aria-hidden="true"
                          />
                          <span>
                            {isAdmin
                              ? `Menelusuri korpus RPS (top-${budget === "low" ? 3 : budget === "high" ? 8 : 5}) dan memverifikasi klaim NLI...`
                              : "Menelusuri dokumen RPS UNS..."}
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
              <div className="shrink-0 px-4 pb-3 pt-2 sm:px-6">
                <div className="mx-auto max-w-[740px]">
                  <ComposerPill
                    role={role}
                    theme={theme}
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
                    showSnow={snowEnabled}
                  />
                  <p className="mt-2 text-center text-[11px] text-[var(--ink-muted)]">
                    {isAdmin
                      ? "SIRAM Admin · Verifikasi klaim terhadap korpus 6.291 RPS UNS v1.1."
                      : "Jawaban dirujuk dari dokumen RPS resmi UNS. Klik nomor sitasi untuk memeriksa sumber aslinya."}
                  </p>
                </div>
              </div>
            </main>
          )}
        </div>

        {/* Desktop On-Demand Right Panel */}
        {inspectorOpen && activeTrace && (
          <aside
            aria-label={isAdmin ? "Inspektor Sumber dan Trace" : "Sumber Dokumen RPS"}
            className="hidden h-full w-[380px] shrink-0 border-l border-[var(--border-subtle)] bg-[var(--surface-card)]/95 backdrop-blur-sm lg:block"
          >
            <InspectorPanel
              role={role}
              activeTrace={activeTrace}
              activeTab={isAdmin ? inspectorTab : "citations"}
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
            Buka percakapan baru atau muat riwayat percakapan.
          </DialogDescription>
          <SidebarNav {...sidebarProps} onCollapse={() => setMobileSidebarOpen(false)} />
        </DialogContent>
      </Dialog>

      {/* Mobile Right Sources / Trace Sheet */}
      <Dialog open={mobileInspectorOpen} onOpenChange={setMobileInspectorOpen}>
        <DialogContent variant="sheet">
          <DialogTitle className="sr-only">
            {isAdmin ? "Sumber dan Trace" : "Sumber Dokumen RPS"}
          </DialogTitle>
          <DialogDescription className="sr-only">
            Detail kutipan resmi dokumen RPS UNS.
          </DialogDescription>
          <InspectorPanel
            role={role}
            activeTrace={activeTrace}
            activeTab={isAdmin ? inspectorTab : "citations"}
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

      {/* Health / Status Modal — Admin Only */}
      {isAdmin && (
        <StatusModal
          open={statusModalOpen}
          onOpenChange={setStatusModalOpen}
          health={health}
          healthError={healthError}
        />
      )}
    </div>
  );
}

export default App;
