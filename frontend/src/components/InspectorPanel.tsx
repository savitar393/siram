import {
  CheckCircle2,
  Clock,
  Cpu,
  FileText,
  Filter,
  History,
  Quote,
  Shield,
  ShieldAlert,
  Wrench,
  X,
  XCircle,
} from "lucide-react";

import type { UserRole } from "@/components/SidebarNav";
import { Badge } from "@/components/ui/badge";
import { CopyButton } from "@/components/ui/copy-button";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { cn } from "@/lib/utils";
import type { CitationItem, QueryResponse, TraceSummaryItem } from "@/types/api";

export type InspectorTab = "citations" | "verification" | "trace";

interface InspectorPanelProps {
  role: UserRole;
  activeTrace: QueryResponse | null;
  activeTab: InspectorTab;
  onTabChange: (tab: InspectorTab) => void;
  selectedCitationIndex: number;
  onSelectCitationIndex: (idx: number) => void;
  recentTraces: TraceSummaryItem[];
  onLoadTraceById: (traceId: string) => void;
  inSheet?: boolean;
  onClose?: () => void;
}

function MetadataRow({ label, value, mono = false }: { label: string; value: string; mono?: boolean }) {
  return (
    <div className="flex flex-col gap-0.5">
      <dt className="text-[11px] font-medium uppercase tracking-wide text-[var(--ink-muted)]">
        {label}
      </dt>
      <dd
        className={cn(
          "break-words text-xs text-[var(--ink-primary)]",
          mono && "font-code text-[11px]"
        )}
      >
        {value || "-"}
      </dd>
    </div>
  );
}

function CitationDetail({ citation, isAdmin }: { citation: CitationItem; isAdmin: boolean }) {
  return (
    <div className="rounded-xl border border-[var(--citation-border)]/75 bg-[var(--surface-card)] p-3.5 space-y-3">
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="flex items-center gap-1.5">
            <Badge variant="citation" className="font-code">
              [{citation.marker}]
            </Badge>
            {isAdmin && (
              <Badge variant={citation.quote_verified ? "supported" : "warning"}>
                {citation.quote_verified ? "Verbatim cocok" : "Perlu cek verbatim"}
              </Badge>
            )}
          </div>
          <h3 className="mt-1.5 text-sm font-semibold text-[var(--ink-primary)]">
            {citation.nama_mk || citation.doc_id}
          </h3>
        </div>
        <CopyButton text={citation.quote} label="Salin kutipan" compact />
      </div>

      <blockquote className="rounded-lg border-l-2 border-[var(--brand-navy)]/60 bg-[var(--surface-inset)] px-3 py-2 text-xs leading-relaxed text-[var(--ink-primary)]">
        "{citation.quote}"
      </blockquote>

      <dl className="grid grid-cols-2 gap-x-3 gap-y-2.5 border-t border-[var(--border-subtle)] pt-3">
        <MetadataRow label="Fakultas" value={citation.kode_fakultas} />
        <MetadataRow label="Prodi & Jenjang" value={`${citation.jenjang} ${citation.prodi}`.trim()} />
        <MetadataRow label="Kode MK" value={citation.kode_mk} mono />
        {isAdmin && <MetadataRow label="Seksi Chunk" value={citation.section} mono />}
        <MetadataRow label="Versi RPS" value={citation.version} mono />
        <MetadataRow label="Tanggal Efektif" value={citation.effective_date} mono />
        {isAdmin && (
          <div className="col-span-2">
            <MetadataRow label="doc_id" value={citation.doc_id} mono />
          </div>
        )}
        {isAdmin && citation.source_url && (
          <div className="col-span-2">
            <MetadataRow label="Sumber Korpus" value={citation.source_url} mono />
          </div>
        )}
      </dl>
    </div>
  );
}

export function InspectorPanel({
  role,
  activeTrace,
  activeTab,
  onTabChange,
  selectedCitationIndex,
  onSelectCitationIndex,
  recentTraces,
  onLoadTraceById,
  inSheet = false,
  onClose,
}: InspectorPanelProps) {
  const isAdmin = role === "admin";

  if (!activeTrace) {
    return (
      <div className="flex h-full flex-col justify-between p-4">
        <div className="space-y-4">
          <div>
            <h2 className="font-editorial text-lg font-semibold text-[var(--ink-primary)]">
              {isAdmin ? "Inspektor Sumber & Trace" : "Sumber Dokumen RPS"}
            </h2>
            <p className="mt-1 text-xs leading-relaxed text-[var(--ink-secondary)]">
              {isAdmin
                ? "Pilih atau kirim pertanyaan akademik untuk melihat kutipan verbatim RPS, skor verifikasi NLI per klaim, guardrails aktif, serta trace JSON lengkap."
                : "Klik nomor sitasi pada jawaban untuk melihat kutipan resmi, kode mata kuliah, versi, dan tanggal efektif RPS."}
            </p>
          </div>

          {isAdmin && recentTraces.length > 0 && (
            <div className="space-y-2">
              <p className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-[var(--ink-muted)]">
                <History className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Riwayat Trace Tersimpan</span>
              </p>
              <ul className="space-y-1.5">
                {recentTraces.slice(0, 6).map((item) => (
                  <li key={item.trace_id}>
                    <button
                      type="button"
                      onClick={() => onLoadTraceById(item.trace_id)}
                      className="w-full cursor-pointer rounded-lg border border-[var(--border-subtle)] bg-[var(--surface-card)] p-2.5 text-left transition-colors hover:border-[var(--brand-navy)]/50"
                    >
                      <div className="flex items-center justify-between gap-2 text-[11px]">
                        <span className="font-code text-[var(--ink-muted)]">{item.trace_id}</span>
                        <Badge variant={item.verdict === "supported" ? "supported" : "neutral"}>
                          {item.verdict}
                        </Badge>
                      </div>
                      <p className="mt-1 line-clamp-2 text-xs text-[var(--ink-primary)]">
                        {item.query}
                      </p>
                    </button>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>

        {isAdmin && (
          <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--surface-inset)] p-3 text-xs text-[var(--ink-secondary)]">
            <p className="font-semibold text-[var(--ink-primary)]">Parameter B4 Beku (Fase 5.3)</p>
            <p className="mt-1 font-code text-[11px]">
              section_aware · planner=none · tau_suf=0.95 · tau_nli=0.50 · attr_check=OFF
            </p>
          </div>
        )}
      </div>
    );
  }

  const safeCitationIdx =
    activeTrace.citations.length > 0
      ? Math.min(selectedCitationIndex, activeTrace.citations.length - 1)
      : -1;
  const activeCitation = safeCitationIdx >= 0 ? activeTrace.citations[safeCitationIdx] : null;
  const rawTraceJson = JSON.stringify(activeTrace, null, 2);

  // Clean non-admin User drawer: strictly academic RPS sources, zero internal telemetry
  if (!isAdmin) {
    return (
      <div className="flex h-full flex-col">
        <div
          className={cn(
            "flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] px-4 py-3",
            inSheet && "pr-12"
          )}
        >
          <div className="min-w-0">
            <h2 className="font-editorial text-base font-bold text-[var(--ink-primary)]">
              Sumber Dokumen RPS
            </h2>
            <p className="text-[11px] text-[var(--ink-muted)]">
              Referensi resmi dari korpus RPS UNS
            </p>
          </div>
          {onClose && !inSheet && (
            <button
              type="button"
              onClick={onClose}
              aria-label="Tutup panel Sumber Dokumen RPS"
              className="inline-flex h-8 w-8 shrink-0 cursor-pointer items-center justify-center rounded-lg text-[var(--ink-secondary)] transition-colors hover:bg-[var(--surface-subtle)] hover:text-[var(--ink-primary)]"
            >
              <X className="h-4 w-4" aria-hidden="true" />
            </button>
          )}
        </div>

        <div className="scroll-pane flex-1 space-y-4 px-4 py-4">
          {activeCitation ? (
            <div className="space-y-2.5">
              {activeTrace.citations.length > 1 && (
                <div className="flex flex-wrap gap-1.5">
                  {activeTrace.citations.map((cit, idx) => (
                    <button
                      key={`${cit.doc_id}-${idx}`}
                      type="button"
                      aria-pressed={idx === safeCitationIdx}
                      onClick={() => onSelectCitationIndex(idx)}
                      className={cn(
                        "cursor-pointer rounded-md border px-2 py-1 font-code text-xs min-h-7 transition-colors",
                        idx === safeCitationIdx
                          ? "border-[var(--citation-border)] bg-[var(--citation-bg)] font-semibold text-[var(--citation-gold)]"
                          : "border-[var(--border-subtle)] bg-[var(--surface-inset)] text-[var(--ink-secondary)] hover:border-[var(--citation-border)]"
                      )}
                    >
                      [{cit.marker}] #{idx + 1}
                    </button>
                  ))}
                </div>
              )}
              <CitationDetail citation={activeCitation} isAdmin={false} />
            </div>
          ) : (
            <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--surface-inset)] p-3.5 text-xs text-[var(--ink-secondary)]">
              Tidak ada kutipan langsung yang terlampir untuk jawaban ini.
            </div>
          )}

          {activeTrace.retrieved.length > 0 && (
            <div className="space-y-2">
              <h3 className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-[var(--ink-muted)]">
                <FileText className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Dokumen RPS Terkait ({activeTrace.retrieved.length})</span>
              </h3>
              <ul className="space-y-2">
                {activeTrace.retrieved.map((ev) => (
                  <li
                    key={ev.chunk_id}
                    className="rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-card)] p-3 text-xs space-y-1.5"
                  >
                    <p className="font-semibold text-[var(--ink-primary)]">
                      <span className="font-code text-[var(--citation-gold)]">[{ev.marker}]</span>{" "}
                      {ev.nama_mk || ev.doc_id}
                    </p>
                    <p className="text-[11px] text-[var(--ink-secondary)]">
                      {ev.kode_fakultas} · {ev.jenjang} {ev.prodi}
                      {ev.version ? ` · ${ev.version}` : ""}
                    </p>
                    <p className="text-[11px] leading-relaxed text-[var(--ink-muted)]">
                      {ev.excerpt}
                    </p>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      </div>
    );
  }

  return (
    <div className="flex h-full flex-col">
      <div className={cn("border-b border-[var(--border-subtle)] px-4 py-3", inSheet && "pr-12")}>
        <div className="flex items-start justify-between gap-2">
          <div className="min-w-0">
            <h2 className="font-editorial text-base font-bold text-[var(--ink-primary)]">
              Sumber &amp; Trace
            </h2>
            <p className="font-code text-[11px] text-[var(--ink-muted)]">
              {activeTrace.trace_id}
            </p>
          </div>
          {onClose && !inSheet && (
            <button
              type="button"
              onClick={onClose}
              aria-label="Tutup panel Sumber dan Trace"
              className="inline-flex h-8 w-8 shrink-0 cursor-pointer items-center justify-center rounded-lg text-[var(--ink-secondary)] transition-colors hover:bg-[var(--surface-subtle)] hover:text-[var(--ink-primary)]"
            >
              <X className="h-4 w-4" aria-hidden="true" />
            </button>
          )}
        </div>

        <Tabs
          value={activeTab}
          onValueChange={(v) => onTabChange(v as InspectorTab)}
          className="mt-2.5"
        >
          <TabsList>
            <TabsTrigger value="citations">
              <Quote className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Sitasi ({activeTrace.citations.length})</span>
            </TabsTrigger>
            <TabsTrigger value="verification">
              <Shield className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Verifikasi</span>
            </TabsTrigger>
            <TabsTrigger value="trace">
              <Cpu className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Trace</span>
            </TabsTrigger>
          </TabsList>

          <div className="scroll-pane mt-1 max-h-[calc(100dvh-165px)] overflow-x-hidden pr-1">
            <TabsContent value="citations" className="space-y-4 pb-6">
              {activeCitation ? (
                <div className="space-y-2.5">
                  {activeTrace.citations.length > 1 && (
                    <div className="flex flex-wrap gap-1.5">
                      {activeTrace.citations.map((cit, idx) => (
                        <button
                          key={`${cit.doc_id}-${idx}`}
                          type="button"
                          aria-pressed={idx === safeCitationIdx}
                          onClick={() => onSelectCitationIndex(idx)}
                          className={cn(
                            "cursor-pointer rounded-md border px-2 py-1 font-code text-xs min-h-7",
                            idx === safeCitationIdx
                              ? "border-[var(--citation-border)] bg-[var(--citation-bg)] font-semibold text-[var(--citation-gold)]"
                              : "border-[var(--border-subtle)] bg-[var(--surface-inset)] text-[var(--ink-secondary)]"
                          )}
                        >
                          [{cit.marker}] #{idx + 1}
                        </button>
                      ))}
                    </div>
                  )}
                  <CitationDetail citation={activeCitation} isAdmin={true} />
                </div>
              ) : (
                <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--surface-inset)] p-3.5 text-xs text-[var(--ink-secondary)]">
                  Tidak ada sitasi pada respons ini (status <code className="font-code">abstain</code>).
                </div>
              )}

              <div className="space-y-2">
                <h3 className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-[var(--ink-muted)]">
                  <FileText className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Passage RPS Terambil ({activeTrace.retrieved.length})</span>
                </h3>
                <ul className="space-y-2">
                  {activeTrace.retrieved.map((ev) => (
                    <li
                      key={ev.chunk_id}
                      className="rounded-lg border border-[var(--border-subtle)] bg-[var(--surface-card)] p-3 text-xs space-y-1.5"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-semibold text-[var(--ink-primary)]">
                          <span className="font-code text-[var(--citation-gold)]">[{ev.marker}]</span>{" "}
                          {ev.nama_mk || ev.doc_id}
                        </span>
                        <span className="font-code text-[11px] text-[var(--ink-muted)]">
                          skor {ev.score.toFixed(3)}
                        </span>
                      </div>
                      <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--surface-subtle)]">
                        <div
                          className="h-full rounded-full bg-[var(--brand-navy)]"
                          style={{ width: `${Math.max(4, Math.min(100, Math.round(ev.score * 100)))}%` }}
                        />
                      </div>
                      <p className="text-[11px] text-[var(--ink-secondary)]">
                        {ev.kode_fakultas} · {ev.jenjang} {ev.prodi} ·{" "}
                        <code className="font-code">{ev.section}</code>
                        {ev.version ? ` · ${ev.version}` : ""}
                      </p>
                      <p className="text-[11px] leading-relaxed text-[var(--ink-muted)]">
                        {ev.excerpt}
                      </p>
                    </li>
                  ))}
                </ul>
              </div>
            </TabsContent>

            <TabsContent value="verification" className="space-y-4 pb-6">
              <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--surface-inset)] p-3 text-xs space-y-2">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-[var(--ink-primary)]">
                    Kecukupan Retrieval Adaptif
                  </span>
                  <Badge variant={activeTrace.retrieval_attempts > 1 ? "warning" : "supported"}>
                    {activeTrace.retrieval_attempts} percobaan
                  </Badge>
                </div>
                <div className="flex flex-wrap gap-2 font-code text-[11px] text-[var(--ink-secondary)]">
                  {activeTrace.sufficiency_scores.map((s, idx) => (
                    <span
                      key={idx}
                      className="rounded border border-[var(--border-strong)] bg-[var(--surface-card)] px-2 py-0.5"
                    >
                      attempt #{idx + 1}: {s.toFixed(3)} (ambang 0.95)
                    </span>
                  ))}
                </div>
              </div>

              <div className="space-y-2">
                <h3 className="text-xs font-semibold uppercase tracking-wide text-[var(--ink-muted)]">
                  Skor Verifier NLI per Klaim ({activeTrace.verifier_scores.length})
                </h3>
                {activeTrace.verifier_scores.length === 0 ? (
                  <p className="rounded-lg border border-[var(--border-subtle)] bg-[var(--surface-inset)] p-3 text-xs text-[var(--ink-secondary)]">
                    Tidak ada klaim positif untuk dinilai (output abstain atau fallback timeout).
                  </p>
                ) : (
                  <ul className="space-y-2">
                    {activeTrace.verifier_scores.map((item, idx) => (
                      <li
                        key={idx}
                        className="rounded-lg border border-[var(--border-subtle)] bg-[var(--surface-card)] p-3 text-xs space-y-2"
                      >
                        <div className="flex items-start justify-between gap-2">
                          <p className="leading-relaxed text-[var(--ink-primary)]">{item.claim}</p>
                          <Badge variant={item.supported ? "supported" : "danger"}>
                            {item.supported ? "Didukung" : "Ditolak"}
                          </Badge>
                        </div>

                        <div className="grid grid-cols-2 gap-2 font-code text-[11px]">
                          <div>
                            <div className="flex justify-between text-[var(--ink-secondary)]">
                              <span>entailment</span>
                              <span>{item.entailment.toFixed(3)}</span>
                            </div>
                            <div className="mt-1 h-1.5 rounded-full bg-[var(--surface-subtle)]">
                              <div
                                className="h-full rounded-full bg-[var(--status-ok-fg)]"
                                style={{ width: `${Math.round(item.entailment * 100)}%` }}
                              />
                            </div>
                          </div>
                          <div>
                            <div className="flex justify-between text-[var(--ink-secondary)]">
                              <span>contradiction</span>
                              <span>{item.contradiction.toFixed(3)}</span>
                            </div>
                            <div className="mt-1 h-1.5 rounded-full bg-[var(--surface-subtle)]">
                              <div
                                className="h-full rounded-full bg-[var(--status-err-fg)]"
                                style={{ width: `${Math.round(item.contradiction * 100)}%` }}
                              />
                            </div>
                          </div>
                        </div>

                        <div className="flex items-center justify-between text-[11px] text-[var(--ink-muted)]">
                          <span>
                            Atribusi MK/Prodi:{" "}
                            <strong
                              className={
                                item.attribution_status === "rejected"
                                  ? "text-[var(--status-err-fg)]"
                                  : "text-[var(--status-ok-fg)]"
                              }
                            >
                              {item.attribution_status}
                            </strong>
                          </span>
                          {item.source_marker && (
                            <span className="font-code">sumber [{item.source_marker}]</span>
                          )}
                        </div>
                        {item.attribution_reason && (
                          <p className="rounded bg-[var(--status-err-bg)] px-2 py-1 text-[11px] text-[var(--status-err-fg)]">
                            {item.attribution_reason}
                          </p>
                        )}
                      </li>
                    ))}
                  </ul>
                )}
              </div>

              <div className="space-y-2">
                <h3 className="text-xs font-semibold uppercase tracking-wide text-[var(--ink-muted)]">
                  Guardrails Aktif ({activeTrace.guards.length})
                </h3>
                <ul className="space-y-1.5">
                  {activeTrace.guards.map((g, idx) => (
                    <li
                      key={`${g.guard}-${idx}`}
                      className="flex items-start gap-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--surface-card)] p-2.5 text-xs"
                    >
                      {g.status === "pass" ? (
                        <CheckCircle2
                          className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--status-ok-fg)]"
                          aria-hidden="true"
                        />
                      ) : g.status === "blocked" ? (
                        <XCircle
                          className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--status-err-fg)]"
                          aria-hidden="true"
                        />
                      ) : (
                        <ShieldAlert
                          className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--status-warn-fg)]"
                          aria-hidden="true"
                        />
                      )}
                      <div className="min-w-0">
                        <p className="font-code font-medium text-[var(--ink-primary)]">
                          {g.guard}{" "}
                          <span className="font-sans text-[11px] font-normal text-[var(--ink-muted)]">
                            ({g.status})
                          </span>
                        </p>
                        <p className="mt-0.5 text-[var(--ink-secondary)]">{g.detail}</p>
                      </div>
                    </li>
                  ))}
                </ul>
              </div>
            </TabsContent>

            <TabsContent value="trace" className="space-y-4 pb-6">
              <div className="grid grid-cols-2 gap-2 text-xs">
                <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--surface-inset)] p-2.5">
                  <p className="inline-flex items-center gap-1 text-[11px] text-[var(--ink-muted)]">
                    <Clock className="h-3 w-3" aria-hidden="true" />
                    <span>Total Latensi</span>
                  </p>
                  <p className="mt-0.5 font-code text-sm font-semibold text-[var(--ink-primary)]">
                    {(activeTrace.latency_ms.total_ms / 1000).toFixed(2)} dtk
                  </p>
                  <p className="mt-0.5 font-code text-[10px] text-[var(--ink-muted)]">
                    ret {activeTrace.latency_ms.retrieval_ms}ms · gen{" "}
                    {activeTrace.latency_ms.generation_ms}ms · nli{" "}
                    {activeTrace.latency_ms.verifier_ms}ms
                  </p>
                </div>

                <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--surface-inset)] p-2.5">
                  <p className="text-[11px] text-[var(--ink-muted)]">Penggunaan Token</p>
                  <p className="mt-0.5 font-code text-sm font-semibold text-[var(--ink-primary)]">
                    {(
                      activeTrace.tokens.prompt_tokens + activeTrace.tokens.completion_tokens
                    ).toLocaleString("id-ID")}{" "}
                    tok
                  </p>
                  <p className="mt-0.5 font-code text-[10px] text-[var(--ink-muted)]">
                    ctx {activeTrace.tokens.context_tokens} · out{" "}
                    {activeTrace.tokens.completion_tokens}
                  </p>
                </div>
              </div>

              <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--surface-card)] p-3 text-xs space-y-1.5">
                <p className="inline-flex items-center gap-1.5 font-semibold text-[var(--ink-primary)]">
                  <Filter className="h-3.5 w-3.5 text-[var(--brand-navy)]" aria-hidden="true" />
                  <span>Filter Query-Side (P2)</span>
                </p>
                <p className="font-code text-[11px] text-[var(--ink-secondary)]">
                  {activeTrace.filters_used
                    ? JSON.stringify(activeTrace.filters_used)
                    : "{} (tidak difilter; lintas-prodi atau umum)"}
                </p>
              </div>

              {activeTrace.tool_trace.length > 0 && (
                <div className="space-y-2">
                  <h3 className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-[var(--ink-muted)]">
                    <Wrench className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Tool Calls B6 ({activeTrace.tool_trace.length})</span>
                  </h3>
                  <ol className="space-y-1.5">
                    {activeTrace.tool_trace.map((step) => (
                      <li
                        key={step.step}
                        className="rounded-lg border border-[var(--border-subtle)] bg-[var(--surface-card)] p-2.5 text-xs space-y-1"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-code font-semibold text-[var(--ink-primary)]">
                            #{step.step} {step.tool}
                          </span>
                          <Badge
                            variant={
                              step.status === "ok"
                                ? "supported"
                                : step.status === "budget_exceeded"
                                  ? "warning"
                                  : "danger"
                            }
                          >
                            {step.status}
                          </Badge>
                        </div>
                        <p className="text-[var(--ink-secondary)]">{step.summary}</p>
                        <p className="break-all font-code text-[10px] text-[var(--ink-muted)]">
                          args: {JSON.stringify(step.arguments)} · {step.latency_ms}ms
                        </p>
                      </li>
                    ))}
                  </ol>
                </div>
              )}

              <div className="space-y-1.5">
                <div className="flex items-center justify-between gap-2">
                  <h3 className="min-w-0 truncate text-xs font-semibold text-[var(--ink-muted)]">
                    <span className="uppercase tracking-wide">JSON Trace</span>{" "}
                    <code className="font-code font-normal text-[11px]">
                      /v1/traces/{activeTrace.trace_id}
                    </code>
                  </h3>
                  <CopyButton text={rawTraceJson} label="Salin JSON" />
                </div>
                <pre
                  tabIndex={0}
                  className="max-h-60 overflow-auto rounded-lg border border-[var(--border-subtle)] bg-[var(--surface-inset)] p-3 font-code text-[11px] leading-relaxed text-[var(--ink-secondary)]"
                >
                  {rawTraceJson}
                </pre>
              </div>
            </TabsContent>
          </div>
        </Tabs>
      </div>
    </div>
  );
}
