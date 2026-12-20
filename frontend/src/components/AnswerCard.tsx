import {
  AlertTriangle,
  CalendarClock,
  CheckCircle2,
  FileSearch,
  HelpCircle,
  Quote,
  ShieldAlert,
  ShieldCheck,
} from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { CopyButton } from "@/components/ui/copy-button";
import { cn } from "@/lib/utils";
import type { CitationItem, QueryResponse } from "@/types/api";

interface AnswerCardProps {
  response: QueryResponse;
  isSelectedTrace: boolean;
  selectedCitationKey: string | null;
  onSelectCitation: (response: QueryResponse, citation: CitationItem, index: number) => void;
  onInspectTrace: (response: QueryResponse, tab: "citations" | "verification" | "trace") => void;
}

export function citationKey(traceId: string, index: number): string {
  return `${traceId}::${index}`;
}

export function AnswerCard({
  response,
  isSelectedTrace,
  selectedCitationKey,
  onSelectCitation,
  onInspectTrace,
}: AnswerCardProps) {
  const isSupported = response.verdict === "supported" && response.answer.trim().length > 0;
  const supportedClaims = response.verifier_scores.filter((s) => s.supported).length;
  const totalClaims = response.verifier_scores.length;

  return (
    <article className="space-y-6">
      {/* User Prompt Bubble (right-aligned, classic ChatGPT) */}
      <div className="flex justify-end">
        <div className="max-w-[85%] rounded-3xl bg-[var(--surface-user-bubble)] px-5 py-3 text-[15px] leading-relaxed text-[var(--ink-primary)] sm:max-w-[78%]">
          {response.query}
        </div>
      </div>

      {/* Assistant Turn (clean editorial flow directly on canvas) */}
      <div className="flex items-start gap-3.5">
        <img
          src="/brand/siram_app_icon.svg"
          alt=""
          aria-hidden="true"
          className="mt-0.5 h-7 w-7 shrink-0 rounded-lg border border-[var(--border-subtle)] bg-white shadow-2xs"
        />

        <div className="min-w-0 flex-1 space-y-3.5">
          {/* Quiet inline status bar */}
          <div className="flex flex-wrap items-center gap-1.5">
            <Badge variant={isSupported ? "supported" : "neutral"}>
              {isSupported ? (
                <CheckCircle2 className="h-3 w-3" aria-hidden="true" />
              ) : (
                <HelpCircle className="h-3 w-3" aria-hidden="true" />
              )}
              <span>{isSupported ? "Terverifikasi" : "Abstain"}</span>
            </Badge>

            {response.valid_time && (
              <Badge variant="citation">
                <CalendarClock className="h-3 w-3" aria-hidden="true" />
                <span>{response.valid_time}</span>
              </Badge>
            )}

            <span className="font-code text-[11px] uppercase text-[var(--ink-muted)]">
              {response.config} · top-{response.top_k}
            </span>
          </div>

          {/* Fallback alert banner when triggered */}
          {response.fallback.triggered && (
            <div
              role="status"
              className="flex items-start gap-2.5 rounded-xl border border-[var(--status-warn-border)] bg-[var(--status-warn-bg)] px-3.5 py-2.5 text-xs text-[var(--status-warn-fg)]"
            >
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
              <div>
                <p className="font-semibold">Fallback aktif ({response.fallback.kind})</p>
                <p className="mt-0.5 leading-relaxed">{response.fallback.message}</p>
              </div>
            </div>
          )}

          {/* Prose Answer or Structured Abstain */}
          {isSupported ? (
            <p className="text-[15.5px] leading-[1.75] text-[var(--ink-primary)]">
              {response.answer}
            </p>
          ) : (
            <div className="flex items-start gap-3 rounded-2xl border border-[var(--border-subtle)] bg-[var(--surface-inset)] p-4">
              <ShieldAlert
                className="mt-0.5 h-4.5 w-4.5 shrink-0 text-[var(--ink-secondary)]"
                aria-hidden="true"
              />
              <div className="space-y-1">
                <p className="text-xs font-semibold text-[var(--ink-secondary)]">
                  Tidak dijawab (Abstain terstruktur)
                </p>
                <p className="text-sm leading-relaxed text-[var(--ink-primary)]">
                  {response.abstain_reason ||
                    "Informasi tidak ditemukan pada passage RPS UNS yang terverifikasi."}
                </p>
              </div>
            </div>
          )}

          {/* Clickable Verbatim Citations Strip */}
          {response.citations.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
              {response.citations.map((cit, idx) => {
                const key = citationKey(response.trace_id, idx);
                const selected = isSelectedTrace && selectedCitationKey === key;
                return (
                  <button
                    key={key}
                    type="button"
                    aria-pressed={selected}
                    onClick={() => onSelectCitation(response, cit, idx)}
                    className={cn(
                      "inline-flex cursor-pointer items-center gap-1.5 rounded-full border px-3 py-1 text-xs transition-colors min-h-7",
                      selected
                        ? "border-[var(--brand-navy)] bg-[var(--citation-bg)] text-[var(--ink-primary)]"
                        : "border-[var(--border-subtle)] bg-[var(--surface-inset)] text-[var(--ink-secondary)] hover:border-[var(--citation-border)] hover:text-[var(--ink-primary)]"
                    )}
                  >
                    <Quote className="h-3 w-3 text-[var(--brand-navy)]" aria-hidden="true" />
                    <span className="font-code font-semibold text-[var(--citation-gold)]">
                      {cit.marker}
                    </span>
                    <span className="max-w-[180px] truncate font-medium text-[var(--ink-primary)]">
                      {cit.nama_mk || cit.doc_id}
                    </span>
                    {cit.kode_fakultas && (
                      <span className="font-code text-[10px] text-[var(--ink-muted)]">
                        {cit.kode_fakultas}
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
          )}

          {/* Quiet ChatGPT-style Action Row */}
          <div className="flex flex-wrap items-center gap-1 pt-0.5 text-xs text-[var(--ink-muted)]">
            {isSupported && <CopyButton text={response.answer} label="Salin" />}

            <button
              type="button"
              onClick={() => onInspectTrace(response, "citations")}
              className="inline-flex cursor-pointer items-center gap-1 rounded-md px-2 py-1 text-xs text-[var(--ink-secondary)] transition-colors hover:bg-[var(--surface-subtle)] hover:text-[var(--ink-primary)] min-h-7"
            >
              <Quote className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Sumber ({response.retrieved.length})</span>
            </button>

            {totalClaims > 0 && (
              <button
                type="button"
                onClick={() => onInspectTrace(response, "verification")}
                className="inline-flex cursor-pointer items-center gap-1 rounded-md px-2 py-1 text-xs text-[var(--ink-secondary)] transition-colors hover:bg-[var(--surface-subtle)] hover:text-[var(--ink-primary)] min-h-7"
              >
                <ShieldCheck className="h-3.5 w-3.5 text-[var(--status-ok-fg)]" aria-hidden="true" />
                <span>
                  NLI {supportedClaims}/{totalClaims}
                </span>
              </button>
            )}

            <button
              type="button"
              onClick={() => onInspectTrace(response, "trace")}
              className="inline-flex cursor-pointer items-center gap-1 rounded-md px-2 py-1 text-xs text-[var(--ink-secondary)] transition-colors hover:bg-[var(--surface-subtle)] hover:text-[var(--ink-primary)] min-h-7"
            >
              <FileSearch className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Trace</span>
            </button>

            <span className="ml-auto font-code text-[11px] text-[var(--ink-muted)]">
              {(response.latency_ms.total_ms / 1000).toFixed(2)} dtk
            </span>
          </div>
        </div>
      </div>
    </article>
  );
}
