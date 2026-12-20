import { ExternalLink, ShieldCheck } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
} from "@/components/ui/dialog";
import type { HealthResponse } from "@/types/api";

interface StatusModalProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  health: HealthResponse | null;
  healthError: string;
}

export function StatusModal({ open, onOpenChange, health, healthError }: StatusModalProps) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent>
        <div className="mb-4 flex items-center justify-center rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-inset)] px-4 py-3">
          <img
            src="/brand/siram_logo.png"
            alt="Logo SIRAM"
            className="h-11 w-auto object-contain [html[data-theme=dark]_&]:hidden"
          />
          <img
            src="/brand/siram_logo_dark.png"
            alt="Logo SIRAM"
            className="hidden h-11 w-auto object-contain [html[data-theme=dark]_&]:block"
          />
        </div>

        <DialogTitle>Status Layanan SIRAM</DialogTitle>
        <DialogDescription className="mt-1">
          Pemeriksaan langsung dari endpoint <code className="font-code">/v1/health</code>.
        </DialogDescription>

        {healthError ? (
          <div
            role="alert"
            className="mt-4 rounded-lg border border-[var(--status-err-border)] bg-[var(--status-err-bg)] p-3 text-sm text-[var(--status-err-fg)]"
          >
            {healthError}
          </div>
        ) : health ? (
          <div className="mt-4 space-y-4">
            <div className="grid grid-cols-2 gap-2.5 text-xs">
              <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--surface-inset)] p-3">
                <p className="text-[var(--ink-muted)]">Korpus RPS UNS v1.1</p>
                <p className="mt-0.5 font-code text-base font-semibold text-[var(--ink-primary)]">
                  {health.corpus_docs.toLocaleString("id-ID")} dokumen
                </p>
              </div>
              <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--surface-inset)] p-3">
                <p className="text-[var(--ink-muted)]">Mode Serving</p>
                <p className="mt-0.5 font-code text-base font-semibold uppercase text-[var(--ink-primary)]">
                  {health.serving_mode}
                </p>
              </div>
            </div>

            <div>
              <h2 className="text-xs font-semibold uppercase tracking-wide text-[var(--ink-muted)]">
                Komponen Pipeline
              </h2>
              <ul className="mt-2 space-y-2">
                {Object.entries(health.components).map(([name, info]) => (
                  <li
                    key={name}
                    className="flex items-start justify-between gap-3 rounded-lg border border-[var(--border-subtle)] p-2.5 text-xs"
                  >
                    <div className="min-w-0">
                      <p className="font-code font-medium text-[var(--ink-primary)]">{name}</p>
                      <p className="mt-0.5 text-[var(--ink-secondary)]">{info.detail}</p>
                    </div>
                    <Badge
                      variant={
                        info.status === "ready"
                          ? "supported"
                          : info.status === "replay"
                            ? "citation"
                            : "warning"
                      }
                    >
                      {info.status}
                    </Badge>
                  </li>
                ))}
              </ul>
            </div>

            <div>
              <h2 className="text-xs font-semibold uppercase tracking-wide text-[var(--ink-muted)]">
                Konfigurasi Tersedia
              </h2>
              <ul className="mt-2 space-y-1.5 text-xs">
                {Object.entries(health.available_configs).map(([key, cfg]) => (
                  <li
                    key={key}
                    className="flex items-start justify-between gap-3 rounded-md bg-[var(--surface-inset)] px-3 py-2"
                  >
                    <div>
                      <span className="font-semibold text-[var(--ink-primary)]">{cfg.label}</span>
                      <p className="text-[var(--ink-secondary)]">{cfg.note}</p>
                    </div>
                    <Badge
                      variant={
                        cfg.status === "recommended" || cfg.status === "calibrated"
                          ? "supported"
                          : cfg.status === "experimental"
                            ? "warning"
                            : "neutral"
                      }
                    >
                      {cfg.status === "recommended"
                        ? "Utama"
                        : cfg.status === "calibrated"
                          ? "Terkalibrasi"
                          : cfg.status === "experimental"
                            ? "Eksperimental"
                            : "Slot Preview"}
                    </Badge>
                  </li>
                ))}
              </ul>
            </div>

            <div className="flex items-center justify-between border-t border-[var(--border-subtle)] pt-3 text-xs">
              <span className="inline-flex items-center gap-1.5 text-[var(--ink-secondary)]">
                <ShieldCheck className="h-4 w-4 text-[var(--status-ok-fg)]" aria-hidden="true" />
                0 PII pada korpus dan indeks Qdrant v1.1
              </span>
              <a
                href="/docs"
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 font-semibold text-[var(--brand-navy)] underline-offset-4 hover:underline"
              >
                Buka Swagger /docs
                <ExternalLink className="h-3.5 w-3.5" aria-hidden="true" />
              </a>
            </div>
          </div>
        ) : (
          <p className="mt-4 text-sm text-[var(--ink-secondary)]">Memeriksa status layanan...</p>
        )}
      </DialogContent>
    </Dialog>
  );
}
