import {
  ArrowRight,
  CalendarClock,
  CheckCircle2,
  Database,
  ExternalLink,
  FileSearch,
  Filter,
  Layers,
  Quote,
  ShieldCheck,
  Sparkles,
  Wrench,
  Zap,
} from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import type { HealthResponse } from "@/types/api";

interface OverviewPageProps {
  health: HealthResponse | null;
  onOpenWorkspace: () => void;
  onOpenAdmin: () => void;
}

const FEATURES = [
  {
    icon: Layers,
    title: "Hybrid Retrieval & BGE Rerank",
    description:
      "Menggabungkan vektor dense multilingual-e5-small, BM25 RRF ternormalisasi, dan BAAI/bge-reranker-v2-m3 pada chunk section_aware.",
  },
  {
    icon: Quote,
    title: "Sitasi Verbatim Klik-Interaktif",
    description:
      "Setiap pernyataan penting tertaut langsung ke doc_id, fakultas, prodi, seksi chunk, versi RPS, dan kutipan asli yang bisa diaudit.",
  },
  {
    icon: ShieldCheck,
    title: "Verifier NLI mDeBERTa-v3",
    description:
      "Memeriksa entailment per klaim secara independen, memangkas klaim tak didukung, dan memaksa abstain bila tidak ada bukti.",
  },
  {
    icon: Filter,
    title: "Filter Query-Side & Guard RT04",
    description:
      "Filter prodi dan fakultas query-side dipadukan dengan guard anti-injeksi serta penapisan penanda bukti palsu [S1] pada lapis serving.",
  },
  {
    icon: Wrench,
    title: "Guarded Agent B6 & 3 Fallback",
    description:
      "Induk B4 dengan 4 tool read-only inti (maks. 3 langkah, 4.000 token bukti), dilengkapi fallback ke B4, abstain terstruktur, dan top-3 passage.",
  },
  {
    icon: Database,
    title: "Korpus v1.1 Bersih 0 PII",
    description:
      "Seluruh 6.291 dokumen RPS, indeks Qdrant, dan benchmark v1.1 terverifikasi bebas NIP, email, nomor telepon, dan path sensitif.",
  },
];

const UNS_FACULTIES = [
  { code: "FATISDA", name: "Teknologi Informasi & Sains Data" },
  { code: "FT", name: "Teknik" },
  { code: "FK", name: "Kedokteran" },
  { code: "FKIP", name: "Keguruan & Ilmu Pendidikan" },
  { code: "FH", name: "Hukum" },
  { code: "FEB", name: "Ekonomi & Bisnis" },
  { code: "FMIPA", name: "MIPA" },
  { code: "SV", name: "Sekolah Vokasi" },
  { code: "FAPERTA", name: "Pertanian" },
  { code: "FISIP", name: "Ilmu Sosial & Politik" },
  { code: "FIB", name: "Ilmu Budaya" },
];

export function OverviewPage({ health, onOpenWorkspace, onOpenAdmin }: OverviewPageProps) {
  const docCount = health?.corpus_docs
    ? health.corpus_docs.toLocaleString("id-ID")
    : "6.291";

  return (
    <div className="flex min-h-dvh flex-col bg-[var(--surface-canvas)] text-[var(--ink-primary)]">
      {/* Standalone Top Bar for Separate Overview Route (#/ikhtisar) */}
      <header className="sticky top-0 z-20 border-b border-white/15 bg-[#153075]/95 px-6 py-3 text-white backdrop-blur-md">
        <div className="mx-auto flex max-w-[1220px] items-center justify-between gap-4">
          <button
            type="button"
            onClick={onOpenWorkspace}
            className="inline-flex cursor-pointer items-center gap-2.5 text-sm font-bold tracking-tight text-white"
          >
            <img
              src="/brand/siram_app_icon.png"
              alt=""
              aria-hidden="true"
              className="h-7 w-7 rounded-lg object-contain"
            />
            <span className="font-editorial text-base font-bold">SIRAM</span>
          </button>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onOpenAdmin}
              className="cursor-pointer rounded-full border border-white/25 px-3.5 py-1.5 text-xs font-medium text-sky-100 transition-colors hover:bg-white/10 hover:text-white"
            >
              Konsol Admin
            </button>
            <button
              type="button"
              onClick={onOpenWorkspace}
              className="cursor-pointer rounded-full bg-white px-4 py-1.5 text-xs font-bold text-[#153075] shadow-xs transition-colors hover:bg-sky-50"
            >
              Buka Chatbot
            </button>
          </div>
        </div>
      </header>

      {/* 1. Enterprise Azure Hero Band */}
      <section className="hero-azure-band relative overflow-hidden text-white">
        <div className="mx-auto grid max-w-[1220px] grid-cols-1 items-center gap-10 px-6 pb-24 pt-12 lg:grid-cols-12 lg:pb-28 lg:pt-16">
          <div className="space-y-6 lg:col-span-6">
            <div className="inline-flex items-center gap-2 rounded-full border border-white/25 bg-white/15 px-3.5 py-1 text-xs font-medium text-white backdrop-blur-xs">
              <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Sistem RAG Akademik Terverifikasi · Korpus {docCount} RPS UNS</span>
            </div>

            <h2 className="font-editorial text-3xl font-bold leading-[1.15] tracking-tight sm:text-4xl lg:text-[42px]">
              Ubah ribuan dokumen RPS menjadi jawaban akademik terverifikasi
            </h2>

            <p className="max-w-[52ch] text-base leading-relaxed text-sky-50/95">
              SIRAM membantu mahasiswa dan dosen menelusuri bobot SKS, CPL/CPMK, perbandingan
              antar program studi, serta versi efektif RPS Universitas Sebelas Maret dengan bukti
              sitasi verbatim dan guardrails anti-halusinasi.
            </p>

            <div className="flex flex-wrap items-center gap-3 pt-1">
              <button
                type="button"
                onClick={onOpenWorkspace}
                className="inline-flex h-11 cursor-pointer items-center gap-2 rounded-full bg-[#0f2b6b] px-6 text-sm font-semibold text-white shadow-lg shadow-blue-950/25 transition-colors hover:bg-[#173a8a]"
              >
                <span>Buka Asisten RPS</span>
                <ArrowRight className="h-4 w-4" aria-hidden="true" />
              </button>
              <a
                href="/docs"
                target="_blank"
                rel="noreferrer"
                className="inline-flex h-11 items-center gap-1.5 rounded-full border border-white/35 bg-white/10 px-5 text-sm font-medium text-white backdrop-blur-xs transition-colors hover:bg-white/20"
              >
                <span>Swagger API /docs</span>
                <ExternalLink className="h-3.5 w-3.5" aria-hidden="true" />
              </a>
            </div>
          </div>

          {/* Right: Signature Floating Hub Diagram with Official SIRAM Vector Logo */}
          <div className="lg:col-span-6">
            <div className="mx-auto flex max-w-[480px] flex-col items-center">
              {/* Top 3 Source Nodes */}
              <div className="grid w-full max-w-[340px] grid-cols-3 gap-3">
                {[
                  { icon: Database, label: "6.291 RPS" },
                  { icon: Filter, label: "Filter Prodi" },
                  { icon: FileSearch, label: "Hybrid+BGE" },
                ].map((node) => {
                  const Icon = node.icon;
                  return (
                    <div
                      key={node.label}
                      className="flex flex-col items-center justify-center rounded-2xl bg-white/95 px-2.5 py-3 text-center text-[#1e3a8a] shadow-md shadow-blue-950/15"
                    >
                      <Icon className="h-4.5 w-4.5 text-[#2563eb]" aria-hidden="true" />
                      <span className="mt-1 text-[11px] font-bold tracking-tight">
                        {node.label}
                      </span>
                    </div>
                  );
                })}
              </div>

              {/* Vertical connector */}
              <div className="h-6 w-0.5 bg-white/45" aria-hidden="true" />

              {/* Center Official SIRAM PNG Lockup Medallion */}
              <div className="relative rounded-3xl border border-white/80 bg-white px-6 py-5 shadow-2xl shadow-blue-950/25">
                <img
                  src="/brand/siram_logo.png"
                  alt="Logo resmi SIRAM — Sistem Informasi Rencana Akademik Mahasiswa"
                  className="block h-[58px] w-auto object-contain sm:h-[68px]"
                />
              </div>

              {/* Branch connector */}
              <div className="h-5 w-0.5 bg-white/45" aria-hidden="true" />
              <div className="h-0.5 w-[78%] bg-white/45" aria-hidden="true" />

              {/* Bottom 4 Output Pillars */}
              <div className="mt-3 grid w-full grid-cols-2 gap-2.5 sm:grid-cols-4">
                {[
                  { icon: Quote, label: "Sitasi Verbatim" },
                  { icon: CalendarClock, label: "Validitas Waktu" },
                  { icon: CheckCircle2, label: "Verifier NLI" },
                  { icon: ShieldCheck, label: "Abstain Aman" },
                ].map((out) => {
                  const Icon = out.icon;
                  return (
                    <div
                      key={out.label}
                      className="flex flex-col items-center rounded-2xl border border-white/25 bg-white/15 px-2 py-3 text-center backdrop-blur-xs"
                    >
                      <div className="flex h-8 w-8 items-center justify-center rounded-full bg-white text-[#2563eb] shadow-xs">
                        <Icon className="h-4 w-4" aria-hidden="true" />
                      </div>
                      <span className="mt-2 text-[11px] font-semibold leading-tight text-white">
                        {out.label}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        </div>

        {/* Bottom Organic Wave Divider */}
        <svg
          aria-hidden="true"
          viewBox="0 0 1440 90"
          preserveAspectRatio="none"
          className="-mb-px block h-14 w-full sm:h-20"
        >
          <path
            d="M0,32 C320,104 1060,-18 1440,56 L1440,90 L0,90 Z"
            fill="var(--surface-canvas)"
          />
        </svg>
      </section>

      {/* 2. How SIRAM Works (3-Step Pipeline on Clean Airy Canvas) */}
      <section className="mx-auto w-full max-w-[1140px] px-6 py-14">
        <div className="flex flex-col items-center text-center">
          <div className="flex h-10 w-10 items-center justify-center rounded-full bg-[#38bdf8]/20 text-[#0284c7]">
            <Zap className="h-5 w-5" aria-hidden="true" />
          </div>
          <h2 className="mt-3 font-editorial text-2xl font-bold tracking-tight text-[var(--ink-primary)] sm:text-3xl">
            Bagaimana SIRAM bekerja?
          </h2>
          <p className="mt-2 max-w-[56ch] text-sm text-[var(--ink-secondary)]">
            Alur end-to-end yang terukur dari ekstraksi filter program studi hingga verifikasi
            setiap klaim jawaban dan pencatatan trace JSONL.
          </p>
        </div>

        <div className="mt-10 grid grid-cols-1 gap-6 md:grid-cols-3">
          {[
            {
              step: "01",
              tag: "B4 · Retrieval Adaptif",
              title: "Ambil passage RPS presisi",
              desc: "Ekstraktor query-side mengunci fakultas & prodi secara ketat, lalu hybrid dense+BM25 dan BGE reranker menyaring chunk section_aware.",
              preview: "filters: {fakultas: 'SV', prodi: 'Komunikasi Terapan'}",
            },
            {
              step: "02",
              tag: "A3 · Verifier NLI mDeBERTa-v3",
              title: "Verifikasi & pangkas klaim",
              desc: "mDeBERTa-v3 menilai entailment setiap klaim terhadap passage kutipan (tau=0,50, check_attribution=False) dan memangkas kalimat tak didukung.",
              preview: "entailment: 0.960 · tau=0.50 · prune_answer: ON",
            },
            {
              step: "03",
              tag: "B6 · Guardrails & Trace",
              title: "Sajikan bukti & jejak audit",
              desc: "Jawaban menampilkan sitasi verbatim, penanda valid_time, serta fallback terstruktur bila bukti kurang atau LLM timeout.",
              preview: "verdict: supported · valid_time: 2026-v2 · trace logged",
            },
          ].map((col) => (
            <div
              key={col.step}
              className="enterprise-card flex flex-col rounded-2xl border border-[var(--border-subtle)] bg-[var(--surface-card)] p-6"
            >
              <div className="flex items-center justify-between gap-2">
                <Badge variant="citation" className="font-code">
                  {col.tag}
                </Badge>
                <span className="font-code text-xs font-semibold text-[var(--ink-muted)]">
                  {col.step}
                </span>
              </div>
              <div className="mt-4 rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-inset)] px-3.5 py-3 font-code text-[11px] text-[var(--brand-navy)]">
                {col.preview}
              </div>
              <h3 className="mt-5 font-editorial text-lg font-bold text-[var(--ink-primary)]">
                {col.title}
              </h3>
              <p className="mt-2 text-sm leading-relaxed text-[var(--ink-secondary)]">{col.desc}</p>
            </div>
          ))}
        </div>
      </section>

      {/* 3. Curved Azure Feature Band (6 Pure White Elevated Cards) */}
      <section className="feature-azure-band relative overflow-hidden text-white">
        <svg
          aria-hidden="true"
          viewBox="0 0 1440 72"
          preserveAspectRatio="none"
          className="-mt-px block h-12 w-full sm:h-16"
        >
          <path
            d="M0,0 L1440,0 L1440,30 C1020,74 420,74 0,30 Z"
            fill="var(--surface-canvas)"
          />
        </svg>

        <div className="px-6 pb-16 pt-8">
          <div className="mx-auto max-w-[1140px]">
            <div className="flex flex-col items-center text-center">
              <div className="flex h-10 w-10 items-center justify-center rounded-full bg-white/20 text-white">
                <CheckCircle2 className="h-5 w-5" aria-hidden="true" />
              </div>
              <h2 className="mt-3 font-editorial text-2xl font-bold tracking-tight sm:text-3xl">
                Kemampuan Inti SIRAM
              </h2>
              <p className="mt-1.5 max-w-[54ch] text-sm text-sky-50/90">
                Dirancang dengan standar evaluasi ilmiah dan kesiapan serving produksi lokal.
              </p>
            </div>

            <div className="mt-10 grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-3">
              {FEATURES.map((feat) => {
                const Icon = feat.icon;
                return (
                  <div
                    key={feat.title}
                    className="enterprise-elevated rounded-2xl bg-[var(--surface-card)] p-6 text-[var(--ink-primary)]"
                  >
                    <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-[var(--citation-bg)] text-[var(--brand-navy)]">
                      <Icon className="h-5 w-5" aria-hidden="true" />
                    </div>
                    <h3 className="mt-4 font-editorial text-base font-bold text-[var(--ink-primary)]">
                      {feat.title}
                    </h3>
                    <p className="mt-1.5 text-xs leading-relaxed text-[var(--ink-secondary)]">
                      {feat.description}
                    </p>
                  </div>
                );
              })}
            </div>
          </div>
        </div>

        <svg
          aria-hidden="true"
          viewBox="0 0 1440 72"
          preserveAspectRatio="none"
          className="-mb-px block h-12 w-full sm:h-16"
        >
          <path
            d="M0,72 L0,42 C420,-4 1020,-4 1440,42 L1440,72 Z"
            fill="var(--surface-canvas)"
          />
        </svg>
      </section>

      {/* 4. Institutional Scope Strip (11 UNS Faculties) */}
      <section className="mx-auto w-full max-w-[1140px] px-6 py-14 text-center">
        <p className="text-xs font-semibold uppercase tracking-widest text-[var(--brand-navy)]">
          Cakupan Korpus Terindeks
        </p>
        <h2 className="mt-2 font-editorial text-2xl font-bold text-[var(--ink-primary)]">
          11 Fakultas Universitas Sebelas Maret
        </h2>
        <p className="mt-1.5 text-sm text-[var(--ink-secondary)]">
          {docCount} dokumen RPS v1.1 · 122 pasangan fakultas-prodi · pemisahan evaluasi ID &amp;
          OOD (FEB, FH, FMIPA).
        </p>

        <div className="mt-8 flex flex-wrap items-center justify-center gap-2.5">
          {UNS_FACULTIES.map((fak) => (
            <div
              key={fak.code}
              className="enterprise-card inline-flex items-center gap-2 rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-card)] px-3.5 py-2 text-xs"
            >
              <span className="font-code font-bold text-[var(--brand-navy)]">{fak.code}</span>
              <span className="text-[var(--ink-secondary)]">{fak.name}</span>
            </div>
          ))}
        </div>
      </section>

      {/* 5. Bottom CTA Band & Enterprise Footer */}
      <section className="hero-azure-band mt-4 text-white">
        <div className="mx-auto flex max-w-[1140px] flex-col items-start justify-between gap-6 px-6 py-12 sm:flex-row sm:items-center">
          <div>
            <h2 className="font-editorial text-2xl font-bold tracking-tight">
              Siap mencoba pencarian RPS dengan verifikasi NLI?
            </h2>
            <p className="mt-1 text-sm text-sky-50/90">
              Uji pertanyaan sederhana, multi-hop, temporal, out-of-scope, serta simulasi 3 jalur
              fallback langsung di ruang kerja.
            </p>
          </div>
          <Button
            onClick={onOpenWorkspace}
            className="h-11 shrink-0 rounded-full bg-white px-6 text-sm font-bold text-[#1e40af] shadow-md hover:bg-sky-50"
          >
            <span>Mulai Tanya RPS</span>
            <ArrowRight className="h-4 w-4" aria-hidden="true" />
          </Button>
        </div>

        <footer className="border-t border-white/15 bg-[#172554]/60 px-6 py-4">
          <div className="mx-auto flex max-w-[1140px] flex-wrap items-center justify-between gap-4 text-xs text-sky-100/90">
            <div className="flex items-center gap-2.5">
              <img
                src="/brand/siram_app_icon.png"
                alt=""
                aria-hidden="true"
                className="h-7 w-7 rounded-lg object-contain"
              />
              <span className="font-editorial font-bold tracking-wide text-white">SIRAM</span>
              <span className="text-sky-200/80">· Kelompok 4 NLP/IR · UNS</span>
            </div>
            <div className="flex items-center gap-4">
              <button
                type="button"
                onClick={onOpenWorkspace}
                className="cursor-pointer font-medium text-sky-100 underline-offset-4 hover:text-white hover:underline"
              >
                Asisten RPS
              </button>
              <a
                href="/docs"
                target="_blank"
                rel="noreferrer"
                className="font-medium text-sky-100 underline-offset-4 hover:text-white hover:underline"
              >
                Swagger /docs
              </a>
            </div>
          </div>
        </footer>
      </section>
    </div>
  );
}
