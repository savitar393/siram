import { Snowflake, X } from "lucide-react";
import * as React from "react";

interface Particle {
  x: number;
  y: number;
  r: number;
  vy: number;
  vx: number;
  phase: number;
  swayAmp: number;
  swayFreq: number;
  alpha: number;
}

/** Smooth 60fps canvas snowfall hovering above composer (always animates, bypassing OS reduced-motion) */
function AnimatedSnowCanvas({ theme }: { theme: "light" | "dark" }) {
  const canvasRef = React.useRef<HTMLCanvasElement | null>(null);

  React.useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let rafId = 0;
    let width = 0;
    let height = 0;
    let particles: Particle[] = [];

    const makeParticle = (w: number, h: number, randomY: boolean): Particle => {
      const depth = 0.45 + Math.random() * 0.55;
      return {
        x: Math.random() * w,
        y: randomY ? Math.random() * h : -4 - Math.random() * 14,
        r: (0.95 + Math.random() * 1.65) * depth,
        vy: (12 + Math.random() * 18) * depth, // gentle px/sec
        vx: (Math.random() - 0.5) * 6,
        phase: Math.random() * Math.PI * 2,
        swayAmp: 6 + Math.random() * 10,
        swayFreq: 0.6 + Math.random() * 0.9,
        alpha: (0.4 + Math.random() * 0.5) * depth,
      };
    };

    const resize = () => {
      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      width = Math.max(1, rect.width);
      height = Math.max(1, rect.height);
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const targetCount = Math.max(24, Math.min(44, Math.round(width / 19)));
      if (particles.length === 0) {
        particles = Array.from({ length: targetCount }, () => makeParticle(width, height, true));
      }
    };

    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(canvas);

    let lastTs = performance.now();
    const tick = (now: number) => {
      const dt = Math.min(0.05, Math.max(0.001, (now - lastTs) / 1000));
      lastTs = now;
      const tSec = now / 1000;

      ctx.clearRect(0, 0, width, height);
      const isDark = theme === "dark";
      const rgb = isDark ? "232, 244, 255" : "59, 130, 246";
      const glowRgb = isDark ? "186, 230, 253" : "147, 197, 253";

      for (let i = 0; i < particles.length; i++) {
        const p = particles[i];
        p.y += p.vy * dt;
        p.x += (p.vx + Math.sin(tSec * p.swayFreq + p.phase) * p.swayAmp * 0.35) * dt;

        if (p.y > height + 4) {
          particles[i] = makeParticle(width, height, false);
          continue;
        }
        if (p.x < -6) p.x = width + 4;
        if (p.x > width + 6) p.x = -4;

        // Smooth fade-in at top 22% and soft fade-out right into the snowcap at bottom 15%
        const topFade = Math.min(1, Math.max(0, p.y / (height * 0.24)));
        const botFade = Math.min(1, Math.max(0, (height - p.y) / (height * 0.14)));
        const finalAlpha = p.alpha * topFade * botFade * (isDark ? 0.95 : 0.72);
        if (finalAlpha <= 0.01) continue;

        ctx.beginPath();
        ctx.arc(p.x, p.y, p.r * 2.1, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(${glowRgb}, ${finalAlpha * 0.22})`;
        ctx.fill();

        ctx.beginPath();
        ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(${rgb}, ${finalAlpha})`;
        ctx.fill();
      }

      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);
    return () => {
      window.cancelAnimationFrame(rafId);
      ro.disconnect();
    };
  }, [theme]);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="pointer-events-none absolute -top-28 inset-x-1 bottom-0 h-[126px] w-[calc(100%-8px)]"
    />
  );
}

export function WinterSnowCanopy({
  visible,
  onToggle,
  theme,
}: {
  visible: boolean;
  onToggle: () => void;
  theme: "light" | "dark";
}) {
  return (
    <div className="pointer-events-none relative w-full">
      {/* Discrete Hide/Show snow pill floating above top-right */}
      <div className="mb-2 flex justify-end pr-1">
        <button
          type="button"
          onClick={onToggle}
          className="pointer-events-auto inline-flex cursor-pointer items-center gap-1.5 rounded-full border border-[var(--border-subtle)] bg-[var(--surface-card)]/75 px-2.5 py-1 text-[11px] font-medium text-[var(--ink-muted)] backdrop-blur-md transition-colors hover:border-[var(--border-strong)] hover:text-[var(--ink-primary)]"
        >
          {visible ? (
            <>
              <span>Sembunyikan salju</span>
              <X className="h-3 w-3" aria-hidden="true" />
            </>
          ) : (
            <>
              <Snowflake className="h-3 w-3 text-[var(--brand-sky)]" aria-hidden="true" />
              <span>Tampilkan salju</span>
            </>
          )}
        </button>
      </div>

      {visible && <AnimatedSnowCanvas theme={theme} />}
    </div>
  );
}

/** Organic snowdrift cap resting cleanly along the top edge of the composer dock */
export function WinterSnowCap() {
  return (
    <div
      aria-hidden="true"
      className="pointer-events-none absolute -top-[9px] inset-x-4 z-10 h-[12px] overflow-visible"
    >
      <svg
        viewBox="0 0 720 16"
        preserveAspectRatio="none"
        className="winter-snowcap-svg h-full w-full"
      >
        <defs>
          <linearGradient id="siram-snowcap-grad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="var(--snow-cap-top)" />
            <stop offset="100%" stopColor="var(--snow-cap-bottom)" />
          </linearGradient>
        </defs>
        <path
          d="M 4,14.5 C 14,8.5 28,7.2 44,9 C 60,10.8 74,6.4 96,7.6 C 118,8.8 134,5.2 158,7.2 C 180,9 196,5.8 222,6.8 C 246,7.8 264,4.4 292,6.6 C 318,8.6 336,4.8 364,6.2 C 392,7.6 410,4.6 438,6.5 C 464,8.2 482,5.2 510,6.8 C 538,8.4 558,5.2 586,7 C 612,8.8 632,6 658,7.5 C 680,8.8 696,7.4 713,11.2 C 716.5,12 718,13.4 718,14.8 L 2,14.8 Z"
          fill="url(#siram-snowcap-grad)"
          stroke="var(--snow-cap-rim)"
          strokeWidth="0.6"
        />
      </svg>
    </div>
  );
}

/** Photorealistic organic windowpane frost textures along right & bottom-left inner glass */
export function WinterFrostCorners({ theme }: { theme: "light" | "dark" }) {
  const isDark = theme === "dark";
  return (
    <div
      aria-hidden="true"
      className="winter-frost-layer pointer-events-none absolute inset-0 overflow-hidden rounded-[inherit]"
    >
      <img
        src={isDark ? "/brand/frost_right_dark.png" : "/brand/frost_right_light.png"}
        alt=""
        className="pointer-events-none absolute right-0 top-0 h-full w-[220px] select-none object-cover object-right opacity-85"
      />
      <img
        src={isDark ? "/brand/frost_left_dark.png" : "/brand/frost_left_light.png"}
        alt=""
        className="pointer-events-none absolute bottom-0 left-0 h-full w-[170px] select-none object-cover object-left-bottom opacity-75"
      />
    </div>
  );
}
