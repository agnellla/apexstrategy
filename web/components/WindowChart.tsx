"use client";

import { useState } from "react";
import type { WindowPoint } from "@/lib/types";
import { useSize } from "@/lib/hooks";
import { planLabel, signed } from "@/lib/data";

/**
 * The pit window: for each lap you could box on, the best plan that starts with a stop on
 * that lap, as seconds gained against what the car actually did. Up is better.
 *
 * The shaded band is every lap the simulation cannot tell apart from the best one, which
 * is why it is usually asymmetric: boxing a lap early costs little, boxing late falls away.
 */
export function WindowChart({
  points,
  bestLap,
  windowLaps,
  executedLap,
}: {
  points: WindowPoint[];
  bestLap: number;
  windowLaps: number[];
  executedLap: number | null;
}) {
  const [ref, { w }] = useSize<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const h = 260;
  const m = { t: 22, r: 14, b: 30, l: 44 };
  const pts = [...points].sort((a, b) => a.lap - b.lap);
  if (!pts.length) return null;

  const laps = pts.map((p) => p.lap);
  const gains = pts.map((p) => -p.delta_s);
  const lo = Math.min(0, ...gains);
  const hi = Math.max(0, ...gains);
  const pad = (hi - lo) * 0.12 || 1;
  const x0 = Math.min(...laps) - 0.5;
  const x1 = Math.max(...laps) + 0.5;
  const pw = Math.max(10, w - m.l - m.r);
  const ph = h - m.t - m.b;
  const X = (l: number) => m.l + ((l - x0) / (x1 - x0)) * pw;
  const Y = (g: number) => m.t + (1 - (g - (lo - pad)) / (hi - lo + 2 * pad)) * ph;

  const line = pts.map((p, i) => `${i ? "L" : "M"}${X(p.lap).toFixed(1)},${Y(-p.delta_s).toFixed(1)}`).join("");
  const area = `${line}L${X(pts[pts.length - 1].lap).toFixed(1)},${Y(0)}L${X(pts[0].lap).toFixed(1)},${Y(0)}Z`;
  const wl = windowLaps.length ? [Math.min(...windowLaps), Math.max(...windowLaps)] : [bestLap, bestLap];
  // Label the best lap first, then any lap far enough from every label already placed.
  const showLabel = new Set<number>([bestLap]);
  for (const p of pts) {
    if ([...showLabel].every((l) => Math.abs(X(l) - X(p.lap)) >= 38)) showLabel.add(p.lap);
  }
  const yTicks = niceTicks(lo - pad, hi + pad, 4);
  const hp = hover !== null ? pts.find((p) => p.lap === hover) : null;

  return (
    <div
      ref={ref}
      className="fig"
      style={{ height: h }}
      onMouseLeave={() => setHover(null)}
      onMouseMove={(e) => {
        const r = e.currentTarget.getBoundingClientRect();
        const lap = Math.round(x0 + ((e.clientX - r.left - m.l) / pw) * (x1 - x0));
        setHover(laps.includes(lap) ? lap : null);
      }}
    >
      {w > 0 && (
        <svg width={w} height={h} role="img" aria-label={`Seconds gained by pit lap, best at lap ${bestLap}`}>
          <defs>
            <linearGradient id="wfill" x1="0" x2="0" y1="0" y2="1">
              <stop offset="0" stopColor="var(--accent)" stopOpacity="0.22" />
              <stop offset="1" stopColor="var(--accent)" stopOpacity="0" />
            </linearGradient>
          </defs>
          <rect x={X(wl[0] - 0.5)} y={m.t} width={X(wl[1] + 0.5) - X(wl[0] - 0.5)} height={ph} fill="var(--accent-soft)" rx={6} />
          {yTicks.map((t) => (
            <g key={t}>
              <line x1={m.l} x2={w - m.r} y1={Y(t)} y2={Y(t)} stroke={t === 0 ? "var(--rule-strong)" : "var(--rule)"} />
              <text x={m.l - 8} y={Y(t) + 4} textAnchor="end">
                {t > 0 ? `+${t}` : t}s
              </text>
            </g>
          ))}
          {pts.map((p) =>
            showLabel.has(p.lap) ? (
              <text key={p.lap} x={X(p.lap)} y={h - 8} textAnchor="middle" style={p.lap === bestLap ? { fill: "var(--ink)", fontWeight: 600 } : undefined}>
                L{p.lap}
              </text>
            ) : null,
          )}
          <path d={area} fill="url(#wfill)" />
          <path d={line} fill="none" stroke="var(--accent)" strokeWidth={2.25} strokeLinejoin="round" className="trace" pathLength={1} />
          {executedLap && executedLap >= x0 && executedLap <= x1 && (
            <g>
              <line x1={X(executedLap)} x2={X(executedLap)} y1={m.t} y2={m.t + ph} stroke="var(--ink-3)" strokeDasharray="3 4" />
              <text x={X(executedLap) + 6} y={m.t + 10} style={{ fill: "var(--ink-2)" }}>
                team boxed
              </text>
            </g>
          )}
          <circle cx={X(bestLap)} cy={Y(-(pts.find((p) => p.lap === bestLap)?.delta_s ?? 0))} r={5.5} fill="var(--surface)" stroke="var(--accent)" strokeWidth={2.5} />
          {hp && (
            <g>
              <line x1={X(hp.lap)} x2={X(hp.lap)} y1={m.t} y2={m.t + ph} stroke="var(--ink)" strokeOpacity={0.25} />
              <circle cx={X(hp.lap)} cy={Y(-hp.delta_s)} r={4} fill="var(--ink)" />
            </g>
          )}
        </svg>
      )}
      {hp && (
        <div className="tip" style={{ left: X(hp.lap), top: Y(-hp.delta_s) }}>
          Box L{hp.lap}: {signed(-hp.delta_s)}s vs as run
          <br />
          <span style={{ opacity: 0.7 }}>{planLabel(hp.label)}</span>
        </div>
      )}
      <style>{`.trace{stroke-dasharray:1;stroke-dashoffset:0;animation:trace 1.1s var(--ease)}@keyframes trace{from{stroke-dashoffset:1}}`}</style>
    </div>
  );
}

export function niceTicks(lo: number, hi: number, n: number) {
  const span = hi - lo || 1;
  const raw = span / n;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map((k) => k * mag).find((s) => span / s <= n + 0.5) ?? mag * 10;
  const out: number[] = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-9; t += step) out.push(Number(t.toFixed(6)));
  return out;
}
