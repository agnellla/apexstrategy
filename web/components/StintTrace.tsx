"use client";

import { teamColor } from "@/lib/teams";
import { useId, useState } from "react";
import type { RacePayload } from "@/lib/types";
import { useSize } from "@/lib/hooks";
import { compoundColor, compoundName } from "./ui";

/**
 * One row per car, one bar per set of tyres. Every mark is observed timing data.
 *
 * A stop reads as a gap in the row rather than as a mark of its own, which matters for a
 * car that runs two stints on the same compound: the gap is the only sign it stopped.
 * Caution laps are shaded across the full height because a safety car hits every car at
 * once. In the hero the traces draw in from lap 1, so the first thing a visitor sees is
 * the race unfolding up to the moment a call has to be made.
 */
export function StintTrace({
  race,
  decisionLap,
  focus,
  animate = false,
  rowH = 14,
  showLabels = true,
  future = false,
  revealed = false,
}: {
  race: RacePayload;
  decisionLap?: number;
  focus?: string;
  animate?: boolean;
  rowH?: number;
  showLabels?: boolean;
  /** Veil everything after the decision lap: the engine is only ever shown the past. */
  future?: boolean;
  /** Lift the veil (the intro's reveal). The veil slides off to the right. */
  revealed?: boolean;
}) {
  const [ref, { w }] = useSize<HTMLDivElement>();
  const clip = useId().replace(/:/g, "");
  const [tip, setTip] = useState<{ x: number; y: number; text: string } | null>(null);

  const drivers = race.drivers.map((d) => d.code);
  const labelW = showLabels ? 50 : 0;
  const top = 26;
  const gap = Math.max(3, Math.round(rowH * 0.32));
  const h = top + drivers.length * (rowH + gap) + 4;
  const plotW = Math.max(10, w - labelW - 4);
  const x = (lap: number) => labelW + ((lap - 1) / race.total_laps) * plotW;
  const row = (code: string) => top + drivers.indexOf(code) * (rowH + gap);
  const ticks = [1, ...Array.from({ length: Math.floor(race.total_laps / 10) }, (_, i) => (i + 1) * 10)];
  const narrow = w < 520;

  return (
    <div ref={ref} className="fig" style={{ height: h }} onMouseLeave={() => setTip(null)}>
      {w > 0 && (
        <svg width={w} height={h} role="img" aria-label={`Tyre stints for ${drivers.length} cars over ${race.total_laps} laps`}>
          <defs>
            <clipPath id={clip}>
              <rect x={0} y={0} width={w} height={h} className={animate ? "draw-in" : undefined} />
            </clipPath>
          </defs>

          {ticks.map((t) =>
            (narrow && t % 20 !== 0 && t !== 1) ||
            (future && decisionLap && Math.abs(x(t) - x(decisionLap)) < (narrow ? 70 : 110)) ? null : (
              <g key={t}>
                <line x1={x(t)} x2={x(t)} y1={top - 6} y2={h} stroke="var(--rule)" strokeWidth={1} />
                <text x={x(t)} y={12} textAnchor="middle">
                  {t === 1 ? "Lap 1" : t}
                </text>
              </g>
            ),
          )}

          {race.caution_laps.map((l) => (
            <rect key={`c${l}`} x={x(l)} y={top - 6} width={plotW / race.total_laps} height={h - top + 6} fill="var(--caution)" />
          ))}

          <g clipPath={`url(#${clip})`}>
            {race.stints.map((s) => {
              const y = row(s.driver);
              if (y < top) return null;
              const x0 = x(s.start_lap);
              const x1 = x(s.end_lap + 1);
              const dim = focus && s.driver !== focus;
              const hard = s.compound === "HARD";
              return (
                <rect
                  key={`${s.driver}-${s.stint}`}
                  x={x0 + 1}
                  y={y}
                  width={Math.max(1, x1 - x0 - 2.5)}
                  height={rowH}
                  rx={Math.min(rowH / 2, 5)}
                  fill={compoundColor(s.compound)}
                  stroke={hard ? "var(--rule-strong)" : "none"}
                  strokeWidth={hard ? 0.75 : 0}
                  opacity={dim ? 0.28 : 1}
                  style={{ transition: "opacity .35s var(--ease)" }}
                  onMouseMove={(e) => {
                    const r = (e.currentTarget.ownerSVGElement as SVGSVGElement).getBoundingClientRect();
                    setTip({
                      x: e.clientX - r.left,
                      y: y,
                      text: `${s.driver}  ${compoundName(s.compound)}  L${s.start_lap}-L${s.end_lap}  (${s.laps} laps${s.censored ? ", to the flag" : ""})`,
                    });
                  }}
                />
              );
            })}
          </g>

          {showLabels &&
            drivers.map((d) => (
              <g key={d}>
              <rect x={0} y={row(d) + 1} width={3} height={Math.max(4, rowH - 2)} rx={1} fill={teamColor(race.drivers.find((r) => r.code === d)?.team)} />
              <text
                x={8}
                y={row(d) + rowH / 2 + 4}
                style={{ fill: focus === d ? "var(--ink)" : "var(--ink-3)", fontWeight: focus === d ? 600 : 400 }}
              >
                {d}
              </text>
              </g>
            ))}

          {future && decisionLap && (
            <g style={{ transition: "transform 1.1s var(--ease), opacity .9s var(--ease)", transform: revealed ? `translateX(${plotW}px)` : "none", opacity: revealed ? 0 : 1 }}>
            <g className={animate ? "fade-late" : undefined}>
              <rect x={x(decisionLap)} y={top - 6} width={labelW + plotW - x(decisionLap) + 4} height={h - top + 6} fill="var(--surface)" opacity={0.7} />
              <text x={x(decisionLap) - 8} y={12} textAnchor="end" style={{ fill: "var(--ink)" }}>
                {narrow ? "known" : `known at lap ${decisionLap}`}
              </text>
              <text x={x(decisionLap) + 8} y={12} style={{ fill: "var(--ink-3)" }}>
                {narrow ? "future" : "not yet raced"}
              </text>
            </g>
            </g>
          )}
          {decisionLap && (
            <g className={animate ? "fade-late" : undefined}>
              <line x1={x(decisionLap)} x2={x(decisionLap)} y1={top - 8} y2={h} stroke="var(--ink)" strokeWidth={1.5} />
              <rect x={x(decisionLap) - 1} y={top - 12} width={8} height={8} rx={2} fill="var(--accent)" />
            </g>
          )}
        </svg>
      )}
      {tip && (
        <div className="tip" style={{ left: tip.x, top: tip.y }}>
          {tip.text}
        </div>
      )}
      <style>{`
        .draw-in { transform-box: fill-box; transform-origin: left; animation: drawIn 2.4s var(--ease) .15s both; }
        .fade-late { animation: fadeLate .6s var(--ease) 1.4s both; }
        @keyframes drawIn { from { transform: scaleX(0.02); } to { transform: scaleX(1); } }
        @keyframes fadeLate { from { opacity: 0; } to { opacity: 1; } }
      `}</style>
    </div>
  );
}
