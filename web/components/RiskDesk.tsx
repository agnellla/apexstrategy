"use client";

import { useCallback, useMemo, useState } from "react";
import type { Decision } from "@/lib/types";
import { useSize, useTween } from "@/lib/hooks";
import { bands, choose, frontier, toPoints, type RiskPoint } from "@/lib/risk";
import { planLabel, signed } from "@/lib/data";
import { niceTicks } from "./WindowChart";

const LAM_MAX = 2;
const PRESETS = [
  { label: "Neutral", lam: 0 },
  { label: "Balanced", lam: 0.5 },
  { label: "Defensive", lam: 1.5 },
];

const nice = (l: string) => (l === "as executed" ? "Keep the plan as run" : planLabel(l));

/**
 * The risk desk: every simulated plan placed by its expected gain against its expected
 * shortfall (the mean of its worst tenth of outcomes against the plan as run), the same
 * two numbers a trading desk puts on a position. The engine ranks on the mean alone and
 * refuses to choose a risk preference for you; this panel lets you supply one and shows
 * exactly where the call changes.
 */
export function RiskDesk({ decision }: { decision: Decision }) {
  const [lam, setLam] = useState(0);

  const points = useMemo(() => {
    const pts = toPoints(decision.candidates);
    if (!pts.some((p) => p.isBaseline)) {
      // The plan as run is always a legal choice: zero gain and, being compared with itself,
      // zero shortfall. The engine omits it from the top 12 when it ranks lower.
      pts.push({ label: "as executed", gain: 0, shortfall: 0, pFaster: 0, se: 0, isBaseline: true });
    }
    return pts;
  }, [decision]);

  const front = useMemo(() => frontier(points), [points]);
  const strip = useMemo(() => bands(points, LAM_MAX), [points]);
  const pick = choose(points, lam);
  const engine = choose(points, 0);
  const changes = strip.length - 1;

  const fmt = useCallback((v: number) => `${signed(v)}s`, []);
  const gainRef = useTween(pick.gain, fmt);
  const sfRef = useTween(pick.shortfall, useCallback((v: number) => `${v.toFixed(2)}s`, []));

  return (
    <div className="risk-grid">
      <div className="card pad" style={{ display: "grid", gap: 14 }}>
        <div style={{ display: "flex", justifyContent: "space-between", gap: 12, flexWrap: "wrap", alignItems: "baseline" }}>
          <h3>Return against tail risk</h3>
          <span className="small">{points.length} plans · {front.length} on the frontier</span>
        </div>
        <Scatter points={points} front={front} pick={pick} lam={lam} />
        <p className="small">
          Up is more time gained on average. Right is a worse bad day: the mean loss in the
          worst 10% of simulations, measured against the plan the team actually ran (expected
          shortfall, or CVaR). Faded plans are dominated: another plan is both faster and safer.
        </p>
      </div>

      <div className="card pad" style={{ display: "grid", gap: 20, alignContent: "start" }}>
        <div className="field">
          <span>Risk appetite</span>
          <div className="seg" role="group" aria-label="Risk presets">
            {PRESETS.map((p) => (
              <button key={p.label} aria-pressed={Math.abs(lam - p.lam) < 1e-6} onClick={() => setLam(p.lam)}>
                {p.label}
              </button>
            ))}
          </div>
          <input
            type="range"
            min={0}
            max={LAM_MAX}
            step={0.01}
            value={lam}
            aria-label="Risk aversion, from neutral to defensive"
            style={{ ["--p" as string]: `${(lam / LAM_MAX) * 100}%` }}
            onChange={(e) => setLam(Number(e.target.value))}
          />
          <span className="small">
            Each second of expected shortfall costs <b className="num" style={{ color: "var(--ink)" }}>{lam.toFixed(2)}s</b> of
            average gain. At 0 this is the engine&rsquo;s own ranking.
          </span>
        </div>

        <div style={{ display: "grid", gap: 6 }}>
          <span className="small">The call at this appetite</span>
          <div style={{ fontSize: 22, fontWeight: 600, letterSpacing: "-0.02em", lineHeight: 1.2 }}>{nice(pick.label)}</div>
          <div className="kv">
            <div>
              <span>Expected gain</span>
              <b className="num" ref={gainRef} style={{ color: pick.gain >= 0 ? "var(--gain)" : "var(--loss)" }} />
            </div>
            <div>
              <span>Bad-tenth loss</span>
              <b className="num" ref={sfRef} />
            </div>
            <div>
              <span>Chance it is faster</span>
              <b className="num">{pick.isBaseline ? "n/a" : `${Math.round(pick.pFaster * 100)}%`}</b>
            </div>
          </div>
          {pick.label !== engine.label && (
            <p className="small" style={{ color: "var(--ink-2)" }}>
              You give up {(engine.gain - pick.gain).toFixed(2)}s on average to cut the bad-tenth loss by{" "}
              {(engine.shortfall - pick.shortfall).toFixed(2)}s, compared with the engine&rsquo;s pick.
            </p>
          )}
        </div>

        <div style={{ display: "grid", gap: 8 }}>
          <span className="small">
            {changes === 0
              ? "The same plan wins at every appetite here, so the call is robust to risk preference."
              : `The call changes ${changes} time${changes > 1 ? "s" : ""} between neutral and defensive.`}
          </span>
          <div className="strip" aria-hidden>
            {strip.map((b, i) => (
              <div
                key={b.label}
                title={`${nice(b.label)}: appetite ${b.from.toFixed(2)} to ${b.to.toFixed(2)}`}
                style={{
                  width: `${((b.to - b.from) / LAM_MAX) * 100}%`,
                  background: i % 2 ? "var(--accent-soft)" : "var(--sunk)",
                  boxShadow: b.label === pick.label ? "inset 0 0 0 2px var(--accent)" : "none",
                }}
              />
            ))}
            <i style={{ left: `${(lam / LAM_MAX) * 100}%` }} />
          </div>
          <ol className="bands">
            {strip.map((b) => (
              <li key={b.label} data-on={b.label === pick.label}>
                <span className="num">
                  {b.from.toFixed(2)} to {b.to.toFixed(2)}
                </span>
                <span>{nice(b.label)}</span>
              </li>
            ))}
          </ol>
        </div>
      </div>
      <style>{`
        .risk-grid{display:grid;grid-template-columns:minmax(0,1.35fr) minmax(0,1fr);gap:20px}
        @media(max-width:900px){.risk-grid{grid-template-columns:minmax(0,1fr)}}
        .kv{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin-top:6px}
        .kv div{display:grid;gap:2px}.kv span{font-size:12.5px;color:var(--ink-3)}.kv b{font-size:20px;font-weight:500}
        .strip{position:relative;display:flex;height:14px;border-radius:7px;overflow:visible;gap:2px}
        .strip>div{height:100%;border-radius:5px;min-width:3px;transition:box-shadow .2s}
        .strip>i{position:absolute;top:-5px;width:2px;height:24px;background:var(--ink);border-radius:2px;transform:translateX(-1px);transition:left .12s linear}
        .bands{list-style:none;margin:0;padding:0;display:grid;gap:2px;font-size:13.5px}
        .bands li{display:grid;grid-template-columns:112px minmax(0,1fr);gap:10px;padding:6px 8px;border-radius:8px;color:var(--ink-2)}
        .bands li[data-on="true"]{background:var(--accent-soft);color:var(--ink)}
        .bands .num{font-size:12.5px;color:var(--ink-3)}
      `}</style>
    </div>
  );
}

function Scatter({ points, front, pick, lam }: { points: RiskPoint[]; front: RiskPoint[]; pick: RiskPoint; lam: number }) {
  const [ref, { w }] = useSize<HTMLDivElement>();
  const [hover, setHover] = useState<RiskPoint | null>(null);
  const h = 320;
  const m = { t: 16, r: 16, b: 34, l: 46 };
  const xs = points.map((p) => p.shortfall);
  const ys = points.map((p) => p.gain);
  const xlo = Math.min(0, ...xs);
  const xhi = Math.max(...xs) || 1;
  const ylo = Math.min(0, ...ys);
  const yhi = Math.max(0, ...ys);
  const px = (xhi - xlo) * 0.08 || 0.5;
  const py = (yhi - ylo) * 0.1 || 0.5;
  const pw = Math.max(10, w - m.l - m.r);
  const ph = h - m.t - m.b;
  const X = (v: number) => m.l + ((v - (xlo - px)) / (xhi - xlo + 2 * px)) * pw;
  const Y = (v: number) => m.t + (1 - (v - (ylo - py)) / (yhi - ylo + 2 * py)) * ph;
  const onFront = new Set(front.map((p) => p.label));
  const fpath = front.map((p, i) => `${i ? "L" : "M"}${X(p.shortfall).toFixed(1)},${Y(p.gain).toFixed(1)}`).join("");

  // The indifference line through the pick: every point on it scores the same at this
  // appetite. Slope in data space is lambda (gain rises lambda per second of shortfall).
  const ix0 = xlo - px;
  const ix1 = xhi + px;
  const c = pick.gain - lam * pick.shortfall;

  return (
    <div ref={ref} className="fig" style={{ height: h }} onMouseLeave={() => setHover(null)}>
      {w > 0 && (
        <svg width={w} height={h} role="img" aria-label="Scatter of plans by expected gain and expected shortfall">
          <defs>
            <clipPath id="plot">
              <rect x={m.l} y={m.t} width={pw} height={ph} />
            </clipPath>
          </defs>
          {niceTicks(ylo - py, yhi + py, 4).map((t) => (
            <g key={`y${t}`}>
              <line x1={m.l} x2={w - m.r} y1={Y(t)} y2={Y(t)} stroke={t === 0 ? "var(--rule-strong)" : "var(--rule)"} />
              <text x={m.l - 8} y={Y(t) + 4} textAnchor="end">
                {t > 0 ? `+${t}` : t}s
              </text>
            </g>
          ))}
          {niceTicks(xlo - px, xhi + px, w < 520 ? 3 : 5).map((t) => (
            <text key={`x${t}`} x={X(t)} y={h - 14} textAnchor="middle">
              {t}s
            </text>
          ))}
          <text x={w - m.r} y={h - 1} textAnchor="end" style={{ fill: "var(--ink-2)" }}>
            bad-tenth loss
          </text>
          <g clipPath="url(#plot)">
            <line x1={X(ix0)} y1={Y(c + lam * ix0)} x2={X(ix1)} y2={Y(c + lam * ix1)} stroke="var(--accent)" strokeOpacity={0.45} strokeDasharray="5 5" style={{ transition: "all .15s linear" }} />
          </g>
          <path d={fpath} fill="none" stroke="var(--ink)" strokeWidth={1.5} strokeOpacity={0.7} />
          {points.map((p) => {
            const on = onFront.has(p.label);
            const sel = p.label === pick.label;
            return (
              <g key={p.label} onMouseEnter={() => setHover(p)} style={{ cursor: "default" }}>
                <circle cx={X(p.shortfall)} cy={Y(p.gain)} r={14} fill="transparent" />
                {p.isBaseline ? (
                  <rect x={X(p.shortfall) - 5} y={Y(p.gain) - 5} width={10} height={10} rx={2} fill="var(--surface)" stroke="var(--ink)" strokeWidth={1.5} />
                ) : (
                  <circle cx={X(p.shortfall)} cy={Y(p.gain)} r={on ? 5 : 4} fill={on ? "var(--ink)" : "var(--ink-3)"} opacity={on ? 1 : 0.35} />
                )}
                {sel && <circle cx={X(p.shortfall)} cy={Y(p.gain)} r={11} fill="none" stroke="var(--accent)" strokeWidth={2.5} className="pulse" />}
              </g>
            );
          })}
        </svg>
      )}
      {hover && (
        <div className="tip" style={{ left: X(hover.shortfall), top: Y(hover.gain) }}>
          {nice(hover.label)}
          <br />
          gain {signed(hover.gain)}s · bad tenth {hover.shortfall.toFixed(2)}s
        </div>
      )}
      <style>{`.pulse{transition:cx .35s var(--ease),cy .35s var(--ease)}`}</style>
    </div>
  );
}
