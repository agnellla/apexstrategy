/**
 * Mean-CVaR selection over the exported candidate table.
 *
 * A line-for-line port of `apexstrategy.strategy.risk` (tested in `tests/test_risk.py`),
 * run in the browser because the risk appetite is the one input the precomputed grid
 * cannot know in advance. It reads only two columns the engine already exports:
 *
 *   gain      = -delta_s          expected seconds saved against the plan actually run
 *   shortfall = cvar10_delta_s    mean of the worst tenth of that same paired difference
 *
 * Score = gain - lambda * shortfall. lambda = 0 reproduces the engine's own ranking.
 */

import type { ScenarioRow } from "./types";

const TIE = 1e-9;

export interface RiskPoint {
  label: string;
  gain: number;
  shortfall: number;
  pFaster: number;
  se: number;
  isBaseline: boolean;
}

export const toPoints = (rows: ScenarioRow[]): RiskPoint[] =>
  rows.map((r) => ({
    label: r.label,
    gain: -r.delta_s,
    shortfall: r.cvar10_delta_s,
    pFaster: r.p_faster,
    se: r.delta_se_s,
    isBaseline: r.is_baseline,
  }));

/** Not dominated on (more gain, less shortfall). Sorted safest first. */
export function frontier(points: RiskPoint[]): RiskPoint[] {
  const sorted = [...points].sort((a, b) => a.shortfall - b.shortfall || b.gain - a.gain);
  const out: RiskPoint[] = [];
  let best = -Infinity;
  for (const p of sorted) {
    if (p.gain > best + TIE) {
      out.push(p);
      best = p.gain;
    }
  }
  return out;
}

export function choose(points: RiskPoint[], lambda: number): RiskPoint {
  return points
    .map((p, i) => ({ p, i, s: p.gain - lambda * p.shortfall }))
    .sort((a, b) => b.s - a.s || a.p.shortfall - b.p.shortfall || a.i - b.i)[0].p;
}

export interface Band {
  label: string;
  from: number;
  to: number;
  point: RiskPoint;
}

/** Which plan wins over [0, lamMax]: the upper envelope of the score lines. */
export function bands(points: RiskPoint[], lamMax: number): Band[] {
  const pts = frontier(points).sort((a, b) => b.gain - a.gain);
  const out: Band[] = [];
  let cur = 0;
  let lam = 0;
  for (;;) {
    const a = pts[cur];
    let next = -1;
    let cross = lamMax;
    for (let j = cur + 1; j < pts.length; j++) {
      const b = pts[j];
      if (a.shortfall - b.shortfall <= TIE) continue;
      const at = (a.gain - b.gain) / (a.shortfall - b.shortfall);
      if (at >= lam - TIE && at < cross) {
        next = j;
        cross = at;
      }
    }
    out.push({ label: a.label, from: lam, to: Math.min(cross, lamMax), point: a });
    if (next < 0) return out;
    cur = next;
    lam = Math.max(cross, lam);
  }
}
