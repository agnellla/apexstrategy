"use client";

import type { Decision } from "@/lib/types";
import { planLabel, signed, windowLaps } from "@/lib/data";
import { compoundName } from "./ui";

/** One real call from the demo race, shown before the visitor has touched anything. */
export function HeroCall({ d }: { d: Decision }) {
  const best = d.window.find((p) => p.label === d.recommendation) ?? d.window[0];
  const laps = windowLaps(d.window);
  const lo = laps.length ? Math.min(...laps) : best?.lap;
  const top = d.options[0];
  const verb = !best ? "Stay out" : (lo ?? best.lap) <= d.state.lap + 2 ? "Box" : "Hold";
  return (
    <a href="#call" className="card hero-call" aria-label="See this call in full">
      <span className="small">
        Hungary 2024, lap {d.state.lap}. {d.ego} is P{d.state.position} on {compoundName(d.state.compound).toLowerCase()}s,{" "}
        {d.state.tyre_age} laps old.
      </span>
      <span className="hc-verdict">
        {verb}
        {best && <span className="num"> L{best.lap}</span>}
      </span>
      <span className="hc-row">
        <span>
          <b className="num" style={{ color: "var(--gain)" }}>{signed(-top.delta_s)}s</b>
          <em>vs the plan as run</em>
        </span>
        <span>
          <b className="num">{Math.round(top.p_faster * 100)}%</b>
          <em>of {d.n_sims.toLocaleString()} paired runs faster</em>
        </span>
      </span>
      <span className="small">Recommended plan: {planLabel(d.recommendation)}</span>
      <style>{`
        .hero-call{display:grid;gap:14px;padding:22px 24px;text-decoration:none;color:inherit;transition:transform .35s var(--ease),box-shadow .35s var(--ease);animation:rise .9s var(--ease) .2s both}
        .hero-call:hover{transform:translateY(-3px);color:inherit;box-shadow:0 1px 0 rgba(13,16,20,.04),0 24px 48px -24px rgba(13,16,20,.3)}
        .hc-verdict{font-size:clamp(48px,5vw,68px);font-weight:650;letter-spacing:-.05em;line-height:.95}
        .hc-verdict .num{color:var(--accent);font-weight:500;letter-spacing:-.04em}
        .hc-row{display:grid;grid-template-columns:1fr 1fr;gap:14px;padding-top:14px;border-top:1px solid var(--rule)}
        .hc-row>span{display:grid;gap:2px}
        .hc-row b{font-size:24px;font-weight:500;letter-spacing:-.03em}
        .hc-row em{font-style:normal;font-size:12.5px;color:var(--ink-3)}
      `}</style>
    </a>
  );
}
