"use client";

import type { Explanation } from "@/lib/types";
import { signed } from "@/lib/data";

/**
 * Where the seconds come from, as a waterfall that physically adds up.
 *
 * These are the simulator's own addends regrouped by cause, not an ablation and not SHAP,
 * so the bars land exactly on the net. Shown as seconds gained (up is good) to match every
 * other figure on the page.
 */
export function Waterfall({ why }: { why: Explanation }) {
  const c = why.components;
  const rows = [
    { label: "Fresher tyres", v: -c.tyre_age_s, note: "running a newer set, compound held fixed" },
    { label: "Compound choice", v: -c.compound_s, note: "a different compound, age held fixed" },
    { label: "Time in the pit lane", v: -c.pit_lane_s, note: "stops one plan makes and the other does not" },
    { label: "Simulation noise", v: -c.sampling_s, note: "averages to zero; its size says how settled this is" },
  ];
  const net = -why.total_s;
  let run = 0;
  const spans = rows.map((r) => {
    const from = run;
    run += r.v;
    return { ...r, from, to: run };
  });
  const all = [0, net, ...spans.flatMap((s) => [s.from, s.to])];
  const lo = Math.min(...all);
  const hi = Math.max(...all);
  const pad = (hi - lo) * 0.06 || 0.5;
  const P = (v: number) => ((v - (lo - pad)) / (hi - lo + 2 * pad)) * 100;
  const sum = rows.reduce((a, r) => a + r.v, 0);
  const adds = Math.abs(sum - net) < 0.005;

  return (
    <div style={{ display: "grid", gap: 4 }}>
      {spans.map((s) => (
        <Row key={s.label} label={s.label} note={s.note} value={s.v} left={P(Math.min(s.from, s.to))} width={Math.abs(P(s.to) - P(s.from))} zero={P(0)} color={s.v >= 0 ? "var(--gain)" : "var(--loss)"} />
      ))}
      <div className="hair" style={{ margin: "8px 0 4px" }} />
      <Row label="Net, vs the plan as run" value={net} left={P(Math.min(0, net))} width={Math.abs(P(net) - P(0))} zero={P(0)} color="var(--ink)" strong />
      <p className="small" style={{ marginTop: 10 }}>
        {adds
          ? `The four rows sum to the net (${signed(sum)}s). Reference pace and track evolution are missing because both plans run the same laps, so they cancel exactly.`
          : "Rounded for display; the engine reconciles these to a millionth of a second before export."}
      </p>
    </div>
  );
}

function Row({
  label,
  note,
  value,
  left,
  width,
  zero,
  color,
  strong,
}: {
  label: string;
  note?: string;
  value: number;
  left: number;
  width: number;
  zero: number;
  color: string;
  strong?: boolean;
}) {
  return (
    <div className="wf-row" title={note}>
      <div style={{ fontSize: 14, fontWeight: strong ? 600 : 400, color: strong ? "var(--ink)" : "var(--ink-2)" }}>{label}</div>
      <div style={{ position: "relative", height: 26 }}>
        <div style={{ position: "absolute", left: `${zero}%`, top: -4, bottom: -4, width: 1, background: "var(--rule-strong)" }} />
        <div
          style={{
            position: "absolute",
            top: 3,
            height: 20,
            left: `${left}%`,
            width: `max(2px, ${width}%)`,
            background: color,
            borderRadius: 5,
            transition: "left .7s var(--ease), width .7s var(--ease), background .3s",
          }}
        />
      </div>
      <div className="num" style={{ textAlign: "right", fontWeight: strong ? 600 : 400, color: strong ? "var(--ink)" : "var(--ink-2)" }}>
        {signed(value)}s
      </div>
      <style>{`.wf-row{display:grid;grid-template-columns:minmax(120px,190px) minmax(0,1fr) 76px;gap:14px;align-items:center;padding:4px 0}@media(max-width:520px){.wf-row{grid-template-columns:minmax(0,1fr) 70px}.wf-row>div:nth-child(2){grid-column:1/-1;order:3}}`}</style>
    </div>
  );
}
