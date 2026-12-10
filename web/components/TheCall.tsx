"use client";

import { teamColor, teamName } from "@/lib/teams";
import { useCallback, useState } from "react";
import type { Decision } from "@/lib/types";
import { costOfWaiting, signed, windowLaps } from "@/lib/data";
import { useTween } from "@/lib/hooks";
import { Chip, Counterfactual } from "./ui";
import { WindowChart } from "./WindowChart";

/**
 * The call, in the order a pit wall reads it: the verb and the lap, how wide the window
 * is, what it is worth, how sure the simulation is, then what would change it.
 */
export function TheCall({ decision, team }: { decision: Decision; team?: string }) {
  const [table, setTable] = useState(false);
  const s = decision.state;
  const best = decision.window.find((p) => p.label === decision.recommendation) ?? decision.window[0];
  const laps = windowLaps(decision.window);
  const winLo = laps.length ? Math.min(...laps) : (best?.lap ?? s.lap);
  const winHi = laps.length ? Math.max(...laps) : (best?.lap ?? s.lap);
  const executed = decision.options.find((o) => o.is_baseline);
  const staysOut = !best;
  const live = !staysOut && winLo <= s.lap + 2;
  const verb = staysOut ? "Stay out" : live ? "Box" : "Hold";
  const top = decision.options[0];
  const gain = -(top?.delta_s ?? 0);
  const close = decision.indistinguishable_from_best.length > 1;
  const waiting = best ? costOfWaiting(decision.window, winHi) : null;

  const gainRef = useTween(gain, useCallback((v: number) => `${signed(v)}s`, []));
  const pRef = useTween((top?.p_faster ?? 0) * 100, useCallback((v: number) => `${Math.round(v)}%`, []));

  return (
    <div className="call-grid">
      <section className="card pad verdict-card" aria-live="polite">
        <div style={{ display: "flex", justifyContent: "space-between", gap: 10, flexWrap: "wrap", alignItems: "center" }}>
          <span className="small" style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
            {team && <i style={{ width: 3, height: 14, borderRadius: 2, background: teamColor(team), display: "inline-block" }} aria-hidden />}
            {decision.ego}{team ? ` (${teamName(team)})` : ""}, P{s.position}, lap {s.lap} of {s.total_laps}
          </span>
          <Counterfactual />
        </div>
        <div className="verdict">
          <span key={verb + decision.ego + s.lap} className="verb">{verb}</span>
          {!staysOut && <span className="vlap num">L{best.lap}</span>}
        </div>
        {!staysOut && (
          <p style={{ color: "var(--ink-2)", fontSize: 15 }}>
            Window lap <span className="num">{winLo}</span> to <span className="num">{winHi}</span>, onto{" "}
            <span style={{ display: "inline-flex", verticalAlign: "-1px" }}>
              <Chip compound={best.compound} />
            </span>
          </p>
        )}
        <div className="stats">
          <div>
            <span>Worth</span>
            <b className="num big" ref={gainRef} style={{ color: gain >= 0 ? "var(--gain)" : "var(--loss)" }} />
            <em>vs the plan as run</em>
          </div>
          <div>
            <span>Faster in</span>
            <b className="num big" ref={pRef} />
            <em>of {decision.n_sims.toLocaleString()} paired runs</em>
          </div>
          <div>
            <span>Each lap late</span>
            <b className="num big">{waiting === null ? "n/a" : `${signed(-waiting)}s`}</b>
            <em>past L{winHi}</em>
          </div>
          <div>
            <span>Tyre now</span>
            <b style={{ marginTop: 6 }}>
              <Chip compound={s.compound} age={s.tyre_age} />
            </b>
          </div>
        </div>
        {close && (
          <div className="note-box">
            <strong>This one is close.</strong> {decision.indistinguishable_from_best.length} plans sit within
            simulation noise of each other, so their order is not a real ranking. Decide on what the
            model cannot see: track position, who you are covering, how the tyre feels.
          </div>
        )}
        {!decision.baseline_in_support && (
          <div className="note-box">
            The plan actually run keeps a set longer than anything observed on that compound, so the
            model extrapolates to price it. Read the gain as indicative.
          </div>
        )}
      </section>

      <section className="card pad" style={{ display: "grid", gap: 14, alignContent: "start" }}>
        <div style={{ display: "flex", justifyContent: "space-between", gap: 12, flexWrap: "wrap", alignItems: "baseline" }}>
          <h3>The pit window</h3>
          <span className="small">best plan for each lap you could box on</span>
        </div>
        {decision.window.length > 1 ? (
          <WindowChart points={decision.window} bestLap={best?.lap ?? s.lap} windowLaps={laps} executedLap={executed?.next_lap ?? null} />
        ) : (
          <p className="body">At this state no stop beats staying out, so there is no window to draw.</p>
        )}
        <div style={{ display: "flex", justifyContent: "space-between", gap: 12, flexWrap: "wrap" }}>
          <span className="small">Shaded laps are the ones the simulation cannot tell apart from the best.</span>
          <button className="link-btn" onClick={() => setTable((v) => !v)} aria-expanded={table}>
            {table ? "Hide the options" : `See all ${decision.options.length} plan shapes`}
          </button>
        </div>
        {table && (
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>Plan</th>
                  <th className="r">Box</th>
                  <th className="r">Gain</th>
                  <th className="r">Faster in</th>
                </tr>
              </thead>
              <tbody>
                {decision.options.map((o) => (
                  <tr key={o.label} data-on={o.label === decision.recommendation}>
                    <td>
                      <span style={{ display: "inline-flex", gap: 10, alignItems: "center", flexWrap: "wrap" }}>
                        <span className="num small">{o.n_stops}-stop</span>
                        {o.next_compound !== "none" && <Chip compound={o.next_compound} />}
                        {o.is_baseline && <span className="small">as run</span>}
                      </span>
                    </td>
                    <td className="r num">{o.next_lap ? `L${o.next_lap}` : "n/a"}</td>
                    <td className="r num nowrap" style={{ color: -o.delta_s > 0 ? "var(--gain)" : undefined }}>
                      {signed(-o.delta_s)}s <span className="small">±{o.delta_se_s.toFixed(2)}</span>
                    </td>
                    <td className="r num">{o.is_baseline ? "n/a" : `${Math.round(o.p_faster * 100)}%`}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="small" style={{ marginTop: 10 }}>
              {decision.candidates_evaluated} legal plans were simulated against the same random draws. They
              collapse to these shapes; the rest are the same plans a lap or two apart. ± is simulation error,
              not model error.
            </p>
          </div>
        )}
        {decision.caution && (
          <div className="note-box">
            <strong>If a safety car came out in the next ten laps</strong>, the call&rsquo;s advantage would move by{" "}
            <span className="num">{signed(decision.caution.option_value_s)}s</span>.{" "}
            {Math.abs(decision.caution.option_value_s) < 0.5
              ? "Effectively no change."
              : "Enough to matter, so this call is exposed to a caution."}{" "}
            That is an assumed caution, never a forecast: safety cars are too rare in the data to predict.
          </div>
        )}
      </section>
      <style>{`
        .call-grid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.45fr);gap:20px;align-items:start}
        @media(max-width:960px){.call-grid{grid-template-columns:minmax(0,1fr)}}
        .verdict-card{display:grid;gap:16px}
        .verdict{display:flex;align-items:baseline;gap:18px;flex-wrap:wrap;margin-top:4px}
        .verb{font-family:var(--font-display);text-transform:uppercase;font-size:clamp(64px,8vw,104px);font-weight:700;letter-spacing:-.01em;line-height:.9;animation:verbIn .55s var(--ease)}
        .vlap{font-size:clamp(34px,4vw,52px);color:var(--best);letter-spacing:-.04em}
        @keyframes verbIn{from{opacity:0;transform:translateY(10px)}}
        .stats{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px 16px;padding-top:16px;border-top:1px solid var(--rule)}
        .stats div{display:grid;gap:2px;align-content:start}
        .stats span{font-size:12.5px;color:var(--ink-3)}
        .stats .big{font-size:28px;font-weight:500;letter-spacing:-.03em;line-height:1.15}
        .stats em{font-style:normal;font-size:12.5px;color:var(--ink-3)}
      `}</style>
    </div>
  );
}

