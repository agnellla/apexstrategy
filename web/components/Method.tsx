"use client";

import { Reveal } from "./ui";

/*
  Every figure here is copied from the repository's own record of the frozen baseline
  (CLAUDE.md, "Where things stand", and decisions D11 and D15). The replay numbers are
  always shown as a pair: the 2024 number alone would flatter the model.
*/

const FIGS = [
  {
    big: "17/20",
    small: "13/20",
    title: "Replays reproduced",
    body: "Before it may recommend anything, the simulator must rebuild real races from a mid-race state. 17 of 20 pass on 2024; 13 of 20 on 2025, a season it never saw.",
  },
  {
    big: "0.610s",
    small: "vs 0.672s",
    title: "The simpler model won",
    body: "Leave-one-race-out across 23 circuits and 25,429 laps. A linear pace model beat LightGBM on error, worst fold (1.12s vs 2.11s) and stability. The boosted trees memorised races, so the simpler model ships.",
  },
  {
    big: "2025",
    small: "never fitted on",
    title: "A held-out season",
    body: "Splitting within one season only tests new circuits. Holding out a whole season tests new cars, tyres and rules too. A test enforces it, so it cannot be forgotten at a call site.",
  },
  {
    big: "432MB",
    small: "to 1.2MB a race",
    title: "Only the data that matters",
    body: "Car telemetry made up most of the cache and added nothing at lap level, so it is not ingested. Lap times are stored raw and every exclusion is a flag, never a deletion.",
  },
];

const NOT_BUILT = [
  {
    t: "No tyre-life model",
    d: "Predicting how many laps a stint lasted predicts when teams chose to pit, which is circular inside an engine that recommends pit laps. Degradation is modelled from pace instead.",
  },
  {
    t: "No safety-car predictor",
    d: "About one caution a race gives tens of examples a season. Too few to predict, so cautions are an assumption you supply, never a forecast.",
  },
  {
    t: "No look-ahead",
    d: "Each race state is built from data cut off at the decision lap. A test overwrites every later lap with garbage and demands an identical state.",
  },
  {
    t: "No attribution tricks",
    d: "Explanations are the simulator's own arithmetic regrouped by cause, not SHAP or ablation, so they sum exactly to the headline.",
  },
];

const LIMITS = [
  "No overtaking model, so the engine answers how much time a plan is worth, never where you finish.",
  "Projections are clean-air times. Rejoining behind traffic is not priced, which flatters some plans.",
  "Dry races only. Monaco and the mixed-weather Silverstone race are stored but excluded from fitting.",
  "A strategy nobody ran has no outcome to check against. Reproduction and spread are validated; the counterfactual rests on both holding.",
  "On the held-out season, per-lap pace transfers well but race-time error roughly doubles and intervals run too narrow. That is the next thing to fix.",
];

export function Method() {
  return (
    <section id="method" className="band method">
      <div className="shell" style={{ display: "grid", gap: "clamp(36px,5vw,64px)" }}>
        <Reveal style={{ display: "grid", gap: 14, maxWidth: 760 }}>
          <h2>A strategy tool is only worth the test it passed.</h2>
          <p className="lede">
            Here is that test, the numbers it produced, and the parts of the problem this build deliberately leaves
            alone. Nothing is softened for the demo.
          </p>
        </Reveal>

        <div className="figs">
          {FIGS.map((f) => (
            <Reveal key={f.title} className="fig-tile card pad">
              <div className="fig-num">
                <b className="num">{f.big}</b>
                <span className="num">{f.small}</span>
              </div>
              <h3>{f.title}</h3>
              <p className="small" style={{ fontSize: 14.5, color: "var(--ink-2)" }}>
                {f.body}
              </p>
            </Reveal>
          ))}
        </div>

        <div className="method-split">
          <Reveal style={{ display: "grid", gap: 18, alignContent: "start" }}>
            <h3 style={{ fontSize: 22 }}>Four things it deliberately does not do</h3>
            <dl className="nb">
              {NOT_BUILT.map((n) => (
                <div key={n.t}>
                  <dt>{n.t}</dt>
                  <dd>{n.d}</dd>
                </div>
              ))}
            </dl>
          </Reveal>
          <Reveal className="card pad" style={{ display: "grid", gap: 16, alignContent: "start", background: "var(--sunk)", boxShadow: "none" }}>
            <h3 style={{ fontSize: 22 }}>Read these before trusting a number</h3>
            <ul className="limits">
              {LIMITS.map((l) => (
                <li key={l}>{l}</li>
              ))}
            </ul>
            <p className="small">
              About the results on this page: the scenario grid was exported in August 2026, before the held-out-season
              fixes. The figures above come from the frozen engine that followed. Re-exporting the grid on that engine is
              the next step, and the page will update without changes to the code.
            </p>
          </Reveal>
        </div>
      </div>
      <style>{`
        .figs{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:16px}
        @media(max-width:1080px){.figs{grid-template-columns:repeat(2,minmax(0,1fr))}}
        @media(max-width:560px){.figs{grid-template-columns:minmax(0,1fr)}}
        .fig-tile{display:grid;gap:10px;align-content:start}
        .fig-tile:nth-child(1){background:var(--ink);color:var(--bg);border-color:var(--ink)}
        .fig-tile:nth-child(1) p,.fig-tile:nth-child(1) .fig-num span{color:color-mix(in srgb,var(--bg) 72%,transparent)!important}
        .fig-num{display:flex;align-items:baseline;gap:10px;flex-wrap:wrap;margin-bottom:6px}
        .fig-num b{font-size:clamp(36px,3.4vw,48px);font-weight:500;letter-spacing:-.05em;line-height:1}
        .fig-num span{font-size:14px;color:var(--ink-3)}
        .fig-tile:nth-child(2) .fig-num b{color:var(--accent)}
        .method-split{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:clamp(24px,4vw,56px)}
        @media(max-width:900px){.method-split{grid-template-columns:minmax(0,1fr)}}
        .nb{margin:0;display:grid;gap:18px}
        .nb div{display:grid;gap:4px;padding-left:16px;border-left:2px solid var(--accent)}
        .nb dt{font-weight:600}
        .nb dd{margin:0;color:var(--ink-2);font-size:15px}
        .limits{margin:0;padding-left:18px;display:grid;gap:10px;color:var(--ink-2);font-size:15px}
        .limits li::marker{color:var(--ink-3)}
      `}</style>
    </section>
  );
}
