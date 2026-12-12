"use client";

import { Reveal } from "./ui";

/*
  The plain-English version, for a reader who will not open the code. Every number is
  from CLAUDE.md (D11, D15, "Where things stand"), and the replay result is always shown
  as its 2024/2025 pair.
*/

const STEPS = [
  {
    n: "01",
    t: "The question",
    b: "Mid-race, a strategist has seconds to decide: pit now, or stay out? The answer depends on tyre wear, pit-lane time and luck, and a wrong call costs places.",
  },
  {
    n: "02",
    t: "What I built",
    b: "A pipeline from public F1 timing data (70 races, 2023 to 2025), a lap-time model, a race simulator that plays each plan out a thousand times, and an engine that ranks every legal pit plan on expected time and on risk.",
  },
  {
    n: "03",
    t: "What I found",
    b: "The simple model beat the complex one (0.610s vs 0.672s error). On a season it never saw, lap pace still held up, but whole-race replays fell from 17/20 to 13/20: the uncertainty, not the pace, needs refitting.",
  },
  {
    n: "04",
    t: "Limits and next",
    b: "It works in race time, not positions, so overtaking and traffic are not modelled yet. Dry races only, and safety cars remain the biggest open gap. Next is a full audit of one race, Hungary 2024.",
  },
];

const SKILLS = [
  "Python · pandas",
  "Data pipelines",
  "Statistical modelling",
  "Model validation",
  "Monte Carlo simulation",
  "Risk (CVaR)",
  "Data visualisation",
  "TypeScript · React",
  "Automated testing",
];

export function CaseStudy() {
  return (
    <section id="brief" className="band brief">
      <div className="shell" style={{ display: "grid", gap: 32 }}>
        <Reveal style={{ display: "grid", gap: 12 }}>
          <p className="eyebrow-k">The 60-second version</p>
          <h2>What this is, in plain English.</h2>
        </Reveal>
        <ol className="brief-grid">
          {STEPS.map((s, i) => (
            <li key={s.n}>
              <Reveal className="brief-step">
                <span className="brief-n">{s.n}</span>
                <h3>{s.t}</h3>
                <p>{s.b}</p>
              </Reveal>
            </li>
          ))}
        </ol>
        <Reveal className="brief-skills">
          <span className="small">Skills used</span>
          <ul>
            {SKILLS.map((s) => (
              <li key={s}>{s}</li>
            ))}
          </ul>
        </Reveal>
      </div>
      <style>{`
        .eyebrow-k{font:600 12px/1 var(--font-mono);letter-spacing:.14em;text-transform:uppercase;color:var(--accent)}
        .brief-grid{list-style:none;margin:0;padding:0;display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:clamp(20px,2.4vw,32px)}
        @media(max-width:1000px){.brief-grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
        @media(max-width:600px){.brief-grid{grid-template-columns:minmax(0,1fr)}}
        .brief-step{display:grid;align-content:start;gap:10px;padding-top:16px;border-top:2px solid var(--rule)}
        .brief-grid li:first-child .brief-step{border-top-color:var(--accent)}
        .brief-n{font:500 13px/1 var(--font-mono);color:var(--ink-3)}
        .brief-step h3{font-size:22px;line-height:1.1}
        .brief-step p{margin:0;color:var(--ink-2);line-height:1.6;font-size:15.5px}
        .brief-skills{display:flex;flex-wrap:wrap;align-items:center;gap:12px 16px;padding-top:8px}
        .brief-skills ul{list-style:none;margin:0;padding:0;display:flex;flex-wrap:wrap;gap:8px}
        .brief-skills li{font:500 12.5px/1 var(--font-mono);color:var(--ink);padding:8px 11px;border:1px solid var(--rule);border-radius:999px;background:var(--surface)}
      `}</style>
    </section>
  );
}
