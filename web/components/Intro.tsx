"use client";

import { useCallback, useEffect, useState } from "react";
import type { Decision, RacePayload } from "@/lib/types";
import { planLabel, signed, windowLaps } from "@/lib/data";
import { useTween } from "@/lib/hooks";
import { StintTrace } from "./StintTrace";
import { teamColor, teamName } from "@/lib/teams";
import { compoundColor, compoundName, Reveal, Skeleton } from "./ui";

/*
  The intro asks the visitor to make the call before the engine does. Everything shown is
  the demo race's own exported decision (Hungary 2024, lap 20, LEC): nothing is staged.
*/

type Pick = "box" | "stay" | null;

function engineVerb(d: Decision) {
  const best = d.window.find((p) => p.label === d.recommendation) ?? d.window[0];
  const laps = windowLaps(d.window);
  const lo = laps.length ? Math.min(...laps) : best?.lap;
  const verb = !best ? "Stay out" : (lo ?? best.lap) <= d.state.lap + 2 ? "Box" : "Hold";
  return { verb, best };
}

/** The lap the team actually pitted on, read from the observed stints. */
function teamPitLap(race: RacePayload, ego: string, lap: number) {
  const s = race.stints.filter((x) => x.driver === ego).sort((a, b) => a.start_lap - b.start_lap);
  const cur = s.find((x) => x.end_lap >= lap);
  return cur && !cur.censored ? cur.end_lap : null;
}

function Stat({ value, format, label, color }: { value: number; format: (v: number) => string; label: string; color?: string }) {
  const ref = useTween(value, format, 1100);
  return (
    <span className="pw-stat">
      <span className="num pw-num" style={{ color }} ref={ref}>
        {format(value)}
      </span>
      <em>{label}</em>
    </span>
  );
}

export function PitWall({ d, race }: { d: Decision | null; race: RacePayload | null }) {
  const [pick, setPick] = useState<Pick>(null);
  const choose = useCallback((p: Pick) => setPick(p), []);

  useEffect(() => {
    if (pick) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLElement && /input|textarea|select/i.test(e.target.tagName)) return;
      if (e.key === "b" || e.key === "B") choose("box");
      if (e.key === "s" || e.key === "S") choose("stay");
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [pick, choose]);

  const eng = d ? engineVerb(d) : null;
  const top = d?.options[0];
  /* "Hold" means stay out now and box later, so it agrees with a STAY OUT call, not a BOX. */
  const agree = !!eng && !!pick && (pick === "box" ? eng.verb === "Box" : eng.verb !== "Box");
  const verdictLine = !eng || !pick ? "" : agree ? "Same call as the engine."
    : eng.verb === "Hold" && eng.best ? `The engine would wait and box on lap ${eng.best.lap}.`
    : eng.verb === "Box" && eng.best ? `The engine would box now, on lap ${eng.best.lap}.` : "The engine would stay out.";
  const team = d && race ? teamPitLap(race, d.ego, d.state.lap) : null;
  const egoTeam = d && race ? race.drivers.find((r) => r.code === d.ego)?.team : undefined;
  const fmtGain = useCallback((v: number) => `${signed(v)}s`, []);
  const fmtPct = useCallback((v: number) => `${Math.round(v)}%`, []);

  return (
    <section className="shell pw" aria-labelledby="pw-title">
      <div className="pw-top">
        <div className="pw-copy">
          <p className="pw-eyebrow">
            <span className="dot" aria-hidden /> ApexStrategy &middot; an F1 strategy engine by Agnella Agrata
          </p>
          <h1 id="pw-title">
            You&rsquo;re on the <br className="br-wide" />
            pit wall.
          </h1>
          <p className="lede">
            {d ? (
              <>
                Hungary 2024, lap {d.state.lap} of {d.state.total_laps}. {d.ego} runs P{d.state.position} on{" "}
                {compoundName(d.state.compound).toLowerCase()}s that are {d.state.tyre_age} laps old. Make the call, then
                see what the engine says.
              </>
            ) : (
              <>Hungary 2024, lap 20. Make the call, then see what the engine says.</>
            )}
          </p>

          {!pick ? (
            <div className="pw-keys" role="group" aria-label="Your call">
              <button className="pw-key pw-box" onClick={() => choose("box")} disabled={!d}>
                <span>Box</span>
                <kbd>B</kbd>
              </button>
              <button className="pw-key pw-stay" onClick={() => choose("stay")} disabled={!d}>
                <span>Stay out</span>
                <kbd>S</kbd>
              </button>
            </div>
          ) : (
            <div className="pw-after" aria-live="polite">
              <p className="pw-you">
                You called <b>{pick === "box" ? "BOX" : "STAY OUT"}</b>.{" "}
                <span style={{ color: agree ? "var(--gain)" : "var(--loss)" }}>
                  {verdictLine}
                </span>
              </p>
              <div className="hero-cta">
                <a className="btn btn-primary" href="#app/call">
                  Make the next call
                </a>
                <button className="btn btn-ghost" onClick={() => setPick(null)}>
                  Try again
                </button>
              </div>
            </div>
          )}
        </div>

        <div className={`card pw-card ${pick ? "is-open" : ""}`}>
          {!d || !eng ? (
            <Skeleton h={250} label="Loading the call" />
          ) : !pick ? (
            <div className="pw-face">
              <span className="pw-label pw-who">
                {egoTeam && <i style={{ background: teamColor(egoTeam) }} aria-hidden />}
                {d.ego}{egoTeam ? ` · ${teamName(egoTeam)}` : ""} · timing at lap {d.state.lap}
              </span>
              <dl className="pw-tower">
                <div>
                  <dt>Lap</dt>
                  <dd className="num">
                    {d.state.lap}
                    <small>/{d.state.total_laps}</small>
                  </dd>
                </div>
                <div>
                  <dt>Position</dt>
                  <dd className="num">P{d.state.position}</dd>
                </div>
                <div>
                  <dt>Tyre</dt>
                  <dd>
                    <i style={{ background: compoundColor(d.state.compound) }} aria-hidden />
                    <span className="num">{d.state.tyre_age}</span>
                    <small> laps</small>
                  </dd>
                </div>
                <div>
                  <dt>To leader</dt>
                  <dd className="num">
                    {d.state.gap_to_leader_s.toFixed(1)}
                    <small>s</small>
                  </dd>
                </div>
              </dl>
              <span className="pw-wait">
                <span className="pulse" aria-hidden /> Engine is waiting for your call
              </span>
            </div>
          ) : (
            <div className="pw-face pw-answer">
              <span className="pw-label">The engine&rsquo;s call</span>
              <span className="pw-verdict">
                {eng.verb}
                {eng.best && eng.verb !== "Stay out" && <span className="num"> L{eng.best.lap}</span>}
              </span>
              {top && (
                <span className="pw-stats">
                  <Stat value={-top.delta_s} format={fmtGain} label="vs the plan as run" color="var(--gain)" />
                  <Stat value={top.p_faster * 100} format={fmtPct} label={`of ${d.n_sims.toLocaleString()} paired runs faster`} />
                </span>
              )}
              <span className="small">
                Plan: {planLabel(d.recommendation)}
                {team ? `. His team actually boxed on lap ${team}.` : "."}
              </span>
            </div>
          )}
        </div>
      </div>

      <div className="card pw-trace">
        <div className="hero-fig-head">
          <span>Every car&rsquo;s tyres, lap by lap. {pick ? "The rest of the race, as it was run." : "The engine can only see up to the line."}</span>
          <span className="legend">
            <span className="chip"><i style={{ background: "var(--soft)" }} />Soft</span>
            <span className="chip"><i style={{ background: "var(--medium)" }} />Medium</span>
            <span className="chip"><i style={{ background: "var(--hard)" }} />Hard</span>
          </span>
        </div>
        {race && d ? (
          <StintTrace race={race} decisionLap={d.state.lap} focus={pick ? d.ego : undefined} animate future revealed={!!pick} rowH={11} />
        ) : (
          <Skeleton h={300} label="Loading the Hungarian Grand Prix" />
        )}
      </div>

      <style>{`
        .pw{display:grid;gap:clamp(24px,3.5vw,40px);padding-top:clamp(36px,6vw,88px);padding-bottom:clamp(56px,8vw,104px)}
        .pw-top{display:grid;grid-template-columns:minmax(0,1.35fr) minmax(0,1fr);gap:clamp(24px,4vw,64px);align-items:center}
        @media(max-width:900px){.pw-top{grid-template-columns:minmax(0,1fr)}}
        .pw-copy{display:grid;gap:20px;max-width:720px}
        .pw-eyebrow{display:flex;align-items:center;gap:10px;margin:0;font:500 12.5px/1.3 var(--font-mono);letter-spacing:.06em;text-transform:uppercase;color:var(--ink-2)}
        .pw-eyebrow .dot{width:8px;height:8px;border-radius:50%;background:var(--accent);box-shadow:0 0 0 4px color-mix(in oklab,var(--accent) 25%,transparent)}
        .pw h1{font-size:clamp(46px,6.2vw,92px);line-height:.92;letter-spacing:-.02em;text-transform:uppercase}
        .pw-keys{display:grid;grid-template-columns:1fr 1fr;gap:12px;max-width:520px;margin-top:4px}
        .pw-key{position:relative;display:flex;align-items:center;justify-content:space-between;gap:12px;padding:20px 22px;border-radius:14px;font:700 clamp(22px,2.4vw,30px)/1 var(--font-display);text-transform:uppercase;letter-spacing:.01em;cursor:pointer;transition:transform .2s var(--ease),box-shadow .3s var(--ease),background .3s var(--ease)}
        .pw-key:active{transform:translateY(1px) scale(.985)}
        .pw-key:disabled{opacity:.5;cursor:progress}
        .pw-key span{white-space:nowrap}
        @media(max-width:600px){.pw-key kbd{display:none}.pw-key{justify-content:center;padding:18px 12px}}
        .pw-key kbd{font:500 12px/1 var(--font-mono);padding:5px 7px;border-radius:6px;border:1px solid currentColor;opacity:.6}
        .pw-box{background:var(--accent);color:#fff;border:0;box-shadow:0 14px 40px -18px var(--accent)}
        .pw-box:hover{box-shadow:0 18px 50px -14px var(--accent);transform:translateY(-2px)}
        .pw-stay{background:transparent;color:var(--ink);border:1.5px solid var(--rule-strong)}
        .pw-stay:hover{border-color:var(--ink);transform:translateY(-2px)}
        .pw-after{display:grid;gap:16px;animation:rise .6s var(--ease) both}
        .pw-you{margin:0;font-size:clamp(18px,1.8vw,22px);line-height:1.4}
        .pw-card{min-height:260px;padding:24px 26px;display:grid;border-top:3px solid var(--rule-strong);transition:border-color .5s var(--ease)}
        .pw-card.is-open{border-top-color:var(--best)}
        .pw-face{display:grid;gap:18px;align-content:start;animation:flip .55s var(--ease) both}
        @keyframes flip{from{opacity:0;transform:perspective(900px) rotateX(-14deg) translateY(10px)}}
        .pw-label{font:500 12px/1 var(--font-mono);letter-spacing:.12em;text-transform:uppercase;color:var(--ink-3)}
        .pw-who{display:flex;align-items:center;gap:8px}.pw-who i{width:3px;height:14px;border-radius:2px;display:inline-block}
        .pw-tower{margin:0;display:grid;grid-template-columns:1fr 1fr;gap:1px;background:var(--rule);border-radius:10px;overflow:hidden}
        .pw-tower>div{background:var(--sunk);padding:14px 16px;display:grid;gap:6px}
        .pw-tower dt{font-size:12.5px;color:var(--ink-3)}
        .pw-tower dd{margin:0;display:flex;align-items:center;gap:8px;font-size:30px;font-weight:500;letter-spacing:-.03em}
        .pw-tower dd small{font-size:14px;color:var(--ink-3);letter-spacing:0}
        .pw-tower dd i{width:14px;height:14px;border-radius:50%;display:inline-block}
        .pw-wait{display:flex;align-items:center;gap:10px;font-size:13.5px;color:var(--ink-2)}
        .pulse{width:8px;height:8px;border-radius:50%;background:var(--accent);animation:pulse 1.6s ease-in-out infinite}
        @keyframes pulse{50%{opacity:.25;transform:scale(.7)}}
        .pw-verdict{font-family:var(--font-display);text-transform:uppercase;font-size:clamp(56px,6vw,84px);font-weight:700;line-height:.9}
        .pw-verdict .num{color:var(--best);font-weight:500;letter-spacing:-.04em;font-size:.8em}
        .pw-stats{display:grid;grid-template-columns:1fr 1fr;gap:14px;padding-top:14px;border-top:1px solid var(--rule)}
        .pw-stat{display:grid;gap:2px}
        .pw-num{font-size:28px;font-weight:500;letter-spacing:-.03em}
        .pw-stat em{font-style:normal;font-size:12.5px;color:var(--ink-3)}
        .pw-trace{padding:clamp(16px,2.2vw,26px);display:grid;gap:14px;animation:rise .9s var(--ease) both}
        @media (prefers-reduced-motion: reduce){.pw-face,.pw-after{animation:none}.pulse{animation:none}}
      `}</style>
    </section>
  );
}

/* ---------- Three doors into the app, each drawn from the same demo decision ---------- */

function MiniWindow({ d }: { d: Decision }) {
  const pts = [...d.window].sort((a, b) => a.lap - b.lap);
  if (pts.length < 2) return null;
  const g = pts.map((p) => -p.delta_s);
  const lo = Math.min(0, ...g), hi = Math.max(...g);
  const W = 260, H = 110;
  const x = (i: number) => 8 + (i / (pts.length - 1)) * (W - 16);
  const y = (v: number) => H - 10 - ((v - lo) / (hi - lo || 1)) * (H - 24);
  const bi = g.indexOf(hi);
  const path = g.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join("");
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="mini" aria-hidden>
      <line x1={0} x2={W} y1={y(0)} y2={y(0)} stroke="var(--rule-strong)" strokeDasharray="3 4" />
      <path d={`${path}L${x(g.length - 1)},${y(lo)}L${x(0)},${y(lo)}Z`} fill="color-mix(in oklab,var(--ink) 10%,transparent)" />
      <path d={path} fill="none" stroke="var(--ink)" strokeWidth={2} pathLength={1} className="mini-draw" />
      <circle cx={x(bi)} cy={y(hi)} r={5} fill="var(--best)" />
    </svg>
  );
}

function MiniWhy({ d }: { d: Decision }) {
  const c = d.explanation?.components;
  if (!c) return null;
  const rows = [
    ["Tyres", -c.tyre_age_s],
    ["Compound", -c.compound_s],
    ["Pit lane", -c.pit_lane_s],
  ] as const;
  const max = Math.max(...rows.map((r) => Math.abs(r[1])), 0.01);
  return (
    <svg viewBox="0 0 260 110" className="mini" aria-hidden>
      {rows.map(([k, v], i) => (
        <g key={k} transform={`translate(0 ${14 + i * 30})`}>
          <text x={0} y={12} style={{ fill: "var(--ink-3)", font: "500 11px var(--font-mono)" }}>
            {k}
          </text>
          <rect x={80} y={2} height={12} rx={3} width={Math.max(3, (Math.abs(v) / max) * 170)} fill={v >= 0 ? "var(--gain)" : "var(--loss)"} className="mini-bar" style={{ animationDelay: `${i * 90}ms` }} />
        </g>
      ))}
    </svg>
  );
}

function MiniRisk({ d }: { d: Decision }) {
  const pts = d.candidates.map((c) => ({ x: c.cvar10_delta_s, y: -c.delta_s, best: c.label === d.recommendation }));
  if (!pts.length) return null;
  const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y);
  const [x0, x1] = [Math.min(...xs), Math.max(...xs)];
  const [y0, y1] = [Math.min(...ys), Math.max(...ys)];
  const W = 260, H = 110;
  const sx = (v: number) => 10 + ((v - x0) / (x1 - x0 || 1)) * (W - 20);
  const sy = (v: number) => H - 10 - ((v - y0) / (y1 - y0 || 1)) * (H - 20);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="mini" aria-hidden>
      {pts.map((p, i) => (
        <circle key={i} cx={sx(p.x)} cy={sy(p.y)} r={p.best ? 5.5 : 3} fill={p.best ? "var(--best)" : "var(--ink-3)"} opacity={p.best ? 1 : 0.55} className="mini-dot" style={{ animationDelay: `${(i % 30) * 18}ms` }} />
      ))}
    </svg>
  );
}

export function Doors({ d }: { d: Decision | null }) {
  const doors = [
    { n: "01", href: "#app/call", t: "Make a call", b: "Any race, lap and driver. See the verdict, the window to box in, and how sure the engine is.", art: d && <MiniWindow d={d} /> },
    { n: "02", href: "#app/why", t: "See why", b: "Every call breaks down into seconds you can add up: fresher tyres, compound, time in the pit lane.", art: d && <MiniWhy d={d} /> },
    { n: "03", href: "#app/risk", t: "Price the risk", b: "Trade the average gain against the worst 10% of outcomes, and watch the best plan change with your appetite.", art: d && <MiniRisk d={d} /> },
  ];
  return (
    <section id="how" className="band">
      <div className="shell" style={{ display: "grid", gap: 32 }}>
        <Reveal style={{ display: "grid", gap: 12, maxWidth: 760 }}>
          <p className="eyebrow-k">What&rsquo;s inside</p>
          <h2>Three ways into the pit wall.</h2>
        </Reveal>
        <div className="doors">
          {doors.map((x) => (
            <a key={x.n} href={x.href} className="card door">
              <span className="door-n">{x.n}</span>
              <div className="door-art">{x.art ?? <Skeleton h={110} label="Loading" />}</div>
              <h3>{x.t}</h3>
              <p>{x.b}</p>
              <span className="door-go">
                Open <span aria-hidden>&rarr;</span>
              </span>
            </a>
          ))}
        </div>
      </div>
      <style>{`
        .eyebrow-k{font:600 12px/1 var(--font-mono);letter-spacing:.14em;text-transform:uppercase;color:var(--accent);margin:0}
        .doors{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:clamp(14px,1.6vw,20px)}
        @media(max-width:900px){.doors{grid-template-columns:minmax(0,1fr)}}
        .door{position:relative;display:grid;gap:12px;align-content:start;padding:22px 22px 20px;text-decoration:none;color:inherit;overflow:hidden;transition:transform .35s var(--ease),box-shadow .35s var(--ease),border-color .35s var(--ease)}
        .door::before{content:"";position:absolute;inset:0 0 auto 0;height:3px;background:var(--accent);transform:scaleX(0);transform-origin:left;transition:transform .5s var(--ease)}
        .door:hover{transform:translateY(-4px);color:inherit;box-shadow:0 0 0 1px var(--rule-strong),0 30px 60px -30px rgba(0,0,0,.9)}
        .door:hover::before{transform:scaleX(1)}
        .door-n{font:500 13px/1 var(--font-mono);color:var(--ink-3)}
        .door-art{aspect-ratio:26/11;border-radius:10px;background:var(--sunk);padding:6px 10px}
        .mini{width:100%;height:100%;display:block}
        .door h3{font-size:24px}
        .door p{margin:0;color:var(--ink-2);font-size:15px;line-height:1.55}
        .door-go{font:500 13px/1 var(--font-mono);color:var(--ink);display:flex;gap:6px;margin-top:4px}
        .door-go span{transition:transform .3s var(--ease)}
        .door:hover .door-go span{transform:translateX(5px)}
        .mini-draw{stroke-dasharray:1;stroke-dashoffset:1;animation:dash 1.4s var(--ease) .2s forwards}
        @keyframes dash{to{stroke-dashoffset:0}}
        .mini-bar{transform-box:fill-box;transform-origin:left;animation:grow .9s var(--ease) both}
        @keyframes grow{from{transform:scaleX(0)}}
        .mini-dot{animation:pop .5s var(--ease) both}
        @keyframes pop{from{opacity:0;transform:scale(0)}}
        .mini-dot{transform-box:fill-box;transform-origin:center}
        @media (prefers-reduced-motion: reduce){.mini-draw{animation:none;stroke-dashoffset:0}.mini-bar,.mini-dot{animation:none}}
      `}</style>
    </section>
  );
}

export function FinalCall({ calls, races }: { calls: number; races: number }) {
  return (
    <section className="band final">
      <div className="shell final-in">
        <Reveal style={{ display: "grid", gap: 16, justifyItems: "start" }}>
          <p className="eyebrow-k">Your turn</p>
          <h2>
            {calls > 0 ? `${calls} calls across ${races} races` : "Every call"} are waiting on the pit wall.
          </h2>
          <a className="btn btn-primary btn-lg" href="#app/call">
            Open the pit wall <span aria-hidden>&rarr;</span>
          </a>
        </Reveal>
      </div>
      <style>{`
        .final{position:relative;overflow:hidden;background:var(--sunk)}
        .final::after{content:"";position:absolute;left:0;right:0;bottom:0;height:4px;background:repeating-linear-gradient(90deg,var(--accent) 0 28px,#f2f4f6 28px 56px);opacity:.9}
        .final h2{font-size:clamp(36px,5vw,72px);text-transform:uppercase;line-height:.95;max-width:16ch}
        .btn-lg{font-size:17px;padding:16px 24px}
      `}</style>
    </section>
  );
}
