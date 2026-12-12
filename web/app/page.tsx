"use client";

import { useEffect, useRef, useState } from "react";
import { circuitName, pct, planLabel, useCircuit, useIndex } from "@/lib/data";
import { pickDecision } from "@/components/DecisionPicker";
import { TheCall } from "@/components/TheCall";
import { Waterfall } from "@/components/Waterfall";
import { RiskDesk } from "@/components/RiskDesk";
import { StintTrace } from "@/components/StintTrace";
import { Method } from "@/components/Method";
import { CaseStudy } from "@/components/CaseStudy";
import { Footer } from "@/components/Footer";
import { teamColor, teamName } from "@/lib/teams";
import { Mark, Reveal, Skeleton } from "@/components/ui";
import { PitWall, Doors, FinalCall } from "@/components/Intro";

const REPO = "https://github.com/agnellla/apexstrategy";

/** Internal cross-references such as "(D3)" or "(Part 14, assumption 8)" mean nothing to a visitor. */
const plain = (s?: string) =>
  (s ?? "").replace(/\s*\((?:D\d+|Part [^)]*|Challenge \d+)\)/g, "").replace(/\s+--\s+/g, ": ");

export default function Home() {
  const index = useIndex();
  const hero = useCircuit("hungary");
  const [circuit, setCircuit] = useState("hungary");
  const [lap, setLap] = useState(20);
  const [driver, setDriver] = useState("LEC");
  const file = useCircuit(circuit);
  const heroCall = hero.data?.decisions.find((d) => d.from_lap === 20 && d.ego === "LEC") ?? null;
  const decision = file.data ? pickDecision(file.data, lap, driver) : null;

  const laps = file.data ? [...new Set(file.data.decisions.map((d) => d.from_lap))].sort((a, b) => a - b) : [];
  const drivers = file.data ? file.data.decisions.filter((d) => d.from_lap === lap).map((d) => d.ego) : [];
  const excluded = !!file.data && file.data.decisions.length === 0;
  const teamOf = (code?: string) => file.data?.race.drivers.find((r) => r.code === code)?.team;

  const sentinel = useRef<HTMLDivElement>(null);
  const [stuck, setStuck] = useState(false);
  useEffect(() => {
    const el = sentinel.current;
    if (!el) return;
    const io = new IntersectionObserver(([e]) => setStuck(!e.isIntersecting));
    io.observe(el);
    return () => io.disconnect();
  }, []);

  /* Two views on one static page, switched by the hash so it works from any host:
     "#app" (optionally "#app/risk") is the pit wall; anything else is the intro. */
  const [view, setView] = useState<"intro" | "app">("intro");
  useEffect(() => {
    const sync = () => {
      const h = window.location.hash;
      const next = h.startsWith("#app") ? "app" : "intro";
      setView(next);
      const target = next === "app" ? h.split("/")[1] : h.slice(1);
      requestAnimationFrame(() => {
        const el = target && target !== "call" ? document.getElementById(target) : null;
        if (el) el.scrollIntoView({ behavior: "auto", block: "start" });
        else window.scrollTo({ top: 0 });
      });
    };
    sync();
    window.addEventListener("hashchange", sync);
    return () => window.removeEventListener("hashchange", sync);
  }, []);
  const calls = index.data ? index.data.races.reduce((n, r) => n + r.n_decisions, 0) : 0;
  const callRaces = index.data ? index.data.races.filter((r) => r.n_decisions > 0).length : 0;

  return (
    <>
      <div ref={sentinel} style={{ position: "absolute", top: 0, height: 1, width: 1 }} />
      <header className="nav" data-stuck={stuck}>
        <div className="shell nav-in">
          <a className="brand" href="#top">
            <Mark />
            ApexStrategy
          </a>
          {view === "intro" ? (
            <nav className="nav-links" aria-label="Sections">
              <a href="#how">Inside</a>
              <a href="#brief">Summary</a>
              <a href="#method">Method</a>
              <a className="gh" href={REPO}>GitHub</a>
              <a className="nav-cta" href="#app/call">Open the pit wall</a>
            </nav>
          ) : (
            <nav className="nav-links" aria-label="Pit wall sections">
              <a href="#app/call">The call</a>
              <a href="#app/why">Why</a>
              <a href="#app/risk">Risk</a>
              <a href="#app/race">The race</a>
              <a className="gh" href="#top">&larr; Intro</a>
            </nav>
          )}
        </div>
      </header>
      <div className="kerb" aria-hidden />

      {view === "intro" ? (
        <main id="top" key="intro">
          <PitWall d={heroCall} race={hero.data?.race ?? null} />
          <Doors d={heroCall} />
          <CaseStudy />
          <Method />
          <FinalCall calls={calls} races={callRaces} />
        </main>
      ) : (
        <main id="pitwall" key="app" className="app-view">
          <section className="shell app-head">
            <p className="small"><a href="#top">Intro</a> / Pit wall</p>
            <h1>The pit wall</h1>
          </section>
        {/* The call */}
        <section id="call" className="band">
          <div className="shell" style={{ display: "grid", gap: 28 }}>
            <Reveal style={{ display: "grid", gap: 14 }}>
              <h2>Pick a race, a lap and a driver.</h2>
              <p className="lede">
                At each state the engine simulates around 90 legal pit plans a thousand times each, all
                against the same random draws, so differences come from strategy and not from luck.
                Nothing you see was fitted on the race it is shown against.
              </p>
            </Reveal>

            <div className="controls card pad">
              <div className="field">
                <span>Race (2024 season)</span>
                {index.data ? (
                  <div className="seg" role="group" aria-label="Race">
                    {index.data.races.map((r) => (
                      <button key={r.circuit} aria-pressed={r.circuit === circuit} onClick={() => setCircuit(r.circuit)} title={r.n_decisions === 0 ? "Excluded from fitting" : undefined}>
                        {circuitName(r.circuit)}
                        {r.n_decisions === 0 && <span style={{ color: "var(--ink-3)" }}> ·&nbsp;excluded</span>}
                      </button>
                    ))}
                  </div>
                ) : (
                  <Skeleton h={44} label="Loading races" />
                )}
              </div>
              {!excluded && laps.length > 0 && (
                <div className="controls-row">
                  <div className="field">
                    <span>Decision lap</span>
                    <div className="seg mono" role="group" aria-label="Decision lap">
                      {laps.map((l) => (
                        <button key={l} aria-pressed={l === lap} onClick={() => setLap(l)}>
                          {l}
                        </button>
                      ))}
                    </div>
                  </div>
                  <div className="field">
                    <span>Driver (the six leading runners at that lap)</span>
                    <div className="seg mono" role="group" aria-label="Driver">
                      {drivers.map((d) => (
                        <button key={d} aria-pressed={d === decision?.ego} onClick={() => setDriver(d)} title={teamName(teamOf(d))}>
                          <i className="tm" style={{ background: teamColor(teamOf(d)) }} aria-hidden />
                          {d}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
              )}
            </div>

            {file.loading && <Skeleton h={460} label={`Loading ${circuitName(circuit)}`} />}
            {file.error && <div className="note-box">Could not load this race: {file.error}</div>}
            {excluded && file.data && (
              <div className="note-box" style={{ fontSize: 15 }}>
                <strong>No call is offered for {circuitName(circuit)}.</strong> {plain(file.data.method.reason)} Its
                stints are still shown in the race section below.
              </div>
            )}
            {decision && <TheCall decision={decision} team={teamOf(decision.ego)} />}
          </div>
        </section>

        {/* Why */}
        {decision && (
          <section id="why" className="band">
            <div className="shell why-grid">
              <Reveal style={{ display: "grid", gap: 14, alignContent: "start" }}>
                <h2>An answer you can add up.</h2>
                <p className="body">
                  The recommendation comes out of the simulator, so it is explained by the simulator. These
                  are the same seconds the simulator added up, regrouped by cause. They reconcile to the
                  headline to a millionth of a second, and the code refuses to export if they ever don&rsquo;t.
                </p>
              </Reveal>
              <div className="card pad">
                {decision.explanation ? (
                  <>
                    <p className="small" style={{ marginBottom: 14 }}>
                      {decision.ego} at lap {decision.from_lap}: {planLabel(decision.explanation.plan.label)} instead of the plan as run,
                      over {decision.explanation.n_sims.toLocaleString()} paired simulations (a separate, larger run, so the net can
                      differ slightly from the headline above)
                    </p>
                    <Waterfall why={decision.explanation} />
                  </>
                ) : (
                  <p className="body">
                    At this state the engine agrees with what the team actually did, so there is no difference to
                    take apart. Try another lap or driver.
                  </p>
                )}
              </div>
            </div>
          </section>
        )}

        {/* Risk */}
        {decision && (
          <section id="risk" className="band tint">
            <div className="shell" style={{ display: "grid", gap: 28 }}>
              <Reveal style={{ display: "grid", gap: 14 }}>
                <h2>Price the risk, not just the average.</h2>
                <p className="lede">
                  A desk would never choose a position on expected return alone, and a strategist shouldn&rsquo;t pick a
                  pit stop that way either. Each plan below sits at its expected gain and its expected shortfall, the
                  average of its worst 10% of outcomes. Set how much you mind a bad day and watch the call move.
                </p>
              </Reveal>
              <RiskDesk decision={decision} />
              <p className="small">
                Both axes are columns the engine already computes from paired simulations. The appetite is yours to
                choose: the engine ranks on the average and deliberately does not pick a risk preference for you.
                Mean-CVaR selection is borrowed from portfolio theory; this is race time, not money.
              </p>
            </div>
          </section>
        )}

        {/* Race */}
        {file.data && (
          <section id="race" className="band">
            <div className="shell" style={{ display: "grid", gap: 28 }}>
              <Reveal style={{ display: "grid", gap: 14 }}>
                <h2>What actually happened at {circuitName(circuit)}.</h2>
                <p className="lede">
                  Observed timing only. Laps are flagged, never dropped, so you can see exactly how much of the race the
                  models were allowed to learn from.
                </p>
              </Reveal>
              <div className="race-grid">
                <div className="card pad" style={{ display: "grid", gap: 12 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", gap: 12, flexWrap: "wrap" }}>
                    <h3>Stints</h3>
                    <span className="small">
                      {file.data.race.total_laps} laps, {file.data.race.drivers.length} starters
                      {decision ? `, ${decision.ego} highlighted` : ""}
                    </span>
                  </div>
                  <StintTrace race={file.data.race} focus={decision?.ego} decisionLap={decision?.from_lap} rowH={13} />
                  {file.data.race.caution_laps.length > 0 && <span className="small">Shaded columns are safety car or virtual safety car laps.</span>}
                </div>
                <div className="card pad" style={{ display: "grid", gap: 14, alignContent: "start" }}>
                  <h3>Where the laps went</h3>
                  <div className="yield">
                    <b className="num">{pct(file.data.race.data_quality.clean_yield, 1)}</b>
                    <span className="small">
                      clean and usable ({file.data.race.data_quality.clean_laps.toLocaleString()} of{" "}
                      {file.data.race.data_quality.total_laps_recorded.toLocaleString()})
                    </span>
                  </div>
                  <div style={{ display: "grid", gap: 8 }}>
                    {file.data.race.data_quality.exclusions.map((e) => {
                      const share = e.n_laps / file.data!.race.data_quality.total_laps_recorded;
                      return (
                        <div key={e.reason} className="ex-row">
                          <span>{e.reason.replace(/_/g, " ")}</span>
                          <div>
                            <i style={{ width: `${Math.max(1, share * 100 * 2.2)}%` }} />
                          </div>
                          <span className="num">{e.n_laps}</span>
                        </div>
                      );
                    })}
                  </div>
                  <p className="small">
                    Dirty air means the car started the lap within a second of the one ahead, so its time says more
                    about traffic than about tyres.
                  </p>
                </div>
              </div>
            </div>
          </section>
        )}

        </main>
      )}
      <Footer />

      <style>{`
        .app-head{display:grid;gap:10px;padding-top:clamp(28px,4vw,56px)}.app-head h1{font-size:clamp(40px,5vw,64px);text-transform:uppercase;line-height:.95}.app-head a{color:var(--ink-2)}.app-view #call{border-top:0;padding-top:clamp(20px,3vw,36px)}.tm{display:inline-block;width:3px;height:12px;border-radius:2px;margin-right:7px;vertical-align:-1px}.nav-cta{background:var(--accent);color:#fff!important;padding:9px 14px;border-radius:999px;font-weight:600}
        .hero{display:grid;gap:clamp(28px,4vw,48px);padding-top:clamp(32px,5vw,72px);padding-bottom:clamp(56px,8vw,104px)}
        .hero-top{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(0,1fr);gap:clamp(24px,4vw,64px);align-items:end}@media(max-width:900px){.hero-top{grid-template-columns:minmax(0,1fr)}}.hero-copy{display:grid;gap:18px;max-width:760px}
        .hero-by{color:var(--ink-2)}
        .hero-cta{display:flex;gap:12px;flex-wrap:wrap;margin-top:6px}
        .hero-fig{padding:clamp(16px,2.2vw,26px);display:grid;gap:14px;animation:rise .9s var(--ease) both}
        .hero-fig-head{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;font-size:14px;color:var(--ink-2)}
        .legend{display:flex;gap:14px}
        @keyframes rise{from{opacity:0;transform:translateY(16px)}}
        .controls{display:grid;gap:18px}
        .controls-row{display:flex;gap:24px;flex-wrap:wrap}
        .why-grid{display:grid;grid-template-columns:minmax(0,.8fr) minmax(0,1.2fr);gap:clamp(24px,4vw,56px);align-items:start}
        @media(max-width:900px){.why-grid{grid-template-columns:minmax(0,1fr)}}
        .race-grid{display:grid;grid-template-columns:minmax(0,1.6fr) minmax(0,1fr);gap:20px;align-items:start}
        @media(max-width:960px){.race-grid{grid-template-columns:minmax(0,1fr)}}
        .yield{display:flex;align-items:baseline;gap:10px;flex-wrap:wrap}
        .yield b{font-size:40px;font-weight:500;letter-spacing:-.04em;color:var(--ink)}
        .ex-row{display:grid;grid-template-columns:92px minmax(0,1fr) 40px;gap:10px;align-items:center;font-size:13.5px;color:var(--ink-2)}
        .ex-row div i{display:block;height:8px;border-radius:4px;background:var(--ink-3);opacity:.55;transition:width .6s var(--ease)}
        .ex-row .num{text-align:right}
      `}</style>
    </>
  );
}

