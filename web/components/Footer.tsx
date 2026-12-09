import { Mark } from "./ui";

export function Footer() {
  return (
    <footer className="foot">
      <div className="shell foot-in">
        <div style={{ display: "grid", gap: 10, maxWidth: 520 }}>
          <span className="brand">
            <Mark />
            ApexStrategy
          </span>
          <p className="small">
            Built by Agnella Agrata, Information Systems at Singapore Management University. Python 3.11 for the engine
            (FastF1, pandas and Parquet, a linear pace model tested against LightGBM, vectorised Monte Carlo, pytest), Next.js and TypeScript for
            this page. Timing data from the public FastF1 archive.
          </p>
          <p className="small" style={{ display: "flex", gap: 16, flexWrap: "wrap" }}>
            <a href="https://github.com/agnellla/apexstrategy">Source on GitHub</a>
            <a href="https://agnella.vercel.app">Portfolio</a>
            <a href="https://linkedin.com/in/agnellagrata">LinkedIn</a>
          </p>
        </div>
        <details className="legal">
          <summary className="small">Privacy and terms</summary>
          <div className="small" style={{ display: "grid", gap: 8, marginTop: 10 }}>
            <p>
              This site is static files and precomputed JSON. It has no accounts, forms, cookies, analytics or tracking,
              and the fonts are served from the same origin. Your selections stay in the browser tab.
            </p>
            <p>
              A personal portfolio project, not affiliated with Formula 1, the FIA or any team. The figures are the output
              of a statistical model with the limits stated above; they are not advice of any kind.
            </p>
          </div>
        </details>
      </div>
      <style>{`
        .foot{border-top:1px solid var(--rule);padding:48px 0 64px}
        .foot-in{display:flex;justify-content:space-between;gap:32px;flex-wrap:wrap;align-items:start}
        .legal{max-width:420px}
        .legal summary{text-decoration:underline;text-underline-offset:3px}
      `}</style>
    </footer>
  );
}
