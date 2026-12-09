# ApexStrategy showcase

The Next.js half of D9's two front ends. It carries the UI/UX story; the internal
diagnostics live in the Python CLIs (`replay`, `calibration`, `strategy --explain`), which
is why no Streamlit app was built.

## It has no backend, on purpose

Everything under `public/data/` is precomputed by the Python side:

```bash
uv run python -m apexstrategy.showcase            # all seven races, ~5 min
uv run python -m apexstrategy.showcase --circuits hungary --laps 20
```

That produces one JSON file per race plus an index, about 800 KB in total, and the app is
a static export (`output: "export"`). No cold starts, no hosting cost, and every figure on
screen was produced by the same code the Phase 7 replay gate ran against. The trade-off is
real and stated: a visitor explores grid points, not arbitrary states.

Re-run the export whenever the engine changes. `lib/types.ts` is hand-written against the
export's shape so that a contract change fails the type check rather than rendering
`undefined` into a table.

## Local

```bash
npm install
npm run dev          # http://localhost:3000
npm run build        # static export to out/
npm run typecheck
```

## Deploying

Point Vercel at this directory as the project root. The framework preset is Next.js and
needs no further configuration; `output: "export"` produces static files that Vercel serves
directly. `public/data/` is committed, so a deploy does not need Python or the Parquet
store.

## Design notes

One page, read top to bottom the way a pit wall reads a call: the race as it stood at the
decision lap (everything after it veiled, because the engine never sees it), the call and
its window, the arithmetic behind it, a risk desk, the race as observed, and the method.

Register: a strategy sheet on white. Geist for words, Geist Mono for every figure, the three
tyre compounds as the only chart hues (always with a text label), one teal accent for time
gained and for controls. Light and dark both follow the system setting. One entrance motion
(sections rise in once), number tweens when a selection changes, and the hero traces draw
in; all of it is switched off under `prefers-reduced-motion`.

Every number on screen is read from `public/data/`. The only arithmetic the page does is
the risk desk, a port of `apexstrategy.strategy.risk` (mean minus lambda times CVaR over the
exported `delta_s` and `cvar10_delta_s` columns), because the risk appetite is the one input
a precomputed grid cannot know in advance.

## Previews on a sub-path

`node scripts/relative-export.mjs out` rewrites a finished export to use relative paths, so
it can be served from any sub-path rather than only a domain root. Vercel does not need it.
