// Rewrites a finished static export so it works from any sub-path, not only a domain root.
// Used for hosted previews; Vercel serves the untouched export from `/`.
//   node scripts/relative-export.mjs out [assetDir]
// With assetDir (e.g. "assets"), _next/ is also renamed, for hosts that reserve "_" names.
import { readFileSync, writeFileSync, readdirSync, statSync, renameSync } from "node:fs";
import { join, extname } from "node:path";

const root = process.argv[2] ?? "out";
const dir = process.argv[3] ?? "_next";
const walk = (d) => readdirSync(d).flatMap((f) => (statSync(join(d, f)).isDirectory() ? walk(join(d, f)) : [join(d, f)]));

for (const file of walk(root)) {
  const ext = extname(file);
  if (![".html", ".js", ".css", ".txt"].includes(ext)) continue;
  let s = readFileSync(file, "utf8");
  const before = s;
  if (ext === ".css") {
    // CSS urls resolve against the stylesheet, which lives in _next/static/css/.
    s = s.replaceAll("url(/_next/static/", "url(../");
  } else if (ext === ".html" || ext === ".txt") {
    s = s.replaceAll('"/_next/', `"./${dir}/`).replaceAll("'/_next/", `'./${dir}/`).replaceAll('href="/icon', 'href="./icon')
      // The same paths inside the serialised React payload, where quotes are escaped.
      .replaceAll('\\"/_next/', `\\"./${dir}/`).replaceAll('\\"/icon', '\\"./icon');
  } else {
    // Webpack's public path, used to load further chunks at run time.
    s = s.replaceAll('"/_next/"', `"./${dir}/"`);
  }
  if (s !== before) writeFileSync(file, s);
}
if (dir !== "_next") renameSync(join(root, "_next"), join(root, dir));
console.log("relative paths written in", root);
