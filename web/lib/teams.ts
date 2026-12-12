/**
 * Team colours as F1's own timing graphics use them for the 2024 season, copied from
 * FastF1's official constants (`fastf1.plotting`, season2024, `Official`). Colour only:
 * no team names are styled as marks and no logos are used.
 */
const TEAM_COLORS: Record<string, string> = {
  alpine: "#0093cc",
  "aston martin": "#229971",
  ferrari: "#e8002d",
  haas: "#b6babd",
  mclaren: "#ff8000",
  mercedes: "#27f4d2",
  rb: "#6692ff",
  "red bull": "#3671c6",
  sauber: "#52e252",
  williams: "#64c4ff",
};

/** The export carries FastF1's TeamName ("Red Bull Racing", "Kick Sauber", "Haas F1 Team"). */
export function teamKey(team?: string | null) {
  const t = (team ?? "").toLowerCase();
  if (t.startsWith("red bull")) return "red bull";
  if (t.includes("sauber")) return "sauber";
  if (t.startsWith("haas")) return "haas";
  if (t === "rb" || t.includes("visa") || t.includes("racing bulls")) return "rb";
  return t;
}

export const teamColor = (team?: string | null) => TEAM_COLORS[teamKey(team)] ?? "var(--ink-3)";

export const teamName = (team?: string | null) =>
  ({ "red bull": "Red Bull", sauber: "Sauber", haas: "Haas", rb: "RB" } as Record<string, string>)[teamKey(team)] ?? team ?? "";
