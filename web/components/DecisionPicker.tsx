import type { CircuitFile, Decision } from "@/lib/types";

/** The decision for a lap and driver, falling back to the first runner at that lap. */
export function pickDecision(file: CircuitFile, lap: number, driver: string): Decision | null {
  return (
    file.decisions.find((d) => d.from_lap === lap && d.ego === driver) ??
    file.decisions.find((d) => d.from_lap === lap) ??
    file.decisions[0] ??
    null
  );
}
