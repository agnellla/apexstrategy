"use client";

import type { Compound } from "@/lib/types";
import { useReveal } from "@/lib/hooks";

export const compoundColor = (c: Compound | string) =>
  ({
    SOFT: "var(--soft)",
    MEDIUM: "var(--medium)",
    HARD: "var(--hard)",
    INTERMEDIATE: "var(--inter)",
    WET: "var(--wet)",
  })[c as string] ?? "var(--rule-strong)";

const NAMES: Record<string, string> = {
  SOFT: "Soft",
  MEDIUM: "Medium",
  HARD: "Hard",
  INTERMEDIATE: "Inter",
  WET: "Wet",
  UNKNOWN: "Unknown",
};
export const compoundName = (c: string) => NAMES[c] ?? c;

export function Chip({ compound, age }: { compound: Compound | string; age?: number }) {
  return (
    <span className="chip">
      <i style={{ background: compoundColor(compound) }} aria-hidden />
      {compoundName(compound)}
      {age !== undefined && <span style={{ color: "var(--ink-3)" }}>{age} laps old</span>}
    </span>
  );
}

export function Reveal({
  children,
  className = "",
  style,
  as: Tag = "div",
}: {
  children: React.ReactNode;
  className?: string;
  style?: React.CSSProperties;
  as?: "div" | "section" | "header";
}) {
  const ref = useReveal<HTMLDivElement>();
  return (
    <Tag ref={ref as React.RefObject<HTMLDivElement>} className={`reveal ${className}`} style={style}>
      {children}
    </Tag>
  );
}

export function Skeleton({ h, label }: { h: number; label: string }) {
  return <div className="skel" style={{ height: h }} role="status" aria-label={label} />;
}

/** The "this is a strategy nobody ran" marker, shown wherever a number is counterfactual. */
export function Counterfactual() {
  return (
    <span className="tag cf" title="A strategy nobody ran. Never validated against an outcome.">
      Counterfactual
    </span>
  );
}

export function Mark() {
  return (
    <svg width="22" height="22" viewBox="0 0 22 22" aria-hidden>
      <rect x="1" y="4" width="20" height="3" rx="1.5" fill="var(--soft)" />
      <rect x="1" y="9.5" width="13" height="3" rx="1.5" fill="var(--medium)" />
      <rect x="1" y="15" width="17" height="3" rx="1.5" fill="var(--ink)" />
      <rect x="15.5" y="8" width="1.6" height="12" rx="0.8" fill="var(--accent)" />
    </svg>
  );
}
