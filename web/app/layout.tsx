import type { Metadata, Viewport } from "next";
import { Geist, Geist_Mono, Titillium_Web } from "next/font/google";
import "./globals.css";

/*
  Titillium Web for headlines, Geist for words and Geist Mono for every figure: a timing number that changes width as
  it ticks is the tell that nobody looked at the numerals. Self-hosted by next/font, so
  viewing the site makes no request to a font provider.
*/
const geist = Geist({ subsets: ["latin"], variable: "--font-geist", display: "swap" });
const geistMono = Geist_Mono({ subsets: ["latin"], variable: "--font-geist-mono", display: "swap" });
// Display face: the squared, technical sans the sport's own graphics lean on.
const titillium = Titillium_Web({ subsets: ["latin"], weight: ["600", "700"], variable: "--font-titillium", display: "swap" });

export const metadata: Metadata = {
  title: "ApexStrategy · F1 pit strategy under uncertainty",
  description:
    "A Formula 1 race strategy engine: it simulates every legal pit plan against the same " +
    "luck, ranks them on expected race time, prices their tail risk, and explains each call " +
    "with arithmetic that adds up.",
};

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  themeColor: "#0a0b0e",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  // Font variables go on <html> so :root can compose them into --font-ui.
  return (
    <html lang="en" className={`${geist.variable} ${geistMono.variable} ${titillium.variable}`}>
      <body>{children}</body>
    </html>
  );
}
