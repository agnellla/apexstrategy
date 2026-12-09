import type { Metadata, Viewport } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";

/*
  Geist for words and Geist Mono for every figure: a timing number that changes width as
  it ticks is the tell that nobody looked at the numerals. Self-hosted by next/font, so
  viewing the site makes no request to a font provider.
*/
const geist = Geist({ subsets: ["latin"], variable: "--font-geist", display: "swap" });
const geistMono = Geist_Mono({ subsets: ["latin"], variable: "--font-geist-mono", display: "swap" });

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
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#fbfbfa" },
    { media: "(prefers-color-scheme: dark)", color: "#0b0d10" },
  ],
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  // Font variables go on <html> so :root can compose them into --font-ui.
  return (
    <html lang="en" className={`${geist.variable} ${geistMono.variable}`}>
      <body>{children}</body>
    </html>
  );
}
