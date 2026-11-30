import type { Metadata } from "next";
import Link from "next/link";
import "./globals.css";

export const metadata: Metadata = {
  title: "AI Video Editor & Transcription Pipeline",
  description: "Multi-agent Hindi/Hinglish transcription, editing, and subtitle burn-in studio",
};

export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" className="dark" suppressHydrationWarning>
      <body
        suppressHydrationWarning
        className="min-h-screen bg-zinc-950 text-zinc-100 antialiased"
      >
        <header className="border-b border-zinc-800 bg-zinc-950/80 backdrop-blur">
          {/* ...existing header and main content... */}
        </header>
        <main className="mx-auto max-w-6xl px-6 py-8">{children}</main>
      </body>
    </html>
  );
}