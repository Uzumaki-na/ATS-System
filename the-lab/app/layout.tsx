import type { Metadata } from "next";
import { Crimson_Pro, IBM_Plex_Mono } from "next/font/google";
import "./globals.css";
import { AppStateProvider } from "@/components/app-state";
import { NavBar } from "@/components/navbar";

const crimsonPro = Crimson_Pro({
  subsets: ["latin"],
  weight: ["400", "600", "700"],
  variable: "--font-crimson-pro",
  display: "swap",
});

const ibmPlexMono = IBM_Plex_Mono({
  subsets: ["latin"],
  weight: ["400", "500", "600"],
  variable: "--font-ibm-plex-mono",
  display: "swap",
});

export const metadata: Metadata = {
  title: "The Lab — TriadRank ATS Showcase",
  description:
    "A transparent, three-tier ML pipeline for resume scoring. See exactly how your resume is scored — no black box.",
  openGraph: {
    title: "The Lab — TriadRank ATS Showcase",
    description:
      "A transparent, three-tier ML pipeline for resume scoring. No black box.",
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      data-scroll-behavior="smooth"
      className={`${crimsonPro.variable} ${ibmPlexMono.variable} h-full`}
    >
      <body className="flex min-h-dvh flex-col antialiased">
        <AppStateProvider>
          <a
            href="#main-content"
            className="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-[100] focus:border-2 focus:border-[#111] focus:bg-[#FFE566] focus:px-4 focus:py-2 focus:font-mono focus:text-xs focus:font-semibold focus:text-[#111] focus:shadow-[4px_4px_0px_#111]"
          >
            Skip to main content
          </a>
          <NavBar />
          <main id="main-content" tabIndex={-1} className="animate-fade-in-up flex flex-1 flex-col outline-none">
            {children}
          </main>
        </AppStateProvider>
      </body>
    </html>
  );
}
