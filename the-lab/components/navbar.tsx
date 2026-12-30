"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { Settings, Terminal, ArrowRight, Menu, X } from "lucide-react";
import { useAppState } from "@/components/app-state";

const NAV_LINKS = [
  { href: "/", label: "Abstract" },
  { href: "/sandbox", label: "Sandbox" },
  { href: "/results", label: "Results" },
  { href: "/performance", label: "Performance" },
  { href: "/methodology", label: "Methodology" },
] as const;

export function NavBar() {
  const pathname = usePathname();
  return <Navigation key={pathname} pathname={pathname} />;
}

function Navigation({ pathname }: { pathname: string }) {
  const [mobileOpen, setMobileOpen] = useState(false);
  const { apiKey, capabilities, setSettingsOpen, terminalOpen, setTerminalOpen } = useAppState();

  useEffect(() => {
    if (!mobileOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setMobileOpen(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [mobileOpen]);

  const isActive = (href: string) =>
    href === "/" ? pathname === "/" : pathname.startsWith(href);

  const openSettings = () => {
    setMobileOpen(false);
    setSettingsOpen(true);
  };

  const toggleTerminal = () => {
    setMobileOpen(false);
    setTerminalOpen(!terminalOpen);
  };

  const needsAuthBadge = capabilities.auth_required && !apiKey;

  return (
    <header className="sticky top-0 z-50 h-14 border-b border-[#111] bg-white/95 backdrop-blur-md shadow-[4px_4px_0px_0px_rgba(17,17,17,1)]">
      <div className="mx-auto flex h-full max-w-7xl items-center gap-4 px-4 sm:gap-8 sm:px-6">
        {/* Brand */}
        <Link
          href="/"
          className="flex shrink-0 items-center gap-2 font-mono text-sm font-semibold uppercase tracking-[0.05em] text-[#111] no-underline"
        >
          <span className="inline-block size-2 bg-[#0000FF]" aria-hidden="true" />
          THE LAB
        </Link>

        {/* Desktop Nav */}
        <nav aria-label="Primary" className="hidden md:flex md:items-center md:gap-6">
          {NAV_LINKS.map((link) => {
            const active = isActive(link.href);
            return (
              <Link
                key={link.href}
                href={link.href}
                aria-current={active ? "page" : undefined}
                className={`border-b-2 py-[3px] font-mono text-xs uppercase tracking-[0.075em] transition-colors duration-150 ${
                  active
                    ? "border-[#0000FF] font-semibold text-[#111]"
                    : "border-transparent font-medium text-[#555] hover:border-[#111] hover:text-[#111]"
                }`}
              >
                {link.label}
              </Link>
            );
          })}
        </nav>

        {/* Toolbar */}
        <div className="ml-auto flex items-center gap-1.5 sm:gap-2">
          {/* Settings */}
          <button
            type="button"
            onClick={openSettings}
            aria-label={needsAuthBadge ? "Settings (API key required)" : "Settings"}
            aria-haspopup="dialog"
            title="Runtime settings and API key"
            className="relative flex size-9 cursor-pointer items-center justify-center border border-transparent bg-transparent text-[#111] transition-all duration-150 hover:border-[#111] hover:bg-[#dad8e8] hover:shadow-[2px_2px_0px_0px_#111]"
          >
            <Settings className="size-4" aria-hidden="true" />
            {(apiKey || needsAuthBadge) && (
              <span
                aria-hidden="true"
                className={`absolute top-1.5 right-1.5 size-2 border border-white ${
                  needsAuthBadge ? "bg-[#c9002b]" : "bg-[#007a00]"
                }`}
              />
            )}
          </button>

          {/* Terminal */}
          <button
            type="button"
            onClick={toggleTerminal}
            aria-label={terminalOpen ? "Close activity terminal" : "Open activity terminal"}
            aria-expanded={terminalOpen}
            title="Client activity log"
            className={`flex size-9 cursor-pointer items-center justify-center border transition-all duration-150 hover:border-[#111] hover:bg-[#dad8e8] hover:shadow-[2px_2px_0px_0px_#111] ${
              terminalOpen
                ? "border-[#111] bg-[#111] text-white hover:bg-[#111] hover:text-white"
                : "border-transparent bg-transparent text-[#111]"
            }`}
          >
            <Terminal className="size-4" aria-hidden="true" />
          </button>

          {/* CTA */}
          <Link
            href="/sandbox"
            className="hidden cursor-pointer items-center gap-2 border border-[#111] bg-[#111] px-4 py-2 font-mono text-xs font-semibold uppercase tracking-[0.075em] text-white shadow-[4px_4px_0px_0px_#0000FF] transition-all duration-150 hover:-translate-x-0.5 hover:-translate-y-0.5 hover:shadow-[6px_6px_0px_0px_#0000FF] active:translate-x-0 active:translate-y-0 active:shadow-[4px_4px_0px_0px_#0000FF] sm:inline-flex"
          >
            Execute Analysis
            <ArrowRight className="size-3.5" aria-hidden="true" />
          </Link>

          {/* Mobile hamburger */}
          <button
            type="button"
            aria-label={mobileOpen ? "Close navigation menu" : "Open navigation menu"}
            aria-expanded={mobileOpen}
            aria-controls="mobile-primary-nav"
            className="flex size-9 cursor-pointer items-center justify-center text-[#111] md:hidden"
            onClick={() => setMobileOpen(!mobileOpen)}
          >
            {mobileOpen ? <X className="size-5" aria-hidden="true" /> : <Menu className="size-5" aria-hidden="true" />}
          </button>
        </div>
      </div>

      {/* Mobile Nav */}
      {mobileOpen && (
        <nav
          id="mobile-primary-nav"
          aria-label="Mobile navigation"
          className="border-t border-[#111] bg-white shadow-[0_6px_0px_0px_rgba(17,17,17,0.12)] md:hidden"
        >
          <div className="flex flex-col px-6 pb-4 pt-2">
            {NAV_LINKS.map((link) => {
              const active = isActive(link.href);
              return (
                <Link
                  key={link.href}
                  href={link.href}
                  aria-current={active ? "page" : undefined}
                  onClick={() => setMobileOpen(false)}
                  className={`border-l-2 py-3 pl-3 font-mono text-sm uppercase tracking-[0.075em] transition-colors ${
                    active
                      ? "border-[#0000FF] font-semibold text-[#111]"
                      : "border-transparent font-medium text-[#333] hover:border-[#111] hover:text-[#111]"
                  }`}
                >
                  {link.label}
                </Link>
              );
            })}
            <hr className="my-3 border-[#111]/20" />
            <div className="flex flex-wrap gap-2 pt-1">
              <button
                type="button"
                onClick={openSettings}
                className="flex cursor-pointer items-center gap-2 border border-[#111] px-3 py-2 font-mono text-xs uppercase text-[#111] transition-colors hover:bg-[#E5E5FF]"
              >
                <Settings className="size-4" aria-hidden="true" />
                Settings
              </button>
              <button
                type="button"
                onClick={toggleTerminal}
                aria-expanded={terminalOpen}
                className="flex cursor-pointer items-center gap-2 border border-[#111] px-3 py-2 font-mono text-xs uppercase text-[#111] transition-colors hover:bg-[#E5E5FF]"
              >
                <Terminal className="size-4" aria-hidden="true" />
                Activity Log
              </button>
            </div>
          </div>
        </nav>
      )}
    </header>
  );
}
