import type { NextConfig } from "next";

// /api/* is served by the streaming App Router Route Handler at
// app/api/[...path]/route.ts (replaces rewrites() which truncated
// multipart PDF uploads above ~10 MiB in Next 16).
// BACKEND_URL is read server-side only and never ships to the browser.
// NEXT_PUBLIC_UPLOAD_ORIGIN (optional) enables direct HTTPS uploads for
// /rank/pdf on Vercel to avoid the 4.5 MB Function payload limit.
// NEXT_PUBLIC_VERCEL_PLATFORM exposes only a non-secret boolean flag so
// the client enforces safe fallback limits on Vercel when direct upload
// is not configured.
// NEXT_DIST_DIR allows isolated verification builds without disturbing a
// running dev server's .next directory.
function resolveDistDir(raw?: string): string | undefined {
  const trimmed = raw?.trim();
  if (!trimmed) return undefined;
  if (trimmed.includes("..") || trimmed.startsWith("/") || trimmed.startsWith("\\") || /^[A-Za-z]:/.test(trimmed)) {
    return undefined;
  }
  return trimmed;
}

const distDir = resolveDistDir(process.env.NEXT_DIST_DIR);

const nextConfig: NextConfig = {
  ...(distDir ? { distDir } : {}),
  env: {
    NEXT_PUBLIC_VERCEL_PLATFORM: process.env.VERCEL === "1" ? "1" : "0",
  },
  turbopack: {
    root: process.cwd(),
  },
};

export default nextConfig;
