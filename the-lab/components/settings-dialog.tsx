"use client";

import { useMemo, useState } from "react";
import { Eye, EyeOff, KeyRound, RefreshCw, Shield, Trash2 } from "lucide-react";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { Button } from "@/components/ui/button";
import { formatBytes, getUploadTransport, healthCheck } from "@/lib/api";
import { getEffectiveUploadCapabilities, isValidBearerToken } from "@/lib/upload";
import { useAppState } from "@/components/app-state";

export default function SettingsDialog() {
  const {
    capabilities,
    capabilitiesSource,
    capabilitiesWarning,
    capabilitiesLoading,
    refreshCapabilities,
    apiKey,
    setApiKey,
    clearApiKey,
    currentRun,
    clearCurrentRun,
    appendLog,
    settingsOpen,
    setSettingsOpen,
  } = useAppState();

  const [draftKey, setDraftKey] = useState("");
  const [showKey, setShowKey] = useState(false);
  const [statusMessage, setStatusMessage] = useState<string>("");
  const [verifying, setVerifying] = useState(false);

  const uploadTransport = useMemo(() => getUploadTransport(), []);
  const effectiveCapabilities = useMemo(
    () => getEffectiveUploadCapabilities(capabilities, uploadTransport),
    [capabilities, uploadTransport],
  );

  const handleOpenChange = (nextOpen: boolean) => {
    if (nextOpen) {
      setDraftKey(apiKey);
      setShowKey(false);
      setStatusMessage("");
    }
    setSettingsOpen(nextOpen);
  };

  const handleSaveKey = async () => {
    const trimmed = draftKey.trim();
    if (trimmed && !isValidBearerToken(trimmed)) {
      setStatusMessage("Invalid Bearer key format. Remove spaces or control characters and retry.");
      return;
    }
    setApiKey(trimmed);
    setVerifying(true);
    setStatusMessage("Checking backend connectivity...");
    await refreshCapabilities();
    const healthy = await healthCheck({ apiKey: trimmed });
    setVerifying(false);
    if (healthy) {
      const msg = trimmed
        ? "Key applied in memory. Backend health check succeeded."
        : "Key cleared. Backend health check succeeded.";
      setStatusMessage(msg);
      appendLog("SUCCESS", msg);
    } else {
      const msg = trimmed
        ? "Key applied in memory, but backend health check returned unhealthy or unreachable."
        : "Backend health check returned unhealthy or unreachable.";
      setStatusMessage(msg);
      appendLog("WARN", msg);
    }
  };

  const handleClearKey = () => {
    setDraftKey("");
    clearApiKey();
    setStatusMessage("API Bearer key removed from memory.");
  };

  const handleClearRun = () => {
    clearCurrentRun();
    setStatusMessage("Active results cleared from memory and any legacy session storage removed.");
  };

  return (
    <Dialog open={settingsOpen} onOpenChange={handleOpenChange}>
      <DialogContent className="w-[calc(100vw-2rem)] max-h-[90dvh] overflow-y-auto rounded-none border border-[#111] bg-white p-0 shadow-[6px_6px_0px_#111] sm:max-w-lg">
        <div className="border-b border-[#111] bg-[#f0f0ee] px-5 py-3.5 pr-12">
          <DialogTitle className="font-mono text-xs font-semibold uppercase tracking-widest text-[#111]">
            Runtime Settings &amp; Privacy
          </DialogTitle>
          <DialogDescription className="mt-1 font-mono text-[11px] text-[#555]">
            Effective server limits, optional in-memory API key, and session privacy controls.
          </DialogDescription>
        </div>

        <div className="space-y-5 p-5 font-mono text-xs">
          {/* ── Effective Capabilities ── */}
          <section aria-labelledby="settings-caps-heading" className="space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 id="settings-caps-heading" className="font-semibold uppercase tracking-wider text-[#111]">
                Server Capabilities
              </h3>
              <button
                type="button"
                onClick={() => void refreshCapabilities()}
                disabled={capabilitiesLoading}
                className="inline-flex cursor-pointer items-center gap-1.5 border border-[#111] bg-white px-2 py-1 text-[10px] uppercase tracking-wider hover:bg-[#E5E5FF] disabled:opacity-50"
              >
                <RefreshCw className={`size-3 ${capabilitiesLoading ? "animate-spin" : ""}`} />
                Refresh
              </button>
            </div>

            <div className="border border-[#111] bg-[#F9F9F6] p-3">
              <div className="mb-2 flex items-center justify-between">
                <span className="text-[10px] uppercase text-[#555]">Source</span>
                <span
                  className={`px-1.5 py-0.5 text-[10px] font-semibold uppercase text-white ${
                    capabilitiesSource === "live" ? "bg-[#007a00]" : "bg-[#FF8800]"
                  }`}
                >
                  {capabilitiesSource === "live" ? "Live /capabilities" : "Default fallback"}
                </span>
              </div>
              <dl className="grid grid-cols-2 gap-y-1.5 text-[11px]">
                <dt className="text-[#555]">API version</dt>
                <dd className="text-right font-semibold">v{capabilities.version}</dd>
                <dt className="text-[#555]">Ranking engine</dt>
                <dd className="text-right font-semibold uppercase">{capabilities.ranking_version ?? "v2"}</dd>
                <dt className="text-[#555]">Max PDF files</dt>
                <dd className="text-right tabular-nums">{capabilities.max_pdf_files}</dd>
                <dt className="text-[#555]">Max size / file</dt>
                <dd className="text-right tabular-nums">{formatBytes(effectiveCapabilities.max_pdf_bytes)}</dd>
                <dt className="text-[#555]">Max batch size</dt>
                <dd className="text-right tabular-nums">{formatBytes(effectiveCapabilities.max_batch_bytes)}</dd>
                <dt className="text-[#555]">Max JD length</dt>
                <dd className="text-right tabular-nums">
                  {effectiveCapabilities.max_job_description_chars.toLocaleString()} chars
                </dd>
                <dt className="text-[#555]">Upload transport</dt>
                <dd className="text-right font-semibold break-all">
                  {uploadTransport.mode === "direct"
                    ? `Direct HTTPS (${uploadTransport.origin})`
                    : uploadTransport.mode === "invalid"
                      ? "Invalid config"
                      : uploadTransport.isVercel
                        ? "Vercel proxy fallback"
                        : "Same-origin proxy"}
                </dd>
                <dt className="text-[#555]">API auth</dt>
                <dd className="text-right font-semibold">
                  {effectiveCapabilities.auth_required ? "Required (Bearer)" : "Public demo (none)"}
                </dd>
              </dl>
              {uploadTransport.mode === "invalid" && uploadTransport.error && (
                <p className="mt-2 border-t border-[#c9002b]/40 pt-2 text-[10px] text-[#8c001e]">
                  {uploadTransport.error}
                </p>
              )}
              {uploadTransport.mode === "proxy" && uploadTransport.isVercel && (
                <p className="mt-2 border-t border-[#ddd] pt-2 text-[10px] text-[#7a4200]">
                  Vercel proxy fallback caps batches at {formatBytes(effectiveCapabilities.max_batch_bytes)} (below the 4.5 MB platform limit). Set <code>NEXT_PUBLIC_UPLOAD_ORIGIN</code> for full batches.
                </p>
              )}
              {capabilitiesWarning && (
                <p className="mt-2 border-t border-[#ddd] pt-2 text-[10px] text-[#7a4200]">
                  {capabilitiesWarning}
                </p>
              )}
            </div>
          </section>

          {/* ── Optional Override for Private Backends ── */}
          <details className="border-t border-[#ddd] pt-4" open={Boolean(apiKey || capabilities.auth_required)}>
            <summary className="flex cursor-pointer items-center justify-between gap-2 font-semibold uppercase tracking-wider text-[#111]">
              <span className="flex items-center gap-1.5">
                <KeyRound className="size-3.5" />
                Private Backend Key (optional)
              </span>
              <span
                className={`px-1.5 py-0.5 text-[10px] font-semibold uppercase ${
                  apiKey
                    ? "bg-[#0000CC] text-white"
                    : capabilities.auth_required
                      ? "bg-[#c9002b] text-white"
                      : "bg-[#EEEEEE] text-[#333]"
                }`}
              >
                {apiKey ? "Set in memory" : capabilities.auth_required ? "Required" : "Not needed"}
              </span>
            </summary>

            <div className="mt-2.5 space-y-2.5">
              <label htmlFor="settings-api-key" className="block text-[11px] text-[#444]">
                Not required for the public portfolio demo. Only enter a Bearer token if pointing to a private authenticated backend. Held in memory only.
              </label>

              <div className="flex items-stretch gap-2">
                <input
                  id="settings-api-key"
                  type={showKey ? "text" : "password"}
                  autoComplete="off"
                  spellCheck={false}
                  value={draftKey}
                  onChange={(e) => setDraftKey(e.target.value)}
                  placeholder="Enter Bearer API key"
                  className="min-w-0 flex-1 border border-[#111] bg-white px-3 py-2 text-xs outline-none focus:ring-2 focus:ring-[#0000FF]"
                />
                <button
                  type="button"
                  onClick={() => setShowKey((v) => !v)}
                  aria-label={showKey ? "Hide API key" : "Show API key"}
                  aria-pressed={showKey}
                  className="flex w-10 cursor-pointer items-center justify-center border border-[#111] bg-white hover:bg-[#E5E5FF]"
                >
                  {showKey ? <EyeOff className="size-4" /> : <Eye className="size-4" />}
                </button>
              </div>

              <div className="flex flex-wrap gap-2">
                <Button
                  type="button"
                  onClick={() => void handleSaveKey()}
                  disabled={verifying}
                  className="h-9 cursor-pointer font-mono text-[11px] uppercase tracking-wider"
                >
                  {verifying ? "Checking..." : "Apply & Verify"}
                </Button>
                <Button
                  type="button"
                  variant="outline"
                  onClick={handleClearKey}
                  disabled={!apiKey && !draftKey}
                  className="h-9 cursor-pointer border-[#111] font-mono text-[11px] uppercase tracking-wider"
                >
                  Clear key
                </Button>
              </div>
            </div>
          </details>

          {/* ── Privacy & Storage ── */}
          <section aria-labelledby="settings-privacy-heading" className="space-y-2.5 border-t border-[#ddd] pt-4">
            <h3 id="settings-privacy-heading" className="flex items-center gap-1.5 font-semibold uppercase tracking-wider text-[#111]">
              <Shield className="size-3.5 text-[#007a00]" />
              Privacy &amp; Storage
            </h3>
            <p className="text-[11px] leading-relaxed text-[#444]">
              New ranking runs, raw job descriptions, evidence excerpts, and API keys stay strictly in
              in-memory state and are never written to <code>sessionStorage</code>, <code>localStorage</code>,
              or cookies.
            </p>
            <div className="flex flex-wrap items-center justify-between gap-2 border border-[#ddd] bg-[#F9F9F6] px-3 py-2 text-[11px]">
              <span>
                Active run: <strong>{currentRun ? `${currentRun.response.returned_candidates} candidate(s) (${currentRun.source === "memory" ? "memory" : "legacy"})` : "None"}</strong>
              </span>
              <button
                type="button"
                onClick={handleClearRun}
                className="inline-flex cursor-pointer items-center gap-1 border border-[#c9002b] bg-white px-2 py-1 text-[10px] font-semibold uppercase text-[#c9002b] hover:bg-[#FFE5EA]"
              >
                <Trash2 className="size-3" />
                Clear results
              </button>
            </div>
          </section>

          {statusMessage && (
            <p role="status" aria-live="polite" className="border border-[#111] bg-[#E5E5FF] px-3 py-2 text-[11px] text-[#111]">
              {statusMessage}
            </p>
          )}
        </div>
      </DialogContent>
    </Dialog>
  );
}
