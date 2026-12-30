"use client";

import {
  useState,
  useRef,
  useCallback,
  useEffect,
  useMemo,
  type ChangeEvent,
  type DragEvent,
  type FormEvent,
} from "react";
import { useRouter } from "next/navigation";
import { KeyRound, RefreshCw, XCircle } from "lucide-react";
import {
  rankPdfs,
  ApiError,
  fetchCategories,
  formatApiErrorGuidance,
  formatBytes,
  getUploadTransport,
  type ApiDocumentStatus,
  type UploadProgress,
} from "@/lib/api";
import { countCodePoints, validateBatchUpload } from "@/lib/contracts";
import { getEffectiveUploadCapabilities } from "@/lib/upload";
import { useAppState } from "@/components/app-state";
import UploadIssues from "@/components/upload-issues";
import VersionBadge from "@/components/version-badge";
import {
  Select,
  SelectTrigger,
  SelectContent,
  SelectItem,
  SelectValue,
} from "@/components/ui/select";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

const SAMPLE_JD = `Senior Machine Learning Engineer

We are looking for a Senior Machine Learning Engineer to join our AI team. You will be responsible for designing, building, and deploying production-grade ML systems that power our core product.

Responsibilities:
- Design and implement end-to-end ML pipelines for training and serving models
- Build scalable data processing pipelines using Python, PySpark, and SQL
- Deploy and monitor models in production using Docker, Kubernetes, and cloud platforms (AWS/GCP)
- Collaborate with product and engineering teams to define ML requirements
- Conduct A/B experiments and statistical analysis to validate model improvements
- Mentor junior engineers and contribute to code reviews

Requirements:
- 5+ years of experience in software engineering with at least 3 years in ML
- Strong proficiency in Python and ML frameworks (PyTorch, TensorFlow, scikit-learn)
- Experience with NLP techniques and transformer architectures (BERT, GPT, etc.)
- Solid understanding of deep learning fundamentals and model optimization
- Experience with feature stores, model registries, and ML CI/CD
- Strong communication skills and ability to work in cross-functional teams

Nice to Have:
- Experience with LLM fine-tuning and prompt engineering
- Published research at top-tier ML conferences
- Experience with graph neural networks or recommendation systems
- Knowledge of MLOps best practices and tools (MLflow, Weights & Biases)

Education:
- MS or PhD in Computer Science, Machine Learning, or related field`;

export default function SandboxPage() {
  const router = useRouter();
  const fileInputRef = useRef<HTMLInputElement>(null);
  const abortRef = useRef<AbortController | null>(null);
  const mountedRef = useRef(true);
  const jdRef = useRef<HTMLTextAreaElement>(null);

  const {
    capabilities,
    capabilitiesSource,
    capabilitiesWarning,
    apiKey,
    setCurrentRun,
    clearCurrentRun,
    appendLog,
    setSettingsOpen,
    setTerminalOpen,
  } = useAppState();

  const [jdText, setJdText] = useState(SAMPLE_JD);
  const [files, setFiles] = useState<File[]>([]);
  const [category, setCategory] = useState("ENGINEERING");
  const [categories, setCategories] = useState<string[]>([]);
  const [categoriesError, setCategoriesError] = useState<string>("");
  const [isProcessing, setIsProcessing] = useState(false);
  const [isDragging, setIsDragging] = useState(false);
  const [progress, setProgress] = useState<UploadProgress | null>(null);
  const [error, setError] = useState<string>("");
  const [apiError, setApiError] = useState<ApiError | null>(null);
  const [retryCountdown, setRetryCountdown] = useState<number>(0);
  const [issues, setIssues] = useState<ApiDocumentStatus[]>([]);
  const [hasSubmitted, setHasSubmitted] = useState(false);

  // Track mount lifecycle and abort any in-flight request on unmount.
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      abortRef.current?.abort();
    };
  }, []);

  // Countdown for Retry-After responses.
  useEffect(() => {
    if (retryCountdown <= 0) return;
    const id = window.setInterval(() => {
      setRetryCountdown((prev) => (prev <= 1 ? 0 : prev - 1));
    }, 1000);
    return () => window.clearInterval(id);
  }, [retryCountdown]);

  // Fetch the real categories at runtime; re-run if apiKey changes.
  useEffect(() => {
    let active = true;
    fetchCategories({ apiKey })
      .then((list) => {
        if (!active) return;
        const resolved = list.length ? list : ["ENGINEERING"];
        setCategories(resolved);
        setCategoriesError("");
        setCategory((prev) => (resolved.includes(prev) ? prev : resolved[0]));
      })
      .catch((err) => {
        if (!active) return;
        setCategories(["ENGINEERING"]);
        if (err instanceof ApiError && err.kind === "auth") {
          setCategoriesError("Authentication required to load categories.");
        } else {
          setCategoriesError("Using default category until backend responds.");
        }
      });
    return () => {
      active = false;
    };
  }, [apiKey]);

  const uploadTransport = useMemo(() => getUploadTransport(), []);
  const effectiveCapabilities = useMemo(
    () => getEffectiveUploadCapabilities(capabilities, uploadTransport),
    [capabilities, uploadTransport],
  );
  const uploadConfigInvalid = uploadTransport.mode === "invalid";
  const isDirectUpload = uploadTransport.mode === "direct";
  const isVercelFallback = uploadTransport.mode === "proxy" && uploadTransport.isVercel;

  const validation = useMemo(
    () => validateBatchUpload(jdText, files, effectiveCapabilities, { apiKey }),
    [jdText, files, effectiveCapabilities, apiKey],
  );

  const jdChars = useMemo(() => countCodePoints(jdText), [jdText]);
  const jdOverLimit = jdChars > effectiveCapabilities.max_job_description_chars;
  const totalBytes = validation.totalBytes;
  const batchOverLimit = totalBytes > effectiveCapabilities.max_batch_bytes;
  const countOverLimit = files.length > effectiveCapabilities.max_pdf_files;
  const authMissing = effectiveCapabilities.auth_required && !apiKey.trim();

  /* ─── Handlers ──────────────────────────────────────────────── */

  const handleFilesAdded = useCallback(
    (incoming: FileList | File[]) => {
      if (isProcessing) return;
      const incomingFiles = Array.from(incoming);
      const validPdf = incomingFiles.filter((file) => file.name.toLowerCase().endsWith(".pdf"));
      const warnings: string[] = [];
      const unsupported = incomingFiles.length - validPdf.length;
      if (unsupported) {
        warnings.push(`Only .pdf files are accepted. ${unsupported} file(s) skipped.`);
      }
      const next = [...files, ...validPdf];
      const maxFiles = effectiveCapabilities.max_pdf_files;
      if (next.length > maxFiles) {
        warnings.push(`Maximum ${maxFiles} files allowed. Extra files were ignored.`);
      }
      const capped = next.slice(0, maxFiles);
      setFiles(capped);
      setIssues([]);
      setApiError(null);
      setRetryCountdown(0);
      setError(warnings.join(" "));
      if (validPdf.length > 0) {
        appendLog("INFO", `Selected ${validPdf.length} PDF file(s) (${capped.length} total).`);
      }
    },
    [files, isProcessing, effectiveCapabilities.max_pdf_files, appendLog],
  );

  const handleDrop = useCallback(
    (e: DragEvent<HTMLButtonElement>) => {
      e.preventDefault();
      setIsDragging(false);
      if (e.dataTransfer.files.length > 0) handleFilesAdded(e.dataTransfer.files);
    },
    [handleFilesAdded],
  );

  const handleDragOver = useCallback((e: DragEvent<HTMLButtonElement>) => {
    e.preventDefault();
    setIsDragging(true);
  }, []);

  const handleDragLeave = useCallback((e: DragEvent<HTMLButtonElement>) => {
    e.preventDefault();
    setIsDragging(false);
  }, []);

  const handleFileSelect = useCallback(
    (e: ChangeEvent<HTMLInputElement>) => {
      if (e.target.files && e.target.files.length > 0) {
        handleFilesAdded(e.target.files);
        e.target.value = "";
      }
    },
    [handleFilesAdded],
  );

  const handleCancel = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    setIsProcessing(false);
    setProgress(null);
    setError("Request cancelled. Adjust your inputs and run again.");
    setApiError(null);
    setRetryCountdown(0);
    appendLog("WARN", "Ranking request cancelled by user.");
  }, [appendLog]);

  const handleReset = useCallback(() => {
    if (isProcessing) return;
    if ((files.length > 0 || jdText.trim()) && !window.confirm("Clear all inputs? This cannot be undone.")) {
      return;
    }
    setJdText("");
    setFiles([]);
    setIssues([]);
    setCategory(categories.includes("ENGINEERING") ? "ENGINEERING" : (categories[0] ?? "ENGINEERING"));
    setError("");
    setApiError(null);
    setRetryCountdown(0);
    setProgress(null);
    setHasSubmitted(false);
    clearCurrentRun();
  }, [isProcessing, files.length, jdText, categories, clearCurrentRun]);

  /* ─── Inference: call backend via streaming proxy, store in memory ─── */

  const runInference = useCallback(async () => {
    setHasSubmitted(true);
    if (uploadConfigInvalid) {
      const cfgMsg = uploadTransport.error ?? "Invalid NEXT_PUBLIC_UPLOAD_ORIGIN configuration.";
      setError(cfgMsg);
      setApiError(
        new ApiError(500, cfgMsg, [], {
          code: "direct_upload_config_error",
          retryable: false,
          kind: "config",
          transport: "direct",
        }),
      );
      return;
    }

    const check = validateBatchUpload(jdText, files, effectiveCapabilities, { apiKey });
    if (!check.ok) {
      setError(check.issues[0]);
      setApiError(null);
      setRetryCountdown(0);
      if (!jdText.trim() || check.jdChars > effectiveCapabilities.max_job_description_chars) {
        jdRef.current?.focus();
      }
      return;
    }

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setError("");
    setApiError(null);
    setRetryCountdown(0);
    setIssues([]);
    setIsProcessing(true);
    setProgress({
      phase: "uploading",
      loadedBytes: 0,
      totalBytes: check.totalBytes,
      percent: isDirectUpload ? null : 0,
    });
    appendLog(
      "INFO",
      `Uploading ${files.length} PDF file(s) (${formatBytes(check.totalBytes)}) for ${category} via ${isDirectUpload ? "direct HTTPS upload" : "same-origin proxy"}.`,
    );

    try {
      const response = await rankPdfs(jdText, category, files, {
        signal: controller.signal,
        apiKey,
        uploadTransport,
        onProgress: (p) => {
          if (mountedRef.current) setProgress(p);
        },
      });

      if (!mountedRef.current) return;
      abortRef.current = null;
      setCurrentRun(response, jdText);

      const skipped = response.documents?.filter((doc) => doc.status === "skipped").length ?? 0;
      const elapsed = response.processing_time_seconds.toFixed(2);
      appendLog(
        "SUCCESS",
        `Ranking complete: ${response.returned_candidates} candidate(s) returned in ${elapsed}s${skipped ? `, ${skipped} skipped` : ""}.`,
      );
      setIsProcessing(false);
      setProgress(null);
      router.push("/results");
    } catch (e) {
      if (!mountedRef.current) return;
      abortRef.current = null;
      setIsProcessing(false);
      setProgress(null);

      const routeLabel = isDirectUpload ? "direct POST /rank/pdf" : "POST /api/rank/pdf";
      if (e instanceof ApiError) {
        if (e.kind === "aborted") {
          setError("Request cancelled. Adjust your inputs and run again.");
          appendLog("WARN", "Ranking request cancelled.");
          return;
        }
        setApiError(e);
        setIssues(e.documents);
        setError(e.detail);
        if (e.retryAfterSeconds && e.retryAfterSeconds > 0) {
          setRetryCountdown(Math.min(e.retryAfterSeconds, 300));
        }
        appendLog(
          "ERROR",
          `${routeLabel} failed (${e.status}${e.code ? ` ${e.code}` : ""})${e.retryAfterSeconds ? `, retry after ${e.retryAfterSeconds}s` : ""}.`,
        );
        return;
      }

      const fallbackMsg = isDirectUpload
        ? "Direct HTTPS upload failed or was blocked (CORS, network, or untrusted redirect)."
        : "Could not reach the backend API through the same-origin proxy. Check that the API server is running and retry.";
      setError(fallbackMsg);
      setApiError(
        new ApiError(0, fallbackMsg, [], {
          code: isDirectUpload ? "direct_upload_network_error" : "network_error",
          retryable: true,
          kind: "network",
          transport: isDirectUpload ? "direct" : "proxy",
        }),
      );
      appendLog("ERROR", `Network error during ${routeLabel}.`);
    }
  }, [jdText, files, category, effectiveCapabilities, apiKey, uploadConfigInvalid, uploadTransport, isDirectUpload, appendLog, setCurrentRun, router]);

  const handleSubmit = useCallback(
    (e: FormEvent<HTMLFormElement>) => {
      e.preventDefault();
      if (!isProcessing) void runInference();
    },
    [isProcessing, runInference],
  );

  const oversizedSet = useMemo(() => new Set(validation.oversizedFileIndices), [validation.oversizedFileIndices]);
  const emptySet = useMemo(() => new Set(validation.emptyFileIndices), [validation.emptyFileIndices]);
  const nonPdfSet = useMemo(() => new Set(validation.nonPdfFileIndices), [validation.nonPdfFileIndices]);

  const progressText = useMemo(() => {
    if (!progress) return "";
    if (progress.phase === "analyzing") {
      return "Uploaded — analyzing resumes on backend...";
    }
    if (isDirectUpload && progress.percent == null) {
      return `Uploading ${formatBytes(progress.totalBytes)} directly over HTTPS...`;
    }
    const pct = progress.percent != null ? ` (${progress.percent}%)` : "";
    return `Uploading ${formatBytes(progress.loadedBytes)} / ${formatBytes(progress.totalBytes)}${pct}...`;
  }, [progress, isDirectUpload]);

  const jdInvalid = (hasSubmitted && !jdText.trim()) || jdOverLimit;

  /* ─── Render ────────────────────────────────────────────────── */

  return (
    <form
      onSubmit={handleSubmit}
      noValidate
      aria-labelledby="sandbox-heading"
      className="flex flex-1 flex-col bg-[#F9F9F6]"
    >
      <div className="animate-fade-in-up px-4 pt-6 pb-4 sm:px-8 sm:pt-8">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <div>
            <h1 id="sandbox-heading" className="font-heading text-[1.5rem] font-semibold">
              Input Sandbox
            </h1>
            <p className="mt-1 text-sm text-[#555] sm:text-base">
              Upload PDF resumes and run them through the scoring pipeline. Results stay in memory only.
            </p>
          </div>
          <span className="border border-[#111] bg-white px-2 py-1 font-mono text-[10px] uppercase tracking-wider text-[#444]">
            API <VersionBadge /> &middot; Ranker {(capabilities.ranking_version ?? "v2").toUpperCase()} &middot; {capabilitiesSource === "live" ? "Live limits" : "Default limits"}
            {isDirectUpload ? " · Direct HTTPS upload" : isVercelFallback ? " · Vercel proxy cap" : ""}
          </span>
        </div>

        {/* Invalid direct upload config banner */}
        {uploadConfigInvalid && (
          <div
            role="alert"
            className="mt-4 border-2 border-[#c9002b] bg-[#FFE5EA] px-4 py-3 font-mono text-xs text-[#111]"
          >
            <p className="font-semibold text-[#8c001e]">Direct upload configuration error</p>
            <p className="mt-1">
              {uploadTransport.error} Fix <code>NEXT_PUBLIC_UPLOAD_ORIGIN</code> (exact HTTPS origin only, no path/query/credentials/localhost) before uploading.
            </p>
          </div>
        )}

        {/* Vercel fallback cap notice */}
        {isVercelFallback && (
          <p
            role="status"
            className="mt-3 border-l-4 border-[#a35400] bg-[#fff4df] px-3 py-2 font-mono text-[11px] text-[#5a3000]"
          >
            Vercel Functions limit proxied uploads to 4.5 MB, so batch uploads are safely capped at{" "}
            {formatBytes(effectiveCapabilities.max_batch_bytes)}. Configure{" "}
            <code>NEXT_PUBLIC_UPLOAD_ORIGIN</code> with a trusted HTTPS backend origin and explicit
            CORS to enable full {formatBytes(capabilities.max_batch_bytes)} batches.
          </p>
        )}

        {/* Auth gate banner */}
        {authMissing && (
          <div
            role="status"
            className="mt-4 flex flex-wrap items-center justify-between gap-3 border-2 border-[#c9002b] bg-[#FFE5EA] px-4 py-3 font-mono text-xs text-[#111]"
          >
            <div className="flex items-center gap-2">
              <KeyRound className="size-4 shrink-0 text-[#c9002b]" aria-hidden="true" />
              <span>
                This backend requires an API Bearer key. Enter it in Settings (held in memory only, never persisted).
              </span>
            </div>
            <button
              type="button"
              onClick={() => setSettingsOpen(true)}
              className="cursor-pointer border border-[#111] bg-[#111] px-3 py-1.5 text-[11px] font-semibold uppercase tracking-wider text-white hover:bg-[#0000FF]"
            >
              Open Settings
            </button>
          </div>
        )}

        {/* Fallback capabilities warning */}
        {capabilitiesWarning && (
          <p
            role="status"
            className="mt-3 border-l-4 border-[#a35400] bg-[#fff4df] px-3 py-2 font-mono text-[11px] text-[#5a3000]"
          >
            {capabilitiesWarning}
          </p>
        )}
      </div>

      <div className="grid flex-1 gap-6 px-4 pb-6 sm:px-8 max-lg:grid-cols-1 lg:grid-cols-2 lg:grid-rows-[1fr]">
        {/* ── Left: JD Input ── */}
        <div className="animate-fade-in-up flex h-full flex-col">
          <div className="mb-2 flex flex-wrap items-baseline justify-between gap-2">
            <label
              htmlFor="job-description"
              className="font-mono text-[12px] uppercase tracking-[0.15em] text-[#555]"
            >
              Job Description
            </label>
            <span
              id="jd-limit-hint"
              className={cn(
                "font-mono text-[11px] tabular-nums",
                jdOverLimit ? "font-semibold text-[#c9002b]" : "text-[#555]",
              )}
            >
              {jdChars.toLocaleString()} / {effectiveCapabilities.max_job_description_chars.toLocaleString()} chars
            </span>
          </div>
          <textarea
            ref={jdRef}
            id="job-description"
            name="job_description"
            value={jdText}
            onChange={(e) => {
              setJdText(e.target.value);
              if (hasSubmitted && e.target.value.trim()) setError("");
            }}
            disabled={isProcessing}
            aria-invalid={jdInvalid || undefined}
            aria-describedby="jd-limit-hint"
            required
            placeholder="Paste a job description here..."
            className={cn(
              "min-h-[300px] w-full flex-1 resize-y border bg-white p-4 font-mono text-[14px] leading-relaxed outline-none focus:ring-2 focus:ring-[#0000FF] disabled:cursor-not-allowed disabled:opacity-50 sm:min-h-[400px]",
              jdInvalid ? "border-2 border-[#c9002b]" : "border-[#111]",
            )}
          />
          {jdOverLimit && (
            <p className="mt-1.5 font-mono text-[11px] font-semibold text-[#c9002b]">
              Reduce the job description by {(jdChars - effectiveCapabilities.max_job_description_chars).toLocaleString()} character(s) to continue.
            </p>
          )}
        </div>

        {/* ── Right: Controls ── */}
        <div className="animate-fade-in-up flex h-full flex-col gap-5" style={{ animationDelay: "80ms" }}>
          <div>
            <label
              htmlFor="category-select"
              className="mb-2 block font-mono text-[12px] uppercase tracking-[0.15em] text-[#555]"
            >
              Category
            </label>
            <Select value={category} onValueChange={(v) => { if (v) setCategory(v); }}>
              <SelectTrigger
                id="category-select"
                className="min-h-10 w-full"
                disabled={isProcessing || categories.length === 0}
              >
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {(categories.length ? categories : ["ENGINEERING"]).map((cat) => (
                  <SelectItem key={cat} value={cat}>{cat}</SelectItem>
                ))}
              </SelectContent>
            </Select>
            {categoriesError && (
              <p className="mt-1 font-mono text-[11px] text-[#7a4200]">{categoriesError}</p>
            )}
          </div>

          {/* Dropzone */}
          <button
            type="button"
            disabled={isProcessing}
            onDrop={handleDrop}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onClick={() => fileInputRef.current?.click()}
            aria-describedby="upload-limits-hint"
            className={cn(
              "flex min-h-[180px] flex-1 cursor-pointer flex-col items-center justify-center gap-2 border-2 border-dashed border-[#111] bg-white/60 px-4 py-6 text-center transition-colors disabled:cursor-not-allowed disabled:opacity-50",
              isDragging && "bg-[#E5E5FF]",
            )}
          >
            <span className="pointer-events-none font-mono text-[14px] text-[#333]">
              Drop .PDF files here or click to browse
            </span>
            <span id="upload-limits-hint" className="pointer-events-none font-mono text-[11px] text-[#555]">
              Up to {effectiveCapabilities.max_pdf_files} files &middot; {formatBytes(effectiveCapabilities.max_pdf_bytes)} / file &middot; {formatBytes(effectiveCapabilities.max_batch_bytes)} total
            </span>
          </button>
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,application/pdf"
            multiple
            disabled={isProcessing}
            onChange={handleFileSelect}
            className="hidden"
          />

          {/* Live batch usage meter */}
          {files.length > 0 && (
            <div className="space-y-2 border border-[#111] bg-white p-3 font-mono text-[11px]">
              <div className="flex flex-wrap items-center justify-between gap-2 tabular-nums">
                <span className={countOverLimit ? "font-semibold text-[#c9002b]" : "text-[#333]"}>
                  {files.length} / {effectiveCapabilities.max_pdf_files} files
                </span>
                <span className={batchOverLimit ? "font-semibold text-[#c9002b]" : "text-[#333]"}>
                  Batch: {formatBytes(totalBytes)} / {formatBytes(effectiveCapabilities.max_batch_bytes)}
                </span>
              </div>
              <progress
                aria-label="Batch upload size usage"
                className="upload-progress"
                max={effectiveCapabilities.max_batch_bytes}
                value={Math.min(totalBytes, effectiveCapabilities.max_batch_bytes)}
                style={
                  batchOverLimit
                    ? ({ "--progress-bar-fill": "#c9002b" } as React.CSSProperties)
                    : undefined
                }
              />
            </div>
          )}

          <UploadIssues documents={issues} />

          {files.length > 0 && (
            <ul aria-label="Selected PDF files" className="flex flex-wrap gap-2">
              {files.map((file, i) => {
                const isOversized = oversizedSet.has(i);
                const isEmpty = emptySet.has(i);
                const isBadExt = nonPdfSet.has(i);
                const hasIssue = isOversized || isEmpty || isBadExt;
                return (
                  <li
                    key={`${file.name}-${i}`}
                    className={cn(
                      "flex min-w-0 max-w-full items-center gap-2 border bg-white pl-2.5 font-mono text-xs",
                      hasIssue ? "border-2 border-[#c9002b] bg-[#FFE5EA]" : "border-[#111]",
                    )}
                  >
                    <span className="text-[#555]">{i + 1}.</span>
                    <span className="truncate" title={file.name}>{file.name}</span>
                    <span className={cn("shrink-0 text-[10px] tabular-nums", hasIssue ? "font-semibold text-[#c9002b]" : "text-[#555]")}>
                      ({formatBytes(file.size)})
                    </span>
                    <button
                      type="button"
                      className="min-h-9 min-w-9 cursor-pointer p-2 hover:text-[#c9002b] disabled:cursor-not-allowed disabled:opacity-40"
                      aria-label={`Remove file ${i + 1}, ${file.name}`}
                      disabled={isProcessing}
                      onClick={() => {
                        setFiles(files.filter((_, index) => index !== i));
                        setIssues([]);
                        setApiError(null);
                        setError("");
                      }}
                    >
                      ×
                    </button>
                  </li>
                );
              })}
            </ul>
          )}

          {/* Actionable error panel */}
          {error && !isProcessing && (
            <div
              role="alert"
              className="space-y-2 border-2 border-[#c9002b] bg-[#FFE5EA] px-4 py-3 font-mono text-xs text-[#111]"
            >
              <p className="font-semibold text-[#8c001e]">{error}</p>
              {apiError && (
                <p className="text-[11px] leading-relaxed text-[#333]">
                  {formatApiErrorGuidance(apiError)}
                  {apiError.requestId ? ` (ref: ${apiError.requestId})` : ""}
                </p>
              )}
              <div className="flex flex-wrap gap-2 pt-1">
                {apiError?.retryable && (
                  <button
                    type="button"
                    disabled={retryCountdown > 0}
                    onClick={() => void runInference()}
                    className="inline-flex min-h-9 cursor-pointer items-center gap-1.5 border border-[#111] bg-[#111] px-3 py-1.5 text-[11px] font-semibold uppercase tracking-wider text-white hover:bg-[#0000FF] disabled:cursor-not-allowed disabled:opacity-60"
                  >
                    <RefreshCw className="size-3.5" aria-hidden="true" />
                    {retryCountdown > 0 ? `Retry in ${retryCountdown}s` : "Retry"}
                  </button>
                )}
                {apiError?.kind === "auth" && (
                  <button
                    type="button"
                    onClick={() => setSettingsOpen(true)}
                    className="inline-flex min-h-9 cursor-pointer items-center gap-1.5 border border-[#111] bg-white px-3 py-1.5 text-[11px] font-semibold uppercase tracking-wider text-[#111] hover:bg-[#E5E5FF]"
                  >
                    <KeyRound className="size-3.5" aria-hidden="true" />
                    Open Settings
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => setTerminalOpen(true)}
                  className="inline-flex min-h-9 cursor-pointer items-center gap-1.5 border border-[#111] bg-white px-3 py-1.5 text-[11px] uppercase tracking-wider text-[#111] hover:bg-[#E5E5FF]"
                >
                  Activity Log
                </button>
              </div>
            </div>
          )}

          {/* Active upload/analysis progress */}
          {isProcessing && (
            <div
              role="status"
              aria-live="polite"
              className="space-y-2 border border-[#111] bg-white px-4 py-3 font-mono text-xs"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="font-semibold text-[#111]">
                  {progressText || "Preparing upload..."}
                </span>
                {progress?.phase === "uploading" && progress.percent != null && (
                  <span className="tabular-nums text-[#0000CC]">{progress.percent}%</span>
                )}
              </div>
              <progress
                aria-label={progress?.phase === "analyzing" ? "Analyzing resumes" : "Uploading resumes"}
                className="upload-progress"
                max={100}
                value={progress?.phase === "uploading" && progress.percent != null ? progress.percent : undefined}
              />
            </div>
          )}
        </div>
      </div>

      {/* ── Bottom Action Bar ── */}
      <div className="animate-fade-in-up sticky bottom-0 z-10 flex w-full flex-col gap-3 border-t border-[#111] bg-white px-4 py-3 sm:flex-row sm:items-center sm:justify-between sm:px-8">
        <span className="flex items-center gap-2 font-mono text-[12px] text-[#555]" aria-live="polite">
          <span
            className={cn(
              "inline-block size-2 shrink-0",
              isProcessing ? "animate-terminal-blink bg-[#0000FF]" : validation.ok ? "bg-[#007a00]" : "bg-[#FF8800]",
            )}
            aria-hidden="true"
          />
          {isProcessing
            ? "SYSTEM STATUS: PROCESSING"
            : `${files.length} file(s) · ${formatBytes(totalBytes)} · ${jdChars.toLocaleString()} chars`}
        </span>

        <div className="flex flex-wrap items-center gap-2 sm:gap-3">
          {isProcessing ? (
            <Button
              type="button"
              variant="outline"
              onClick={handleCancel}
              className="min-h-10 cursor-pointer border-[#c9002b] font-mono text-[12px] font-semibold uppercase tracking-widest text-[#c9002b] hover:bg-[#FFE5EA]"
            >
              <XCircle className="mr-1.5 size-4" aria-hidden="true" />
              Cancel
            </Button>
          ) : (
            <>
              <Button
                type="button"
                variant="ghost"
                onClick={handleReset}
                className="min-h-10 cursor-pointer font-mono text-[12px] font-semibold uppercase tracking-widest text-[#c9002b] hover:bg-[#FFE5EA] hover:text-[#c9002b]"
              >
                Reset
              </Button>
              <Button
                type="submit"
                disabled={uploadConfigInvalid}
                className="min-h-10 cursor-pointer border border-[#111] font-mono text-[12px] font-semibold uppercase tracking-widest shadow-[4px_4px_0px_#111] transition-all hover:translate-x-[2px] hover:translate-y-[2px] hover:shadow-[2px_2px_0px_#111] disabled:cursor-not-allowed disabled:opacity-50"
              >
                Initialize Inference
              </Button>
            </>
          )}
        </div>
      </div>
    </form>
  );
}
