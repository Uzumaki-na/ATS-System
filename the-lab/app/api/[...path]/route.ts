import type { NextRequest } from "next/server";
import {
  BodyLimitExceededError,
  ProxyConfigError,
  buildForwardRequestHeaders,
  buildForwardResponseHeaders,
  buildUpstreamUrl,
  createBoundedStream,
  isVercelServerEnv,
  jsonErrorResponse,
  resolveBackendOrigin,
  resolveMaxProxyBodyBytes,
  resolveProxyTimeoutMs,
  validateProxyPath,
} from "@/lib/proxy";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export const maxDuration = 300;

type NodeFetchInit = RequestInit & { duplex?: "half" };

function isTimeoutError(err: unknown): boolean {
  if (!(err instanceof Error)) return false;
  return err.name === "TimeoutError" || err.name === "AbortError";
}

function formatMiB(bytes: number): string {
  return `${(bytes / (1024 * 1024)).toFixed(1)} MiB`;
}

async function handleProxy(
  request: NextRequest,
  context: { params: Promise<{ path: string[] }> },
): Promise<Response> {
  const { path } = await context.params;
  const relativePath = validateProxyPath(request.method, path ?? []);
  if (!relativePath) {
    return jsonErrorResponse(404, "API route not found.", "route_not_allowed");
  }

  let origin: string;
  try {
    origin = resolveBackendOrigin(process.env.BACKEND_URL, process.env);
  } catch (err) {
    const msg = err instanceof ProxyConfigError ? err.message : "Invalid BACKEND_URL configuration.";
    return jsonErrorResponse(500, msg, "proxy_config_error");
  }

  const onVercel = isVercelServerEnv(process.env);
  const maxBytes = resolveMaxProxyBodyBytes(process.env);
  const payloadTooLargeSuffix = onVercel
    ? " Vercel Functions cap request bodies at 4.5 MB; reduce batch size or configure NEXT_PUBLIC_UPLOAD_ORIGIN for direct HTTPS uploads."
    : "";
  const method = request.method.toUpperCase();
  const hasBody = method === "POST";

  // Early rejection via Content-Length before streaming any bytes.
  if (hasBody) {
    const rawCl = request.headers.get("content-length");
    if (rawCl !== null) {
      if (!/^\d+$/.test(rawCl.trim())) {
        return jsonErrorResponse(400, "Invalid Content-Length header.", "invalid_content_length");
      }
      const parsedLength = Number.parseInt(rawCl.trim(), 10);
      if (parsedLength > maxBytes) {
        return jsonErrorResponse(
          413,
          `Request body (${formatMiB(parsedLength)}) exceeds proxy limit (${formatMiB(maxBytes)}).${payloadTooLargeSuffix}`,
          "payload_too_large",
          { retryable: false },
        );
      }
    }
  }

  let upstreamUrl: URL;
  try {
    upstreamUrl = buildUpstreamUrl(
      origin,
      relativePath,
      method === "GET" ? request.nextUrl.search : "",
      process.env,
    );
  } catch (err) {
    const msg = err instanceof ProxyConfigError ? err.message : "Invalid upstream URL.";
    return jsonErrorResponse(500, msg, "proxy_config_error");
  }

  const timeoutMs = resolveProxyTimeoutMs(relativePath, process.env);
  const upstreamAbort = new AbortController();
  const state: {
    timedOut: boolean;
    clientAborted: boolean;
    limitError: BodyLimitExceededError | null;
  } = {
    timedOut: false,
    clientAborted: false,
    limitError: null,
  };

  const timer = setTimeout(() => {
    state.timedOut = true;
    upstreamAbort.abort(new DOMException("Upstream request timed out", "TimeoutError"));
  }, timeoutMs);

  const onClientAbort = () => {
    state.clientAborted = true;
    upstreamAbort.abort(new DOMException("Client disconnected", "AbortError"));
  };
  if (request.signal.aborted) {
    clearTimeout(timer);
    return jsonErrorResponse(499, "Request cancelled.", "client_cancelled");
  }
  request.signal.addEventListener("abort", onClientAbort, { once: true });

  const rawCl = request.headers.get("content-length");
  const forwardHeaders = buildForwardRequestHeaders(request.headers, hasBody && Boolean(rawCl));

  let body: ReadableStream<Uint8Array> | undefined;
  if (hasBody && request.body) {
    body = createBoundedStream(request.body, maxBytes, (err) => {
      state.limitError = err;
      upstreamAbort.abort(err);
    });
  }

  try {
    const init: NodeFetchInit = {
      method,
      headers: forwardHeaders,
      redirect: "manual",
      cache: "no-store",
      signal: upstreamAbort.signal,
      ...(body ? { body, duplex: "half" as const } : {}),
    };

    const upstream = await fetch(upstreamUrl, init);
    if (upstream.status >= 300 && upstream.status < 400) {
      await upstream.body?.cancel().catch(() => undefined);
      return jsonErrorResponse(
        502,
        "Upstream backend returned an unexpected redirect, which the proxy blocked for security.",
        "upstream_redirect_blocked",
        { retryable: false },
      );
    }

    const responseHeaders = buildForwardResponseHeaders(upstream.headers);

    if (method === "HEAD" || upstream.status === 204 || upstream.status === 304) {
      await upstream.body?.cancel().catch(() => undefined);
      return new Response(null, { status: upstream.status, headers: responseHeaders });
    }

    return new Response(upstream.body, {
      status: upstream.status,
      headers: responseHeaders,
    });
  } catch (err) {
    if (state.limitError) {
      return jsonErrorResponse(
        413,
        `Request body exceeds proxy limit (${formatMiB(maxBytes)}).${payloadTooLargeSuffix}`,
        "payload_too_large",
        { retryable: false },
      );
    }
    if (state.clientAborted) {
      return jsonErrorResponse(499, "Request cancelled.", "client_cancelled");
    }
    if (state.timedOut || isTimeoutError(err)) {
      return jsonErrorResponse(
        504,
        `Backend did not respond within ${Math.round(timeoutMs / 1000)}s. Try a smaller batch or retry.`,
        "upstream_timeout",
        { retryable: true, retryAfterSeconds: 2 },
      );
    }
    return jsonErrorResponse(
      502,
      "Could not reach the backend API. Confirm the API server is running and retry.",
      "upstream_unreachable",
      { retryable: true, retryAfterSeconds: 2 },
    );
  } finally {
    clearTimeout(timer);
    request.signal.removeEventListener("abort", onClientAbort);
  }
}

export async function GET(
  request: NextRequest,
  context: { params: Promise<{ path: string[] }> },
): Promise<Response> {
  return handleProxy(request, context);
}

export async function HEAD(
  request: NextRequest,
  context: { params: Promise<{ path: string[] }> },
): Promise<Response> {
  return handleProxy(request, context);
}

export async function POST(
  request: NextRequest,
  context: { params: Promise<{ path: string[] }> },
): Promise<Response> {
  return handleProxy(request, context);
}
