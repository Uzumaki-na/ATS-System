import { describe, it, expect } from "vitest";
import {
  BodyLimitExceededError,
  DEFAULT_BACKEND_ORIGIN,
  DEFAULT_MAX_PROXY_BODY_BYTES,
  HARD_MAX_PROXY_BODY_BYTES,
  ProxyConfigError,
  buildForwardRequestHeaders,
  buildForwardResponseHeaders,
  buildUpstreamUrl,
  createBoundedStream,
  jsonErrorResponse,
  resolveBackendOrigin,
  resolveMaxProxyBodyBytes,
  resolveProxyTimeoutMs,
  validateProxyPath,
} from "../../lib/proxy";

describe("resolveBackendOrigin", () => {
  it("defaults to loopback origin when unset or empty", () => {
    expect(resolveBackendOrigin(undefined)).toBe(DEFAULT_BACKEND_ORIGIN);
    expect(resolveBackendOrigin("   ")).toBe(DEFAULT_BACKEND_ORIGIN);
  });

  it("accepts valid http and https origins", () => {
    expect(resolveBackendOrigin("http://127.0.0.1:8000")).toBe("http://127.0.0.1:8000");
    expect(resolveBackendOrigin("https://api.example.com")).toBe("https://api.example.com");
    expect(resolveBackendOrigin("http://127.0.0.1:9000/")).toBe("http://127.0.0.1:9000");
  });

  it("rejects non-http schemes, creds, query, hash, paths, and control chars", () => {
    expect(() => resolveBackendOrigin("file:///etc/passwd")).toThrow(ProxyConfigError);
    expect(() => resolveBackendOrigin("ftp://127.0.0.1")).toThrow(ProxyConfigError);
    expect(() => resolveBackendOrigin("http://user:pass@127.0.0.1:8000")).toThrow(ProxyConfigError);
    expect(() => resolveBackendOrigin("http://127.0.0.1:8000?a=1")).toThrow(ProxyConfigError);
    expect(() => resolveBackendOrigin("http://127.0.0.1:8000#frag")).toThrow(ProxyConfigError);
    expect(() => resolveBackendOrigin("http://127.0.0.1:8000/prefix")).toThrow(ProxyConfigError);
    expect(() => resolveBackendOrigin("http://127.0.0.1:8000\r\nX-Inject: 1")).toThrow(ProxyConfigError);
  });
});

describe("validateProxyPath", () => {
  it("allows documented GET/HEAD routes", () => {
    for (const segs of [
      ["health"],
      ["capabilities"],
      ["categories"],
      ["categories", "0", "name"],
      ["categories", "23", "name"],
      ["runtime", "stats"],
      ["diagnostics", "phase2"],
      ["diagnostics", "phase4"],
    ]) {
      expect(validateProxyPath("GET", segs)).toBe(segs.join("/"));
      expect(validateProxyPath("HEAD", segs)).toBe(segs.join("/"));
    }
  });

  it("allows documented POST routes", () => {
    for (const segs of [["rank", "pdf"], ["rank"], ["rank", "single"], ["extract"]]) {
      expect(validateProxyPath("POST", segs)).toBe(segs.join("/"));
    }
  });

  it("rejects method mismatches, unknown routes, traversal, and encoded attacks", () => {
    expect(validateProxyPath("POST", ["health"])).toBeNull();
    expect(validateProxyPath("GET", ["rank", "pdf"])).toBeNull();
    expect(validateProxyPath("DELETE", ["health"])).toBeNull();
    expect(validateProxyPath("GET", ["admin", "secret"])).toBeNull();
    expect(validateProxyPath("GET", ["categories", "abc", "name"])).toBeNull();
    expect(validateProxyPath("GET", ["..", "etc", "passwd"])).toBeNull();
    expect(validateProxyPath("GET", ["health%2f..%2fadmin"])).toBeNull();
    expect(validateProxyPath("GET", ["health%00"])).toBeNull();
    expect(validateProxyPath("GET", ["a\\b"])).toBeNull();
    expect(validateProxyPath("GET", [])).toBeNull();
  });
});

describe("buildUpstreamUrl", () => {
  it("pins upstream URL to the validated origin", () => {
    const url = buildUpstreamUrl("http://127.0.0.1:9123", "categories/4/name", "?fmt=short");
    expect(url.href).toBe("http://127.0.0.1:9123/categories/4/name?fmt=short");
  });
});

describe("buildForwardRequestHeaders", () => {
  it("forwards safe headers and valid Bearer token only, dropping untrusted headers", () => {
    const incoming = new Headers({
      accept: "application/json",
      "content-type": "multipart/form-data; boundary=abc",
      "content-length": "12345",
      authorization: "Bearer sk_test-123.ABC_~+/=",
      host: "evil.example",
      cookie: "session=secret",
      origin: "https://attacker.example",
      referer: "https://attacker.example/page",
      "x-forwarded-for": "1.2.3.4",
      "x-real-ip": "1.2.3.4",
      forwarded: "for=1.2.3.4",
    });

    const out = buildForwardRequestHeaders(incoming, true);
    expect(out.get("accept")).toBe("application/json");
    expect(out.get("content-type")).toBe("multipart/form-data; boundary=abc");
    expect(out.get("content-length")).toBe("12345");
    expect(out.get("authorization")).toBe("Bearer sk_test-123.ABC_~+/=");
    for (const dropped of ["host", "cookie", "origin", "referer", "x-forwarded-for", "x-real-ip", "forwarded"]) {
      expect(out.get(dropped)).toBeNull();
    }
  });

  it("drops malformed or non-Bearer authorization headers", () => {
    for (const bad of ["Basic dXNlcjpwYXNz", "Bearer ", "Bearer a b c", "Token xyz"]) {
      const out = buildForwardRequestHeaders(new Headers({ authorization: bad }));
      expect(out.get("authorization")).toBeNull();
    }
  });

  it("omits content-length when includeContentLength is false", () => {
    const out = buildForwardRequestHeaders(new Headers({ "content-length": "42" }), false);
    expect(out.get("content-length")).toBeNull();
  });
});

describe("buildForwardResponseHeaders", () => {
  it("forwards allowed metadata and always forces no-store and nosniff", () => {
    const upstream = new Headers({
      "content-type": "application/json",
      "retry-after": "5",
      "x-error-code": "overloaded",
      "x-request-id": "req-abc",
      "www-authenticate": "Bearer",
      "set-cookie": "bad=1",
      "cache-control": "public, max-age=3600",
      "x-internal-secret": "nope",
    });
    const out = buildForwardResponseHeaders(upstream);
    expect(out.get("content-type")).toBe("application/json");
    expect(out.get("retry-after")).toBe("5");
    expect(out.get("x-error-code")).toBe("overloaded");
    expect(out.get("x-request-id")).toBe("req-abc");
    expect(out.get("www-authenticate")).toBe("Bearer");
    expect(out.get("cache-control")).toBe("no-store");
    expect(out.get("x-content-type-options")).toBe("nosniff");
    expect(out.get("set-cookie")).toBeNull();
    expect(out.get("x-internal-secret")).toBeNull();
  });

  it("drops invalid Retry-After header values", () => {
    const out = buildForwardResponseHeaders(new Headers({ "retry-after": "not-a-delay" }));
    expect(out.get("retry-after")).toBeNull();
  });

  it("allows valid HTTP-date Retry-After headers", () => {
    const date = "Wed, 21 Oct 2026 07:28:00 GMT";
    const out = buildForwardResponseHeaders(new Headers({ "retry-after": date }));
    expect(out.get("retry-after")).toBe(date);
  });
});

describe("resolveMaxProxyBodyBytes and resolveProxyTimeoutMs", () => {
  it("defaults to 28 MiB and derives from MAX_BATCH_BYTES + 3 MiB overhead", () => {
    expect(resolveMaxProxyBodyBytes({})).toBe(DEFAULT_MAX_PROXY_BODY_BYTES);
    expect(resolveMaxProxyBodyBytes({ MAX_BATCH_BYTES: String(20 * 1024 * 1024) })).toBe(23 * 1024 * 1024);
    expect(resolveMaxProxyBodyBytes({ MAX_PROXY_BODY_BYTES: String(999 * 1024 * 1024) })).toBe(
      HARD_MAX_PROXY_BODY_BYTES,
    );
  });

  it("uses higher timeout for ranking routes", () => {
    expect(resolveProxyTimeoutMs("rank/pdf", {})).toBeGreaterThan(resolveProxyTimeoutMs("health", {}));
    expect(resolveProxyTimeoutMs("rank/pdf", { PROXY_RANK_TIMEOUT_MS: "45000" })).toBe(45_000);
  });
});

describe("createBoundedStream", () => {
  function streamOf(chunks: Uint8Array[]): ReadableStream<Uint8Array> {
    return new ReadableStream<Uint8Array>({
      start(controller) {
        for (const c of chunks) controller.enqueue(c);
        controller.close();
      },
    });
  }

  it("streams payloads within limit without alteration", async () => {
    const src = streamOf([new Uint8Array([1, 2, 3]), new Uint8Array([4, 5])]);
    const bounded = createBoundedStream(src, 5);
    const reader = bounded.getReader();
    const collected: number[] = [];
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      collected.push(...value);
    }
    expect(collected).toEqual([1, 2, 3, 4, 5]);
  });

  it("aborts and invokes callback immediately when total streamed bytes exceed maxBytes", async () => {
    let notified: BodyLimitExceededError | null = null;
    const src = streamOf([new Uint8Array(6), new Uint8Array(6)]);
    const bounded = createBoundedStream(src, 10, (err) => {
      notified = err;
    });
    const reader = bounded.getReader();
    expect((await reader.read()).value?.byteLength).toBe(6);
    await expect(reader.read()).rejects.toBeInstanceOf(BodyLimitExceededError);
    expect(notified).toBeInstanceOf(BodyLimitExceededError);
  });
});

describe("jsonErrorResponse", () => {
  it("sets no-store, nosniff, x-error-code, and retry-after when provided", async () => {
    const res = jsonErrorResponse(503, "Busy", "overloaded", {
      retryable: true,
      retryAfterSeconds: 4.2,
    });
    expect(res.status).toBe(503);
    expect(res.headers.get("cache-control")).toBe("no-store");
    expect(res.headers.get("x-content-type-options")).toBe("nosniff");
    expect(res.headers.get("x-error-code")).toBe("overloaded");
    expect(res.headers.get("retry-after")).toBe("5");
    expect(await res.json()).toEqual({ detail: "Busy", code: "overloaded", retryable: true });
  });
});
