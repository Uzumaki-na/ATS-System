import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import {
  ApiError,
  DEFAULT_CAPABILITIES,
  fetchCapabilities,
  fetchCategories,
  formatApiErrorGuidance,
  healthCheck,
  parseRetryAfterSeconds,
  rankPdfs,
} from "../../lib/api";

/* All fns hit global fetch at the same-origin /api/* (proxied to the
   backend by app/api/[...path]/route.ts streaming handler). Node has
   fetch/FormData/Response/File as globals, so we stub globalThis.fetch. */

function jsonRes(body: unknown, init: { status?: number; headers?: Record<string, string> } = {}): Response {
  return new Response(JSON.stringify(body), {
    status: init.status ?? 200,
    headers: { "content-type": "application/json", ...(init.headers ?? {}) },
  });
}

describe("healthCheck — returns boolean, never throws", () => {
  beforeEach(() => vi.stubGlobal("fetch", vi.fn()));
  afterEach(() => vi.unstubAllGlobals());

  it("true on 200", async () => {
    vi.mocked(globalThis.fetch).mockResolvedValueOnce(jsonRes({ status: "ok" }, { status: 200 }));
    expect(await healthCheck()).toBe(true);
  });
  it("false on non-2xx (swallowed, not thrown)", async () => {
    vi.mocked(globalThis.fetch).mockResolvedValueOnce(jsonRes({}, { status: 503 }));
    expect(await healthCheck()).toBe(false);
  });
  it("false when fetch rejects (network/abort)", async () => {
    vi.mocked(globalThis.fetch).mockRejectedValueOnce(new Error("network"));
    expect(await healthCheck()).toBe(false);
  });
});

describe("fetchCategories", () => {
  beforeEach(() => vi.stubGlobal("fetch", vi.fn()));
  afterEach(() => vi.unstubAllGlobals());

  it("returns the categories array from the backend", async () => {
    const cats = ["ACCOUNTANT", "ENGINEERING", "TEACHER"];
    vi.mocked(globalThis.fetch).mockResolvedValueOnce(jsonRes({ categories: cats }));
    expect(await fetchCategories()).toEqual(cats);
  });
  it("returns [] when 'categories' is absent (?? coalesce)", async () => {
    vi.mocked(globalThis.fetch).mockResolvedValueOnce(jsonRes({}));
    expect(await fetchCategories()).toEqual([]);
  });
  it("throws ApiError(500) on non-2xx with a fixed detail", async () => {
    vi.mocked(globalThis.fetch).mockResolvedValueOnce(jsonRes({ detail: "oops" }, { status: 500 }));
    await expect(fetchCategories()).rejects.toMatchObject({
      status: 500,
      detail: "Failed to fetch categories",
    });
  });
});

describe("rankPdfs", () => {
  beforeEach(() => vi.stubGlobal("fetch", vi.fn()));
  afterEach(() => vi.unstubAllGlobals());

  const okBody = {
    job_id: "j1",
    job_category: "ENGINEERING",
    total_candidates: 2,
    returned_candidates: 2,
    processing_time_seconds: 1.2,
    results: [],
  };

  it("POSTs multipart FormData to /api/rank/pdf with jd, category, files[]", async () => {
    const spy = vi.mocked(globalThis.fetch);
    spy.mockResolvedValueOnce(jsonRes(okBody));
    const files = [new File(["a"], "r1.pdf"), new File(["b"], "r2.pdf")];

    await rankPdfs("a JD", "ENGINEERING", files);

    const [url, init] = spy.mock.calls[0];
    expect(url).toBe("/api/rank/pdf");
    expect(init?.method).toBe("POST");
    const fd = init?.body as FormData;
    expect(fd.get("job_description")).toBe("a JD");
    expect(fd.get("job_category")).toBe("ENGINEERING");
    expect(fd.getAll("files")).toHaveLength(2);
    expect((fd.getAll("files")[0] as File).name).toBe("r1.pdf");
  });

  it("returns the parsed ApiRankResponse on success", async () => {
    vi.mocked(globalThis.fetch).mockResolvedValueOnce(jsonRes(okBody));
    const res = await rankPdfs("jd", "ENGINEERING", [new File(["x"], "r.pdf")]);
    expect(res).toEqual(okBody);
  });

  it("unwraps body.detail into ApiError on non-2xx", async () => {
    vi.mocked(globalThis.fetch).mockResolvedValueOnce(jsonRes({ detail: "No valid PDFs" }, { status: 400 }));
    const p = rankPdfs("jd", "X", []);
    // Specifically an ApiError (not a plain Error), carrying the unwrapped detail
    await expect(p).rejects.toBeInstanceOf(ApiError);
    await expect(p).rejects.toMatchObject({ status: 400, detail: "No valid PDFs" });
  });

  it("keeps per-file diagnostics when no document was accepted", async () => {
    const documents = [
      {
        index: 1,
        document_id: "doc-bad-1",
        filename: "bad.pdf",
        candidate_id: null,
        status: "skipped",
        code: "invalid_pdf",
        message: "Unreadable PDF",
      },
    ];
    vi.mocked(globalThis.fetch).mockResolvedValueOnce(jsonRes({
      detail: { message: "No readable files", documents },
    }, { status: 400 }));
    await expect(rankPdfs("jd", "X", [])).rejects.toMatchObject({ detail: "No readable files", documents });
  });

  it("makes FastAPI validation errors readable", async () => {
    vi.mocked(globalThis.fetch).mockResolvedValueOnce(jsonRes({
      detail: [{ msg: "Job description is required" }],
    }, { status: 422 }));
    await expect(rankPdfs("", "X", [])).rejects.toMatchObject({ detail: "Job description is required" });
  });

  it("falls back to 'HTTP <status>' when the error body is not JSON", async () => {
    vi.mocked(globalThis.fetch).mockResolvedValueOnce(new Response("not json", { status: 500 }));
    await expect(rankPdfs("jd", "X", [])).rejects.toMatchObject({
      status: 500,
      detail: "HTTP 500",
    });
  });

  it("forwards in-memory Bearer token when provided", async () => {
    const spy = vi.mocked(globalThis.fetch);
    spy.mockResolvedValueOnce(jsonRes(okBody));
    await rankPdfs("jd", "ENGINEERING", [new File(["x"], "r.pdf")], { apiKey: "  my-secret-key  " });
    const headers = spy.mock.calls[0][1]?.headers as Headers;
    expect(headers.get("authorization")).toBe("Bearer my-secret-key");
  });

  it("parses Retry-After and maps 503 overload metadata cleanly", async () => {
    vi.mocked(globalThis.fetch).mockResolvedValueOnce(
      jsonRes(
        { detail: "Server overloaded", code: "overloaded" },
        { status: 503, headers: { "retry-after": "7", "x-request-id": "req-42" } },
      ),
    );
    try {
      await rankPdfs("jd", "ENGINEERING", [new File(["x"], "r.pdf")]);
      expect.fail("should have thrown");
    } catch (err) {
      expect(err).toBeInstanceOf(ApiError);
      const apiErr = err as ApiError;
      expect(apiErr.status).toBe(503);
      expect(apiErr.retryable).toBe(true);
      expect(apiErr.retryAfterSeconds).toBe(7);
      expect(apiErr.requestId).toBe("req-42");
      expect(formatApiErrorGuidance(apiErr)).toContain("7s");
    }
  });

  it("maps AbortError to non-retryable aborted ApiError", async () => {
    const controller = new AbortController();
    controller.abort();
    vi.mocked(globalThis.fetch).mockRejectedValueOnce(new DOMException("Aborted", "AbortError"));
    await expect(
      rankPdfs("jd", "ENGINEERING", [new File(["x"], "r.pdf")], { signal: controller.signal }),
    ).rejects.toMatchObject({ status: 499, kind: "aborted", retryable: false });
  });

  it("rejects drifted 2xx rank responses with contract_mismatch", async () => {
    vi.mocked(globalThis.fetch).mockResolvedValueOnce(jsonRes({ unexpected: true }));
    await expect(rankPdfs("jd", "ENGINEERING", [])).rejects.toMatchObject({
      status: 502,
      code: "contract_mismatch",
    });
  });
});

describe("fetchCapabilities & parseRetryAfterSeconds", () => {
  beforeEach(() => vi.stubGlobal("fetch", vi.fn()));
  afterEach(() => vi.unstubAllGlobals());

  it("returns live capabilities when response matches contract", async () => {
    const live = { ...DEFAULT_CAPABILITIES, max_pdf_files: 12, auth_required: true };
    vi.mocked(globalThis.fetch).mockResolvedValueOnce(jsonRes(live));
    const res = await fetchCapabilities();
    expect(res).toEqual({ capabilities: live, source: "live", warning: null });
  });

  it("falls back honestly on 404, contract drift, or network failure", async () => {
    vi.mocked(globalThis.fetch).mockResolvedValueOnce(jsonRes({}, { status: 404 }));
    expect((await fetchCapabilities()).source).toBe("fallback");

    vi.mocked(globalThis.fetch).mockResolvedValueOnce(jsonRes({ version: "2.0.0" }));
    const drift = await fetchCapabilities();
    expect(drift.source).toBe("fallback");
    expect(drift.warning).toMatch(/drifted/i);

    vi.mocked(globalThis.fetch).mockRejectedValueOnce(new Error("offline"));
    expect((await fetchCapabilities()).source).toBe("fallback");
  });

  it("parses delta-seconds Retry-After values", () => {
    expect(parseRetryAfterSeconds("12")).toBe(12);
    expect(parseRetryAfterSeconds("bad")).toBeNull();
    expect(parseRetryAfterSeconds(null)).toBeNull();
  });
});
