import type { ApiDocumentStatus } from "@/lib/api";

export default function UploadIssues({ documents }: { documents: ApiDocumentStatus[] }) {
  const issues = documents.filter((doc) => doc.status !== "ranked");
  if (!issues.length) return null;
  return (
    <section role="status" className="border-l-4 border-[#a35400] bg-[#fff4df] px-4 py-3 text-sm text-[#5a3000]">
      <h2 className="font-semibold">
        {issues.length} {issues.length === 1 ? "file" : "files"} outside the results
      </h2>
      <ul className="mt-1 space-y-1">
        {issues.map((doc) => (
          <li key={doc.document_id} className="break-words">
            <span className="font-mono text-xs">{doc.index}. {doc.filename || "Unnamed file"}</span>
            {" — "}
            {doc.status === "not_returned"
              ? "Processed successfully. Outside the requested shortlist."
              : doc.message || "This file could not be read."}
          </li>
        ))}
      </ul>
    </section>
  );
}
