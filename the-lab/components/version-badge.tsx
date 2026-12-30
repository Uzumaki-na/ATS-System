"use client";

import { useAppState } from "@/components/app-state";

export default function VersionBadge({ prefix = "v" }: { prefix?: string }) {
  const { capabilities, capabilitiesSource } = useAppState();
  return (
    <span title={capabilitiesSource === "live" ? "Live backend version" : "Default version (backend offline)"}>
      {prefix}
      {capabilities.version}
    </span>
  );
}
