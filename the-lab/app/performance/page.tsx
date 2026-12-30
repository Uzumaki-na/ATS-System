import type { Metadata } from "next";
import PerformanceDashboard from "@/components/performance-dashboard";

export const metadata: Metadata = {
  title: "Performance — The Lab | TriadRank ATS",
  description:
    "Live aggregate backend runtime stats, bounded queue saturation telemetry, and saved local CPU benchmarks.",
};

export default function PerformancePage() {
  return <PerformanceDashboard />;
}
