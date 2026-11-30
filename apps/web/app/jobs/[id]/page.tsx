import { Suspense } from "react";
import JobDetailClient from "./job-detail-client";

export default function JobDetailPage() {
  return (
    <Suspense
      fallback={
        <div className="py-12 text-sm text-zinc-400">
          Loading job details...
        </div>
      }
    >
      <JobDetailClient />
    </Suspense>
  );
}
