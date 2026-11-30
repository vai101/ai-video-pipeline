"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { API_BASE, JobListItem, uploadFileWithProgress } from "@/lib/api";

export default function HomePage() {
  const router = useRouter();
  const [file, setFile] = useState<File | null>(null);
  const [stylePreset, setStylePreset] = useState<"creator_bold" | "minimal_clean">("creator_bold");
  const [accessCode, setAccessCode] = useState("");
  const [uploadPct, setUploadPct] = useState<number>(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [jobs, setJobs] = useState<JobListItem[]>([]);

  useEffect(() => {
    fetch(`${API_BASE}/api/v1/jobs`)
      .then((r) => (r.ok ? r.json() : []))
      .then(setJobs)
      .catch(() => {});
  }, []);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!file) return;
    setBusy(true);
    setError(null);
    setUploadPct(0);

    try {
      const initRes = await fetch(`${API_BASE}/api/v1/jobs/init`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Idempotency-Key": crypto.randomUUID(),
        },
        body: JSON.stringify({
          filename: file.name,
          content_type: file.type || "video/mp4",
          file_size_bytes: file.size,
          style_preset: stylePreset,
        }),
      });
      if (!initRes.ok) {
        const err = await initRes.json().catch(() => ({}));
        throw new Error(err.detail || "Failed to initialize job");
      }
      const init = await initRes.json();

      await uploadFileWithProgress(init.upload_url, file, setUploadPct);

      const startRes = await fetch(`${API_BASE}/api/v1/jobs/${init.job_id}/start`, {
        method: "POST",
      });
      if (!startRes.ok) throw new Error("Failed to start pipeline");

      router.push(`/jobs/${init.job_id}`);
    } catch (err: any) {
      setError(err?.message || "Upload failed");
      setBusy(false);
    }
  }

  return (
    <div className="space-y-10">
      <section className="rounded-2xl border border-zinc-800 bg-zinc-900/50 p-8">
        <h1 className="text-2xl font-semibold tracking-tight">
          Upload a video for multi-agent editing &amp; subtitles
        </h1>
        <p className="mt-1 text-sm text-zinc-400">
          Direct S3 presigned upload → FFmpeg 16 kHz extraction → Chunked STT (SHA-256 cached) →
          Director / Verifier / LLM Judge loop → Styled ASS burn-in.
        </p>

        <form onSubmit={handleSubmit} className="mt-6 space-y-5">
          <label className="flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-zinc-700 bg-zinc-950/60 p-10 text-center hover:border-amber-400/70 transition">
            <input
              type="file"
              accept="video/mp4,video/quicktime,video/webm"
              className="hidden"
              disabled={busy}
              onChange={(e) => setFile(e.target.files?.[0] || null)}
            />
            {file ? (
              <div>
                <p className="font-medium text-amber-300">{file.name}</p>
                <p className="mt-1 text-xs text-zinc-400">
                  {(file.size / (1024 * 1024)).toFixed(2)} MB • {file.type || "video/mp4"}
                </p>
              </div>
            ) : (
              <div>
                <p className="font-medium text-zinc-200">Click to select MP4, MOV, or WebM</p>
                <p className="mt-1 text-xs text-zinc-500">1–15 minutes, up to 500 MB</p>
              </div>
            )}
          </label>

          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-center gap-3 text-sm">
              <span className="text-zinc-400">Caption style:</span>
              <button
                type="button"
                onClick={() => setStylePreset("creator_bold")}
                className={`rounded-lg border px-3 py-1.5 ${
                  stylePreset === "creator_bold"
                    ? "border-amber-400 bg-amber-400/10 text-amber-300"
                    : "border-zinc-700 text-zinc-400"
                }`}
              >
                Creator Bold
              </button>
              <button
                type="button"
                onClick={() => setStylePreset("minimal_clean")}
                className={`rounded-lg border px-3 py-1.5 ${
                  stylePreset === "minimal_clean"
                    ? "border-amber-400 bg-amber-400/10 text-amber-300"
                    : "border-zinc-700 text-zinc-400"
                }`}
              >
                Minimal Box
              </button>
            </div>

            <button
              type="submit"
              disabled={!file || busy}
              className="rounded-xl bg-amber-400 px-6 py-2.5 text-sm font-semibold text-zinc-950 hover:bg-amber-300 disabled:opacity-40 transition"
            >
              {busy ? `Uploading (${uploadPct}%)...` : "Process Video"}
            </button>
          </div>

          {busy && (
            <div className="h-2 w-full overflow-hidden rounded-full bg-zinc-800">
              <div
                className="h-full bg-amber-400 transition-all"
                style={{ width: `${uploadPct}%` }}
              />
            </div>
          )}
          {error && <p className="text-sm text-red-400">{error}</p>}
        </form>
      </section>

      <section>
        <h2 className="text-lg font-semibold">Recent Jobs</h2>
        <div className="mt-4 overflow-hidden rounded-xl border border-zinc-800">
          <table className="w-full text-left text-sm">
            <thead className="bg-zinc-900 text-xs uppercase text-zinc-400">
              <tr>
                <th className="px-4 py-3">File</th>
                <th className="px-4 py-3">Status</th>
                <th className="px-4 py-3">Duration</th>
                <th className="px-4 py-3">Judge</th>
                <th className="px-4 py-3">Cost</th>
                <th className="px-4 py-3 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-zinc-800/80 bg-zinc-950">
              {jobs.length === 0 ? (
                <tr>
                  <td colSpan={6} className="px-4 py-6 text-center text-zinc-500">
                    No jobs yet. Upload a clip above to get started.
                  </td>
                </tr>
              ) : (
                jobs.map((j) => (
                  <tr key={j.job_id} className="hover:bg-zinc-900/40">
                    <td className="px-4 py-3 font-medium text-zinc-200">{j.filename}</td>
                    <td className="px-4 py-3">
                      <span
                        className={`rounded-full px-2.5 py-0.5 text-xs font-medium ${
                          j.status === "COMPLETED"
                            ? "bg-emerald-500/15 text-emerald-300"
                            : j.status === "FAILED"
                            ? "bg-red-500/15 text-red-300"
                            : "bg-amber-500/15 text-amber-300"
                        }`}
                      >
                        {j.status} ({j.progress_pct}%)
                      </span>
                    </td>
                    <td className="px-4 py-3 text-zinc-400">
                      {j.duration_sec ? `${j.duration_sec.toFixed(1)}s` : "—"}
                    </td>
                    <td className="px-4 py-3 text-zinc-300">
                      {j.judge_avg_score != null ? `${j.judge_avg_score}/5` : "—"}
                    </td>
                    <td className="px-4 py-3 text-zinc-400">
                      {j.total_cost_usd != null ? `$${j.total_cost_usd.toFixed(4)}` : "—"}
                    </td>
                    <td className="px-4 py-3 text-right">
                      <Link
                        href={`/jobs/${j.job_id}`}
                        className="text-amber-400 hover:text-amber-300"
                      >
                        Inspect →
                      </Link>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}