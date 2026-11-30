"use client";

import { useEffect, useRef, useState } from "react";
import { useParams } from "next/navigation";
import { API_BASE, JobDetail, JobReviewsResponse } from "@/lib/api";

const PIPELINE_STEPS = [
  { key: "EXTRACTING", label: "Audio Extract & Chunk", minPct: 10 },
  { key: "TRANSCRIBING", label: "Parallel STT + Cache", minPct: 30 },
  { key: "AGENT_EDITING", label: "Director · Verifier · Judge", minPct: 52 },
  { key: "RENDERING", label: "ASS Burn-In Render", minPct: 82 },
  { key: "COMPLETED", label: "Ready", minPct: 100 },
];

export default function JobDetailPage() {
  const { id } = useParams<{ id: string }>();
  const videoRef = useRef<HTMLVideoElement | null>(null);

  const [liveStatus, setLiveStatus] = useState("QUEUED");
  const [progress, setProgress] = useState(0);
  const [liveMessage, setLiveMessage] = useState("Connecting to live SSE stream...");
  const [metrics, setMetrics] = useState<Record<string, any>>({});
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [job, setJob] = useState<JobDetail | null>(null);
  const [reviewsData, setReviewsData] = useState<JobReviewsResponse | null>(null);
  const [currentTime, setCurrentTime] = useState(0);
  const [activeTab, setActiveTab] = useState<"transcript" | "diff">("transcript");

  async function loadFinalArtifacts() {
    const [jRes, rRes] = await Promise.all([
      fetch(`${API_BASE}/api/v1/jobs/${id}`),
      fetch(`${API_BASE}/api/v1/jobs/${id}/reviews`),
    ]);
    if (jRes.ok) {
      const jd: JobDetail = await jRes.json();
      setJob(jd);
      setMetrics(jd.stage_metrics || {});
    }
    if (rRes.ok) {
      setReviewsData(await rRes.json());
    }
  }

  useEffect(() => {
    if (!id) return;
    const es = new EventSource(`${API_BASE}/api/v1/jobs/${id}/events`);
    es.onmessage = (evt) => {
      try {
        const data = JSON.parse(evt.data);
        setLiveStatus(data.status);
        setProgress(data.progress_pct ?? 0);
        if (data.message) setLiveMessage(data.message);
        if (data.stage_metrics) setMetrics(data.stage_metrics);
        if (data.error_message) setErrorMsg(data.error_message);

        if (data.status === "COMPLETED") {
          es.close();
          loadFinalArtifacts();
        } else if (data.status === "FAILED") {
          es.close();
        }
      } catch {
        // Ignore non-JSON keepalives
      }
    };
    return () => es.close();
  }, [id]);

  function seekTo(sec: number) {
    if (!videoRef.current) return;
    videoRef.current.currentTime = sec;
    videoRef.current.play().catch(() => {});
  }

  function downloadEditScript() {
    if (!reviewsData?.edit_script) return;
    const blob = new Blob([JSON.stringify(reviewsData.edit_script, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `edit_script_${id}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  const words =
    reviewsData?.edit_script?.remapped_words ||
    reviewsData?.edit_script?.cleaned_words ||
    [];
  const highlightSet = new Set(reviewsData?.edit_script?.highlight_word_ids || []);

  return (
    <div className="space-y-6">
      {/* Live Progress Header */}
      <section className="rounded-2xl border border-zinc-800 bg-zinc-900/60 p-6">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <p className="text-xs uppercase tracking-wider text-zinc-400">Job {id}</p>
            <h1 className="mt-1 text-xl font-semibold">{liveMessage}</h1>
          </div>
          <div className="flex items-center gap-2">
            {metrics.stt_cache_hit && (
              <span className="rounded-full bg-sky-500/15 px-3 py-1 text-xs font-medium text-sky-300">
                STT Cache Hit ($0)
              </span>
            )}
            <span
              className={`rounded-full px-3 py-1 text-xs font-semibold ${
                liveStatus === "COMPLETED"
                  ? "bg-emerald-500/15 text-emerald-300"
                  : liveStatus === "FAILED"
                  ? "bg-red-500/15 text-red-300"
                  : "bg-amber-500/15 text-amber-300"
              }`}
            >
              {liveStatus} · {progress}%
            </span>
          </div>
        </div>

        <div className="mt-4 h-2 w-full overflow-hidden rounded-full bg-zinc-800">
          <div
            className="h-full bg-amber-400 transition-all duration-300"
            style={{ width: `${progress}%` }}
          />
        </div>

        <div className="mt-4 grid grid-cols-2 gap-2 sm:grid-cols-5">
          {PIPELINE_STEPS.map((s) => {
            const reached = progress >= s.minPct;
            return (
              <div
                key={s.key}
                className={`rounded-lg border px-3 py-2 text-xs ${
                  reached
                    ? "border-amber-400/50 bg-amber-400/10 text-amber-200"
                    : "border-zinc-800 bg-zinc-950/60 text-zinc-500"
                }`}
              >
                {s.label}
              </div>
            );
          })}
        </div>

        {errorMsg && (
          <div className="mt-4 rounded-xl border border-red-500/40 bg-red-500/10 p-3 text-sm text-red-300">
            {errorMsg}
          </div>
        )}
      </section>

      {/* Telemetry Strip */}
      {Object.keys(metrics).length > 0 && (
        <section className="grid grid-cols-2 gap-3 sm:grid-cols-5">
          <MetricCard label="Extract" value={metrics.extract_sec != null ? `${metrics.extract_sec}s` : "—"} />
          <MetricCard label="STT" value={metrics.stt_sec != null ? `${metrics.stt_sec}s` : "—"} sub={metrics.stt_provider} />
          <MetricCard label="Agents" value={metrics.agent_sec != null ? `${metrics.agent_sec}s` : "—"} sub={metrics.llm_fast_model} />
          <MetricCard label="Judge Score" value={metrics.judge_avg_score != null ? `${metrics.judge_avg_score}/5` : "—"} sub={metrics.judge_retry_count != null ? `${metrics.judge_retry_count} retries` : undefined} />
          <MetricCard label="Cost / Video-Min" value={metrics.cost_per_video_min_usd != null ? `$${metrics.cost_per_video_min_usd.toFixed(4)}` : "—"} sub={metrics.total_cost_usd != null ? `Total $${metrics.total_cost_usd.toFixed(4)}` : undefined} />
        </section>
      )}

      {/* Completed Workspace: Synced Player + Transcript / Agent Diff */}
      {job && job.status === "COMPLETED" && (
        <section className="grid gap-6 lg:grid-cols-12">
          <div className="space-y-4 lg:col-span-6">
            <div className="overflow-hidden rounded-2xl border border-zinc-800 bg-black">
              {job.final_video_url && (
                <video
                  ref={videoRef}
                  controls
                  src={job.final_video_url}
                  onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
                  className="max-h-[480px] w-full object-contain"
                />
              )}
            </div>
            <div className="flex flex-wrap gap-2">
              {job.final_video_url && (
                <a
                  href={job.final_video_url}
                  download="final_subtitled.mp4"
                  className="rounded-lg bg-amber-400 px-4 py-2 text-xs font-semibold text-zinc-950 hover:bg-amber-300"
                >
                  Download MP4
                </a>
              )}
              {job.srt_url && (
                <a
                  href={job.srt_url}
                  download="subtitles.srt"
                  className="rounded-lg border border-zinc-700 px-4 py-2 text-xs font-medium hover:border-zinc-500"
                >
                  Export .SRT
                </a>
              )}
              {job.ass_url && (
                <a
                  href={job.ass_url}
                  download="subtitles.ass"
                  className="rounded-lg border border-zinc-700 px-4 py-2 text-xs font-medium hover:border-zinc-500"
                >
                  Export .ASS
                </a>
              )}
              <button
                onClick={downloadEditScript}
                className="rounded-lg border border-zinc-700 px-4 py-2 text-xs font-medium hover:border-zinc-500"
              >
                Export Edit JSON
              </button>
            </div>
          </div>

          <div className="rounded-2xl border border-zinc-800 bg-zinc-900/50 p-5 lg:col-span-6">
            <div className="flex items-center gap-2 border-b border-zinc-800 pb-3">
              <button
                onClick={() => setActiveTab("transcript")}
                className={`rounded-lg px-3 py-1.5 text-xs font-medium ${
                  activeTab === "transcript"
                    ? "bg-amber-400/15 text-amber-300"
                    : "text-zinc-400 hover:text-zinc-200"
                }`}
              >
                Synced Transcript ({words.length} words)
              </button>
              <button
                onClick={() => setActiveTab("diff")}
                className={`rounded-lg px-3 py-1.5 text-xs font-medium ${
                  activeTab === "diff"
                    ? "bg-amber-400/15 text-amber-300"
                    : "text-zinc-400 hover:text-zinc-200"
                }`}
              >
                Agent Diff Inspector ({reviewsData?.reviews.length || 0})
              </button>
            </div>

            {activeTab === "transcript" ? (
              <div className="mt-4 max-h-[420px] overflow-y-auto leading-8 text-sm">
                <p className="mb-3 text-xs text-zinc-500">
                  Click any word to jump the video player. Highlighted keywords appear in gold in the burned-in ASS captions.
                </p>
                <div className="flex flex-wrap gap-1">
                  {words.map((w) => {
                    const isActive = currentTime >= w.start && currentTime <= w.end + 0.12;
                    const isHighlight = highlightSet.has(w.id);
                    return (
                      <button
                        key={w.id}
                        onClick={() => seekTo(w.start)}
                        title={`${w.id} (${w.start.toFixed(2)}s - ${w.end.toFixed(2)}s)`}
                        className={`rounded px-1.5 py-0.5 transition ${
                          isActive
                            ? "bg-amber-400 text-zinc-950 font-semibold"
                            : isHighlight
                            ? "bg-amber-400/15 text-amber-300"
                            : w.edited
                            ? "bg-emerald-500/15 text-emerald-200 underline decoration-emerald-500/50"
                            : "text-zinc-200 hover:bg-zinc-800"
                        }`}
                      >
                        {w.text}
                      </button>
                    );
                  })}
                </div>
              </div>
            ) : (
              <div className="mt-4 max-h-[420px] space-y-4 overflow-y-auto pr-1">
                {reviewsData?.reviews.map((r) => (
                  <div
                    key={`${r.segment_index}-${r.attempt_num}`}
                    className="rounded-xl border border-zinc-800 bg-zinc-950/70 p-4 text-xs space-y-2.5"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="font-semibold text-zinc-200">
                        Segment #{r.segment_index + 1} · Attempt {r.attempt_num}
                      </span>
                      <div className="flex items-center gap-2">
                        <span
                          className={`rounded-full px-2 py-0.5 ${
                            r.verifier_passed
                              ? "bg-emerald-500/15 text-emerald-300"
                              : "bg-red-500/15 text-red-300"
                          }`}
                        >
                          Verifier: {r.verifier_passed ? "PASS" : "FLAGGED"}
                        </span>
                        <span className="rounded-full bg-amber-400/15 px-2 py-0.5 text-amber-300">
                          Judge: {r.judge_score}/5.0
                        </span>
                      </div>
                    </div>

                    <div className="grid gap-2 sm:grid-cols-2">
                      <div className="rounded-lg bg-zinc-900 p-2.5">
                        <p className="mb-1 text-[10px] uppercase text-zinc-500">Raw STT</p>
                        <p className="text-zinc-400">{r.raw_text}</p>
                      </div>
                      <div className="rounded-lg bg-zinc-900 p-2.5">
                        <p className="mb-1 text-[10px] uppercase text-emerald-400">Director Cleaned</p>
                        <p className="text-zinc-100">{r.director_text}</p>
                      </div>
                    </div>

                    {r.edit_ops.length > 0 && (
                      <div className="flex flex-wrap gap-1.5">
                        {r.edit_ops.map((op, i) => (
                          <span
                            key={i}
                            className="rounded border border-zinc-700 bg-zinc-900 px-2 py-0.5 text-[11px] text-zinc-300"
                          >
                            {op.word_id}: {op.action} {op.new_text ? `→ "${op.new_text}"` : ""} ({op.reason})
                          </span>
                        ))}
                      </div>
                    )}

                    {r.verifier_issues.length > 0 && (
                      <p className="text-red-300">Verifier issues: {r.verifier_issues.join(" | ")}</p>
                    )}
                    {r.judge_feedback && (
                      <p className="text-zinc-400">Judge notes: {r.judge_feedback}</p>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>
        </section>
      )}
    </div>
  );
}

function MetricCard({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-3.5">
      <p className="text-[11px] uppercase tracking-wide text-zinc-500">{label}</p>
      <p className="mt-1 text-lg font-semibold text-zinc-100">{value}</p>
      {sub && <p className="mt-0.5 truncate text-[11px] text-zinc-400">{sub}</p>}
    </div>
  );
}