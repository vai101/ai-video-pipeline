"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { API_BASE, EvalRunItem } from "@/lib/api";

export default function EvalsPage() {
  const [runs, setRuns] = useState<EvalRunItem[]>([]);
  const [selectedIdx, setSelectedIdx] = useState(0);

  useEffect(() => {
    fetch(`${API_BASE}/api/v1/evals`)
      .then((r) => (r.ok ? r.json() : []))
      .then(setRuns)
      .catch(() => {});
  }, []);

  const current = runs[selectedIdx];

  return (
    <div className="space-y-8">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">
          Hindi / Hinglish WER Evaluation Suite
        </h1>
        <p className="mt-1 text-sm text-zinc-400">
          Measures Baseline STT Word Error Rate vs. Post-Agent WER, hallucination insertion rate,
          and LLM Judge first-pass rate across hand-checked benchmark clips.
        </p>
      </div>

      {!current ? (
        <div className="rounded-2xl border border-zinc-800 bg-zinc-900/40 p-8 text-sm text-zinc-400 space-y-3">
          <p className="font-medium text-zinc-200">No benchmark runs recorded yet.</p>
          <p>Run the evaluation harness inside Docker to populate this dashboard:</p>
          <pre className="overflow-x-auto rounded-lg bg-zinc-950 p-3 text-xs text-amber-300">
            docker compose exec worker-ai python evals/run_wer_eval.py --name &quot;Hinglish 10-Clip Suite&quot;
          </pre>
        </div>
      ) : (
        <>
          <div className="flex flex-wrap gap-2">
            {runs.map((r, i) => (
              <button
                key={r.id}
                onClick={() => setSelectedIdx(i)}
                className={`rounded-lg border px-3 py-1.5 text-xs ${
                  i === selectedIdx
                    ? "border-amber-400 bg-amber-400/15 text-amber-300"
                    : "border-zinc-800 text-zinc-400"
                }`}
              >
                {r.name} ({r.clip_count} clips)
              </button>
            ))}
          </div>

          <section className="grid grid-cols-2 gap-4 sm:grid-cols-5">
            <Stat label="Baseline STT WER" value={`${current.baseline_wer}%`} />
            <Stat label="Post-Agent WER" value={`${current.post_agent_wer}%`} accent="emerald" />
            <Stat label="WER Reduction" value={`${current.wer_reduction_pct}%`} accent="amber" />
            <Stat label="Hallucination Rate" value={`${current.hallucination_rate}%`} />
            <Stat label="Judge 1st-Pass" value={`${current.judge_first_pass_rate}%`} sub={`Avg ${current.avg_judge_score}/5`} />
          </section>

          <section className="overflow-hidden rounded-xl border border-zinc-800">
            <table className="w-full text-left text-xs">
              <thead className="bg-zinc-900 uppercase text-zinc-400">
                <tr>
                  <th className="px-4 py-3">Clip</th>
                  <th className="px-4 py-3">Baseline WER</th>
                  <th className="px-4 py-3">Post-Agent WER</th>
                  <th className="px-4 py-3">Judge</th>
                  <th className="px-4 py-3">Raw vs. Cleaned</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-800 bg-zinc-950">
                {current.clips_detail.map((c) => (
                  <tr key={c.clip_id} className="align-top">
                    <td className="px-4 py-3">
                      <p className="font-semibold text-zinc-200">{c.clip_id}</p>
                      <p className="text-zinc-500">{c.category}</p>
                      <Link href={`/jobs/${c.job_id}`} className="text-amber-400 hover:underline">
                        View job →
                      </Link>
                    </td>
                    <td className="px-4 py-3 text-zinc-300">{c.baseline_wer}%</td>
                    <td className="px-4 py-3 font-semibold text-emerald-300">{c.post_agent_wer}%</td>
                    <td className="px-4 py-3 text-amber-300">{c.judge_score}/5</td>
                    <td className="px-4 py-3 space-y-1.5 max-w-md">
                      <p className="text-zinc-500">
                        <strong className="text-zinc-400">GT:</strong> {c.ground_truth}
                      </p>
                      <p className="text-zinc-400">
                        <strong className="text-zinc-300">Raw:</strong> {c.raw_text}
                      </p>
                      <p className="text-emerald-200">
                        <strong className="text-emerald-400">Clean:</strong> {c.cleaned_text}
                      </p>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        </>
      )}
    </div>
  );
}

function Stat({
  label,
  value,
  sub,
  accent,
}: {
  label: string;
  value: string;
  sub?: string;
  accent?: "emerald" | "amber";
}) {
  const color =
    accent === "emerald"
      ? "text-emerald-300"
      : accent === "amber"
      ? "text-amber-300"
      : "text-zinc-100";
  return (
    <div className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-4">
      <p className="text-[11px] uppercase text-zinc-500">{label}</p>
      <p className={`mt-1 text-2xl font-bold ${color}`}>{value}</p>
      {sub && <p className="mt-0.5 text-xs text-zinc-400">{sub}</p>}
    </div>
  );
}