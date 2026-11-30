export const API_BASE =
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export interface JobListItem {
  job_id: string;
  video_id: string;
  filename: string;
  status: string;
  progress_pct: number;
  style_preset: string;
  duration_sec: number | null;
  judge_avg_score: number | null;
  total_cost_usd: number | null;
  created_at: string;
}

export interface JobDetail {
  job_id: string;
  video_id: string;
  status: string;
  progress_pct: number;
  current_stage: string;
  style_preset: string;
  stage_metrics: Record<string, any>;
  needs_human_review: boolean;
  error_message: string | null;
  final_video_url: string | null;
  srt_url: string | null;
  ass_url: string | null;
  created_at: string;
  updated_at: string;
}

export interface WordToken {
  id: string;
  text: string;
  start: number;
  end: number;
  confidence?: number;
  edited?: boolean;
  edit_reason?: string;
}

export interface SegmentReviewItem {
  segment_index: number;
  attempt_num: number;
  raw_text: string;
  director_text: string;
  edit_ops: Array<{
    word_id: string;
    action: string;
    new_text: string;
    reason: string;
  }>;
  verifier_passed: boolean;
  verifier_issues: string[];
  judge_score: number;
  judge_feedback: string;
  passed: boolean;
}

export interface JobReviewsResponse {
  job_id: string;
  status: string;
  needs_human_review: boolean;
  edit_script: {
    raw_text: string;
    cleaned_text: string;
    remapped_words?: WordToken[];
    cleaned_words?: WordToken[];
    highlight_word_ids?: string[];
    cut_ranges?: Array<{ start: number; end: number; reason: string }>;
  } | null;
  reviews: SegmentReviewItem[];
}

export interface EvalRunItem {
  id: string;
  name: string;
  stt_provider: string;
  llm_fast_model: string;
  llm_judge_model: string;
  clip_count: number;
  baseline_wer: number;
  post_agent_wer: number;
  wer_reduction_pct: number;
  hallucination_rate: number;
  judge_first_pass_rate: number;
  avg_judge_score: number;
  clips_detail: Array<{
    clip_id: string;
    category: string;
    job_id: string;
    ground_truth: string;
    raw_text: string;
    cleaned_text: string;
    baseline_wer: number;
    post_agent_wer: number;
    hallucination_rate: number;
    judge_score: number;
    first_pass_rate: number;
  }>;
  created_at: string;
}

export function uploadFileWithProgress(
  uploadUrl: string,
  file: File,
  onProgress: (pct: number) => void
): Promise<void> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("PUT", uploadUrl, true);
    xhr.setRequestHeader("Content-Type", file.type || "video/mp4");
    xhr.upload.onprogress = (evt) => {
      if (evt.lengthComputable) {
        onProgress(Math.round((evt.loaded / evt.total) * 100));
      }
    };
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) resolve();
      else reject(new Error(`Object storage upload failed (${xhr.status})`));
    };
    xhr.onerror = () => reject(new Error("Network error uploading to object storage"));
    xhr.send(file);
  });
}