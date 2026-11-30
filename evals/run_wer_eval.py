from __future__ import annotations

import unicodedata
import argparse
import json
import re
import time
import uuid
from pathlib import Path

import httpx
from jiwer import process_words

from packages.core.config import get_settings
from packages.core.s3 import get_internal_s3

API_URL = "http://api:8000"


def normalize_hinglish(text: str) -> str:
    """NFC-normalize, lowercase, strip Latin and Devanagari punctuation, and collapse whitespace."""
    t = unicodedata.normalize("NFC", text).lower()
    # Devanagari danda (।), double danda (॥), and abbreviation sign (॰) fall inside U+0900–U+097F
    t = re.sub(r"[\u0964\u0965\u0970]", " ", t)
    t = re.sub(r"[^\w\s\u0900-\u097F]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def compute_metrics(reference: str, hypothesis: str) -> tuple[float, float]:
    ref_n = normalize_hinglish(reference)
    hyp_n = normalize_hinglish(hypothesis)
    if not ref_n:
        return 0.0, 0.0
    out = process_words(ref_n, hyp_n)
    ref_len = max(len(ref_n.split()), 1)
    wer_pct = round(out.wer * 100.0, 2)
    insertion_rate_pct = round((out.insertions / ref_len) * 100.0, 2)
    return wer_pct, insertion_rate_pct


def submit_and_wait(client: httpx.Client, clip_path: Path, run_tag: str) -> tuple[dict, dict]:
    s3 = get_internal_s3()
    settings = get_settings()

    init_resp = client.post(
        f"{API_URL}/api/v1/jobs/init",
        headers={"X-Idempotency-Key": f"eval-{run_tag}-{clip_path.stem}-{uuid.uuid4().hex[:6]}"},
        json={
            "filename": clip_path.name,
            "content_type": "video/mp4",
            "file_size_bytes": clip_path.stat().st_size,
            "style_preset": "creator_bold",
        },
    )
    init_resp.raise_for_status()
    init_data = init_resp.json()
    job_id = init_data["job_id"]

    s3.upload_file(
        str(clip_path),
        settings.s3_bucket,
        init_data["s3_key"],
        ExtraArgs={"ContentType": "video/mp4"},
    )

    start_resp = client.post(f"{API_URL}/api/v1/jobs/{job_id}/start")
    start_resp.raise_for_status()

    deadline = time.time() + 300
    while time.time() < deadline:
        status_resp = client.get(f"{API_URL}/api/v1/jobs/{job_id}")
        status_resp.raise_for_status()
        job_data = status_resp.json()
        if job_data["status"] == "COMPLETED":
            rev_resp = client.get(f"{API_URL}/api/v1/jobs/{job_id}/reviews")
            rev_resp.raise_for_status()
            return job_data, rev_resp.json()
        if job_data["status"] == "FAILED":
            raise RuntimeError(f"Eval job {job_id} failed: {job_data.get('error_message')}")
        time.sleep(2.5)

    raise TimeoutError(f"Eval job {job_id} timed out after 300s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Hinglish WER Evaluation Suite")
    parser.add_argument("--name", default="Hinglish Benchmark v1", help="Benchmark run label")
    parser.add_argument("--dataset", default="evals/dataset.json", help="Path to dataset JSON")
    parser.add_argument("--job-id", default="", help="Evaluate a single already-completed job_id")
    parser.add_argument("--ground-truth", default="", help="Ground truth string when using --job-id")
    args = parser.parse_args()

    settings = get_settings()
    clips_detail: list[dict] = []

    with httpx.Client(timeout=60.0) as client:
        if args.job_id:
            if not args.ground_truth:
                raise SystemExit("--ground-truth is required when using --job-id")
            job_data = client.get(f"{API_URL}/api/v1/jobs/{args.job_id}").json()
            rev_data = client.get(f"{API_URL}/api/v1/jobs/{args.job_id}/reviews").json()
            entries = [{"clip_id": args.job_id[:8], "category": "single_job", "ground_truth": args.ground_truth, "_pre": (job_data, rev_data)}]
        else:
            raw_entries = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
            entries = raw_entries

        for item in entries:
            if "_pre" in item:
                job_data, rev_data = item["_pre"]
            else:
                clip_path = Path(item["file"])
                if not clip_path.exists():
                    raise FileNotFoundError(f"Missing clip file: {clip_path}")
                print(f"Processing {item['clip_id']} ({clip_path.name})...")
                job_data, rev_data = submit_and_wait(client, clip_path, args.name.replace(" ", "_"))

            edit_script = rev_data.get("edit_script") or {}
            raw_text = edit_script.get("raw_text", "")
            cleaned_text = edit_script.get("cleaned_text", "")
            metrics = job_data.get("stage_metrics") or {}

            base_wer, _ = compute_metrics(item["ground_truth"], raw_text)
            post_wer, halluc_rate = compute_metrics(item["ground_truth"], cleaned_text)

            clips_detail.append(
                {
                    "clip_id": item["clip_id"],
                    "category": item.get("category", "general"),
                    "job_id": job_data["job_id"],
                    "ground_truth": item["ground_truth"],
                    "raw_text": raw_text,
                    "cleaned_text": cleaned_text,
                    "baseline_wer": base_wer,
                    "post_agent_wer": post_wer,
                    "hallucination_rate": halluc_rate,
                    "judge_score": float(metrics.get("judge_avg_score", 0.0)),
                    "first_pass_rate": float(metrics.get("judge_first_pass_rate_pct", 0.0)),
                }
            )
            print(f"  -> {item['clip_id']}: Baseline WER={base_wer}% | Post-Agent WER={post_wer}% | Judge={metrics.get('judge_avg_score')}/5")

        n = max(len(clips_detail), 1)
        avg_base = round(sum(c["baseline_wer"] for c in clips_detail) / n, 2)
        avg_post = round(sum(c["post_agent_wer"] for c in clips_detail) / n, 2)
        reduction = round(((avg_base - avg_post) / avg_base) * 100.0, 2) if avg_base > 0 else 0.0
        avg_halluc = round(sum(c["hallucination_rate"] for c in clips_detail) / n, 2)
        avg_first_pass = round(sum(c["first_pass_rate"] for c in clips_detail) / n, 1)
        avg_judge = round(sum(c["judge_score"] for c in clips_detail) / n, 2)

        payload = {
            "name": args.name,
            "stt_provider": settings.stt_provider,
            "llm_fast_model": settings.llm_fast_model,
            "llm_judge_model": settings.llm_judge_model,
            "clip_count": len(clips_detail),
            "baseline_wer": avg_base,
            "post_agent_wer": avg_post,
            "wer_reduction_pct": reduction,
            "hallucination_rate": avg_halluc,
            "judge_first_pass_rate": avg_first_pass,
            "avg_judge_score": avg_judge,
            "clips_detail": clips_detail,
        }
        res = client.post(f"{API_URL}/api/v1/evals", json=payload)
        res.raise_for_status()
        print("\nSaved EvalRun:", json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()