from __future__ import annotations

import re
from typing import Any, Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from rapidfuzz import fuzz

from packages.core.config import get_settings
from packages.core.db import SessionLocal
from packages.core.models import SegmentReview
from workers.ai.agents.llm_factory import get_fast_llm, get_judge_llm, invoke_structured
from workers.ai.agents.schemas import DirectorOutput, JudgeOutput, VerifierLLMOutput

settings = get_settings()

FILLER_WORDS = {"um", "umm", "uh", "uhh", "erm", "hmm", "ah", "ahh", "like"}


class SegmentState(TypedDict):
    job_id: str
    segment_index: int
    prev_context: str
    raw_words: list[dict[str, Any]]

    # Current attempt working fields
    edit_ops: list[dict[str, Any]]
    highlight_word_ids: list[str]
    cut_ranges: list[dict[str, Any]]
    proposed_text: str

    verifier_passed: bool
    verifier_issues: list[str]
    judge_score: float
    judge_feedback: str

    attempt: int
    max_attempts: int
    needs_human_review: bool

    # High-water mark across attempts so retries never regress quality
    best_score: float
    best_verifier_passed: bool
    best_edit_ops: list[dict[str, Any]]
    best_highlight_word_ids: list[str]
    best_cut_ranges: list[dict[str, Any]]
    best_text: str

    # Cost & telemetry
    input_tokens: int
    output_tokens: int
    token_cost_usd: float


def partition_words_into_segments(
    words: list[dict[str, Any]],
    target_words: int = 75,
    max_words: int = 105,
    pause_threshold_sec: float = 0.55,
) -> list[list[dict[str, Any]]]:
    """Group word tokens into natural ~30-45s segments split on speech pauses."""
    if not words:
        return []
    if len(words) <= max_words:
        return [words]

    segments: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []

    for idx, w in enumerate(words):
        current.append(w)
        if len(current) < target_words:
            continue

        next_gap = 0.0
        if idx + 1 < len(words):
            next_gap = float(words[idx + 1]["start"]) - float(w["end"])

        ends_sentence = str(w["text"]).endswith((".", "?", "!", "।"))
        if next_gap >= pause_threshold_sec or ends_sentence or len(current) >= max_words:
            segments.append(current)
            current = []

    if current:
        # Merge tiny trailing fragments (< 15 words) into the previous segment
        if segments and len(current) < 15:
            segments[-1].extend(current)
        else:
            segments.append(current)

    return segments


def apply_edit_ops(
    raw_words: list[dict[str, Any]],
    edit_ops: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], str]:
    """Deterministically apply sparse word_id edits while preserving exact timestamps."""
    op_map: dict[str, dict[str, Any]] = {}
    for op in edit_ops:
        op_map[op["word_id"]] = op

    cleaned_words: list[dict[str, Any]] = []
    for w in raw_words:
        op = op_map.get(w["id"])
        if op is None:
            cleaned_words.append(dict(w))
            continue

        action = op.get("action")
        if action == "drop":
            continue
        if action == "replace":
            new_text = str(op.get("new_text", "")).strip()
            if not new_text:
                continue
            updated = dict(w)
            updated["text"] = new_text
            updated["edited"] = True
            updated["edit_reason"] = op.get("reason", "stt_fix")
            cleaned_words.append(updated)
        else:
            cleaned_words.append(dict(w))

    return cleaned_words, " ".join(w["text"] for w in cleaned_words)


def _has_devanagari(text: str) -> bool:
    return bool(re.search(r"[\u0900-\u097F]", text))


def _format_words_for_prompt(raw_words: list[dict[str, Any]]) -> str:
    lines = []
    for w in raw_words:
        lines.append(
            f"{w['id']} | \"{w['text']}\" | t={w['start']:.2f}-{w['end']:.2f}s | conf={w.get('confidence', 1.0):.2f}"
        )
    return "\n".join(lines)


def director_node(state: SegmentState) -> dict[str, Any]:
    llm, model_name = get_fast_llm()
    raw_words = state["raw_words"]
    attempt = state["attempt"] + 1

    system_prompt = (
        "You are a Senior AI Video Caption & Script Director specializing in Hindi, Hinglish, and English creator videos.\n"
        "Your job is to clean raw Speech-to-Text (STT) output into accurate, punchy captions WITHOUT ever inventing content.\n"
        "STRICT RULES:\n"
        "1. Anchor every edit to an exact `word_id` from the input list.\n"
        "2. Return SPARSE `edit_ops`: ONLY include words you want to `replace` or `drop`. Leave accurate words out.\n"
        "3. Fix misheard phonetic errors, technical terms, and broken punctuation—especially on low-confidence words (conf < 0.80).\n"
        "4. Preserve the speaker's script/language naturally (do NOT translate Hindi to English or rewrite their style).\n"
        "5. ONLY `drop` pure verbal fillers (umm, uhh, stutter duplicates). Never drop meaningful words.\n"
        "6. Pick up to 15% of impactful keywords in `highlight_word_ids` for caption emphasis.\n"
        "7. Only emit `cut_ranges` for dead silence > 1.2s or obvious repeated stumbles. When in doubt, return an empty `cut_ranges` list."
    )

    retry_block = ""
    if attempt > 1:
        issues = "\n".join(f"- {i}" for i in state.get("verifier_issues", [])) or "- None"
        retry_block = (
            f"\n\n### RETRY ATTEMPT {attempt}/{state['max_attempts']}\n"
            f"Your previous edit failed review (score={state.get('judge_score', 0):.1f}/5.0).\n"
            f"Verifier issues to fix:\n{issues}\n"
            f"Judge feedback:\n{state.get('judge_feedback', '')}\n"
            "Fix every flagged issue strictly without hallucinating."
        )

    user_prompt = (
        f"Previous segment context (read-only): {state.get('prev_context') or '(start of video)'}\n\n"
        f"Word-level STT tokens:\n{_format_words_for_prompt(raw_words)}"
        f"{retry_block}"
    )

    parsed, usage = invoke_structured(
        llm,
        model_name,
        DirectorOutput,
        [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)],
    )

    edit_ops = [op.model_dump() for op in parsed.edit_ops]
    cut_ranges = [c.model_dump() for c in parsed.cut_ranges]
    _, proposed_text = apply_edit_ops(raw_words, edit_ops)

    return {
        "attempt": attempt,
        "edit_ops": edit_ops,
        "highlight_word_ids": list(parsed.highlight_word_ids),
        "cut_ranges": cut_ranges,
        "proposed_text": proposed_text,
        "input_tokens": state["input_tokens"] + usage["input_tokens"],
        "output_tokens": state["output_tokens"] + usage["output_tokens"],
        "token_cost_usd": round(state["token_cost_usd"] + usage["cost_usd"], 6),
    }


def verifier_node(state: SegmentState) -> dict[str, Any]:
    """Hybrid Verifier: Step A deterministic guardrails + Step B LLM faithfulness check."""
    raw_words = state["raw_words"]
    edit_ops = state["edit_ops"]
    word_by_id = {w["id"]: w for w in raw_words}
    issues: list[str] = []

    # --- Step A: Deterministic Python Checks ---
    dropped_non_filler = 0
    for op in edit_ops:
        wid = op.get("word_id")
        if wid not in word_by_id:
            issues.append(f"Invalid word_id '{wid}' does not exist in segment.")
            continue

        orig = word_by_id[wid]
        orig_text = str(orig["text"]).strip()
        orig_clean = re.sub(r"[^\w\u0900-\u097F]", "", orig_text).lower()

        if op["action"] == "drop":
            if orig_clean and orig_clean not in FILLER_WORDS:
                dropped_non_filler += 1
        elif op["action"] == "replace":
            new_text = str(op.get("new_text", "")).strip()
            if len(new_text.split()) > 3:
                issues.append(
                    f"Word {wid} ('{orig_text}') expanded to >3 words ('{new_text}'). Possible hallucination."
                )
            # Only enforce strict fuzzy similarity when both share script and STT had high confidence
            same_script = _has_devanagari(orig_text) == _has_devanagari(new_text)
            if same_script and float(orig.get("confidence", 1.0)) >= 0.92:
                sim = fuzz.ratio(orig_text.lower(), new_text.lower())
                if sim < 35:
                    issues.append(
                        f"High-confidence word {wid} ('{orig_text}', conf={orig['confidence']:.2f}) "
                        f"replaced with unrelated text '{new_text}' (similarity={sim:.0f}%)."
                    )

    if raw_words and (dropped_non_filler / len(raw_words)) > 0.25:
        issues.append(
            f"Dropped {dropped_non_filler}/{len(raw_words)} non-filler words (>25% deletion limit)."
        )

    # Validate highlight word IDs exist
    valid_highlights = [wid for wid in state["highlight_word_ids"] if wid in word_by_id]

    # Validate cut_ranges bounds
    seg_start = float(raw_words[0]["start"]) if raw_words else 0.0
    seg_end = float(raw_words[-1]["end"]) if raw_words else 0.0
    for c in state["cut_ranges"]:
        if c["end"] <= c["start"]:
            issues.append(f"Invalid cut_range {c['start']}-{c['end']}s (end <= start).")
        elif c["start"] < seg_start - 0.5 or c["end"] > seg_end + 0.5:
            issues.append(f"Cut range {c['start']}-{c['end']}s falls outside segment bounds.")

    # --- Step B: LLM Semantic Faithfulness Check ---
    raw_text = " ".join(w["text"] for w in raw_words)
    proposed_text = state["proposed_text"]

    llm, model_name = get_fast_llm()
    sys_msg = (
        "You are a strict Transcript Faithfulness Verifier. Compare RAW STT against EDITED TEXT.\n"
        "Allowed edits: fixing obvious STT mishearings (phonetically plausible), punctuation, capitalization, "
        "Hinglish spelling normalization, and removing fillers (um/uh).\n"
        "FORBIDDEN edits: inventing new facts, names, numbers, opinions, or changing the speaker's meaning.\n"
        "Set faithful=False and list exact issues if any forbidden edit occurred."
    )
    usr_msg = f"RAW STT:\n{raw_text}\n\nEDITED TEXT:\n{proposed_text}"

    parsed, usage = invoke_structured(
        llm,
        model_name,
        VerifierLLMOutput,
        [SystemMessage(content=sys_msg), HumanMessage(content=usr_msg)],
    )

    if not parsed.faithful:
        issues.extend(parsed.issues or ["LLM Verifier flagged semantic drift from raw audio."])

    return {
        "highlight_word_ids": valid_highlights,
        "verifier_passed": len(issues) == 0,
        "verifier_issues": issues,
        "input_tokens": state["input_tokens"] + usage["input_tokens"],
        "output_tokens": state["output_tokens"] + usage["output_tokens"],
        "token_cost_usd": round(state["token_cost_usd"] + usage["cost_usd"], 6),
    }


def judge_node(state: SegmentState) -> dict[str, Any]:
    """Stronger LLM-as-a-Judge scores the segment on a 4-axis rubric and persists SegmentReview."""
    llm, model_name = get_judge_llm()
    raw_text = " ".join(w["text"] for w in state["raw_words"])
    proposed_text = state["proposed_text"]

    sys_msg = (
        "You are a senior LLM Judge grading AI-cleaned video subtitles on a 1.0 to 5.0 scale.\n"
        "Grade strictly on:\n"
        "- faithfulness (no invented words/meaning)\n"
        "- hinglish_naturalness (natural Hindi/Hinglish/English flow)\n"
        "- caption_readability (clean punctuation & filler removal)\n"
        "- edit_sensibility (conservative edits, no clipped speech)\n"
        "If verifier_passed is False, cap overall_score at 3.0 and explain what must be fixed."
    )
    usr_msg = (
        f"RAW STT:\n{raw_text}\n\n"
        f"DIRECTOR EDITED TEXT:\n{proposed_text}\n\n"
        f"EDIT OPS COUNT: {len(state['edit_ops'])} | CUTS: {state['cut_ranges']}\n"
        f"VERIFIER PASSED: {state['verifier_passed']}\n"
        f"VERIFIER ISSUES: {state['verifier_issues']}"
    )

    parsed, usage = invoke_structured(
        llm,
        model_name,
        JudgeOutput,
        [SystemMessage(content=sys_msg), HumanMessage(content=usr_msg)],
    )

    score = round(float(parsed.overall_score), 2)
    if not state["verifier_passed"]:
        score = min(score, 3.0)

    passed = state["verifier_passed"] and score >= settings.agent_pass_score

    # Persist every attempt in PostgreSQL for the Agent Diff Inspector & Eval dashboard
    with SessionLocal() as db:
        db.add(
            SegmentReview(
                job_id=state["job_id"],
                segment_index=state["segment_index"],
                attempt_num=state["attempt"],
                raw_text=raw_text,
                director_text=proposed_text,
                edit_ops=state["edit_ops"],
                verifier_passed=state["verifier_passed"],
                verifier_issues=state["verifier_issues"],
                judge_score=score,
                judge_feedback=parsed.feedback,
                passed=passed,
            )
        )
        db.commit()

    # Update best-seen high-water mark (prefer verified attempts over unverified)
    is_better = (
        (state["verifier_passed"] and not state["best_verifier_passed"])
        or (state["verifier_passed"] == state["best_verifier_passed"] and score > state["best_score"])
    )

    updates: dict[str, Any] = {
        "judge_score": score,
        "judge_feedback": parsed.feedback,
        "input_tokens": state["input_tokens"] + usage["input_tokens"],
        "output_tokens": state["output_tokens"] + usage["output_tokens"],
        "token_cost_usd": round(state["token_cost_usd"] + usage["cost_usd"], 6),
    }

    if is_better:
        updates.update(
            {
                "best_score": score,
                "best_verifier_passed": state["verifier_passed"],
                "best_edit_ops": state["edit_ops"],
                "best_highlight_word_ids": state["highlight_word_ids"],
                "best_cut_ranges": state["cut_ranges"],
                "best_text": proposed_text,
            }
        )

    return updates


def fallback_node(state: SegmentState) -> dict[str, Any]:
    """Deterministic safety net when max retries exhaust without passing the pass threshold."""
    if state["best_verifier_passed"]:
        return {
            "edit_ops": state["best_edit_ops"],
            "highlight_word_ids": state["best_highlight_word_ids"],
            "cut_ranges": state["best_cut_ranges"],
            "proposed_text": state["best_text"],
            "needs_human_review": True,
        }

    # Never ship an unverified/hallucinated transcript: fall back cleanly to raw STT
    raw_text = " ".join(w["text"] for w in state["raw_words"])
    return {
        "edit_ops": [],
        "highlight_word_ids": [],
        "cut_ranges": [],
        "proposed_text": raw_text,
        "needs_human_review": True,
    }


def route_after_judge(state: SegmentState) -> Literal["director", "fallback", "__end__"]:
    if state["verifier_passed"] and state["judge_score"] >= settings.agent_pass_score:
        return END
    if state["attempt"] < state["max_attempts"]:
        return "director"
    return "fallback"


def build_segment_graph(checkpointer: Any):
    builder = StateGraph(SegmentState)
    builder.add_node("director", director_node)
    builder.add_node("verifier", verifier_node)
    builder.add_node("judge", judge_node)
    builder.add_node("fallback", fallback_node)

    builder.add_edge(START, "director")
    builder.add_edge("director", "verifier")
    builder.add_edge("verifier", "judge")
    builder.add_conditional_edges(
        "judge",
        route_after_judge,
        {
            "director": "director",
            "fallback": "fallback",
            END: END,
        },
    )
    builder.add_edge("fallback", END)

    return builder.compile(checkpointer=checkpointer)