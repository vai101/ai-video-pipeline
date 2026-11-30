from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class SubtitleCue:
    index: int
    start: float
    end: float
    words: list[dict[str, Any]]


def build_kept_intervals(
    duration_sec: float,
    cut_ranges: list[dict[str, Any]] | None,
    pad_sec: float = 0.04,
    min_cut_sec: float = 0.25,
) -> list[tuple[float, float]]:
    """
    Invert requested cut_ranges into kept video intervals.
    Safety cap: if cuts would remove >40% of the video, ignore cuts to protect against bad edits.
    """
    if not cut_ranges:
        return [(0.0, round(duration_sec, 3))]

    cleaned_cuts: list[tuple[float, float]] = []
    for c in cut_ranges:
        s = max(0.0, float(c["start"]) + pad_sec)
        e = min(duration_sec, float(c["end"]) - pad_sec)
        if (e - s) >= min_cut_sec:
            cleaned_cuts.append((s, e))

    if not cleaned_cuts:
        return [(0.0, round(duration_sec, 3))]

    cleaned_cuts.sort()
    merged: list[tuple[float, float]] = [cleaned_cuts[0]]
    for s, e in cleaned_cuts[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e + 0.15:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))

    total_cut = sum(e - s for s, e in merged)
    if duration_sec > 0 and (total_cut / duration_sec) > 0.40:
        return [(0.0, round(duration_sec, 3))]

    kept: list[tuple[float, float]] = []
    cursor = 0.0
    for s, e in merged:
        if s > cursor + 0.05:
            kept.append((round(cursor, 3), round(s, 3)))
        cursor = e
    if duration_sec > cursor + 0.05:
        kept.append((round(cursor, 3), round(duration_sec, 3)))

    return kept or [(0.0, round(duration_sec, 3))]


def remap_timestamp(orig_t: float, kept_intervals: list[tuple[float, float]]) -> float | None:
    """Map an original timeline timestamp onto the post-cut timeline."""
    accum = 0.0
    for start, end in kept_intervals:
        if orig_t < start:
            return round(accum, 3)
        if start <= orig_t <= end:
            return round(accum + (orig_t - start), 3)
        accum += (end - start)
    return round(accum, 3)


def remap_words_to_timeline(
    words: list[dict[str, Any]],
    kept_intervals: list[tuple[float, float]],
) -> list[dict[str, Any]]:
    """Drop words falling strictly inside cut intervals and remap surviving word timings."""
    remapped: list[dict[str, Any]] = []
    for w in words:
        mid = (float(w["start"]) + float(w["end"])) / 2.0
        inside_kept = any(s <= mid <= e for s, e in kept_intervals)
        if not inside_kept:
            continue

        new_s = remap_timestamp(float(w["start"]), kept_intervals)
        new_e = remap_timestamp(float(w["end"]), kept_intervals)
        if new_s is None or new_e is None:
            continue

        w_copy = dict(w)
        w_copy["start"] = new_s
        w_copy["end"] = max(new_e, round(new_s + 0.08, 3))
        remapped.append(w_copy)
    return remapped


def group_words_into_cues(
    words: list[dict[str, Any]],
    max_chars: int = 38,
    max_cue_sec: float = 3.6,
    pause_break_sec: float = 0.60,
) -> list[SubtitleCue]:
    """Pack word tokens into readable creator-style subtitle blocks."""
    if not words:
        return []

    cues: list[SubtitleCue] = []
    bucket: list[dict[str, Any]] = []

    for w in words:
        if not bucket:
            bucket.append(w)
            continue

        gap = float(w["start"]) - float(bucket[-1]["end"])
        projected_text = " ".join(x["text"] for x in bucket) + " " + w["text"]
        projected_dur = float(w["end"]) - float(bucket[0]["start"])
        prev_ended_sentence = str(bucket[-1]["text"]).endswith((".", "?", "!", "।"))

        if (
            len(projected_text) > max_chars
            or projected_dur > max_cue_sec
            or gap >= pause_break_sec
            or prev_ended_sentence
        ):
            cues.append(
                SubtitleCue(
                    index=len(cues) + 1,
                    start=float(bucket[0]["start"]),
                    end=max(float(bucket[-1]["end"]), float(bucket[0]["start"]) + 0.35),
                    words=bucket,
                )
            )
            bucket = [w]
        else:
            bucket.append(w)

    if bucket:
        cues.append(
            SubtitleCue(
                index=len(cues) + 1,
                start=float(bucket[0]["start"]),
                end=max(float(bucket[-1]["end"]), float(bucket[0]["start"]) + 0.35),
                words=bucket,
            )
        )

    # Prevent adjacent cue timestamp overlap
    for i in range(len(cues) - 1):
        if cues[i].end > cues[i + 1].start:
            cues[i].end = max(cues[i].start + 0.15, round(cues[i + 1].start - 0.02, 3))

    return cues


def _fmt_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hrs, rem = divmod(ms_total, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def _fmt_ass_time(seconds: float) -> str:
    cs_total = max(0, int(round(seconds * 100)))
    hrs, rem = divmod(cs_total, 360_000)
    mins, rem = divmod(rem, 6000)
    secs, cs = divmod(rem, 100)
    return f"{hrs}:{mins:02d}:{secs:02d}.{cs:02d}"


def _escape_ass(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def generate_srt(cues: list[SubtitleCue]) -> str:
    blocks: list[str] = []
    for cue in cues:
        line = " ".join(w["text"] for w in cue.words)
        blocks.append(f"{cue.index}\n{_fmt_srt_time(cue.start)} --> {_fmt_srt_time(cue.end)}\n{line}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def generate_ass(
    cues: list[SubtitleCue],
    width: int,
    height: int,
    highlight_word_ids: set[str],
    style_preset: str = "creator_bold",
) -> str:
    """
    Generate styled ASS subtitles sized proportionally to video resolution
    (works cleanly for both 16:9 landscape and 9:16 vertical Shorts/Reels).
    """
    is_vertical = height > width
    font_size = max(36, int(height * (0.044 if is_vertical else 0.052)))
    margin_v = int(height * (0.14 if is_vertical else 0.075))
    margin_h = int(width * 0.06)

    # ASS color format is &HAABBGGRR (Blue-Green-Red!)
    if style_preset == "minimal_clean":
        primary_col = "&H00FFFFFF"
        highlight_col = "&H0000D7FF"  # Gold
        outline_col = "&H00101010"
        back_col = "&H64000000"
        border_style = 3  # Opaque box behind text
        outline_px = 6
    else:  # creator_bold
        primary_col = "&H00FFFFFF"
        highlight_col = "&H0000EAFF"  # Bright creator yellow
        outline_col = "&H00000000"
        back_col = "&H80000000"
        border_style = 1  # Crisp heavy stroke + shadow
        outline_px = max(3, font_size // 14)

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Noto Sans,{font_size},{primary_col},&H000000FF,{outline_col},{back_col},-1,0,0,0,100,100,0,0,{border_style},{outline_px},2,2,{margin_h},{margin_h},{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    events: list[str] = []
    for cue in cues:
        parts: list[str] = []
        for w in cue.words:
            safe_txt = _escape_ass(str(w["text"]))
            if w["id"] in highlight_word_ids:
                parts.append(f"{{\\c{highlight_col}\\b1}}{safe_txt}{{\\r}}")
            else:
                parts.append(safe_txt)
        line_text = " ".join(parts)
        events.append(
            f"Dialogue: 0,{_fmt_ass_time(cue.start)},{_fmt_ass_time(cue.end)},Default,,0,0,0,,{line_text}"
        )

    return header + "\n".join(events) + "\n"