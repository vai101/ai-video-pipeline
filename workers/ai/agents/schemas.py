from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class EditOp(BaseModel):
    word_id: str = Field(description="Exact word_id from the input list, e.g. w_00005")
    action: Literal["replace", "drop"] = Field(
        description="'replace' to fix misheard text/script/punctuation, 'drop' only for pure verbal fillers like umm/uhh"
    )
    new_text: str = Field(
        default="",
        description="Corrected word text when action='replace'; empty string when action='drop'",
    )
    reason: Literal["stt_fix", "hinglish_norm", "filler_removal", "punctuation"] = Field(
        description="Short reason category for the edit"
    )


class CutRange(BaseModel):
    start: float = Field(description="Start timestamp in seconds to cut out")
    end: float = Field(description="End timestamp in seconds to cut out")
    reason: str = Field(description="Why this interval should be removed (e.g., long silence, false start)")


class DirectorOutput(BaseModel):
    edit_ops: list[EditOp] = Field(
        default_factory=list,
        description="ONLY words that need replacing or dropping. Omit words that stay unchanged.",
    )
    highlight_word_ids: list[str] = Field(
        default_factory=list,
        description="Up to 15% of impactful keyword word_ids to visually highlight in captions",
    )
    cut_ranges: list[CutRange] = Field(
        default_factory=list,
        description="Optional dead-air (>1.2s silence) or repeated-stumble ranges to cut. Leave empty if speech flows cleanly.",
    )
    notes: str = Field(default="", description="Brief editorial rationale")


class VerifierLLMOutput(BaseModel):
    faithful: bool = Field(
        description="True ONLY if the edited transcript preserves the exact meaning of the raw STT without inventing facts, names, or numbers"
    )
    issues: list[str] = Field(
        default_factory=list,
        description="Specific hallucinations, invented words, or meaning distortions found. Empty if faithful=True.",
    )


class JudgeOutput(BaseModel):
    faithfulness: float = Field(ge=1.0, le=5.0, description="1-5: Zero hallucinated words or altered meaning")
    hinglish_naturalness: float = Field(ge=1.0, le=5.0, description="1-5: Natural Hindi/Hinglish/English phrasing and spelling")
    caption_readability: float = Field(ge=1.0, le=5.0, description="1-5: Clean punctuation, filler cleanup, good highlight choices")
    edit_sensibility: float = Field(ge=1.0, le=5.0, description="1-5: Edits and cuts are conservative and never clip real speech")
    overall_score: float = Field(ge=1.0, le=5.0, description="Weighted overall quality score (1.0 to 5.0)")
    feedback: str = Field(description="Concrete, actionable instructions for the Director if overall_score < 4.0")