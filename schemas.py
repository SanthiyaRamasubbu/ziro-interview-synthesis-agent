from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator


PillarName = Literal[
    "Code Quality",
    "Problem Solving",
    "Communication",
    "Ownership",
    "Scalability",
]

RecommendationLabel = Literal[
    "Strong Hire",
    "Lean Hire",
    "Lean Reject",
    "Strong Reject",
]

SeniorityLevel = Literal["Junior / FDE", "Mid", "Senior"]


class InterviewRoundInput(BaseModel):
    round_name: str = Field(..., min_length=1)
    panelist_name: str = Field(..., min_length=1)
    focus_area: str = Field(..., min_length=1)  # e.g., Coding, System Design, Cultural Fit
    raw_notes: str = Field(..., min_length=1)
    rating_out_of_5: Optional[float] = Field(default=None, ge=1.0, le=5.0)


class EvaluationInput(BaseModel):
    candidate_name: str = Field(default="Candidate")
    target_role: str = Field(default="Forward Deployed Engineer (FDE)")
    seniority_level: SeniorityLevel = Field(default="Junior / FDE")
    custom_rubric_guidance: str = Field(default="")
    rounds: list[InterviewRoundInput] = Field(..., min_length=2, max_length=4)

    @field_validator("rounds")
    @classmethod
    def validate_round_count(cls, v: list[InterviewRoundInput]) -> list[InterviewRoundInput]:
        if not (2 <= len(v) <= 4):
            raise ValueError("Provide between 2 and 4 interview panel rounds.")
        return v


class PillarScore(BaseModel):
    pillar: PillarName
    score: float = Field(..., ge=1.0, le=5.0)
    confidence: Literal["High", "Medium", "Low"] = "Medium"
    evidence_quotes: list[str] = Field(default_factory=list)
    rationale: str = Field(..., min_length=1)


class ContradictionItem(BaseModel):
    topic: str
    involved_panelists: list[str]
    conflict_summary: str
    unsupported_claim_flag: bool = False


class ReconciledScorecard(BaseModel):
    weighted_overall_score: float = Field(..., ge=1.0, le=5.0)
    pillar_weights_used: dict[str, float]
    scorecard_summary: str


class BiasAlert(BaseModel):
    panelist_name: str
    historical_avg_score: Optional[float] = None
    current_score: Optional[float] = None
    bias_note: str


class SynthesisOutput(BaseModel):
    standardized_matrix: list[PillarScore]
    reconciled_scorecard: ReconciledScorecard
    contradictions: list[ContradictionItem] = Field(default_factory=list)
    recommendation: RecommendationLabel
    hiring_committee_brief: str
    bias_alerts: list[BiasAlert] = Field(default_factory=list)
    constructive_rejection_email: Optional[str] = None
    safety_warnings: list[str] = Field(default_factory=list)