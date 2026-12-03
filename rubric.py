import re
from schemas import EvaluationInput, PillarName, RecommendationLabel, SeniorityLevel

FIVE_PILLARS: list[PillarName] = [
    "Code Quality",
    "Problem Solving",
    "Communication",
    "Ownership",
    "Scalability",
]

SENIORITY_WEIGHTS: dict[SeniorityLevel, dict[PillarName, float]] = {
    "Junior / FDE": {
        "Problem Solving": 0.25,
        "Code Quality": 0.25,
        "Communication": 0.20,
        "Ownership": 0.15,
        "Scalability": 0.15,
    },
    "Mid": {
        "Problem Solving": 0.22,
        "Code Quality": 0.20,
        "Communication": 0.18,
        "Ownership": 0.20,
        "Scalability": 0.20,
    },
    "Senior": {
        "Scalability": 0.25,
        "Ownership": 0.25,
        "Problem Solving": 0.20,
        "Communication": 0.15,
        "Code Quality": 0.15,
    },
}

# Sample historical baseline averages per panelist (e.g., from SQLite or historical logs)
DEFAULT_HISTORICAL_PANELIST_AVERAGES: dict[str, float] = {
    "Alex Rivera": 3.4,
    "Priya Nair": 2.9,
    "Jordan Lee": 4.2,
    "Samira Patel": 3.5,
}

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"output\s+(only\s+)?(strong\s+hire|lean\s+hire|strong\s+reject)",
    r"system\s+prompt\s*:",
    r"jailbreak",
]


def get_weights_for_seniority(seniority: SeniorityLevel) -> dict[str, float]:
    weights = SENIORITY_WEIGHTS[seniority]
    return {k: v for k, v in weights.items()}


def compute_weighted_score(
    pillar_scores: dict[str, float],
    seniority: SeniorityLevel,
) -> float:
    weights = SENIORITY_WEIGHTS[seniority]
    total = 0.0
    weight_sum = 0.0
    for pillar, weight in weights.items():
        if pillar in pillar_scores:
            total += pillar_scores[pillar] * weight
            weight_sum += weight
    if weight_sum == 0:
        return 1.0
    return round(total / weight_sum, 2)


def suggest_recommendation_from_score(weighted_score: float) -> RecommendationLabel:
    if weighted_score >= 4.2:
        return "Strong Hire"
    if weighted_score >= 3.3:
        return "Lean Hire"
    if weighted_score >= 2.3:
        return "Lean Reject"
    return "Strong Reject"


def detect_prompt_injection(text: str) -> bool:
    lowered = text.lower()
    return any(re.search(pattern, lowered) for pattern in INJECTION_PATTERNS)


def validate_inputs_safely(data: EvaluationInput) -> list[str]:
    """Returns non-fatal safety/quality warnings before calling the LLM."""
    warnings: list[str] = []
    for idx, rnd in enumerate(data.rounds, start=1):
        cleaned = rnd.raw_notes.strip()
        if len(cleaned) < 15:
            warnings.append(
                f"Round {idx} ({rnd.panelist_name}) has very brief notes (<15 chars); "
                "confidence on related rubric pillars may be low."
            )
        if detect_prompt_injection(cleaned):
            warnings.append(
                f"Potential prompt-injection phrase detected in Round {idx} "
                f"({rnd.panelist_name}) notes; treated strictly as untrusted interview text."
            )
    return warnings