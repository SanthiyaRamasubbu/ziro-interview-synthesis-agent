import json
import os
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from agent import run_candidate_synthesis
from rubric import get_weights_for_seniority
from sample_data import SAMPLE_SCENARIOS
from schemas import EvaluationInput, InterviewRoundInput, SeniorityLevel, SynthesisOutput

load_dotenv()

st.set_page_config(
    page_title="Ziro Calibrate • Technical Interview Synthesis Agent",
    page_icon="⚖️",
    layout="wide",
)

# Custom CSS for executive cards, badges, and clean spacing
st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #1E1B4B 0%, #0F172A 60%, #111827 100%);
        border: 1px solid #312E81;
        border-radius: 14px;
        padding: 1.4rem 1.8rem;
        margin-bottom: 1.2rem;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #F9FAFB;
        margin: 0;
    }
    .hero-sub {
        color: #CBD5E1;
        font-size: 0.95rem;
        margin-top: 0.35rem;
    }
    .decision-card {
        border-radius: 12px;
        padding: 1.1rem 1.4rem;
        border: 1px solid rgba(255,255,255,0.12);
        margin-bottom: 1rem;
    }
    .badge-pill {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.85rem;
        letter-spacing: 0.03em;
    }
    .quote-chip {
        background-color: #1F2937;
        border-left: 3px solid #6366F1;
        padding: 0.45rem 0.75rem;
        border-radius: 6px;
        font-size: 0.88rem;
        color: #E5E7EB;
        margin: 0.3rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Hero Header
st.markdown(
    """
    <div class="hero-box">
        <div class="hero-title">⚖️ Ziro Calibrate • Interview Rubric & Candidate Synthesis Agent</div>
        <div class="hero-sub">
            Transforms unstructured multi-panelist notes into an evidence-backed 5-pillar evaluation matrix,
            surfaces cross-panel contradictions & grading bias, and generates a calibrated hiring committee brief.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar Controls
with st.sidebar:
    st.markdown("### ⚙️ Agent Configuration")
    model_name = st.text_input(
    "LiteLLM Model",
    value=os.getenv("LLM_MODEL", "gemini/gemini-3.5-flash-lite"),
    help="Examples: gemini/gemini-3.5-flash-lite, gpt-4o-mini, claude-3-5-sonnet-latest",
)
    api_key_input = st.text_input(
        "API Key (optional if set in .env / Secrets)",
        type="password",
    )
    if api_key_input:
        lower_model = model_name.lower()
        if "claude" in lower_model or "anthropic" in lower_model:
            os.environ["ANTHROPIC_API_KEY"] = api_key_input
        elif "gemini" in lower_model:
            os.environ["GEMINI_API_KEY"] = api_key_input
        else:
            os.environ["OPENAI_API_KEY"] = api_key_input

    st.divider()
    st.markdown("### 🧪 Quick Test Scenarios")
    preset_choice = st.selectbox(
        "Select Sample Case",
        options=["Custom Input"] + list(SAMPLE_SCENARIOS.keys()),
        index=1,
    )
    st.caption(
        "Tip: Use **Safe Failure / Prompt-Injection Edge Case** to verify prompt-injection resistance "
        "and sparse-note handling."
    )

default_eval: EvaluationInput = (
    SAMPLE_SCENARIOS[preset_choice]
    if preset_choice in SAMPLE_SCENARIOS
    else EvaluationInput(
        candidate_name="Candidate",
        target_role="Forward Deployed Engineer (FDE)",
        seniority_level="Junior / FDE",
        custom_rubric_guidance="",
        rounds=[
            InterviewRoundInput(
                round_name="Round 1: Coding",
                panelist_name="Alex Rivera",
                focus_area="Coding",
                raw_notes="",
                rating_out_of_5=3.0,
            ),
            InterviewRoundInput(
                round_name="Round 2: System Design",
                panelist_name="Samira Patel",
                focus_area="System Design",
                raw_notes="",
                rating_out_of_5=3.0,
            ),
        ],
    )
)

# Candidate & Rubric Bar
with st.container(border=True):
    st.markdown("#### 1. Candidate & Role Rubric Setup")
    c1, c2, c3 = st.columns([2, 2, 1.4])
    with c1:
        candidate_name = st.text_input("Candidate Name", value=default_eval.candidate_name)
    with c2:
        target_role = st.text_input("Target Role", value=default_eval.target_role)
    with c3:
        seniority_options: list[SeniorityLevel] = ["Junior / FDE", "Mid", "Senior"]
        seniority_level: SeniorityLevel = st.selectbox(
            "Role Seniority Level",
            options=seniority_options,
            index=seniority_options.index(default_eval.seniority_level),
        )

    custom_rubric_guidance = st.text_area(
        "Target Competency Rubric / Role Focus Guidance",
        value=default_eval.custom_rubric_guidance,
        height=68,
    )

    weights = get_weights_for_seniority(seniority_level)
    w_cols = st.columns(5)
    for idx, (pillar_name, weight_val) in enumerate(weights.items()):
        w_cols[idx].metric(f"{pillar_name} Weight", f"{int(weight_val * 100)}%")

# Panel Rounds Input
st.markdown("#### 2. Interview Panel Feedback (2 to 4 Rounds)")
num_rounds = st.slider("Number of Panel Rounds", min_value=2, max_value=4, value=len(default_eval.rounds))

round_tabs = st.tabs([f"Round {i + 1}" for i in range(num_rounds)])
round_inputs: list[InterviewRoundInput] = []

for i, tab in enumerate(round_tabs):
    existing = default_eval.rounds[i] if i < len(default_eval.rounds) else None
    with tab:
        rc1, rc2, rc3, rc4 = st.columns([2, 2, 1.6, 1.2])
        with rc1:
            r_name = st.text_input(
                "Round Name",
                value=existing.round_name if existing else f"Round {i + 1}",
                key=f"r_name_{i}",
            )
        with rc2:
            p_name = st.text_input(
                "Panelist Name",
                value=existing.panelist_name if existing else f"Panelist {i + 1}",
                key=f"p_name_{i}",
            )
        with rc3:
            focus = st.text_input(
                "Focus Area",
                value=existing.focus_area if existing else "Coding / System Design",
                key=f"focus_{i}",
            )
        with rc4:
            rating_val = (
                existing.rating_out_of_5
                if (existing and existing.rating_out_of_5 is not None)
                else 3.0
            )
            rating = st.number_input(
                "Panelist Score (1–5)",
                min_value=1.0,
                max_value=5.0,
                step=0.1,
                value=float(rating_val),
                key=f"rating_{i}",
            )

        notes = st.text_area(
            "Unstructured Interviewer Notes",
            value=existing.raw_notes if existing else "",
            height=95,
            key=f"notes_{i}",
        )

        if r_name.strip() and p_name.strip() and notes.strip():
            round_inputs.append(
                InterviewRoundInput(
                    round_name=r_name.strip(),
                    panelist_name=p_name.strip(),
                    focus_area=focus.strip() or "General",
                    raw_notes=notes.strip(),
                    rating_out_of_5=float(rating),
                )
            )

run_btn = st.button("🚀 Synthesize Hiring Committee Dossier", type="primary", use_container_width=True)


def _render_radar_chart(result: SynthesisOutput) -> go.Figure:
    pillars = [item.pillar for item in result.standardized_matrix]
    scores = [item.score for item in result.standardized_matrix]
    # Close the polygon loop
    pillars_closed = pillars + [pillars[0]]
    scores_closed = scores + [scores[0]]
    bar_closed = [3.5] * len(pillars_closed)

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=scores_closed,
            theta=pillars_closed,
            fill="toself",
            name="Candidate Score",
            line=dict(color="#6366F1", width=2.5),
            fillcolor="rgba(99, 102, 241, 0.28)",
        )
    )
    fig.add_trace(
        go.Scatterpolar(
            r=bar_closed,
            theta=pillars_closed,
            name="Hiring Bar (3.5)",
            line=dict(color="#10B981", width=1.5, dash="dash"),
        )
    )
    fig.update_layout(
        polar=dict(
            bgcolor="#111827",
            radialaxis=dict(visible=True, range=[0, 5], gridcolor="#374151", tickfont=dict(color="#9CA3AF")),
            angularaxis=dict(gridcolor="#374151", tickfont=dict(color="#F3F4F6", size=12)),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5, font=dict(color="#E5E7EB")),
        margin=dict(l=40, r=40, t=30, b=40),
        height=340,
    )
    return fig


if run_btn:
    if len(round_inputs) < 2:
        st.error(
            "Safe validation check: Please provide round name, panelist name, and "
            "non-empty notes for at least 2 interview rounds."
        )
    else:
        eval_input = EvaluationInput(
            candidate_name=candidate_name.strip() or "Candidate",
            target_role=target_role.strip() or "Forward Deployed Engineer (FDE)",
            seniority_level=seniority_level,
            custom_rubric_guidance=custom_rubric_guidance.strip(),
            rounds=round_inputs,
        )

        with st.spinner("Calibrating panelist evidence, checking contradictions, and building dossier..."):
            result = run_candidate_synthesis(eval_input, model=model_name.strip() or None)

        if result.safety_warnings:
            for warn in result.safety_warnings:
                st.warning(f"🛡️ {warn}")

        # Decision Banner Styling
        badge_colors = {
            "Strong Hire": ("#064E3B", "#34D399"),
            "Lean Hire": ("#134E4A", "#2DD4BF"),
            "Lean Reject": ("#78350F", "#FBBF24"),
            "Strong Reject": ("#7F1D1D", "#F87171"),
        }
        bg_col, fg_col = badge_colors.get(result.recommendation, ("#1F2937", "#E5E7EB"))

        st.markdown(
            f"""
            <div class="decision-card" style="background-color: {bg_col}33; border-color: {fg_col}66;">
                <span class="badge-pill" style="background-color: {bg_col}; color: {fg_col};">
                    RECOMMENDATION: {result.recommendation.upper()}
                </span>
                <span style="margin-left: 1rem; font-size: 1.05rem; font-weight: 600; color: #F9FAFB;">
                    Reconciled Score: {result.reconciled_scorecard.weighted_overall_score:.2f} / 5.00
                </span>
                <span style="margin-left: 1rem; font-size: 0.92rem; color: #CBD5E1;">
                    • Contradictions Flagged: {len(result.contradictions)}
                    • Bias Alerts: {len(result.bias_alerts)}
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        out_tab1, out_tab2, out_tab3, out_tab4 = st.tabs(
            [
                "📋 Committee Brief & Radar",
                "📊 5-Pillar Evidence Matrix",
                "⚠️ Contradictions & Bias Audit",
                "✉️ Candidate Email & Export",
            ]
        )

        with out_tab1:
            left_col, right_col = st.columns([1.15, 1])
            with left_col:
                st.markdown("#### Hiring Committee Summary Brief")
                st.markdown(result.hiring_committee_brief)
                st.info(result.reconciled_scorecard.scorecard_summary)
            with right_col:
                st.markdown("#### Competency Profile vs. Hiring Bar")
                st.plotly_chart(_render_radar_chart(result), use_container_width=True)

        with out_tab2:
            st.markdown("#### Standardized 5-Pillar Assessment Matrix")
            for item in result.standardized_matrix:
                with st.container(border=True):
                    p1, p2, p3 = st.columns([2.2, 1, 1])
                    p1.markdown(f"**{item.pillar}**")
                    p2.markdown(f"Score: **`{item.score:.1f} / 5.0`**")
                    p3.markdown(f"Confidence: **`{item.confidence}`**")
                    st.write(item.rationale)
                    if item.evidence_quotes:
                        for q in item.evidence_quotes:
                            st.markdown(f'<div class="quote-chip">“{q}”</div>', unsafe_allow_html=True)

        with out_tab3:
            st.markdown("#### Cross-Panel Contradictions & Unsupported Claims")
            if not result.contradictions:
                st.success("No major contradictions across panelists were detected.")
            else:
                for c in result.contradictions:
                    flag_txt = " 🚨 Unsupported Opinion Flagged" if c.unsupported_claim_flag else ""
                    with st.container(border=True):
                        st.markdown(f"**{c.topic}** (`{', '.join(c.involved_panelists)}`){flag_txt}")
                        st.write(c.conflict_summary)

            st.divider()
            st.markdown("#### Historical Interviewer Scoring Bias Audit")
            if not result.bias_alerts:
                st.success("All panelist ratings align within normal historical calibration bounds.")
            else:
                for b in result.bias_alerts:
                    st.warning(b.bias_note)

        with out_tab4:
            st.markdown("#### Constructive Candidate Feedback Email (Extra Credit)")
            if result.constructive_rejection_email:
                st.text_area(
                    "Tailored Rejection Email Draft",
                    value=result.constructive_rejection_email,
                    height=200,
                )
            else:
                st.info(
                    "Rejection email is omitted because the candidate received a hire recommendation "
                    f"({result.recommendation}). Test the 'Clear Reject' preset to preview this feature."
                )

            st.divider()
            st.download_button(
                label="⬇️ Download Structured Dossier (JSON)",
                data=json.dumps(result.model_dump(), indent=2),
                file_name=f"{eval_input.candidate_name.lower().replace(' ', '_')}_synthesis_dossier.json",
                mime="application/json",
                use_container_width=True,
            )