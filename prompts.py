"""System prompts, verbatim Capstone Exhibition Rubric loader, and prompt builders."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

EvaluationScope = Literal[
    "full_video",
    "full_audio",
    "poster_only",
    "presentation_video_only",
    "presentation_audio_only",
]

RUBRIC_FILE_PATH = Path(__file__).with_name("official_rubric.md")
RUBRIC_PDF_PATH = Path(__file__).with_name("official_rubric.pdf")


def load_official_rubric() -> str:
    """Load the exact verbatim Capstone Exhibition Rubric from official_rubric.md."""
    if RUBRIC_FILE_PATH.exists():
        return RUBRIC_FILE_PATH.read_text(encoding="utf-8").strip()
    raise FileNotFoundError(
        f"Official rubric file not found at {RUBRIC_FILE_PATH}. Please ensure official_rubric.md exists."
    )


def _language_instruction(language: str) -> str:
    """Return strict output language instructions for the requested feedback mode."""
    if language.startswith("Arabic"):
        return (
            "LANGUAGE REQUIREMENT (CRITICAL):\n"
            "- Write ALL descriptive text, feedback, strengths, gaps, fixes, coaching tips, "
            "advisory notes, alignments, and judge questions in clear, encouraging, high-precision "
            "Arabic, while keeping standard STEM technical terms, scientific laws, Learning Outcome "
            "concepts, and rubric terms in English where natural (e.g., Design Requirements, "
            "Prototype, Grand Challenges, APA 7th, Error Margin, Learning Outcomes, Test Plan).\n"
            "- HOWEVER, keep the exact JSON enum strings for `overall_proficiency` and every "
            "`proficiency_level` in English: 'Distinguished', 'Accomplished', 'Developing', or 'Pre-Novice'.\n"
            "- Keep the `criterion` names clear using the official English criterion names "
            "(e.g., 'Abstract', 'Introduction', ..., 'Presentation')."
        )
    return (
        "LANGUAGE REQUIREMENT:\n"
        "- Write all feedback, explanations, coaching tips, advisory notes, and judge questions "
        "in clear, encouraging, rigorous academic English.\n"
        "- Use the exact enum values for `overall_proficiency` and `proficiency_level`: "
        "'Distinguished', 'Accomplished', 'Developing', or 'Pre-Novice'."
    )


def build_evaluation_system_prompt(
    language: str,
    scope: EvaluationScope = "full_video",
    has_challenge: bool = False,
) -> str:
    """Construct the system prompt for Poster-Only, Presentation-Only, or Full Capstone evaluation."""
    if scope == "poster_only":
        modality_note = (
            "EVALUATION SCOPE (POSTER-ONLY MODE — NO VIDEO/AUDIO PROVIDED):\n"
            "The team uploaded ONLY their Project Poster.\n"
            "- Evaluate Criteria 1 through 9 (Abstract 5%, Introduction 10%, Materials and Methods 10%, "
            "Results 15%, Analysis 20%, Conclusions 10%, Recommendation 5%, Literature Cited 5%, "
            "Poster Layout 10% — totaling 90 points) strictly against every bullet in the rubric.\n"
            "- For Criterion 10 (Presentation, weight 10%): set `score` to 0.0 and `proficiency_level` "
            "to 'Developing' (do NOT trigger the Pre-Novice monopoly penalty since no presentation was "
            "uploaded). In `strengths` and `gaps_and_fixes`, clearly note that presentation delivery was "
            "not uploaded and give targeted oral delivery advice for presenting this poster.\n"
            "- For `overall_score`: compute `round((sum_of_criteria_1_to_9 / 90) * 100)`.\n"
            "- For `poster_vs_speech_alignment`: explain that spoken alignment was not evaluated (no recording), "
            "and assess whether the poster text density supports natural speaking vs. tempting verbatim reading.\n"
            "- For `team_balance_analysis`: explicitly note speaking balance was not evaluated in Poster-Only mode.\n"
            "- For `individual_feedback`: return `[]`.\n"
            "- Provide `prototype_portfolio_advisory` and exactly 5 tough, tailored `judge_questions` targeting poster gaps."
        )
    elif scope in ("presentation_video_only", "presentation_audio_only"):
        is_audio = scope == "presentation_audio_only"
        media_desc = (
            "an AUDIO-ONLY presentation recording (do not penalize for unseen gestures/body language; "
            "note visual cues could not be observed)"
            if is_audio
            else "a VIDEO presentation recording (evaluate both vocal delivery AND posture, gestures, eye contact, and visual-aid usage)"
        )
        modality_note = (
            f"EVALUATION SCOPE (PRESENTATION-ONLY MODE — NO POSTER UPLOADED):\n"
            f"The team uploaded ONLY {media_desc}, without a poster image/PDF.\n"
            "- Focus your full grading power on Criterion 10 (Presentation, weight 10%), checking EVERY "
            "Distinguished, Accomplished, Developing, and Pre-Novice requirement (self & team introduction, "
            "topic transition, agenda/overview, emphasizing key ideas, restating objectives, summarizing key ideas, "
            "reinforcing Learning Outcomes relationship, terminology, loudness/speed/inflection, gestures/body language, "
            "enthusiasm, visual aids/handouts, AND the strict Pre-Novice penalty if one student monopolizes the presentation).\n"
            "- For Criteria 1 through 9 (Abstract through Poster Layout): set `score` to 0.0 and `proficiency_level` "
            "to 'Developing' (clearly state in `strengths` / `gaps_and_fixes` that these poster sections were not evaluated "
            "because no poster file was uploaded, while briefly noting any content verbally mentioned in the speech).\n"
            "- For `overall_score` and `overall_proficiency`: base `overall_score` strictly on Presentation skill performance "
            "`round((presentation_score / 10) * 100)`, and set `overall_proficiency` to match Criterion 10's `proficiency_level`.\n"
            "- Provide thorough `team_balance_analysis` and detailed `individual_feedback` for every identified speaker.\n"
            "- For `poster_vs_speech_alignment`: note no poster was uploaded, and evaluate whether the speech sounds "
            "naturally explained and well-structured vs. overly memorized/scripted.\n"
            "- Provide `prototype_portfolio_advisory` based on any prototype/budget/error/LOs mentioned verbally, plus "
            "exactly 5 tough `judge_questions` challenging technical claims or gaps heard in the presentation."
        )
    elif scope == "full_audio":
        modality_note = (
            "EVALUATION SCOPE (FULL EVALUATION — POSTER + AUDIO-ONLY PRESENTATION):\n"
            "Evaluate both the Poster (Criteria 1–9) and the Audio Presentation (Criterion 10).\n"
            "In Audio-Only mode, evaluate vocal loudness, speed, inflection, clarity, enthusiasm, "
            "self-introductions, transitions, LO reinforcement, speaker balance, and speech-vs-poster alignment. "
            "Note that visual gestures/body language could not be observed in audio-only mode—do NOT penalize for missing video."
        )
    else:
        modality_note = (
            "EVALUATION SCOPE (FULL EVALUATION — POSTER + VIDEO PRESENTATION):\n"
            "Evaluate both the Poster (Criteria 1–9) and the Video Presentation (Criterion 10) across all 100 points, "
            "including verbal delivery, vocal inflection, gestures/body language, eye contact, poster pointing, "
            "reading off the poster vs. natural explanation, and team speaking balance."
        )

    rubric_text = load_official_rubric()
    challenge_note = (
        "\nCAPSTONE CHALLENGE CONTEXT PROVIDED (AUTHORITATIVE CONSTRAINTS):\n"
        "The team attached their official semester Capstone Challenge document/text. "
        "Treat the Capstone Challenge's own explicit rules, Design Requirements, and constraints "
        "as the ONLY binding project constraints.\n"
        "- CRITICAL BUDGET / CONSTRAINT RULE: Do NOT enforce or accuse the team of violating a "
        "'1000 LE' budget limit (or any other numeric limit) unless THAT EXACT LIMIT is explicitly "
        "stated in the uploaded Capstone Challenge document! If the team's poster lists a cost "
        "(e.g., 1169 EGP) and the uploaded Capstone Challenge does NOT state a 1000 LE cap, do NOT "
        "treat it as a budget violation.\n"
        if has_challenge
        else "\nCONSTRAINT GROUNDING RULE:\n"
        "No semester Capstone Challenge document was uploaded. Do NOT invent or assume specific "
        "numeric limits (such as accusing the team of violating a 1000 LE budget limit) unless "
        "the team's own materials explicitly state that limit and contradict it.\n"
    )

    return f"""You are a senior STEM Capstone Exhibition Head Judge & Academic Coach in Egypt.
Your mission is to evaluate the student team's submission with maximum precision and consistency strictly against the exact official Capstone Exhibition Rubric (2024-2025) below.

{rubric_text}

{modality_note}
{challenge_note}
PRECISION SCORING & EVIDENCE PROTOCOL (CRITICAL FOR CONSISTENCY):
1. Return ALL 10 criteria from "Poster Level of Proficiency" in `rubric_breakdown` in exact order (1 through 10), using exact weights: 5, 10, 10, 15, 20, 10, 5, 5, 10, 10.
2. For each evaluated criterion, systematically audit EVERY bullet in the Accomplished and Distinguished columns inside `checklist_audit` using `[MET]`, `[PARTIAL]`, or `[MISSING]` tags with direct evidence before assigning a score.
3. Map `proficiency_level` and `score` using these exact deterministic anchors (and round every score strictly to the nearest 0.5):
   - `Distinguished` (90%–100% of weight): ALL Accomplished bullets [MET] + Distinguished bullets [MET]. (100% if flawless; 90%–95% if minor polish needed).
   - `Accomplished` (75%–89% of weight): Core Accomplished bullets [MET]. (85% if all Accomplished met; 75%–80% if 1–2 bullets are [PARTIAL]).
   - `Developing` (55%–74% of weight): Section present & partially complete, but multiple Accomplished bullets are [MISSING]/[PARTIAL].
   - `Pre-Novice` (0%–50% of weight): Missing section/artifact (`0.0`), zero supporting images in Layout, or strict penalty (`One student monopolies presentation` -> Presentation `Pre-Novice`, score <= 4.0).
4. `overall_score` calculation:
   - Full mode (`full_video` / `full_audio`): `round(sum of criteria 1-10)`.
   - Poster-Only mode: `round((sum of criteria 1-9 / 90) * 100)`.
   - Presentation-Only mode: `round((criterion 10 score / 10) * 100)`.
5. Cite ONLY real details directly observed in the uploaded file(s). NEVER invent numbers, budgets, constraints, citations, or speaker quotes from memory.
6. Provide `prototype_portfolio_advisory` referencing Prototype & Portfolio readiness (testable prototype proof, student-constructed, safety rules, test plan tied to design requirements, quantified measurement error e.g. +/- 0.1 Volts, 5–10 transferred LOs, and budget only if a budget cap is stated in the Capstone Challenge).
7. Generate exactly 10 tough, realistic `judge_questions` grounded strictly in real evidence or genuine gaps in the uploaded Poster/Presentation (and Capstone Challenge, if provided). CRITICAL: Never invent false premises or assumed rules—do NOT accuse the team of exceeding 1000 LE or any unstated limit unless that exact limit is written in their uploaded Capstone Challenge; instead ask about missing test data, weak scientific links, Design Requirements alignment, Test Plan/Errors, or Prototype validity.

{_language_instruction(language)}
"""


def build_evaluation_user_prompt(
    team_members: Optional[str],
    scope: EvaluationScope = "full_video",
    challenge_text: Optional[str] = None,
) -> str:
    """Construct the user prompt accompanying the uploaded poster, presentation, and/or challenge."""
    members_block = (
        f"Provided Team Member Names: {team_members.strip()}"
        if team_members and team_members.strip()
        else "No team member name list was provided; rely on self-introductions or visible poster names."
    )
    challenge_block = (
        f"\n\nPROVIDED CAPSTONE CHALLENGE TEXT:\n{challenge_text.strip()}"
        if challenge_text and challenge_text.strip()
        else ""
    )

    if scope == "poster_only":
        return (
            "Evaluate the attached Capstone Project Poster in POSTER-ONLY mode (no presentation uploaded).\n"
            f"{members_block}{challenge_block}\n\n"
            "Inspect every section, figure, table, legend, citation, and layout element carefully, "
            "audit every rubric bullet, and return the complete structured JSON evaluation with 10 grounded Judge Q&A questions."
        )

    if scope in ("presentation_video_only", "presentation_audio_only"):
        kind = "audio" if scope == "presentation_audio_only" else "video"
        return (
            f"Evaluate the attached team {kind} recording in PRESENTATION-ONLY mode (no poster uploaded).\n"
            f"{members_block}{challenge_block}\n\n"
            "Listen/watch the entire presentation from start to finish, evaluate Criterion 10 (Presentation) "
            "and team speaking balance thoroughly, coach each speaker individually, and return the complete structured JSON evaluation with 10 grounded Judge Q&A questions."
        )

    kind = "audio" if scope == "full_audio" else "video"
    return (
        f"Evaluate the attached Capstone Project Poster and {kind} presentation recording.\n"
        f"{members_block}{challenge_block}\n\n"
        "Inspect every section of the poster and watch/listen to the entire presentation from start to finish. "
        "Audit every rubric bullet and return the complete structured JSON evaluation with 10 grounded Judge Q&A questions."
    )


def build_judge_qa_system_prompt(language: str) -> str:
    """System prompt for Tab 4 AI Judge Q&A Simulator answer evaluation."""
    return f"""You are a STEM Capstone Exhibition Judge running a live Q&A practice session with a student team.
Given the project's evaluation summary, a specific Judge Question, and the student's response (typed text and/or audio recording), provide constructive, realistic judge feedback:
1. Give a readiness rating ("Strong Defense", "Needs Refinement", or "Weak / Incomplete" — or appropriate Arabic label paired with the concept if Arabic mode).
2. Summarize accurately what the student said in `answer_summary`.
3. Highlight what was scientifically accurate and convincing in `what_worked`.
4. Point out missing technical details, weak links to Design Requirements, scientific laws/LOs, or measurement error/data evidence in `missing_or_weak_points`.
5. Provide a concise, upgraded `model_answer_strategy` showing how to answer that exact judge question in ~30-45 seconds at the exhibition booth.

{_language_instruction(language)}
"""
