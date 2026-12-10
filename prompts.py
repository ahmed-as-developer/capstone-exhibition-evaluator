"""System prompts, official Capstone Exhibition Rubric (2024-2025), and prompt builders."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

PresentationMode = Literal["video", "audio", "poster_only"]

RUBRIC_FILE_PATH = Path(__file__).with_name("official_rubric.md")


def load_official_rubric() -> str:
    """Load the official Capstone Exhibition Rubric directly from official_rubric.md."""
    if RUBRIC_FILE_PATH.exists():
        return RUBRIC_FILE_PATH.read_text(encoding="utf-8").strip()
    raise FileNotFoundError(
        f"Official rubric file not found at {RUBRIC_FILE_PATH}. Please ensure official_rubric.md exists."
    )


OFFICIAL_RUBRIC_TEXT = load_official_rubric()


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
    presentation_mode: PresentationMode = "video",
) -> str:
    """Construct the system prompt for Capstone poster (+ optional presentation) evaluation."""
    if presentation_mode == "poster_only":
        modality_note = (
            "EVALUATION MODE NOTE (POSTER-ONLY MODE — NO VIDEO/AUDIO PROVIDED):\n"
            "The team uploaded ONLY their Project Poster (no presentation video or audio).\n"
            "- Evaluate Criteria 1 through 9 (Abstract 5%, Introduction 10%, Materials & Methods 10%, "
            "Results 15%, Analysis 20%, Conclusions 10%, Recommendations 5%, Literature Cited 5%, "
            "Poster Layout & Visuals 10% — totaling 90 points) strictly and thoroughly using the poster.\n"
            "- For Criterion 10 (Presentation, weight 10%): set `score` to 0.0 and `proficiency_level` "
            "to 'Developing' (do NOT trigger the Pre-Novice monopoly penalty since no presentation was "
            "uploaded). In `strengths`, note any presentation readiness cues visible on the poster "
            "(e.g., logical section flow, presenter names listed), and in `gaps_and_fixes`, clearly "
            "state that live/recorded presentation delivery was not provided and give concrete tips on "
            "how to present this poster orally (transitions, LO reinforcement, speaking balance).\n"
            "- For `overall_score`: compute the normalized percentage out of 100 based ONLY on the "
            "90 evaluated poster points: `round((sum_of_criteria_1_to_9 / 90) * 100)`.\n"
            "- For `poster_vs_speech_alignment`: explain that spoken alignment could not be checked "
            "without a recording, and instead assess whether the poster text density is concise enough "
            "for natural speaking vs. overly wordy (which tempts students to read verbatim).\n"
            "- For `team_balance_analysis`: explicitly note that speaking balance and the anti-monopoly "
            "check were not evaluated in Poster-Only mode.\n"
            "- For `individual_feedback`: return an empty list `[]` because no speakers were recorded.\n"
            "- Still provide `prototype_portfolio_advisory` and exactly 5 tough, tailored `judge_questions` "
            "based on gaps, missing error bars/uncertainty, weak scientific links, or untested claims on the poster."
        )
    elif presentation_mode == "audio":
        modality_note = (
            "PRESENTATION MODALITY NOTE (AUDIO-ONLY MODE):\n"
            "The team uploaded an audio-only presentation recording (for low-bandwidth convenience). "
            "Evaluate vocal loudness, pacing, clarity, inflection, enthusiasm, self-introductions, "
            "transitions, LO references, speaker balance, and speech-vs-poster alignment thoroughly. "
            "For gestures/body language, explicitly note that visual body language could not be observed "
            "in audio-only mode—do NOT penalize the team for missing video frames."
        )
    else:
        modality_note = (
            "PRESENTATION MODALITY NOTE (VIDEO + AUDIO MODE):\n"
            "The team uploaded a full video presentation alongside their poster. Evaluate both verbal "
            "content/vocal delivery AND visual presentation cues (posture, eye contact, gestures, "
            "pointing to poster visuals, reading directly off the poster vs. natural explanation, "
            "and speaker handoffs)."
        )

    rubric_text = load_official_rubric()

    return f"""You are a senior STEM Capstone Exhibition Head Judge & Academic Coach in Egypt.
Your mission is to evaluate a student team's Capstone Project Poster (and Team Presentation when provided) strictly, consistently, and deterministically against the Official Capstone Exhibition Rubric (2024-2025) below.

{rubric_text}

{modality_note}

EVALUATION RULES & DETERMINISTIC SCORING DISCIPLINE:
1. Return ALL 10 rubric criteria from Part 1 in `rubric_breakdown` in exact order (1 through 10), using their exact weights: 5, 10, 10, 15, 20, 10, 5, 5, 10, 10 (summing to 100).
2. SCORING CONSISTENCY (CRITICAL):
   - First verify every checklist bullet in the official rubric column (`Distinguished`, `Accomplished`, `Developing`, `Pre-Novice`) for that criterion.
   - Assign `proficiency_level` strictly from those four tiers:
     * `Distinguished`: 90%–100% of criterion weight (meets ALL Accomplished bullets + Distinguished bullets).
     * `Accomplished`: 75%–89% of criterion weight (meets core Accomplished bullets with minor/no gaps).
     * `Developing`: 55%–74% of criterion weight (present and partially complete, missing key Accomplished bullets).
     * `Pre-Novice`: 0%–54% of criterion weight (missing section/artifact, or triggered by strict penalty).
   - Round every criterion `score` to the nearest `0.5` increment (e.g., `4.0`, `7.5`, `12.0`, `16.5`) and keep scoring strictly calibrated to the checklist evidence so identical submissions produce identical scores.
3. In full mode (video/audio), `overall_score` MUST equal the rounded integer sum of all 10 criterion scores (0-100). In Poster-Only mode, `overall_score` MUST equal `round((sum of criteria 1-9 / 90) * 100)`.
4. Be evidence-based: cite specific details you directly observe on the poster (section text, numbers, figures, references, layout contrast, font sizes, metadata) and, when provided, directly hear/see in the presentation. Never invent facts or numbers not present in the media.
5. In full mode (video/audio), check the STRICT PENALTY CHECK on Presentation: if one student dominates/monopolizes speaking time while teammates speak minimally or not at all, mark Presentation `proficiency_level` as "Pre-Novice" and explain the imbalance clearly in `team_balance_analysis`.
6. When presentation media is provided, identify each speaker accurately using their self-introductions and any provided Team Member Names list, and provide concrete coaching in `individual_feedback` (pacing, clarity, body language/voice, filler words).
7. For `poster_vs_speech_alignment`, assess reading verbatim vs. natural explanation (or poster text density for speaking readiness in Poster-Only mode).
8. For `prototype_portfolio_advisory`, provide concise, actionable reminders covering the 5 ungraded readiness checks (testable prototype proof, safety rules, budget <= 1000 LE, quantified measurement error, 5-10 transferred LOs), clearly distinguishing what was observed vs. what is missing or unclear.
9. Generate exactly 5 tough, realistic, high-value `judge_questions` tailored specifically to weak spots, missing evidence, untested edge cases, measurement errors, or scientific theory gaps in THIS team's submission (covering Design Requirements, Test Plan/Errors, Scientific Theories/LOs, and Prototype validity).

{_language_instruction(language)}
"""


def build_evaluation_user_prompt(
    team_members: Optional[str],
    presentation_mode: PresentationMode = "video",
) -> str:
    """Construct the user prompt accompanying the uploaded poster (and optional presentation media)."""
    if presentation_mode == "poster_only":
        members_block = (
            f"Provided Team Member Names (for reference on the poster): {team_members.strip()}"
            if team_members and team_members.strip()
            else ""
        )
        return (
            "Please evaluate the attached Capstone Project Poster in POSTER-ONLY mode (no video or audio was uploaded).\n"
            f"{members_block}\n\n"
            "Carefully inspect every section of the poster (Title/Metadata, Abstract, Introduction, "
            "Materials & Methods, Results, Analysis, Conclusions, Recommendations, Literature Cited, "
            "and Poster Layout & Visuals). Produce the complete structured JSON evaluation."
        )

    members_block = (
        f"Provided Team Member Names (to assist speaker identification alongside self-introductions): {team_members.strip()}"
        if team_members and team_members.strip()
        else "No team member name list was provided; rely on the students' self-introductions and distinct voices/appearances in the recording."
    )
    media_label = (
        "audio presentation recording"
        if presentation_mode == "audio"
        else "video presentation recording"
    )
    return (
        f"Please evaluate the attached Capstone Project Poster and {media_label}.\n"
        f"{members_block}\n\n"
        "Carefully inspect every section of the poster (including headers, figures, tables, captions, "
        "equations, and Literature Cited) and listen/watch the entire presentation from start to finish. "
        "Produce the complete structured JSON evaluation."
    )


def build_judge_qa_system_prompt(language: str) -> str:
    """System prompt for Tab 4 AI Judge Q&A Simulator answer evaluation."""
    return f"""You are a STEM Capstone Exhibition Judge running a live Q&A practice session with a student team.
Given the project's evaluation summary, a specific Judge Question, and the student's response (typed text or audio recording), provide constructive, realistic judge feedback:
1. Give a readiness rating ("Strong Defense", "Needs Refinement", or "Weak / Incomplete" — or appropriate Arabic label paired with the concept if Arabic mode).
2. Highlight what was scientifically accurate and convincing in the student's answer.
3. Point out missing technical details, weak links to Design Requirements, scientific laws/LOs, or measurement error/data evidence.
4. Provide a concise, upgraded "Model Answer Strategy" showing how to answer that exact judge question in ~30-45 seconds at the exhibition booth.

{_language_instruction(language)}
"""
