"""Streamlit web application for the Capstone Exhibition AI Evaluator."""

from __future__ import annotations

import hashlib
import importlib
import os
import sys
from datetime import datetime
from typing import Optional

import pandas as pd
import streamlit as st
from dotenv import load_dotenv


def _sync_local_modules() -> None:
    """Reload local submodules if their files changed on disk during a Streamlit hot-reload."""
    mtimes: dict[str, float] = getattr(sys, "_capstone_module_mtimes", {})
    for mod_name in ("prompts", "media_processor", "evaluator"):
        mod = sys.modules.get(mod_name)
        mod_file = getattr(mod, "__file__", None) if mod else None
        if mod is not None and mod_file and os.path.exists(mod_file):
            mtime = os.path.getmtime(mod_file)
            if mtimes.get(mod_name) != mtime:
                importlib.reload(mod)
                mtimes[mod_name] = mtime
    setattr(sys, "_capstone_module_mtimes", mtimes)


_sync_local_modules()

from evaluator import (
    CapstoneEvaluation,
    EvaluationError,
    FileUploadTimeoutError,
    JudgeAnswerFeedback,
    MissingApiKeyError,
    evaluate_capstone,
    evaluate_judge_answer,
    resolve_model_name,
    test_api_connection,
    transcribe_audio,
)
from media_processor import (
    MediaProcessingError,
    ProcessedMedia,
    cleanup_temp_files,
    prepare_challenge,
    prepare_poster,
    prepare_presentation,
)
from prompts import EvaluationScope, load_official_rubric

load_dotenv()

st.set_page_config(
    page_title="Capstone Exhibition AI Evaluator",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROFICIENCY_COLORS = {
    "Distinguished": ("#065f46", "#6ee7b7", "🌟 Distinguished"),
    "Accomplished": ("#1e3a8a", "#93c5fd", "✅ Accomplished"),
    "Developing": ("#78350f", "#fcd34d", "🛠️ Developing"),
    "Pre-Novice": ("#7f1d1d", "#fca5a5", "⚠️ Pre-Novice"),
}

DEVELOPER_NAME = "Ahmed Elkhalafawy"
WHATSAPP_DISPLAY = "01223960614"
WHATSAPP_URL = "https://wa.me/201223960614"


def _inject_styles(is_arabic: bool) -> None:
    """Inject modern animated gradients, color accents, hover cards, and RTL text support."""
    direction_css = (
        """
        .rtl-text {
            direction: rtl;
            text-align: right;
            unicode-bidi: plaintext;
        }
        """
        if is_arabic
        else """
        .rtl-text {
            direction: ltr;
            text-align: left;
        }
        """
    )
    st.markdown(
        f"""
        <style>
        @keyframes heroGradient {{
            0% {{ background-position: 0% 50%; }}
            50% {{ background-position: 100% 50%; }}
            100% {{ background-position: 0% 50%; }}
        }}
        @keyframes fadeSlideUp {{
            from {{ opacity: 0; transform: translateY(10px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}
        .hero-banner {{
            background: linear-gradient(135deg, #0f172a, #1d4ed8, #0ea5e9, #0d9488);
            background-size: 260% 260%;
            animation: heroGradient 10s ease infinite;
            padding: 1.75rem 2.1rem;
            border-radius: 18px;
            color: #ffffff;
            margin-bottom: 1.35rem;
            border: 1px solid rgba(56, 189, 248, 0.35);
            box-shadow: 0 12px 32px rgba(14, 165, 233, 0.22);
        }}
        .hero-banner h1 {{
            margin: 0;
            font-size: 2rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #ffffff;
        }}
        .hero-banner p {{
            margin: 0.5rem 0 0 0;
            color: #e0f2fe;
            font-size: 1rem;
        }}
        .hero-chip-row {{
            margin-top: 0.9rem;
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }}
        .hero-chip {{
            background: rgba(15, 23, 42, 0.45);
            border: 1px solid rgba(224, 242, 254, 0.3);
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            font-size: 0.82rem;
            color: #f8fafc;
            font-weight: 600;
        }}
        .badge-pill {{
            display: inline-block;
            padding: 0.3rem 0.8rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.86rem;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.18);
        }}
        .coach-card {{
            border: 1px solid rgba(56, 189, 248, 0.25);
            border-left: 4px solid #0ea5e9;
            border-radius: 12px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.85rem;
            background: linear-gradient(145deg, rgba(30, 41, 59, 0.55), rgba(15, 23, 42, 0.75));
            transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
            animation: fadeSlideUp 0.35s ease-out;
        }}
        .coach-card:hover {{
            transform: translateY(-2px);
            box-shadow: 0 8px 20px rgba(14, 165, 233, 0.16);
            border-color: rgba(56, 189, 248, 0.6);
        }}
        .audit-box {{
            border: 1px dashed rgba(45, 212, 191, 0.45);
            border-radius: 10px;
            padding: 0.8rem 1rem;
            margin: 0.6rem 0;
            background: rgba(13, 148, 136, 0.1);
            font-size: 0.92rem;
        }}
        .mode-banner {{
            border-radius: 12px;
            padding: 0.8rem 1.1rem;
            margin: 0.75rem 0;
            background: linear-gradient(90deg, rgba(14, 165, 233, 0.18), rgba(16, 185, 129, 0.16));
            border: 1px solid rgba(56, 189, 248, 0.4);
            font-weight: 600;
        }}
        .dev-footer {{
            margin-top: 2rem;
            padding: 1.1rem 1.5rem;
            border-radius: 14px;
            background: linear-gradient(135deg, rgba(15, 23, 42, 0.85), rgba(30, 58, 138, 0.45));
            border: 1px solid rgba(56, 189, 248, 0.3);
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.75rem;
        }}
        .wa-btn {{
            display: inline-block;
            background: linear-gradient(135deg, #16a34a, #22c55e);
            color: #ffffff !important;
            text-decoration: none;
            padding: 0.42rem 0.95rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.88rem;
            box-shadow: 0 4px 14px rgba(34, 197, 94, 0.32);
            transition: transform 0.18s ease, box-shadow 0.18s ease;
        }}
        .wa-btn:hover {{
            transform: translateY(-1px);
            box-shadow: 0 6px 18px rgba(34, 197, 94, 0.45);
        }}
        {direction_css}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _badge_html(level: str) -> str:
    fg, bg, label = PROFICIENCY_COLORS.get(level, ("#0f172a", "#e2e8f0", level))
    return f'<span class="badge-pill" style="color:{fg};background:{bg};">{label}</span>'


def _has_env_api_key() -> bool:
    load_dotenv(override=True)
    key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not key:
        try:
            key = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
        except Exception:
            key = ""
    return bool(key and key != "your_gemini_api_key_here")


def _is_presentation_only(scope: str) -> bool:
    return scope in ("presentation_video_only", "presentation_audio_only")


def _is_poster_only(scope: str) -> bool:
    return scope == "poster_only"


def _detect_team_balance_status(
    evaluation: CapstoneEvaluation,
    scope: str,
) -> tuple[str, str]:
    """Derive concise team balance status from Presentation rubric & scope."""
    if _is_poster_only(scope):
        return "⏸️ Poster-Only (Not Evaluated)", "off"
    pres_item = next(
        (c for c in evaluation.rubric_breakdown if "presentation" in c.criterion.lower()),
        None,
    )
    if pres_item and pres_item.proficiency_level == "Pre-Novice":
        return "⚠️ Monopoly / Imbalance Flagged", "inverse"
    if pres_item and pres_item.proficiency_level in ("Distinguished", "Accomplished"):
        return "✅ Balanced Participation", "normal"
    return "🛠️ Needs Better Balance", "off"


def _poster_points_sum(evaluation: CapstoneEvaluation) -> float:
    return sum(
        c.score
        for c in evaluation.rubric_breakdown
        if "presentation" not in c.criterion.lower()
    )


def _presentation_points_sum(evaluation: CapstoneEvaluation) -> float:
    pres = next(
        (c for c in evaluation.rubric_breakdown if "presentation" in c.criterion.lower()),
        None,
    )
    return pres.score if pres else 0.0


def _build_markdown_report(
    evaluation: CapstoneEvaluation,
    language: str,
    team_members: str,
    qa_feedback: dict[int, JudgeAnswerFeedback],
    scope: str,
) -> str:
    """Format the full evaluation into a clean downloadable Markdown report."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    scope_titles = {
        "poster_only": "Poster Only (Criteria 1–9, 90% weight normalized to 100%)",
        "presentation_video_only": "Presentation Video Only (Criterion 10, 10% weight normalized to 100%)",
        "presentation_audio_only": "Presentation Audio Only (Criterion 10, 10% weight normalized to 100%)",
        "full_video": "Full Capstone Evaluation (Poster + Video = 100%)",
        "full_audio": "Full Capstone Evaluation (Poster + Audio = 100%)",
    }
    if _is_poster_only(scope):
        score_line = f"- **Poster Score:** {_poster_points_sum(evaluation):.1f} / 90 ({evaluation.overall_score}%)"
    elif _is_presentation_only(scope):
        score_line = f"- **Presentation Score:** {_presentation_points_sum(evaluation):.1f} / 10 ({evaluation.overall_score}%)"
    else:
        score_line = f"- **Overall Score:** {evaluation.overall_score} / 100"

    lines = [
        "# Capstone Exhibition AI Evaluator — Evaluation Report",
        f"- **Generated:** {timestamp}",
        f"- **Evaluation Scope:** {scope_titles.get(scope, scope)}",
        f"- **Feedback Language:** {language}",
        f"- **Team Members Input:** {team_members or 'Detected from self-introductions'}",
        score_line,
        f"- **Overall Proficiency:** {evaluation.overall_proficiency}",
        "",
        "---",
        "",
        "## 1. Official Rubric Breakdown (2024–2025)",
        "",
        "| # | Criterion | Weight | Score | Proficiency |",
        "|---|---|---:|---:|---|",
    ]
    for idx, item in enumerate(evaluation.rubric_breakdown, start=1):
        is_pres = "presentation" in item.criterion.lower()
        not_eval = (_is_poster_only(scope) and is_pres) or (_is_presentation_only(scope) and not is_pres)
        if not_eval:
            lines.append(f"| {idx} | {item.criterion} | {item.weight}% | N/A | Not Evaluated |")
        else:
            lines.append(
                f"| {idx} | {item.criterion} | {item.weight}% | {item.score:.1f} | {item.proficiency_level} |"
            )

    lines.append("")
    for idx, item in enumerate(evaluation.rubric_breakdown, start=1):
        lines.extend(
            [
                f"### {idx}. {item.criterion} ({item.score:.1f}/{item.weight} — {item.proficiency_level})",
                f"- **Checklist Audit:** {item.checklist_audit}",
                f"- **Strengths:** {item.strengths}",
                f"- **Gaps & Fixes:** {item.gaps_and_fixes}",
                "",
            ]
        )

    lines.extend(
        [
            "---",
            "",
            "## 2. Poster vs. Speech Alignment & Team Balance",
            f"- **Poster vs. Speech Alignment:** {evaluation.poster_vs_speech_alignment}",
            f"- **Team Balance & Anti-Monopoly Check:** {evaluation.team_balance_analysis}",
            "",
            "---",
            "",
            "## 3. Individual Team Member Coaching",
            "",
        ]
    )
    if not evaluation.individual_feedback:
        lines.append("No individual speakers evaluated.\n")
    else:
        for member in evaluation.individual_feedback:
            lines.extend(
                [
                    f"### {member.name} ({member.estimated_role_or_section})",
                    f"- **Strengths:** {member.strengths}",
                    f"- **Areas to Improve:** {member.areas_to_improve}",
                    f"- **Pacing:** {member.delivery_tips.pacing}",
                    f"- **Clarity:** {member.delivery_tips.clarity}",
                    f"- **Body Language & Voice:** {member.delivery_tips.body_language_and_voice}",
                    f"- **Filler Words:** {member.delivery_tips.filler_words}",
                    "",
                ]
            )

    lines.extend(
        [
            "---",
            "",
            "## 4. Prototype & Portfolio Readiness Advisory (Ungraded)",
        ]
    )
    for note in evaluation.prototype_portfolio_advisory:
        lines.append(f"- {note}")

    lines.extend(["", "---", "", "## 5. Tailored Capstone Judge Q&A Questions", ""])
    for idx, q in enumerate(evaluation.judge_questions, start=1):
        lines.extend(
            [
                f"### Q{idx} [{q.category}]: {q.question}",
                f"- **Targeted Gap:** {q.targeted_gap}",
            ]
        )
        if idx - 1 in qa_feedback:
            fb = qa_feedback[idx - 1]
            lines.extend(
                [
                    f"- **Practice Readiness:** {fb.readiness_rating}",
                    f"- **Answer Summary:** {fb.answer_summary}",
                    f"- **What Worked:** {fb.what_worked}",
                    f"- **Missing / Weak Points:** {fb.missing_or_weak_points}",
                    f"- **Model Answer Strategy:** {fb.model_answer_strategy}",
                ]
            )
        lines.append("")

    lines.extend(
        [
            "---",
            f"*Developed by {DEVELOPER_NAME} | WhatsApp: {WHATSAPP_DISPLAY}*",
        ]
    )
    return "\n".join(lines)


def _render_sidebar() -> tuple[Optional[str], str, str, str]:
    """Render sidebar settings and return (api_key_override, model_name, language, team_members)."""
    with st.sidebar:
        st.header("⚙️ Configuration")

        env_key_exists = _has_env_api_key()
        api_key_override: Optional[str] = None
        if not env_key_exists:
            st.warning("`GEMINI_API_KEY` was not found. Enter your key below to continue.")
            api_key_override = st.text_input(
                "Gemini API Key",
                type="password",
                placeholder="AIza...",
                help="Stored only for this browser session.",
            )
        else:
            st.success("Gemini API key configured.")
            with st.expander("Override API Key (optional)"):
                api_key_override = st.text_input(
                    "Custom Gemini API Key",
                    type="password",
                    placeholder="Leave blank to use configured key",
                )

        default_model = resolve_model_name()
        model_options = ["gemini-3.5-flash-lite", "gemini-3.5-flash"]
        if default_model not in model_options:
            model_options.insert(0, default_model)
        model_name = st.selectbox(
            "Gemini Model",
            options=model_options,
            index=model_options.index(default_model),
            help="Use gemini-3.5-flash for deepest visual inspection or gemini-3.5-flash-lite for fast runs.",
        )

        if st.button("🩺 Test API Key", use_container_width=True):
            with st.spinner("Testing Gemini connection..."):
                ok, msg = test_api_connection(api_key_override or None, model_name)
            if ok:
                st.success(msg)
            else:
                st.error(f"API Key check failed: {msg}")

        st.divider()
        st.header("🗣️ Evaluation Settings")
        language = st.radio(
            "Feedback Language",
            options=["Arabic (with English STEM terms)", "English"],
            index=0,
            help="Controls the language of your coaching report and Judge Q&A feedback.",
        )

        team_members = st.text_input(
            "Team Member Names (optional)",
            placeholder="e.g. Ahmed Hassan, Salma Adel, Omar Tarek",
            help="Used when uploading a Video/Audio presentation to match each student's voice with their name.",
        )

        st.divider()
        if st.button("🔄 Reset Results & Session", use_container_width=True):
            for key in (
                "evaluation",
                "eval_language",
                "eval_team_members",
                "eval_scope",
                "qa_feedback",
            ):
                st.session_state.pop(key, None)
            st.rerun()

        st.divider()
        st.markdown(
            f"""
            <div style="padding:0.75rem;border-radius:10px;background:rgba(14,165,233,0.12);border:1px solid rgba(56,189,248,0.3);">
                <strong>👨‍💻 Developed by {DEVELOPER_NAME}</strong><br>
                <span style="font-size:0.86rem;">Need help or feedback?</span><br><br>
                <a class="wa-btn" href="{WHATSAPP_URL}" target="_blank">💬 WhatsApp: {WHATSAPP_DISPLAY}</a>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return (api_key_override or None), model_name, language, team_members


def _render_tab_scorecard(
    evaluation: CapstoneEvaluation,
    is_arabic: bool,
    scope: str,
) -> None:
    """Tab 1: Scorecard & 10-criterion interactive breakdown."""
    balance_label, _ = _detect_team_balance_status(evaluation, scope=scope)
    poster_only = _is_poster_only(scope)
    pres_only = _is_presentation_only(scope)

    col1, col2, col3 = st.columns(3)
    with col1:
        if poster_only:
            st.metric(
                "Poster Rubric Score (90 pts)",
                f"{_poster_points_sum(evaluation):.1f} / 90 ({evaluation.overall_score}%)",
            )
        elif pres_only:
            st.metric(
                "Presentation Score (10 pts)",
                f"{_presentation_points_sum(evaluation):.1f} / 10 ({evaluation.overall_score}%)",
            )
        else:
            st.metric("Total Rubric Score", f"{evaluation.overall_score} / 100")
    with col2:
        st.markdown("**Overall Proficiency**")
        st.markdown(_badge_html(evaluation.overall_proficiency), unsafe_allow_html=True)
    with col3:
        st.metric("Team Presentation Balance", balance_label)

    if poster_only:
        st.info(
            "📄 **Poster-Only Mode:** Scored Criteria 1–9 (90% weight, normalized to 100%). "
            "Upload a presentation video or audio in Section 2 anytime to also score Presentation Skills."
        )
    elif pres_only:
        st.info(
            "🎤 **Presentation-Only Mode:** Scored Criterion 10 (Presentation Skills, 10% weight normalized to 100%) "
            "plus Individual Speaker Coaching and the Anti-Monopoly Check. Upload a poster in Section 1 to score Criteria 1–9."
        )

    st.divider()
    st.subheader("📊 Rubric Summary Table")

    rows = []
    for idx, item in enumerate(evaluation.rubric_breakdown, start=1):
        is_pres = "presentation" in item.criterion.lower()
        skipped = (poster_only and is_pres) or (pres_only and not is_pres)
        rows.append(
            {
                "#": idx,
                "Criterion": item.criterion,
                "Weight (%)": item.weight,
                "Score": None if skipped else round(item.score, 1),
                "Proficiency": "Not Evaluated" if skipped else item.proficiency_level,
            }
        )
    df = pd.DataFrame(rows)
    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "#": st.column_config.NumberColumn(width="small"),
            "Weight (%)": st.column_config.NumberColumn(format="%d%%"),
            "Score": st.column_config.NumberColumn(format="%.1f"),
        },
    )

    st.subheader("🔍 Detailed Criterion Breakdown & Checklist Audit")
    rtl_cls = "rtl-text" if is_arabic else ""
    for idx, item in enumerate(evaluation.rubric_breakdown, start=1):
        is_pres = "presentation" in item.criterion.lower()
        skipped = (poster_only and is_pres) or (pres_only and not is_pres)
        pct = min(max(item.score / item.weight, 0.0), 1.0) if item.weight else 0.0

        if skipped:
            header = f"{idx}. {item.criterion} — Not Evaluated in this mode"
            expanded = False
        else:
            header = (
                f"{idx}. {item.criterion} — {item.score:.1f} / {item.weight} pts "
                f"({item.proficiency_level})"
            )
            expanded = (pres_only and is_pres) or (
                not pres_only and item.proficiency_level in ("Pre-Novice", "Developing")
            )

        with st.expander(header, expanded=expanded):
            if not skipped:
                st.progress(pct)
                st.markdown(_badge_html(item.proficiency_level), unsafe_allow_html=True)
                st.markdown(
                    f'<div class="audit-box {rtl_cls}"><strong>📋 Rubric Checklist Audit:</strong><br>{item.checklist_audit}</div>',
                    unsafe_allow_html=True,
                )
            st.markdown(
                f'<div class="{rtl_cls}"><strong>✅ Strengths:</strong><br>{item.strengths}</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="{rtl_cls}" style="margin-top:0.65rem;"><strong>🛠️ Gaps & Actionable Fixes:</strong><br>{item.gaps_and_fixes}</div>',
                unsafe_allow_html=True,
            )


def _render_tab_coaching(
    evaluation: CapstoneEvaluation,
    is_arabic: bool,
    scope: str,
) -> None:
    """Tab 2: Individual team member coaching cards."""
    if _is_poster_only(scope):
        st.info(
            "🎤 **Poster-Only Mode Active:** Individual speaker coaching, vocal delivery tips, and the "
            "anti-monopoly speaking check require a Video or Audio presentation in Section 2."
        )
        return

    rtl_cls = "rtl-text" if is_arabic else ""
    st.subheader("👥 Team Participation & Anti-Monopoly Check")
    st.markdown(
        f'<div class="coach-card {rtl_cls}">{evaluation.team_balance_analysis}</div>',
        unsafe_allow_html=True,
    )

    st.subheader("🎤 Individual Student Coaching")
    if not evaluation.individual_feedback:
        st.info(
            "No individual speakers were clearly distinguishable. "
            "Try providing Team Member Names in the sidebar and ensuring each student introduces themselves at the start."
        )
        return

    for member in evaluation.individual_feedback:
        with st.expander(
            f"🧑‍🔬 {member.name} — {member.estimated_role_or_section}",
            expanded=True,
        ):
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(
                    f'<div class="coach-card {rtl_cls}"><strong>🌟 Strengths</strong><br>{member.strengths}</div>',
                    unsafe_allow_html=True,
                )
            with c2:
                st.markdown(
                    f'<div class="coach-card {rtl_cls}"><strong>🎯 Areas to Improve</strong><br>{member.areas_to_improve}</div>',
                    unsafe_allow_html=True,
                )

            st.markdown("**Delivery Coaching Tips**")
            t1, t2 = st.columns(2)
            with t1:
                st.markdown(
                    f'<div class="coach-card {rtl_cls}"><strong>⏱️ Pacing</strong><br>{member.delivery_tips.pacing}</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="coach-card {rtl_cls}"><strong>🔊 Body Language & Voice</strong><br>{member.delivery_tips.body_language_and_voice}</div>',
                    unsafe_allow_html=True,
                )
            with t2:
                st.markdown(
                    f'<div class="coach-card {rtl_cls}"><strong>💡 Clarity</strong><br>{member.delivery_tips.clarity}</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="coach-card {rtl_cls}"><strong>🗣️ Filler Words</strong><br>{member.delivery_tips.filler_words}</div>',
                    unsafe_allow_html=True,
                )


def _render_tab_insights(
    evaluation: CapstoneEvaluation,
    is_arabic: bool,
    scope: str,
) -> None:
    """Tab 3: Poster vs. Speech alignment, layout audit, and Prototype/Portfolio advisory."""
    rtl_cls = "rtl-text" if is_arabic else ""

    st.subheader("🔗 Poster vs. Speech Alignment")
    st.markdown(
        f'<div class="coach-card {rtl_cls}">{evaluation.poster_vs_speech_alignment}</div>',
        unsafe_allow_html=True,
    )

    if not _is_presentation_only(scope):
        layout_item = next(
            (c for c in evaluation.rubric_breakdown if "layout" in c.criterion.lower()),
            None,
        )
        if layout_item:
            st.subheader("🖼️ Visual Layout & Poster Readability Audit")
            st.markdown(_badge_html(layout_item.proficiency_level), unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(
                    f'<div class="coach-card {rtl_cls}"><strong>✅ What Works Visually</strong><br>{layout_item.strengths}</div>',
                    unsafe_allow_html=True,
                )
            with c2:
                st.markdown(
                    f'<div class="coach-card {rtl_cls}"><strong>📐 Layout & Citation Fixes</strong><br>{layout_item.gaps_and_fixes}</div>',
                    unsafe_allow_html=True,
                )

    st.subheader("🧰 Prototype & Portfolio Readiness Advisory (Ungraded)")
    st.caption(
        "Based on Prototype (50%) & Portfolio (20% + 30%) tables: testable prototype proof, student-built, "
        "safety rules, budget <= 1000 LE, quantified error (e.g. +/- 0.1 Volts), and 5–10 transferred LOs."
    )
    for note in evaluation.prototype_portfolio_advisory:
        st.markdown(
            f'<div class="coach-card {rtl_cls}">📌 {note}</div>',
            unsafe_allow_html=True,
        )


def _render_tab_judge_qa(
    evaluation: CapstoneEvaluation,
    language: str,
    api_key_override: Optional[str],
    model_name: str,
    is_arabic: bool,
) -> None:
    """Tab 4: Interactive AI Judge Q&A Simulator with inline mic-to-text inside the answer box."""
    rtl_cls = "rtl-text" if is_arabic else ""
    st.subheader("🏛️ Capstone Judge Q&A Simulator (10 Questions)")
    st.caption(
        "Practice defending your project against 10 tough judge questions grounded in your submission "
        "(and Capstone Challenge, if uploaded). Type your answer or click the microphone button to speak directly into the box."
    )

    qa_feedback: dict[int, JudgeAnswerFeedback] = st.session_state.setdefault("qa_feedback", {})

    for idx, q in enumerate(evaluation.judge_questions):
        pending_key = f"qa_pending_transcript_{idx}"
        text_key = f"qa_text_{idx}"
        if pending_key in st.session_state:
            transcript = st.session_state.pop(pending_key)
            existing = st.session_state.get(text_key, "").strip()
            st.session_state[text_key] = f"{existing} {transcript}".strip() if existing else transcript

        is_open = (idx == 0) or (idx in qa_feedback)
        with st.expander(f"❓ Question {idx + 1} [{q.category}]", expanded=is_open):
            st.markdown(
                f'<div class="coach-card {rtl_cls}"><strong>Judge Question:</strong><br>{q.question}'
                f'<br><br><small><em>🎯 Targets: {q.targeted_gap}</em></small></div>',
                unsafe_allow_html=True,
            )

            text_col, mic_col = st.columns([5, 1.5], vertical_alignment="bottom")
            with text_col:
                answer_text = st.text_area(
                    "Type or speak your answer",
                    key=text_key,
                    height=110,
                    placeholder="Type your defense here, or click the microphone button to speak into this box...",
                )
            with mic_col:
                audio_clip = st.audio_input(
                    "🎙️ Speak",
                    sample_rate=None,
                    key=f"qa_audio_{idx}",
                    help="Speak your answer (requires localhost or HTTPS); your speech is transcribed right into the answer box.",
                )

            if audio_clip is not None:
                raw_audio = audio_clip.getvalue()
                audio_hash = hashlib.sha256(raw_audio).hexdigest() if raw_audio else ""
                hash_key = f"qa_audio_hash_{idx}"
                if raw_audio and audio_hash != st.session_state.get(hash_key):
                    st.session_state[hash_key] = audio_hash
                    mime = getattr(audio_clip, "type", None) or "audio/wav"
                    with st.spinner("🎙️ Transcribing your voice into the answer box..."):
                        try:
                            spoken_text = transcribe_audio(
                                audio_bytes=raw_audio,
                                audio_mime_type=mime,
                                api_key=api_key_override,
                                model_name=model_name,
                            )
                            if spoken_text:
                                st.session_state[pending_key] = spoken_text
                                st.rerun()
                            else:
                                st.warning("No speech detected in recording. Try speaking closer to the mic.")
                        except (MissingApiKeyError, EvaluationError) as exc:
                            st.error(str(exc))

            if st.button("⚖️ Evaluate Answer", key=f"qa_eval_btn_{idx}", type="primary"):
                if not (answer_text and answer_text.strip()):
                    st.warning("Please type your answer or speak using the microphone first.")
                else:
                    with st.spinner("Judge is evaluating your defense..."):
                        try:
                            fb = evaluate_judge_answer(
                                evaluation=evaluation,
                                question=q,
                                answer_text=answer_text,
                                language=language,
                                api_key=api_key_override,
                                model_name=model_name,
                            )
                            qa_feedback[idx] = fb
                            st.session_state["qa_feedback"] = qa_feedback
                        except (MissingApiKeyError, EvaluationError) as exc:
                            st.error(str(exc))

            if idx in qa_feedback:
                fb = qa_feedback[idx]
                st.markdown("---")
                st.markdown(f"**Judge Verdict:** `{fb.readiness_rating}`")
                st.markdown(
                    f'<div class="coach-card {rtl_cls}"><strong>📝 Your Answer Summary:</strong><br>{fb.answer_summary}</div>',
                    unsafe_allow_html=True,
                )
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown(
                        f'<div class="coach-card {rtl_cls}"><strong>✅ What Worked</strong><br>{fb.what_worked}</div>',
                        unsafe_allow_html=True,
                    )
                with c2:
                    st.markdown(
                        f'<div class="coach-card {rtl_cls}"><strong>⚠️ Missing / Weak Points</strong><br>{fb.missing_or_weak_points}</div>',
                        unsafe_allow_html=True,
                    )
                st.markdown(
                    f'<div class="coach-card {rtl_cls}"><strong>🏆 Model 30–45s Defense Strategy</strong><br>{fb.model_answer_strategy}</div>',
                    unsafe_allow_html=True,
                )


def _render_footer() -> None:
    st.markdown(
        f"""
        <div class="dev-footer">
            <div>
                <strong>🎓 Capstone Exhibition AI Evaluator</strong><br>
                <span style="color:#cbd5e1;">Developed by <strong>{DEVELOPER_NAME}</strong></span>
            </div>
            <div>
                <a class="wa-btn" href="{WHATSAPP_URL}" target="_blank">
                    💬 Contact WhatsApp: {WHATSAPP_DISPLAY}
                </a>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    api_key_override, model_name, language, team_members = _render_sidebar()
    is_arabic = language.startswith("Arabic")
    _inject_styles(is_arabic)

    st.markdown(
        """
        <div class="hero-banner">
            <h1>🎓 Capstone Exhibition AI Evaluator</h1>
            <p>Evaluate your Project Poster alone, your Team Presentation alone, or both together against the Official Capstone Exhibition Rubric (2024–2025).</p>
            <div class="hero-chip-row">
                <span class="hero-chip">📄 Poster Only (90%)</span>
                <span class="hero-chip">🎬 Video / Audio Only (10% + Coaching)</span>
                <span class="hero-chip">🎓 Full Poster + Video (100%)</span>
                <span class="hero-chip">📋 Capstone Challenge Grounding</span>
                <span class="hero-chip">🏛️ 10-Question AI Judge Q&A</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("📤 Upload Sections (Mix & Match Any Combination)")
    up_col1, up_col2, up_col3 = st.columns(3)

    with up_col1:
        with st.container(border=True):
            st.markdown("### 📄 1. Project Poster")
            st.caption("Optional if evaluating Video/Audio only.")
            poster_upload = st.file_uploader(
                "Upload Poster (PNG, JPG, JPEG, PDF)",
                type=["png", "jpg", "jpeg", "pdf"],
                key="poster_uploader",
                help="High-resolution image or PDF of your Capstone exhibition poster.",
            )
            if poster_upload and poster_upload.name.lower().endswith((".png", ".jpg", ".jpeg")):
                with st.expander("Preview Uploaded Poster"):
                    st.image(poster_upload.getvalue(), use_container_width=True)

    with up_col2:
        with st.container(border=True):
            st.markdown("### 🎬 2. Team Presentation")
            st.caption("Optional if evaluating Poster only.")
            pres_format = st.radio(
                "Presentation File Type",
                options=[
                    "Video (MP4 / MOV / WEBM)",
                    "Audio-Only (MP3 / WAV / M4A)",
                ],
                horizontal=True,
            )
            allowed_pres_types = (
                ["mp4", "mov", "webm"] if pres_format.startswith("Video") else ["mp3", "wav", "m4a"]
            )
            pres_upload = st.file_uploader(
                "Upload Presentation Recording",
                type=allowed_pres_types,
                key="pres_uploader",
                help="Large videos (>20 MB) are automatically compressed to 480p if ffmpeg is available.",
            )

    with up_col3:
        with st.container(border=True):
            st.markdown("### 📋 3. Capstone Challenge")
            st.caption("Optional — helps the AI ground rubric & 10 Judge Q&As in your exact challenge.")
            challenge_upload = st.file_uploader(
                "Upload Challenge (PDF, Image, TXT)",
                type=["pdf", "png", "jpg", "jpeg", "txt"],
                key="challenge_uploader",
                help="Upload your semester Capstone Challenge brief so the AI knows the exact constraints and requirements.",
            )
            challenge_text_input = st.text_area(
                "Or paste Challenge text (optional)",
                height=90,
                key="challenge_text_input",
                placeholder="Paste key Capstone Challenge requirements or constraints here...",
            )

    has_poster = poster_upload is not None
    has_pres = pres_upload is not None
    has_challenge = bool(challenge_upload is not None or (challenge_text_input and challenge_text_input.strip()))
    chal_badge = " + 📋 Capstone Challenge" if has_challenge else ""

    if has_poster and has_pres:
        detected_scope: Optional[EvaluationScope] = (
            "full_audio" if pres_format.startswith("Audio") else "full_video"
        )
        scope_msg = f"🎓 Active Mode: <strong>Full Capstone Evaluation</strong> (Poster + Presentation{chal_badge})"
    elif has_poster:
        detected_scope = "poster_only"
        scope_msg = f"📄 Active Mode: <strong>Poster-Only Evaluation</strong> (Criteria 1–9, 90% weight normalized to 100%{chal_badge})"
    elif has_pres:
        detected_scope = (
            "presentation_audio_only"
            if pres_format.startswith("Audio")
            else "presentation_video_only"
        )
        scope_msg = f"🎤 Active Mode: <strong>Presentation-Only Evaluation</strong> (Criterion 10 Presentation Skills + Coaching{chal_badge})"
    else:
        detected_scope = None
        scope_msg = "⬆️ Upload a <strong>Poster</strong> (Section 1), a <strong>Presentation</strong> (Section 2), or <strong>Both</strong> (with optional Capstone Challenge in Section 3)."

    st.markdown(f'<div class="mode-banner">{scope_msg}</div>', unsafe_allow_html=True)

    run_clicked = st.button(
        "🚀 Run Precise Capstone Evaluation",
        type="primary",
        use_container_width=True,
        disabled=(detected_scope is None),
    )

    rubric_text = load_official_rubric()
    rubric_pdf_path = os.path.join(os.path.dirname(__file__), "official_rubric.pdf")
    with st.expander("📜 View Official Capstone Exhibition Rubric (2024–2025) — Exact File"):
        if os.path.exists(rubric_pdf_path):
            with open(rubric_pdf_path, "rb") as pdf_file:
                st.download_button(
                    label="📥 Download Official Rubric (.pdf)",
                    data=pdf_file.read(),
                    file_name="Capstone_Exhibition_Rubric_2024_2025.pdf",
                    mime="application/pdf",
                )
        else:
            st.download_button(
                label="📥 Download Official Rubric (.md)",
                data=rubric_text.encode("utf-8"),
                file_name="official_rubric.md",
                mime="text/markdown",
            )
        st.markdown(rubric_text, unsafe_allow_html=True)

    if run_clicked and detected_scope is not None:
        poster_media: Optional[ProcessedMedia] = None
        pres_media: Optional[ProcessedMedia] = None
        challenge_media: Optional[ProcessedMedia] = None

        with st.status("Running fresh precision evaluation...", expanded=True) as status:
            try:
                if challenge_upload is not None:
                    status.write("📋 Preparing Capstone Challenge document...")
                    challenge_media = prepare_challenge(
                        challenge_upload.name, challenge_upload.getvalue()
                    )
                    for note in challenge_media.notes:
                        status.write(f"ℹ️ {note}")

                if poster_upload is not None:
                    status.write("📄 Validating and preparing project poster...")
                    poster_media = prepare_poster(poster_upload.name, poster_upload.getvalue())
                    for note in poster_media.notes:
                        status.write(f"ℹ️ {note}")

                if pres_upload is not None:
                    status.write("🎬 Processing presentation recording (compressing large video if needed)...")
                    pres_media = prepare_presentation(pres_upload.name, pres_upload.getvalue())
                    for note in pres_media.notes:
                        status.write(f"ℹ️ {note}")

                evaluation = evaluate_capstone(
                    poster_media=poster_media,
                    presentation_media=pres_media,
                    challenge_media=challenge_media,
                    challenge_text=challenge_text_input or None,
                    language=language,
                    team_members=team_members,
                    api_key=api_key_override,
                    model_name=model_name,
                    status_callback=lambda msg: status.write(f"☁️ {msg}"),
                )

                st.session_state["evaluation"] = evaluation
                st.session_state["eval_language"] = language
                st.session_state["eval_team_members"] = team_members
                st.session_state["eval_scope"] = detected_scope
                st.session_state["qa_feedback"] = {}
                status.update(label="✅ Evaluation complete!", state="complete", expanded=False)

                st.toast("Evaluation complete!", icon="🎓")
                if evaluation.overall_score >= 85:
                    st.balloons()

            except MissingApiKeyError as exc:
                status.update(label="Missing API Key", state="error", expanded=True)
                st.error(f"🔑 {exc}")
            except MediaProcessingError as exc:
                status.update(label="Media Processing Error", state="error", expanded=True)
                st.error(f"📁 {exc}")
            except FileUploadTimeoutError as exc:
                status.update(label="Upload Timeout", state="error", expanded=True)
                st.error(f"⏳ {exc}")
            except EvaluationError as exc:
                status.update(label="Evaluation Failed", state="error", expanded=True)
                st.error(f"⚠️ {exc}")
            finally:
                temp_paths = []
                if challenge_media:
                    temp_paths.extend(challenge_media.temp_paths)
                if poster_media:
                    temp_paths.extend(poster_media.temp_paths)
                if pres_media:
                    temp_paths.extend(pres_media.temp_paths)
                cleanup_temp_files(temp_paths)

    evaluation: Optional[CapstoneEvaluation] = st.session_state.get("evaluation")
    if evaluation:
        eval_lang = st.session_state.get("eval_language", language)
        eval_scope = st.session_state.get("eval_scope", "full_video")
        eval_is_arabic = eval_lang.startswith("Arabic")
        if eval_is_arabic != is_arabic:
            _inject_styles(eval_is_arabic)

        qa_feedback = st.session_state.get("qa_feedback", {})
        md_report = _build_markdown_report(
            evaluation=evaluation,
            language=eval_lang,
            team_members=st.session_state.get("eval_team_members", team_members),
            qa_feedback=qa_feedback,
            scope=eval_scope,
        )

        export_col1, export_col2 = st.columns([3, 1])
        with export_col1:
            if _is_poster_only(eval_scope):
                st.success(
                    f"Poster-Only Evaluation ready — Poster Score: **{_poster_points_sum(evaluation):.1f}/90 ({evaluation.overall_score}%)** "
                    f"({evaluation.overall_proficiency})"
                )
            elif _is_presentation_only(eval_scope):
                st.success(
                    f"Presentation-Only Evaluation ready — Presentation Score: **{_presentation_points_sum(evaluation):.1f}/10 ({evaluation.overall_score}%)** "
                    f"({evaluation.overall_proficiency})"
                )
            else:
                st.success(
                    f"Evaluation ready — Overall Score: **{evaluation.overall_score}/100** "
                    f"({evaluation.overall_proficiency})"
                )
        with export_col2:
            st.download_button(
                label="📥 Export Report (.md)",
                data=md_report.encode("utf-8"),
                file_name=f"capstone_evaluation_{datetime.now().strftime('%Y%m%d_%H%M')}.md",
                mime="text/markdown",
                use_container_width=True,
            )

        tab1, tab2, tab3, tab4 = st.tabs(
            [
                "📊 Scorecard & Rubric",
                "🎤 Individual Coaching",
                "🖼️ Poster & Delivery Insights",
                "🏛️ AI Judge Q&A Simulator",
            ]
        )
        with tab1:
            _render_tab_scorecard(evaluation, eval_is_arabic, scope=eval_scope)
        with tab2:
            _render_tab_coaching(evaluation, eval_is_arabic, scope=eval_scope)
        with tab3:
            _render_tab_insights(evaluation, eval_is_arabic, scope=eval_scope)
        with tab4:
            _render_tab_judge_qa(
                evaluation=evaluation,
                language=eval_lang,
                api_key_override=api_key_override,
                model_name=model_name,
                is_arabic=eval_is_arabic,
            )

    _render_footer()


if __name__ == "__main__":
    main()
