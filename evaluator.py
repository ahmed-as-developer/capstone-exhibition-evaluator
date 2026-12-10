"""Gemini API integration for multimodal Capstone evaluation and Judge Q&A coaching."""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path
from typing import Callable, Literal, Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from media_processor import ProcessedMedia
from prompts import (
    RUBRIC_PDF_PATH,
    EvaluationScope,
    build_evaluation_system_prompt,
    build_evaluation_user_prompt,
    build_judge_qa_system_prompt,
)

load_dotenv()

ProficiencyLevel = Literal["Distinguished", "Accomplished", "Developing", "Pre-Novice"]

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"


class MissingApiKeyError(Exception):
    """Raised when GEMINI_API_KEY is missing."""


class FileUploadTimeoutError(Exception):
    """Raised when an uploaded Gemini file does not become ACTIVE within the timeout."""


class EvaluationError(Exception):
    """Raised when Gemini evaluation or schema parsing fails."""


class RubricCriterionEvaluation(BaseModel):
    """Evaluation breakdown for one official Capstone rubric criterion."""

    criterion: str = Field(..., description="Official rubric criterion name.")
    weight: int = Field(..., ge=1, le=25, description="Exact rubric weight percentage.")
    checklist_audit: str = Field(
        ...,
        description="Explicit bullet-by-bullet check using [MET], [PARTIAL], or [MISSING] before scoring.",
    )
    proficiency_level: ProficiencyLevel = Field(
        ..., description="Must be Distinguished, Accomplished, Developing, or Pre-Novice."
    )
    score: float = Field(
        ...,
        ge=0.0,
        le=25.0,
        description="Earned score out of criterion weight, rounded to nearest 0.5.",
    )
    strengths: str = Field(..., description="Specific observed strengths supported by evidence.")
    gaps_and_fixes: str = Field(
        ..., description="Specific gaps observed and actionable fixes to reach Distinguished."
    )


class DeliveryTips(BaseModel):
    """Detailed presentation delivery coaching for an individual team member."""

    pacing: str = Field(..., description="Feedback on speaking speed, pauses, and time control.")
    clarity: str = Field(..., description="Feedback on articulation, technical explanation, and flow.")
    body_language_and_voice: str = Field(
        ...,
        description="Feedback on vocal loudness, inflection, enthusiasm, and gestures/posture (or audio-only note).",
    )
    filler_words: str = Field(
        ..., description="Observations on filler words/hesitations and how to reduce them."
    )


class IndividualMemberFeedback(BaseModel):
    """Personalized coaching card for one identified team member."""

    name: str = Field(..., description="Student name from self-introduction or provided roster.")
    estimated_role_or_section: str = Field(
        ..., description="Poster/presentation sections handled by this speaker."
    )
    strengths: str = Field(..., description="Personal strengths shown in delivery and content.")
    areas_to_improve: str = Field(..., description="Targeted areas for improvement.")
    delivery_tips: DeliveryTips


class JudgeQuestion(BaseModel):
    """A tailored Capstone Exhibition judge question targeting a project weakness or gap."""

    category: str = Field(
        ...,
        description="E.g., Design Requirements, Test Plan & Errors, Scientific Theories & LOs, Presentation, or Prototype Validity.",
    )
    question: str = Field(..., description="Tough, realistic judge question for the exhibition booth.")
    targeted_gap: str = Field(
        ..., description="Brief note on which poster/presentation gap triggered this question."
    )


class CapstoneEvaluation(BaseModel):
    """Complete structured evaluation output returned by Gemini."""

    overall_score: int = Field(..., ge=0, le=100)
    overall_proficiency: ProficiencyLevel
    rubric_breakdown: list[RubricCriterionEvaluation] = Field(
        ..., min_length=10, max_length=10
    )
    poster_vs_speech_alignment: str = Field(
        ...,
        description="Assessment of whether speakers read verbatim off the poster vs. naturally explain concepts.",
    )
    team_balance_analysis: str = Field(
        ...,
        description="Assessment of speaking time fairness across team members and strict anti-monopoly check.",
    )
    individual_feedback: list[IndividualMemberFeedback]
    prototype_portfolio_advisory: list[str] = Field(
        ...,
        description="Ungraded advisory reminders on prototype proof, safety, <=1000 LE budget, +/- error, and 5-10 LOs.",
    )
    judge_questions: list[JudgeQuestion] = Field(..., min_length=10, max_length=10)


class JudgeAnswerFeedback(BaseModel):
    """Structured instant feedback for a student's practice answer in the Judge Q&A simulator."""

    readiness_rating: str = Field(
        ..., description="Strong Defense, Needs Refinement, or Weak / Incomplete."
    )
    answer_summary: str = Field(
        ..., description="Brief summary (or transcript gist if audio) of what the student answered."
    )
    what_worked: str = Field(..., description="Scientifically accurate or persuasive points.")
    missing_or_weak_points: str = Field(
        ..., description="Gaps in evidence, scientific laws, design requirements, or error analysis."
    )
    model_answer_strategy: str = Field(
        ..., description="Concise 30-45 second model response strategy for the exhibition booth."
    )


def _get_streamlit_secret(name: str) -> str:
    """Safely read a secret from Streamlit secrets when deployed on Streamlit Cloud."""
    try:
        import streamlit as st

        val = st.secrets.get(name, "")
        return str(val).strip() if val else ""
    except Exception:
        return ""


def resolve_api_key(override_key: Optional[str] = None) -> str:
    """Resolve Gemini API key from sidebar override, .env/env var, or Streamlit secrets."""
    load_dotenv(override=True)
    raw_key = (
        override_key
        or os.getenv("GEMINI_API_KEY")
        or _get_streamlit_secret("GEMINI_API_KEY")
        or ""
    )
    key = raw_key.strip().strip('"').strip("'")
    if not key or key == "your_gemini_api_key_here":
        raise MissingApiKeyError(
            "GEMINI_API_KEY is missing. Add it to .env, Streamlit Secrets, or enter it in the sidebar."
        )
    return key


def test_api_connection(
    override_key: Optional[str] = None,
    override_model: Optional[str] = None,
) -> tuple[bool, str]:
    """Verify that the configured Gemini API key and model can authenticate and respond."""
    try:
        key = resolve_api_key(override_key)
        model = resolve_model_name(override_model)
        client = genai.Client(api_key=key)
        resp = _generate_with_retry_and_fallback(
            client=client,
            primary_model=model,
            contents=["Reply with OK"],
            config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=8),
        )
        if resp and (resp.text is not None or resp.candidates):
            return True, f"Connected successfully using key `{key[:8]}...`."
        return False, "API responded with an empty payload."
    except Exception as exc:
        return False, str(exc)


def resolve_model_name(override_model: Optional[str] = None) -> str:
    """Resolve Gemini model name from override, .env, Streamlit secrets, or default."""
    load_dotenv(override=True)
    model = (
        override_model
        or os.getenv("GEMINI_MODEL")
        or _get_streamlit_secret("GEMINI_MODEL")
        or DEFAULT_MODEL
    ).strip()
    return model or "gemini-3.5-flash-lite"


def _upload_and_wait(
    client: genai.Client,
    media: ProcessedMedia,
    display_name: str,
    timeout_seconds: int = 240,
    status_callback: Optional[Callable[[str], None]] = None,
) -> types.File:
    """Upload a local media file to Gemini File API and poll until ACTIVE."""
    if status_callback:
        status_callback(f"Uploading {display_name} ({media.processed_size_mb:.1f} MB) to Gemini...")

    uploaded = client.files.upload(
        file=str(media.file_path),
        config=types.UploadFileConfig(
            mime_type=media.mime_type,
            display_name=display_name,
        ),
    )

    deadline = time.monotonic() + timeout_seconds
    current = uploaded
    while current.state == types.FileState.PROCESSING:
        if time.monotonic() > deadline:
            raise FileUploadTimeoutError(
                f"Timed out waiting for '{display_name}' to finish processing on Gemini File API."
            )
        if status_callback:
            status_callback(f"Waiting for Gemini to process {display_name}...")
        time.sleep(2.5)
        current = client.files.get(name=current.name)

    if current.state == types.FileState.FAILED:
        error_msg = getattr(getattr(current, "error", None), "message", None) or "Unknown file processing failure."
        raise EvaluationError(f"Gemini File API failed to process '{display_name}': {error_msg}")

    if current.state != types.FileState.ACTIVE:
        raise EvaluationError(
            f"Unexpected file state '{current.state}' for '{display_name}'."
        )

    return current


def _cleanup_remote_files(client: genai.Client, remote_files: list[types.File]) -> None:
    """Best-effort deletion of uploaded files from Gemini File API for privacy."""
    for f in remote_files:
        if f and getattr(f, "name", None):
            try:
                client.files.delete(name=f.name)
            except Exception:
                pass


FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.6-flash",
]


def _is_transient_or_unavailable(exc: Exception) -> bool:
    """Return True if the Gemini API error is a transient overload/rate-limit or unavailable model."""
    msg = str(exc).upper()
    return any(
        token in msg
        for token in (
            "503",
            "UNAVAILABLE",
            "HIGH DEMAND",
            "429",
            "RESOURCE_EXHAUSTED",
            "500",
            "INTERNAL",
            "404",
            "NOT_FOUND",
            "DEADLINE_EXCEEDED",
            "TIMEOUT",
        )
    )


def _generate_with_retry_and_fallback(
    client: genai.Client,
    primary_model: str,
    contents: list,
    config: types.GenerateContentConfig,
    status_callback: Optional[Callable[[str], None]] = None,
) -> types.GenerateContentResponse:
    """Call generate_content with exponential backoff retries and fallback models on 503/429/404."""
    candidates = [primary_model] + [m for m in FALLBACK_MODELS if m != primary_model]
    last_exc: Optional[Exception] = None

    for idx, candidate in enumerate(candidates):
        max_attempts = 3 if idx < 2 else 2
        for attempt in range(1, max_attempts + 1):
            try:
                if status_callback and (idx > 0 or attempt > 1):
                    status_callback(
                        f"Retrying with model '{candidate}' (attempt {attempt}/{max_attempts})..."
                    )
                return client.models.generate_content(
                    model=candidate,
                    contents=contents,
                    config=config,
                )
            except Exception as exc:
                last_exc = exc
                if not _is_transient_or_unavailable(exc):
                    raise
                msg_upper = str(exc).upper()
                if "404" in msg_upper or "NOT_FOUND" in msg_upper:
                    break
                if attempt < max_attempts:
                    delay = 2.0 * attempt
                    if status_callback:
                        status_callback(
                            f"Model '{candidate}' is busy (high demand); retrying in {int(delay)}s..."
                        )
                    time.sleep(delay)

    raise EvaluationError(f"Evaluation failed across all available models: {last_exc}")


def _round_half(val: float, max_weight: int) -> float:
    clamped = max(0.0, min(float(max_weight), float(val)))
    return round(clamped * 2.0) / 2.0


def _normalize_scores_for_scope(
    result: CapstoneEvaluation,
    scope: EvaluationScope,
) -> CapstoneEvaluation:
    """Round criterion scores to 0.5 and normalize overall_score to match the active evaluation scope."""
    if scope == "poster_only":
        poster_sum = 0.0
        for item in result.rubric_breakdown:
            if "presentation" in item.criterion.lower():
                item.score = 0.0
            else:
                item.score = _round_half(item.score, item.weight)
                poster_sum += item.score
        result.overall_score = max(0, min(100, round((poster_sum / 90.0) * 100.0)))
        return result

    if scope in ("presentation_video_only", "presentation_audio_only"):
        pres_item = None
        for item in result.rubric_breakdown:
            if "presentation" in item.criterion.lower():
                item.score = _round_half(item.score, item.weight)
                pres_item = item
            else:
                item.score = 0.0
        if pres_item is not None:
            result.overall_score = max(0, min(100, round((pres_item.score / 10.0) * 100.0)))
            result.overall_proficiency = pres_item.proficiency_level
        return result

    total = 0.0
    for item in result.rubric_breakdown:
        item.score = _round_half(item.score, item.weight)
        total += item.score
    result.overall_score = max(0, min(100, round(total)))
    return result


def determine_evaluation_scope(
    poster_media: Optional[ProcessedMedia],
    presentation_media: Optional[ProcessedMedia],
) -> EvaluationScope:
    """Resolve the active evaluation scope from provided poster/presentation media."""
    if poster_media is not None and presentation_media is not None:
        return "full_audio" if presentation_media.is_audio_only else "full_video"
    if poster_media is not None:
        return "poster_only"
    if presentation_media is not None:
        return (
            "presentation_audio_only"
            if presentation_media.is_audio_only
            else "presentation_video_only"
        )
    raise EvaluationError("Please upload at least a Project Poster or a Presentation recording.")


def evaluate_capstone(
    poster_media: Optional[ProcessedMedia] = None,
    presentation_media: Optional[ProcessedMedia] = None,
    challenge_media: Optional[ProcessedMedia] = None,
    challenge_text: Optional[str] = None,
    language: str = "Arabic (with English STEM terms)",
    team_members: Optional[str] = None,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
    status_callback: Optional[Callable[[str], None]] = None,
) -> CapstoneEvaluation:
    """Upload poster, presentation, and/or Capstone Challenge to Gemini File API, run evaluation, and delete remote files."""
    scope = determine_evaluation_scope(poster_media, presentation_media)
    resolved_key = resolve_api_key(api_key)
    resolved_model = resolve_model_name(model_name)

    client = genai.Client(api_key=resolved_key)
    remote_files: list[types.File] = []

    try:
        contents: list = []
        merged_challenge_text = (challenge_text or "").strip()

        # Attach official_rubric.pdf directly if present in the project folder.
        if RUBRIC_PDF_PATH.exists():
            contents.append(
                types.Part.from_bytes(
                    data=RUBRIC_PDF_PATH.read_bytes(),
                    mime_type="application/pdf",
                )
            )

        if challenge_media is not None:
            if challenge_media.mime_type == "text/plain":
                file_txt = challenge_media.file_path.read_text(encoding="utf-8", errors="ignore").strip()
                if file_txt:
                    merged_challenge_text = (
                        f"{merged_challenge_text}\n\n{file_txt}".strip()
                        if merged_challenge_text
                        else file_txt
                    )
            else:
                challenge_file = _upload_and_wait(
                    client,
                    challenge_media,
                    display_name="capstone_challenge",
                    timeout_seconds=120,
                    status_callback=status_callback,
                )
                remote_files.append(challenge_file)
                contents.append(challenge_file)

        if poster_media is not None:
            poster_file = _upload_and_wait(
                client,
                poster_media,
                display_name="capstone_poster",
                timeout_seconds=120,
                status_callback=status_callback,
            )
            remote_files.append(poster_file)
            contents.append(poster_file)

        if presentation_media is not None:
            pres_file = _upload_and_wait(
                client,
                presentation_media,
                display_name="capstone_presentation",
                timeout_seconds=300,
                status_callback=status_callback,
            )
            remote_files.append(pres_file)
            contents.append(pres_file)

        if status_callback:
            scope_labels = {
                "poster_only": "poster only",
                "presentation_video_only": "presentation video only",
                "presentation_audio_only": "presentation audio only",
                "full_video": "poster & video presentation",
                "full_audio": "poster & audio presentation",
            }
            chal_suffix = " + Capstone Challenge" if (challenge_media or merged_challenge_text) else ""
            status_callback(
                f"Analyzing {scope_labels[scope]}{chal_suffix} against Official Rubric using {resolved_model}..."
            )

        has_challenge = bool(challenge_media is not None or merged_challenge_text)
        system_prompt = build_evaluation_system_prompt(
            language=language,
            scope=scope,
            has_challenge=has_challenge,
        )
        user_prompt = build_evaluation_user_prompt(
            team_members=team_members,
            scope=scope,
            challenge_text=merged_challenge_text or None,
        )
        contents.append(user_prompt)

        response = _generate_with_retry_and_fallback(
            client=client,
            primary_model=resolved_model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                response_mime_type="application/json",
                response_schema=CapstoneEvaluation,
                temperature=0.0,
                top_p=0.1,
                top_k=1,
                seed=42,
            ),
            status_callback=status_callback,
        )

        parsed: Optional[CapstoneEvaluation] = None
        if isinstance(response.parsed, CapstoneEvaluation):
            parsed = response.parsed
        elif response.text:
            parsed = CapstoneEvaluation.model_validate_json(response.text)

        if parsed is None:
            raise EvaluationError("Gemini returned an empty evaluation response.")

        return _normalize_scores_for_scope(parsed, scope)

    except (MissingApiKeyError, FileUploadTimeoutError, EvaluationError):
        raise
    except Exception as exc:
        raise EvaluationError(f"Evaluation failed: {exc}") from exc
    finally:
        if remote_files and status_callback:
            status_callback("Cleaning up temporary media files from Gemini File API...")
        _cleanup_remote_files(client, remote_files)


def evaluate_judge_answer(
    evaluation: CapstoneEvaluation,
    question: JudgeQuestion,
    answer_text: Optional[str] = None,
    audio_bytes: Optional[bytes] = None,
    audio_mime_type: str = "audio/wav",
    language: str = "Arabic (with English STEM terms)",
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
) -> JudgeAnswerFeedback:
    """Evaluate a student's typed or audio-recorded answer to a specific Capstone Judge question."""
    has_text = bool(answer_text and answer_text.strip())
    has_audio = bool(audio_bytes and len(audio_bytes) > 1024)
    if audio_bytes is not None and not has_audio and not has_text:
        raise EvaluationError(
            "Recorded audio was too short or empty. Please speak clearly for at least 2 seconds, "
            "check microphone permissions (localhost/HTTPS required), or type/upload your answer."
        )
    if not has_text and not has_audio:
        raise EvaluationError("Please type an answer or record/upload audio before clicking Evaluate Answer.")

    resolved_key = resolve_api_key(api_key)
    resolved_model = resolve_model_name(model_name)
    client = genai.Client(api_key=resolved_key)

    rubric_snapshot = "\n".join(
        f"- {item.criterion} ({item.score}/{item.weight}, {item.proficiency_level}): Gaps: {item.gaps_and_fixes}"
        for item in evaluation.rubric_breakdown
    )

    context_prompt = (
        f"PROJECT EVALUATION CONTEXT:\n"
        f"Overall Score: {evaluation.overall_score}/100 ({evaluation.overall_proficiency})\n"
        f"Rubric Summary:\n{rubric_snapshot}\n\n"
        f"JUDGE QUESTION ({question.category}):\n{question.question}\n"
        f"Targeted Project Gap: {question.targeted_gap}\n\n"
    )

    contents: list = []
    remote_files: list[types.File] = []
    temp_audio_path: Optional[Path] = None

    try:
        if has_audio and audio_bytes is not None:
            ext_map = {
                "audio/wav": ".wav",
                "audio/x-wav": ".wav",
                "audio/mpeg": ".mp3",
                "audio/mp3": ".mp3",
                "audio/mp4": ".m4a",
                "audio/webm": ".webm",
                "audio/ogg": ".ogg",
            }
            suffix = ext_map.get(audio_mime_type.lower(), ".wav")
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, prefix="capstone_qa_") as tmp:
                tmp.write(audio_bytes)
                temp_audio_path = Path(tmp.name)

            audio_media = ProcessedMedia(
                file_path=temp_audio_path,
                mime_type=audio_mime_type or "audio/wav",
                is_audio_only=True,
                original_size_mb=len(audio_bytes) / (1024 * 1024),
                processed_size_mb=len(audio_bytes) / (1024 * 1024),
            )
            uploaded_audio = _upload_and_wait(
                client,
                audio_media,
                display_name="capstone_qa_answer",
                timeout_seconds=120,
            )
            remote_files.append(uploaded_audio)
            contents.append(uploaded_audio)
            context_prompt += (
                "The student recorded their oral response in the attached audio clip. "
                "Listen carefully to their spoken answer (Arabic or English)"
            )
            if has_text and answer_text:
                context_prompt += f" and also consider their written notes: {answer_text.strip()}"
            context_prompt += "."
        elif answer_text:
            context_prompt += f"STUDENT'S ANSWER:\n{answer_text.strip()}"

        contents.append(context_prompt)

        response = _generate_with_retry_and_fallback(
            client=client,
            primary_model=resolved_model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=build_judge_qa_system_prompt(language=language),
                response_mime_type="application/json",
                response_schema=JudgeAnswerFeedback,
                temperature=0.0,
                top_p=0.1,
                top_k=1,
                seed=42,
            ),
        )

        if isinstance(response.parsed, JudgeAnswerFeedback):
            return response.parsed
        if response.text:
            return JudgeAnswerFeedback.model_validate_json(response.text)

        raise EvaluationError("Gemini returned an empty judge feedback response.")
    except (MissingApiKeyError, FileUploadTimeoutError, EvaluationError):
        raise
    except Exception as exc:
        raise EvaluationError(f"Judge Q&A evaluation failed: {exc}") from exc
    finally:
        _cleanup_remote_files(client, remote_files)
        if temp_audio_path and temp_audio_path.exists():
            try:
                temp_audio_path.unlink(missing_ok=True)
            except OSError:
                pass


def transcribe_audio(
    audio_bytes: bytes,
    audio_mime_type: str = "audio/wav",
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
) -> str:
    """Transcribe spoken student answer (Arabic or English with STEM terms) into plain text."""
    if not audio_bytes or len(audio_bytes) <= 1024:
        raise EvaluationError("Recorded audio was too short or empty. Please speak clearly for at least 1–2 seconds.")

    resolved_key = resolve_api_key(api_key)
    resolved_model = resolve_model_name(model_name)
    client = genai.Client(api_key=resolved_key)

    temp_audio_path: Optional[Path] = None
    remote_files: list[types.File] = []

    try:
        ext_map = {
            "audio/wav": ".wav",
            "audio/x-wav": ".wav",
            "audio/mpeg": ".mp3",
            "audio/mp3": ".mp3",
            "audio/mp4": ".m4a",
            "audio/webm": ".webm",
            "audio/ogg": ".ogg",
        }
        suffix = ext_map.get(audio_mime_type.lower(), ".wav")
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, prefix="capstone_stt_") as tmp:
            tmp.write(audio_bytes)
            temp_audio_path = Path(tmp.name)

        audio_media = ProcessedMedia(
            file_path=temp_audio_path,
            mime_type=audio_mime_type or "audio/wav",
            is_audio_only=True,
            original_size_mb=len(audio_bytes) / (1024 * 1024),
            processed_size_mb=len(audio_bytes) / (1024 * 1024),
        )
        uploaded = _upload_and_wait(
            client,
            audio_media,
            display_name="capstone_qa_voice",
            timeout_seconds=90,
        )
        remote_files.append(uploaded)

        prompt = (
            "Transcribe the spoken audio accurately word-for-word. "
            "If the speaker speaks Arabic, write in Arabic and keep any English STEM terms in English. "
            "If the speaker speaks English, write in English. "
            "Return ONLY the clean transcript text with no commentary or labels. "
            "If the audio is silent or unintelligible, return an empty string."
        )
        response = _generate_with_retry_and_fallback(
            client=client,
            primary_model=resolved_model,
            contents=[uploaded, prompt],
            config=types.GenerateContentConfig(temperature=0.0, seed=42),
        )
        return (response.text or "").strip()
    except (MissingApiKeyError, FileUploadTimeoutError, EvaluationError):
        raise
    except Exception as exc:
        raise EvaluationError(f"Voice transcription failed: {exc}") from exc
    finally:
        _cleanup_remote_files(client, remote_files)
        if temp_audio_path and temp_audio_path.exists():
            try:
                temp_audio_path.unlink(missing_ok=True)
            except OSError:
                pass
