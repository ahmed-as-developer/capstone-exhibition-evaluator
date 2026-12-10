"""Media validation, compression, PDF/image preparation, and temp-file cleanup."""

from __future__ import annotations

import mimetypes
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

from PIL import Image, UnidentifiedImageError

POSTER_EXTENSIONS = {".png", ".jpg", ".jpeg", ".pdf"}
CHALLENGE_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".txt"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a"}

VIDEO_COMPRESSION_THRESHOLD_BYTES = 20 * 1024 * 1024  # 20 MB

MIME_OVERRIDES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".pdf": "application/pdf",
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".txt": "text/plain",
}


class MediaProcessingError(Exception):
    """Raised when an uploaded media file is invalid or unsupported."""


@dataclass
class ProcessedMedia:
    """Represents a prepared local media file ready for Gemini File API upload."""

    file_path: Path
    mime_type: str
    is_audio_only: bool = False
    original_size_mb: float = 0.0
    processed_size_mb: float = 0.0
    was_compressed: bool = False
    notes: list[str] = field(default_factory=list)
    temp_paths: list[Path] = field(default_factory=list)


def _get_extension(filename: str) -> str:
    return Path(filename).suffix.lower()


def _resolve_mime_type(filename: str, fallback: str = "application/octet-stream") -> str:
    ext = _get_extension(filename)
    if ext in MIME_OVERRIDES:
        return MIME_OVERRIDES[ext]
    guessed, _ = mimetypes.guess_type(filename)
    return guessed or fallback


def _find_ffmpeg() -> Optional[str]:
    """Locate ffmpeg binary on PATH, or via imageio-ffmpeg if available."""
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        return ffmpeg_path
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _write_temp_bytes(data: bytes, suffix: str) -> Path:
    """Write bytes to a named temporary file and return its Path."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, prefix="capstone_") as tmp:
        tmp.write(data)
        return Path(tmp.name)


def prepare_poster(filename: str, data: bytes) -> ProcessedMedia:
    """Validate and prepare a poster (PNG, JPG, JPEG, or PDF) for Gemini upload."""
    if not data:
        raise MediaProcessingError("The uploaded poster file is empty.")

    ext = _get_extension(filename)
    if ext not in POSTER_EXTENSIONS:
        raise MediaProcessingError(
            f"Unsupported poster format '{ext}'. Please upload PNG, JPG, JPEG, or PDF."
        )

    orig_mb = len(data) / (1024 * 1024)
    raw_path = _write_temp_bytes(data, suffix=ext)
    temp_paths = [raw_path]
    notes: list[str] = []

    if ext == ".pdf":
        # Prefer high-DPI PNG render of page 1 if PyMuPDF is installed; otherwise upload PDF directly.
        try:
            import fitz  # type: ignore

            doc = fitz.open(raw_path)
            if len(doc) == 0:
                doc.close()
                raise MediaProcessingError("The uploaded PDF poster has 0 pages.")
            page = doc[0]
            pix = page.get_pixmap(dpi=220)
            png_path = Path(tempfile.NamedTemporaryFile(delete=False, suffix=".png", prefix="capstone_poster_").name)
            pix.save(str(png_path))
            doc.close()
            temp_paths.append(png_path)
            notes.append("Converted first page of PDF poster to high-resolution PNG (220 DPI).")
            return ProcessedMedia(
                file_path=png_path,
                mime_type="image/png",
                original_size_mb=orig_mb,
                processed_size_mb=png_path.stat().st_size / (1024 * 1024),
                notes=notes,
                temp_paths=temp_paths,
            )
        except ImportError:
            notes.append("PDF poster will be uploaded directly to Gemini File API.")
            return ProcessedMedia(
                file_path=raw_path,
                mime_type="application/pdf",
                original_size_mb=orig_mb,
                processed_size_mb=orig_mb,
                notes=notes,
                temp_paths=temp_paths,
            )
        except MediaProcessingError:
            cleanup_temp_files(temp_paths)
            raise
        except Exception as exc:
            notes.append(f"PDF rasterization skipped ({exc}); uploading PDF directly.")
            return ProcessedMedia(
                file_path=raw_path,
                mime_type="application/pdf",
                original_size_mb=orig_mb,
                processed_size_mb=orig_mb,
                notes=notes,
                temp_paths=temp_paths,
            )

    # Validate image integrity using Pillow
    try:
        with Image.open(raw_path) as img:
            img.verify()
    except (UnidentifiedImageError, OSError) as exc:
        cleanup_temp_files(temp_paths)
        raise MediaProcessingError(f"Invalid or corrupted poster image: {exc}") from exc

    return ProcessedMedia(
        file_path=raw_path,
        mime_type=_resolve_mime_type(filename, "image/png"),
        original_size_mb=orig_mb,
        processed_size_mb=orig_mb,
        notes=notes,
        temp_paths=temp_paths,
    )


def prepare_challenge(filename: str, data: bytes) -> ProcessedMedia:
    """Validate and prepare a Capstone Challenge document (PDF, PNG, JPG, JPEG, or TXT)."""
    if not data:
        raise MediaProcessingError("The uploaded Capstone Challenge file is empty.")

    ext = _get_extension(filename)
    if ext not in CHALLENGE_EXTENSIONS:
        raise MediaProcessingError(
            f"Unsupported challenge format '{ext}'. Please upload PDF, PNG, JPG, JPEG, or TXT."
        )

    orig_mb = len(data) / (1024 * 1024)
    raw_path = _write_temp_bytes(data, suffix=ext)
    temp_paths = [raw_path]

    if ext in {".png", ".jpg", ".jpeg"}:
        try:
            with Image.open(raw_path) as img:
                img.verify()
        except (UnidentifiedImageError, OSError) as exc:
            cleanup_temp_files(temp_paths)
            raise MediaProcessingError(f"Invalid or corrupted challenge image: {exc}") from exc

    return ProcessedMedia(
        file_path=raw_path,
        mime_type=_resolve_mime_type(filename, "application/pdf"),
        original_size_mb=orig_mb,
        processed_size_mb=orig_mb,
        notes=["Capstone Challenge document attached for grounded evaluation & Judge Q&A."],
        temp_paths=temp_paths,
    )


def prepare_presentation(filename: str, data: bytes) -> ProcessedMedia:
    """Validate and prepare a presentation video or audio file, compressing large videos (>20MB)."""
    if not data:
        raise MediaProcessingError("The uploaded presentation file is empty.")

    ext = _get_extension(filename)
    if ext not in VIDEO_EXTENSIONS and ext not in AUDIO_EXTENSIONS:
        raise MediaProcessingError(
            f"Unsupported presentation format '{ext}'. "
            "Supported video: MP4, MOV, WEBM. Supported audio: MP3, WAV, M4A."
        )

    is_audio = ext in AUDIO_EXTENSIONS
    orig_bytes = len(data)
    orig_mb = orig_bytes / (1024 * 1024)
    raw_path = _write_temp_bytes(data, suffix=ext)
    temp_paths = [raw_path]
    notes: list[str] = []

    if is_audio:
        notes.append("Audio-only presentation mode active (low-bandwidth friendly).")
        return ProcessedMedia(
            file_path=raw_path,
            mime_type=_resolve_mime_type(filename, "audio/mpeg"),
            is_audio_only=True,
            original_size_mb=orig_mb,
            processed_size_mb=orig_mb,
            notes=notes,
            temp_paths=temp_paths,
        )

    # Video handling: compress if > 20MB and ffmpeg is available
    if orig_bytes > VIDEO_COMPRESSION_THRESHOLD_BYTES:
        ffmpeg_bin = _find_ffmpeg()
        if not ffmpeg_bin:
            notes.append(
                f"Video is {orig_mb:.1f} MB (>20 MB), but ffmpeg was not found; uploading original file."
            )
            return ProcessedMedia(
                file_path=raw_path,
                mime_type=_resolve_mime_type(filename, "video/mp4"),
                is_audio_only=False,
                original_size_mb=orig_mb,
                processed_size_mb=orig_mb,
                was_compressed=False,
                notes=notes,
                temp_paths=temp_paths,
            )

        compressed_path = Path(
            tempfile.NamedTemporaryFile(delete=False, suffix=".mp4", prefix="capstone_480p_").name
        )
        temp_paths.append(compressed_path)

        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(raw_path),
            "-vf",
            "scale=-2:480",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "28",
            "-c:a",
            "aac",
            "-b:a",
            "64k",
            "-movflags",
            "+faststart",
            str(compressed_path),
        ]

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
            if (
                result.returncode == 0
                and compressed_path.exists()
                and compressed_path.stat().st_size > 0
            ):
                comp_mb = compressed_path.stat().st_size / (1024 * 1024)
                notes.append(
                    f"Compressed video from {orig_mb:.1f} MB to {comp_mb:.1f} MB (480p) for faster upload."
                )
                return ProcessedMedia(
                    file_path=compressed_path,
                    mime_type="video/mp4",
                    is_audio_only=False,
                    original_size_mb=orig_mb,
                    processed_size_mb=comp_mb,
                    was_compressed=True,
                    notes=notes,
                    temp_paths=temp_paths,
                )
            notes.append(
                "Video compression failed; falling back to uploading the original video file."
            )
        except Exception as exc:
            notes.append(
                f"Video compression skipped ({exc}); falling back to uploading the original video."
            )

    return ProcessedMedia(
        file_path=raw_path,
        mime_type=_resolve_mime_type(filename, "video/mp4"),
        is_audio_only=False,
        original_size_mb=orig_mb,
        processed_size_mb=orig_mb,
        was_compressed=False,
        notes=notes,
        temp_paths=temp_paths,
    )


def cleanup_temp_files(paths: Iterable[Path]) -> None:
    """Safely delete temporary files on disk, ignoring missing files or OS lock errors."""
    for path in paths:
        try:
            if path and Path(path).exists():
                Path(path).unlink(missing_ok=True)
        except OSError:
            pass
