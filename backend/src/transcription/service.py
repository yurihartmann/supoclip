"""Chunk a recording, transcribe each slice, and stitch the results.

Ffmpeg work runs in a thread. HTTP stays on the event loop. The vendor client
is injected; this module only knows ``SpeechTranscriber.transcribe``.
"""

from __future__ import annotations

import asyncio
import logging
import tempfile
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from ..media.ffmpeg import ffprobe_duration, run_ffmpeg_command
from ..utils.async_helpers import run_in_thread
from .chunks import MAX_CHUNK_BYTES, chunk_bounds, merge_results, offset_result
from .openrouter_client import OpenRouterSpeechClient, language_code
from .port import SpeechTranscriber, TranscriptionError, TranscriptionOptions, TranscriptionResult

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, str, str], Awaitable[None]]
_MP3_BITRATE = "40k"
_MP3_RATE = "16000"


def build_openrouter_transcriber(api_key: str) -> SpeechTranscriber:
    """Composition root for the OpenRouter speech client."""
    return OpenRouterSpeechClient(api_key)


async def transcribe_chunks(
    bounds: list[tuple[float, float]],
    extract: Callable[[float, float], Awaitable[bytes]],
    transcriber: SpeechTranscriber,
    options: TranscriptionOptions,
    *,
    concurrency: int,
    on_progress: Callable[[int, int], Awaitable[None]] | None = None,
) -> dict[str, Any]:
    """Transcribe each ``(start, length)`` slice and merge onto one timeline."""
    total = len(bounds)
    if total == 0:
        raise TranscriptionError("No audio to transcribe")
    semaphore = asyncio.Semaphore(max(1, concurrency))
    done = 0
    progress_lock = asyncio.Lock()
    merged: list[TranscriptionResult | None] = [None] * total

    async def run_one(index: int, start: float, length: float) -> None:
        nonlocal done
        async with semaphore:
            audio = await extract(start, length)
            if len(audio) > MAX_CHUNK_BYTES:
                raise TranscriptionError(
                    f"Audio slice is {len(audio)} bytes, over the {MAX_CHUNK_BYTES} byte transcription limit"
                )
            result = await transcriber.transcribe(audio, options)
            merged[index] = offset_result(result, start)
        async with progress_lock:
            done += 1
            if on_progress is not None:
                await on_progress(done, total)

    await asyncio.gather(*(run_one(index, start, length) for index, (start, length) in enumerate(bounds)))
    parts = [part for part in merged if part is not None]
    if len(parts) != total:
        raise TranscriptionError("A transcription slice did not return")
    return merge_results(parts)


async def transcribe_with_openrouter(
    video_path: Path,
    config: Any,
    progress_callback: ProgressCallback | None = None,
) -> str:
    """Transcribe ``video_path`` with OpenRouter, or local Whisper when that fails and fallback is on.

    The returned text and the cached word timings match the local Whisper path.
    """
    from ..media.transcription import (
        _get_transcript_with_whisper,
        cache_transcript_data,
        format_transcript_for_analysis,
    )
    from ..transcription_profile import transcription_profile

    try:
        whisper_result = await _transcribe_file(video_path, config, progress_callback)
    except Exception:
        if not getattr(config, "transcription_fallback_to_local", True):
            logger.error("OpenRouter speech-to-text failed and local fallback is off")
            raise
        logger.exception(
            "OpenRouter speech-to-text failed; falling back to local Whisper for the whole job"
        )
        if progress_callback is not None:
            await progress_callback(30, "Transcribing locally after the speech service failed...", "processing")
        return await run_in_thread(_get_transcript_with_whisper, video_path, config)

    formatted = format_transcript_for_analysis(whisper_result)
    cache_transcript_data(video_path, whisper_result, profile=transcription_profile(config))
    text = "\n".join(formatted)
    logger.info("OpenRouter transcript formatted: %d segments, %d chars", len(formatted), len(text))
    return text


async def _transcribe_file(
    video_path: Path,
    config: Any,
    progress_callback: ProgressCallback | None,
) -> dict[str, Any]:
    duration = await run_in_thread(ffprobe_duration, video_path)
    bounds = chunk_bounds(duration, int(getattr(config, "openrouter_stt_chunk_seconds", 600)))
    options = TranscriptionOptions(
        model=str(getattr(config, "openrouter_stt_model", "openai/whisper-large-v3-turbo")),
        language=language_code(getattr(config, "transcription_language", "") or None),
        timeout_seconds=float(getattr(config, "openrouter_stt_timeout_seconds", 120)),
        provider_order=tuple(getattr(config, "openrouter_stt_provider_order", ()) or ()),
    )
    transcriber = build_openrouter_transcriber(str(getattr(config, "openrouter_api_key", "") or ""))

    async def extract(start: float, length: float) -> bytes:
        return await run_in_thread(_extract_mp3_slice, video_path, start, length, options.timeout_seconds)

    async def on_progress(done: int, total: int) -> None:
        logger.info("OpenRouter transcribed slice %d/%d", done, total)
        if progress_callback is not None:
            await progress_callback(30, f"Transcribing audio ({done}/{total})...", "processing")

    logger.info(
        "Starting OpenRouter transcription with %s (%d slices, language %s, providers %s)",
        options.model, len(bounds), options.language or "auto",
        ",".join(options.provider_order) or "openrouter",
    )
    return await transcribe_chunks(
        bounds, extract, transcriber, options,
        concurrency=int(getattr(config, "openrouter_stt_concurrency", 2)),
        on_progress=on_progress,
    )


def _extract_mp3_slice(video_path: Path, start: float, length: float, timeout_seconds: float) -> bytes:
    """Mono 16 kHz speech mp3. Ten minutes at 40 kbps is a few megabytes, under the 25 MB cap."""
    with tempfile.TemporaryDirectory(prefix="supoclip_stt_") as temp:
        target = Path(temp) / "slice.mp3"
        command = [
            "ffmpeg", "-y", "-nostdin",
            "-ss", f"{max(0.0, start):.3f}",
            "-t", f"{max(0.1, length):.3f}",
            "-i", str(video_path),
            "-vn", "-ac", "1", "-ar", _MP3_RATE,
            "-b:a", _MP3_BITRATE,
            "-f", "mp3",
            str(target),
        ]
        result = run_ffmpeg_command(command, timeout=max(60, int(timeout_seconds)))
        if result.returncode != 0 or not target.is_file() or target.stat().st_size == 0:
            raise TranscriptionError("Could not extract audio for transcription")
        return target.read_bytes()
