"""Pure helpers: slice a recording and stitch vendor transcripts onto one timeline."""

from __future__ import annotations

from .port import TimedSegment, TimedWord, TranscriptionResult

# OpenRouter's multipart cap is 25 MB. Base64 expands by 4/3, so the mp3 itself
# stays under 18 MB and the JSON body stays under that cap.
MAX_CHUNK_BYTES = 18_000_000


def chunk_bounds(duration_seconds: float, chunk_seconds: int) -> list[tuple[float, float]]:
    """``(start, length)`` slices covering ``duration_seconds``. The last slice is shorter."""
    if duration_seconds <= 0:
        return [(0.0, 0.1)]
    size = max(1, int(chunk_seconds))
    bounds: list[tuple[float, float]] = []
    start = 0.0
    while start < duration_seconds - 0.05:
        length = min(float(size), duration_seconds - start)
        bounds.append((start, max(0.1, length)))
        start += float(size)
    return bounds or [(0.0, duration_seconds)]


def offset_result(result: TranscriptionResult, origin_seconds: float) -> TranscriptionResult:
    """Move every segment and word time onto the source timeline."""
    origin = float(origin_seconds)
    return TranscriptionResult(
        text=result.text,
        language=result.language,
        segments=tuple(_offset_segment(segment, origin) for segment in result.segments),
    )


def merge_results(parts: list[TranscriptionResult]) -> dict:
    """Whisper-shaped dict: segments in seconds, words nested, ``probability`` on each word.

    ``format_transcript_for_analysis`` and ``_whisper_result_to_transcript_data``
    both read this shape, so captions and clip selection stay on the existing path.
    """
    segments: list[dict] = []
    texts: list[str] = []
    language = None
    for part in parts:
        if language is None and part.language:
            language = part.language
        if part.text.strip():
            texts.append(part.text.strip())
        for segment in part.segments:
            segments.append(_segment_dict(segment))
    return {
        "text": " ".join(texts),
        "language": language,
        "segments": segments,
    }


def _offset_segment(segment: TimedSegment, origin: float) -> TimedSegment:
    return TimedSegment(
        text=segment.text,
        start=segment.start + origin,
        end=segment.end + origin,
        words=tuple(
            TimedWord(
                word=word.word,
                start=word.start + origin,
                end=word.end + origin,
                confidence=word.confidence,
            )
            for word in segment.words
        ),
    )


def _segment_dict(segment: TimedSegment) -> dict:
    return {
        "start": segment.start,
        "end": segment.end,
        "text": segment.text,
        "words": [
            {
                "word": word.word,
                "start": word.start,
                "end": word.end,
                "probability": word.confidence,
            }
            for word in segment.words
        ],
    }
