"""Speech-to-text port. Business code depends on this, not on a vendor client."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class TranscriptionOptions:
    """Options for one audio slice. ``language`` is an ISO 639-1 code, or None to detect it."""

    model: str
    language: str | None
    timeout_seconds: float
    provider_order: tuple[str, ...] = ()


@dataclass(frozen=True)
class TimedWord:
    word: str
    start: float
    end: float
    confidence: float = 1.0


@dataclass(frozen=True)
class TimedSegment:
    text: str
    start: float
    end: float
    words: tuple[TimedWord, ...] = ()


@dataclass(frozen=True)
class TranscriptionResult:
    """One slice, with times relative to the start of that slice."""

    text: str
    language: str | None
    segments: tuple[TimedSegment, ...]


class SpeechTranscriber(Protocol):
    """Vendor operation: transcribe one audio payload. Callers own chunking and retries of the job."""

    async def transcribe(self, audio: bytes, options: TranscriptionOptions) -> TranscriptionResult:
        """Transcribe ``audio`` (encoded bytes, not a path)."""


class TranscriptionError(RuntimeError):
    """The provider could not transcribe this audio after its own retries."""
