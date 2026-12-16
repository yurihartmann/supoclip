"""OpenRouter speech-to-text client.

Request shape, verified against the Speech-to-Text guide
(https://openrouter.ai/docs/guides/overview/multimodal/stt):

``POST https://openrouter.ai/api/v1/audio/transcriptions``
``Authorization: Bearer <key>`` and ``Content-Type: application/json``

.. code-block:: json

    {
      "model": "openai/whisper-large-v3-turbo",
      "input_audio": {"data": "<base64 raw bytes>", "format": "mp3"},
      "language": "pt",
      "response_format": "verbose_json",
      "timestamp_granularities": ["segment", "word"]
    }

An optional ``provider.order`` list pins provider priority. Omitting it leaves
routing to OpenRouter. The speech-to-text guide documents ``provider.order``.

``verbose_json`` returns ``text``, ``language``, ``segments`` (``start``, ``end``,
``text``) and, with word granularity, a ``words`` array (``word``, ``start``,
``end``). Words may sit on each segment or only at the top level.
"""

from __future__ import annotations

import asyncio
import base64
import logging
from typing import Any

import httpx

from .port import TimedSegment, TimedWord, TranscriptionError, TranscriptionOptions, TranscriptionResult

logger = logging.getLogger(__name__)

OPENROUTER_STT_URL = "https://openrouter.ai/api/v1/audio/transcriptions"
_RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
_MAX_ATTEMPTS = 3


def language_code(value: str | None) -> str | None:
    """AssemblyAI-style ``pt`` or ``pt_br`` becomes the ISO 639-1 code OpenRouter expects."""
    if not value:
        return None
    base = value.strip().lower().replace("-", "_").split("_", 1)[0]
    return base or None


def parse_verbose_transcript(payload: dict[str, Any]) -> TranscriptionResult:
    """Map an OpenRouter ``verbose_json`` body onto timed segments.

    Top-level ``words`` are placed into the segment that contains each word's start.
    """
    raw_segments = payload.get("segments") if isinstance(payload.get("segments"), list) else []
    raw_words = payload.get("words") if isinstance(payload.get("words"), list) else []
    segments = [_segment_from_json(item) for item in raw_segments if isinstance(item, dict)]
    loose_words = [_word_from_json(item) for item in raw_words if isinstance(item, dict)]
    if loose_words and any(not segment.words for segment in segments):
        segments = _attach_loose_words(segments, loose_words)
    elif loose_words and not segments:
        start = min(word.start for word in loose_words)
        end = max(word.end for word in loose_words)
        segments = [TimedSegment(text=str(payload.get("text") or ""), start=start, end=end, words=tuple(loose_words))]
    language = payload.get("language")
    return TranscriptionResult(
        text=str(payload.get("text") or ""),
        language=str(language) if isinstance(language, str) and language else None,
        segments=tuple(segments),
    )


def _segment_from_json(item: dict[str, Any]) -> TimedSegment:
    words = item.get("words") if isinstance(item.get("words"), list) else []
    return TimedSegment(
        text=str(item.get("text") or ""),
        start=float(item.get("start") or 0),
        end=float(item.get("end") or 0),
        words=tuple(_word_from_json(word) for word in words if isinstance(word, dict)),
    )


def _word_from_json(item: dict[str, Any]) -> TimedWord:
    confidence = item.get("confidence", item.get("probability", 1.0))
    try:
        score = float(confidence)
    except (TypeError, ValueError):
        score = 1.0
    return TimedWord(
        word=str(item.get("word") or item.get("text") or ""),
        start=float(item.get("start") or 0),
        end=float(item.get("end") or 0),
        confidence=score,
    )


def _attach_loose_words(
    segments: list[TimedSegment], words: list[TimedWord]
) -> list[TimedSegment]:
    if not segments:
        return segments
    buckets: list[list[TimedWord]] = [list(segment.words) for segment in segments]
    for word in words:
        index = _segment_index(segments, word.start)
        if not segments[index].words:
            buckets[index].append(word)
    return [
        TimedSegment(text=segment.text, start=segment.start, end=segment.end, words=tuple(buckets[index]))
        for index, segment in enumerate(segments)
    ]


def _segment_index(segments: list[TimedSegment], start: float) -> int:
    for index, segment in enumerate(segments):
        if segment.start <= start < segment.end or start <= segment.start:
            return index
    return len(segments) - 1


class OpenRouterSpeechClient:
    """Infrastructure client. ``transcribe`` is the only operation the application needs."""

    def __init__(self, api_key: str, *, client: httpx.AsyncClient | None = None):
        self._api_key = api_key
        self._client = client

    async def transcribe(self, audio: bytes, options: TranscriptionOptions) -> TranscriptionResult:
        if not self._api_key:
            raise TranscriptionError("OPENROUTER_API_KEY is not set")
        if not audio:
            raise TranscriptionError("OpenRouter transcription received empty audio")
        body: dict[str, Any] = {
            "model": options.model,
            "input_audio": {
                "data": base64.b64encode(audio).decode("ascii"),
                "format": "mp3",
            },
            "response_format": "verbose_json",
            "timestamp_granularities": ["segment", "word"],
        }
        language = language_code(options.language)
        if language:
            body["language"] = language
        if options.provider_order:
            body["provider"] = {"order": list(options.provider_order)}
        payload = await self._post_with_retries(body, options.timeout_seconds)
        if not isinstance(payload, dict):
            raise TranscriptionError("OpenRouter transcription returned a non-object body")
        return parse_verbose_transcript(payload)

    async def _post_with_retries(self, body: dict[str, Any], timeout_seconds: float) -> Any:
        timeout = httpx.Timeout(timeout_seconds)
        owns_client = self._client is None
        client = self._client or httpx.AsyncClient(timeout=timeout)
        try:
            for attempt in range(1, _MAX_ATTEMPTS + 1):
                try:
                    response = await client.post(
                        OPENROUTER_STT_URL,
                        headers={
                            "Authorization": f"Bearer {self._api_key}",
                            "Content-Type": "application/json",
                        },
                        json=body,
                        timeout=timeout,
                    )
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    if attempt == _MAX_ATTEMPTS:
                        raise TranscriptionError("OpenRouter transcription request failed") from exc
                    await asyncio.sleep(_backoff_seconds(attempt, None))
                    continue
                if response.status_code in _RETRYABLE_STATUS:
                    if attempt == _MAX_ATTEMPTS:
                        raise TranscriptionError(
                            f"OpenRouter transcription failed with HTTP {response.status_code}"
                        )
                    logger.warning(
                        "OpenRouter transcription HTTP %s; retrying attempt %s/%s",
                        response.status_code, attempt + 1, _MAX_ATTEMPTS,
                    )
                    await asyncio.sleep(_backoff_seconds(attempt, response.headers.get("retry-after")))
                    continue
                if response.status_code >= 400:
                    raise TranscriptionError(
                        f"OpenRouter transcription failed with HTTP {response.status_code}"
                    )
                try:
                    return response.json()
                except ValueError as exc:
                    raise TranscriptionError("OpenRouter transcription returned invalid JSON") from exc
        finally:
            if owns_client:
                await client.aclose()
        raise TranscriptionError("OpenRouter transcription request failed")


def _backoff_seconds(attempt: int, retry_after: str | None) -> float:
    if retry_after:
        try:
            return min(30.0, max(0.0, float(retry_after)))
        except ValueError:
            pass
    return float(2 ** (attempt - 1))
