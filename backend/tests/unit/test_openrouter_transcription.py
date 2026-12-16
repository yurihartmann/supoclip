"""OpenRouter speech-to-text: chunk offsets, request shape, and local fallback."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest

from src.config import Config
from src.transcription.chunks import chunk_bounds, merge_results, offset_result
from src.transcription.openrouter_client import OpenRouterSpeechClient, parse_verbose_transcript
from src.transcription.port import TimedSegment, TimedWord, TranscriptionError, TranscriptionOptions, TranscriptionResult
from src.transcription.service import transcribe_with_openrouter


def test_unset_provider_is_local_whisper_and_turbo_is_the_default_model(monkeypatch):
    monkeypatch.delenv("TRANSCRIPTION_PROVIDER", raising=False)
    monkeypatch.delenv("OPENROUTER_STT_MODEL", raising=False)
    monkeypatch.delenv("OPENROUTER_STT_PROVIDER_ORDER", raising=False)
    monkeypatch.delenv("OPENROUTER_STT_CHUNK_SECONDS", raising=False)
    monkeypatch.delenv("OPENROUTER_STT_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("OPENROUTER_STT_CONCURRENCY", raising=False)
    monkeypatch.delenv("TRANSCRIPTION_FALLBACK_TO_LOCAL", raising=False)
    cfg = Config()
    assert cfg.transcription_provider == "whisper"
    assert cfg.openrouter_stt_model == "openai/whisper-large-v3-turbo"
    assert cfg.openrouter_stt_provider_order == ()
    assert cfg.openrouter_stt_chunk_seconds == 600
    assert cfg.openrouter_stt_timeout_seconds == 120
    assert cfg.openrouter_stt_concurrency == 2
    assert cfg.transcription_fallback_to_local is True


def test_openrouter_accepts_large_v3_and_a_provider_order(monkeypatch):
    monkeypatch.setenv("TRANSCRIPTION_PROVIDER", "OpenRouter")
    monkeypatch.setenv("OPENROUTER_STT_MODEL", "openai/whisper-large-v3")
    monkeypatch.setenv("OPENROUTER_STT_PROVIDER_ORDER", "groq, deepinfra/us")
    cfg = Config()
    assert cfg.transcription_provider == "openrouter"
    assert cfg.openrouter_stt_model == "openai/whisper-large-v3"
    assert cfg.openrouter_stt_provider_order == ("groq", "deepinfra/us")


def test_local_alias_stays_on_whisper(monkeypatch):
    monkeypatch.setenv("TRANSCRIPTION_PROVIDER", "local")
    assert Config().transcription_provider == "whisper"
    monkeypatch.setenv("TRANSCRIPTION_PROVIDER", "not-a-provider")
    assert Config().transcription_provider == "whisper"
    monkeypatch.setenv("TRANSCRIPTION_PROVIDER", "assemblyai")
    assert Config().transcription_provider == "assemblyai"


def test_chunk_offsets_land_on_the_source_timeline():
    later = TranscriptionResult(
        text="depois",
        language="pt",
        segments=(
            TimedSegment(
                text="depois",
                start=1.0,
                end=1.4,
                words=(TimedWord(word="depois", start=1.0, end=1.4, confidence=0.8),),
            ),
        ),
    )
    merged = merge_results([offset_result(later, 600)])
    word = merged["segments"][0]["words"][0]
    assert word["start"] == 601.0
    assert word["end"] == 601.4
    assert word["probability"] == 0.8
    assert merged["language"] == "pt"
    assert chunk_bounds(1200, 600) == [(0.0, 600.0), (600.0, 600.0)]


def test_top_level_words_attach_to_the_segment_that_contains_them():
    result = parse_verbose_transcript({
        "language": "en",
        "duration": 6.4,
        "text": "Hello there. Hi, how are you?",
        "segments": [
            {"id": 0, "start": 0.0, "end": 1.2, "text": "Hello there."},
            {"id": 1, "start": 1.5, "end": 3.1, "text": "Hi, how are you?"},
        ],
        "words": [
            {"word": "Hello", "start": 0.0, "end": 0.4},
            {"word": "there.", "start": 0.4, "end": 1.2},
            {"word": "Hi,", "start": 1.5, "end": 1.8, "confidence": 0.5},
        ],
    })
    assert [word.word for word in result.segments[0].words] == ["Hello", "there."]
    assert result.segments[1].words[0].confidence == 0.5


def _client(handler) -> OpenRouterSpeechClient:
    return OpenRouterSpeechClient("sk-test", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))


@pytest.mark.asyncio
async def test_request_uses_verbose_json_word_timestamps_and_retries_429(monkeypatch):
    async def no_wait(*_args, **_kwargs):
        return None

    monkeypatch.setattr("src.transcription.openrouter_client.asyncio.sleep", no_wait)
    seen = {"n": 0, "body": None}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["n"] += 1
        seen["body"] = json.loads(request.content)
        assert request.headers["authorization"] == "Bearer sk-test"
        if seen["n"] == 1:
            return httpx.Response(429, headers={"retry-after": "0"})
        return httpx.Response(200, json={
            "text": "olá",
            "language": "pt",
            "segments": [{"start": 0.0, "end": 0.4, "text": "olá", "words": [
                {"word": "olá", "start": 0.0, "end": 0.4, "confidence": 0.9},
            ]}],
        })

    result = await _client(handler).transcribe(
        b"audio",
        TranscriptionOptions(model="openai/whisper-large-v3-turbo", language="pt_br", timeout_seconds=30),
    )
    body = seen["body"]
    assert seen["n"] == 2
    assert body["model"] == "openai/whisper-large-v3-turbo"
    assert body["language"] == "pt"
    assert body["response_format"] == "verbose_json"
    assert body["timestamp_granularities"] == ["segment", "word"]
    assert body["input_audio"]["format"] == "mp3"
    assert "provider" not in body
    assert result.segments[0].words[0].word == "olá"


@pytest.mark.asyncio
async def test_provider_order_is_sent_and_repeated_5xx_raises(monkeypatch):
    async def no_wait(*_args, **_kwargs):
        return None

    monkeypatch.setattr("src.transcription.openrouter_client.asyncio.sleep", no_wait)
    seen = {"n": 0, "body": None}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["n"] += 1
        seen["body"] = json.loads(request.content)
        return httpx.Response(503)

    with pytest.raises(TranscriptionError, match="HTTP 503"):
        await _client(handler).transcribe(
            b"audio",
            TranscriptionOptions(
                model="openai/whisper-large-v3",
                language=None,
                timeout_seconds=30,
                provider_order=("groq", "deepinfra/us"),
            ),
        )
    assert seen["n"] == 3
    assert seen["body"]["provider"] == {"order": ["groq", "deepinfra/us"]}
    assert "language" not in seen["body"]


@pytest.mark.asyncio
async def test_failed_openrouter_job_falls_back_to_local_whisper(monkeypatch, tmp_path):
    source = tmp_path / "episode.mp4"
    source.write_bytes(b"video")
    seen = {}

    async def boom(*_args, **_kwargs):
        raise TranscriptionError("OpenRouter transcription failed with HTTP 500")

    def whisper(path, _config):
        seen["path"] = path
        return "transcrição local"

    monkeypatch.setattr("src.transcription.service._transcribe_file", boom)
    monkeypatch.setattr("src.media.transcription._get_transcript_with_whisper", whisper)
    text = await transcribe_with_openrouter(
        source, SimpleNamespace(transcription_fallback_to_local=True),
    )
    assert text == "transcrição local"
    assert seen["path"] == source


@pytest.mark.asyncio
async def test_fallback_off_propagates_the_provider_error(monkeypatch, tmp_path):
    async def boom(*_args, **_kwargs):
        raise TranscriptionError("OpenRouter transcription failed with HTTP 500")

    monkeypatch.setattr("src.transcription.service._transcribe_file", boom)
    with pytest.raises(TranscriptionError, match="HTTP 500"):
        await transcribe_with_openrouter(
            tmp_path / "episode.mp4",
            SimpleNamespace(transcription_fallback_to_local=False),
        )
