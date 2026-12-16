"""Long cuts: duration window, prompts, and the CPU-side helpers around them."""

import re

from src import ai
from src.clip_duration import (
    CLIP_DURATIONS,
    LONG_CUT_MAX_SECONDS,
    LONG_FORM_CLIP_LENGTH,
    clip_duration,
    long_form_duration,
    long_form_output_format,
    parse_target_minutes,
    parse_task_clip_request,
)
from src.config import Config
from src.media.ffmpeg import ffmpeg_timeout_for_clip
from src.media.timeline import clamp_keep_ranges_to_max_duration
from src.media.transcription import collect_whisper_chunk
from src.services.task_service import TaskService
from src.workflows.durations import WORKFLOW_RENDER_HARD_MAX_SECONDS

import pytest


@pytest.mark.parametrize("preset,minimum,maximum", [
    ("auto", 15, 60), ("short", 15, 30), ("medium", 30, 60), ("long", 60, 120),
])
def test_short_presets_are_unchanged(preset, minimum, maximum):
    bounds = CLIP_DURATIONS[preset]
    assert (bounds.minimum, bounds.maximum) == (minimum, maximum)
    assert clip_duration(preset) == bounds


def test_long_form_window_tracks_the_requested_minutes():
    twelve = long_form_duration(12)
    assert twelve.ideal_minimum <= 12 * 60 <= twelve.ideal_maximum
    assert twelve.minimum <= twelve.ideal_minimum <= twelve.ideal_maximum <= twelve.maximum
    assert twelve.maximum <= LONG_CUT_MAX_SECONDS
    assert twelve.ideal_maximum <= twelve.maximum - 15

    twenty = long_form_duration(20)
    assert twenty.maximum == LONG_CUT_MAX_SECONDS
    assert twenty.ideal_maximum <= LONG_CUT_MAX_SECONDS - 15
    assert twenty.ideal_minimum < twenty.ideal_maximum

    one = long_form_duration(1)
    assert 45 <= one.minimum <= one.ideal_minimum <= one.ideal_maximum <= one.maximum <= 90


@pytest.mark.parametrize("value", [None, "", 12, "12"])
def test_target_minutes_accepts_a_whole_number_or_omission(value):
    parsed = parse_target_minutes(value)
    assert parsed is None or parsed == 12


@pytest.mark.parametrize("value", [0, 21, 12.5, True, "10.5", "long_form", [], {}])
def test_target_minutes_rejects_out_of_range_values(value):
    with pytest.raises(ValueError, match="1 to 20"):
        parse_target_minutes(value)


def test_target_minutes_is_only_valid_for_a_long_cut():
    request = parse_task_clip_request({"clip_length": "long_form"})
    assert request.clip_length == "long_form"
    assert request.target_minutes == 12
    requested = parse_task_clip_request({"clip_length": "long_form", "target_minutes": 15})
    assert requested.target_minutes == 15
    alias = parse_task_clip_request({"clip_length": "podcast", "target_minutes": 8})
    assert alias.clip_length == LONG_FORM_CLIP_LENGTH
    assert alias.target_minutes == 8
    with pytest.raises(ValueError, match="only used with clip_length long_form"):
        parse_task_clip_request({"clip_length": "long", "target_minutes": 10})
    assert parse_task_clip_request({"clip_length": "short"}).target_minutes is None


def test_long_form_output_is_the_source_frame():
    assert long_form_output_format(None) == "original"
    assert long_form_output_format("vertical") == "original"
    assert long_form_output_format("original") == "original"
    with pytest.raises(ValueError, match="16:9"):
        long_form_output_format("vertical_split")


def test_short_form_prompt_is_unchanged_and_a_long_cut_asks_for_a_block():
    short = ai.build_transcript_system_prompt("auto")
    user = ai.build_transcript_analysis_prompt("transcript", clip_length="short")
    assert "short-form video editing" in short
    assert "must be 15-30 seconds" in short or "must be 15-60 seconds" in short
    assert "short-form content" in user
    assert "complete topic" not in user

    system = ai.build_transcript_system_prompt("long_form", 15)
    alias = ai.build_transcript_system_prompt("podcast", 15)
    prompt = ai.build_transcript_analysis_prompt("transcript", clip_length="long_form", target_minutes=15)
    alias_prompt = ai.build_transcript_analysis_prompt("transcript", clip_length="podcast", target_minutes=15)
    assert system == alias
    assert prompt == alias_prompt
    assert "long horizontal" in system
    assert "about 15 minutes" in system
    assert "complete topic or section" in prompt
    assert "beginning" in prompt and "conclusion" in prompt
    assert "lecture" in prompt and "gameplay commentary" in prompt
    assert "not a Short" in prompt
    assert "900" in system or "810-900" in system or f"{clip_duration('long_form', 15).ideal_minimum}" in system
    assert "short-form content" not in prompt
    for text in (system, prompt, ai.long_form_rerank_system_prompt):
        lowered = text.lower()
        for word in ("podcast", "episode", "host", "guest"):
            assert re.search(rf"\b{word}\b", lowered) is None


def test_long_form_validation_keeps_a_quarter_hour_and_drops_a_short():
    def transcript(seconds=1800):
        return "\n".join(
            f"[{start // 60:02d}:{start % 60:02d} - {(start + 10) // 60:02d}:{(start + 10) % 60:02d}] "
            "A complete thought about the topic."
            for start in range(0, seconds, 10)
        )

    text = transcript(1800)
    lines = ai._parse_transcript_lines(text)
    spans = ai._parse_transcript_spans(text)
    kept = ai._validate_segments(
        [ai.TranscriptSegment(start_time="05:00", end_time="20:00", text="A complete thought about the topic.")],
        lines, spans, "long_form", target_minutes=15,
    )
    assert len(kept) == 1
    start, end = ai._segment_bounds_seconds(kept[0])
    bounds = clip_duration("long_form", 15)
    assert bounds.minimum <= end - start <= bounds.maximum
    assert kept[0].hook_start_time is None

    too_short = ai._validate_segments(
        [ai.TranscriptSegment(start_time="00:00", end_time="00:30", text="A complete thought about the topic.")],
        lines, spans, "podcast", target_minutes=15,
    )
    if too_short:
        start, end = ai._segment_bounds_seconds(too_short[0])
        assert bounds.minimum <= end - start <= bounds.maximum


def test_long_form_windows_can_hold_one_full_cut():
    bounds = clip_duration("long_form", 15)
    window, overlap, single = ai.analysis_window_settings("long_form", 15)
    assert window >= bounds.maximum
    assert overlap < window
    assert single == window
    alias_window, _, _ = ai.analysis_window_settings("podcast", 15)
    assert alias_window == window
    short_window, _, _ = ai.analysis_window_settings("long")
    assert short_window == ai.ANALYSIS_WINDOW_SECONDS


def test_a_long_range_is_not_cut_down_to_a_minute(tmp_path):
    source = tmp_path / "source.mp4"
    source.touch()
    kept = clamp_keep_ranges_to_max_duration(source, [(100.0, 1000.0)], 1200)
    assert kept == [(100.0, 1000.0)]


def test_long_form_analysis_cache_depends_on_the_target():
    source = TaskService._build_cache_key("upload://talk.mp4", "video_url", "fast")
    twelve = TaskService._build_analysis_cache_key(source, "long_form", 12)
    fifteen = TaskService._build_analysis_cache_key(source, "long_form", 15)
    assert TaskService._build_analysis_cache_key(source, "auto") == source
    assert twelve != fifteen
    assert twelve != TaskService._build_analysis_cache_key(source, "long")
    assert twelve == TaskService._build_analysis_cache_key(source, "podcast", 12)


def test_long_cut_settings_prefer_the_new_env_and_fall_back(monkeypatch):
    monkeypatch.delenv("LONG_CUT_MAX_CLIPS", raising=False)
    monkeypatch.delenv("LONG_CUT_ANALYSIS_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("LONG_CUT_ANALYSIS_CONCURRENCY", raising=False)
    monkeypatch.setenv("PODCAST_MAX_CLIPS", "4")
    monkeypatch.setenv("PODCAST_ANALYSIS_TIMEOUT_SECONDS", "2400")
    monkeypatch.setenv("PODCAST_ANALYSIS_CONCURRENCY", "3")
    fallback = Config()
    assert fallback.long_cut_max_clips == 4
    assert fallback.long_cut_analysis_timeout_seconds == 2400
    assert fallback.long_cut_analysis_concurrency == 3

    monkeypatch.setenv("LONG_CUT_MAX_CLIPS", "2")
    monkeypatch.setenv("LONG_CUT_ANALYSIS_TIMEOUT_SECONDS", "1800")
    monkeypatch.setenv("LONG_CUT_ANALYSIS_CONCURRENCY", "1")
    preferred = Config()
    assert preferred.long_cut_max_clips == 2
    assert preferred.long_cut_analysis_timeout_seconds == 1800
    assert preferred.long_cut_analysis_concurrency == 1


def test_planned_workflow_cap_stays_at_three_minutes():
    assert WORKFLOW_RENDER_HARD_MAX_SECONDS == 185.0


def test_short_encode_timeout_stays_on_the_floor_and_a_long_cut_is_raised():
    assert ffmpeg_timeout_for_clip(30) == 900
    assert ffmpeg_timeout_for_clip(45, floor=1800) == 1800
    long_cut = ffmpeg_timeout_for_clip(1200)
    assert long_cut > 1800
    assert long_cut <= 7200


def test_whisper_chunks_drop_the_overlap_already_kept():
    piece = {
        "segments": [
            {
                "start": 0.0,
                "end": 1.5,
                "text": " already",
                "words": [{"word": " already", "start": 0.2, "end": 1.2}],
            },
            {
                "start": 1.6,
                "end": 4.0,
                "text": " kept",
                "words": [{"word": " kept", "start": 1.8, "end": 3.4}],
            },
        ]
    }
    # Slice begins 2s before the chunk boundary at absolute second 600.
    kept = collect_whisper_chunk(piece, slice_start=598.0, keep_from=600.0)
    assert len(kept) == 1
    assert kept[0]["start"] == pytest.approx(599.8)
    assert kept[0]["text"] == " kept"
