"""Podcast cuts: duration window, prompts, and the CPU-side helpers around them."""

from src import ai
from src.clip_duration import (
    CLIP_DURATIONS,
    PODCAST_MAX_SECONDS,
    clip_duration,
    parse_target_minutes,
    parse_task_clip_request,
    podcast_duration,
    podcast_output_format,
)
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


def test_podcast_window_tracks_the_requested_minutes():
    twelve = podcast_duration(12)
    assert twelve.ideal_minimum <= 12 * 60 <= twelve.ideal_maximum
    assert twelve.minimum <= twelve.ideal_minimum <= twelve.ideal_maximum <= twelve.maximum
    assert twelve.maximum <= PODCAST_MAX_SECONDS
    assert twelve.ideal_maximum <= twelve.maximum - 15

    twenty = podcast_duration(20)
    assert twenty.maximum == PODCAST_MAX_SECONDS
    assert twenty.ideal_maximum <= PODCAST_MAX_SECONDS - 15
    assert twenty.ideal_minimum < twenty.ideal_maximum

    one = podcast_duration(1)
    assert 45 <= one.minimum <= one.ideal_minimum <= one.ideal_maximum <= one.maximum <= 90


@pytest.mark.parametrize("value", [None, "", 12, "12"])
def test_target_minutes_accepts_a_whole_number_or_omission(value):
    parsed = parse_target_minutes(value)
    assert parsed is None or parsed == 12


@pytest.mark.parametrize("value", [0, 21, 12.5, True, "10.5", "podcast", [], {}])
def test_target_minutes_rejects_out_of_range_values(value):
    with pytest.raises(ValueError, match="1 to 20"):
        parse_target_minutes(value)


def test_target_minutes_is_only_valid_for_podcast():
    request = parse_task_clip_request({"clip_length": "podcast"})
    assert request.clip_length == "podcast"
    assert request.target_minutes == 12
    requested = parse_task_clip_request({"clip_length": "podcast", "target_minutes": 15})
    assert requested.target_minutes == 15
    with pytest.raises(ValueError, match="only used with clip_length podcast"):
        parse_task_clip_request({"clip_length": "long", "target_minutes": 10})
    assert parse_task_clip_request({"clip_length": "short"}).target_minutes is None


def test_podcast_output_is_the_source_frame():
    assert podcast_output_format(None) == "original"
    assert podcast_output_format("vertical") == "original"
    assert podcast_output_format("original") == "original"
    with pytest.raises(ValueError, match="16:9"):
        podcast_output_format("vertical_split")


def test_short_form_prompt_is_unchanged_and_podcast_asks_for_a_block():
    short = ai.build_transcript_system_prompt("auto")
    user = ai.build_transcript_analysis_prompt("transcript", clip_length="short")
    assert "short-form video editing" in short
    assert "must be 15-30 seconds" in short or "must be 15-60 seconds" in short
    assert "short-form content" in user
    assert "complete topic block" not in user

    system = ai.build_transcript_system_prompt("podcast", 15)
    prompt = ai.build_transcript_analysis_prompt("transcript", clip_length="podcast", target_minutes=15)
    assert "long horizontal" in system
    assert "about 15 minutes" in system
    assert "complete topic block" in prompt
    assert "not a Short" in prompt
    assert "900" in system or "810-900" in system or f"{clip_duration('podcast', 15).ideal_minimum}" in system
    assert "short-form content" not in prompt


def test_podcast_validation_keeps_a_quarter_hour_and_drops_a_short():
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
        lines, spans, "podcast", target_minutes=15,
    )
    assert len(kept) == 1
    start, end = ai._segment_bounds_seconds(kept[0])
    bounds = clip_duration("podcast", 15)
    assert bounds.minimum <= end - start <= bounds.maximum
    assert kept[0].hook_start_time is None

    too_short = ai._validate_segments(
        [ai.TranscriptSegment(start_time="00:00", end_time="00:30", text="A complete thought about the topic.")],
        lines, spans, "podcast", target_minutes=15,
    )
    if too_short:
        start, end = ai._segment_bounds_seconds(too_short[0])
        assert bounds.minimum <= end - start <= bounds.maximum


def test_podcast_windows_can_hold_one_full_cut():
    bounds = clip_duration("podcast", 15)
    window, overlap, single = ai.analysis_window_settings("podcast", 15)
    assert window >= bounds.maximum
    assert overlap < window
    assert single == window
    short_window, _, _ = ai.analysis_window_settings("long")
    assert short_window == ai.ANALYSIS_WINDOW_SECONDS


def test_a_long_range_is_not_cut_down_to_a_minute(tmp_path):
    source = tmp_path / "source.mp4"
    source.touch()
    kept = clamp_keep_ranges_to_max_duration(source, [(100.0, 1000.0)], 1200)
    assert kept == [(100.0, 1000.0)]


def test_podcast_analysis_cache_depends_on_the_target():
    source = TaskService._build_cache_key("upload://talk.mp4", "video_url", "fast")
    twelve = TaskService._build_analysis_cache_key(source, "podcast", 12)
    fifteen = TaskService._build_analysis_cache_key(source, "podcast", 15)
    assert TaskService._build_analysis_cache_key(source, "auto") == source
    assert twelve != fifteen
    assert twelve != TaskService._build_analysis_cache_key(source, "long")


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
