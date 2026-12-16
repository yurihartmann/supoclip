import asyncio
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from supoclip_mcp import server


@pytest.mark.parametrize("preset", ["auto", "short", "medium", "long"])
def test_create_tool_forwards_clip_length(monkeypatch, preset):
    request = AsyncMock(return_value={"task_id": "task-1"})
    monkeypatch.setattr(server, "_client", lambda: SimpleNamespace(request=request))
    asyncio.run(server.supoclip_create_clip_task(url="https://youtu.be/abcdefghijk", clip_length=preset))
    assert request.await_args.kwargs["json_body"]["clip_length"] == preset


def test_invalid_length_does_not_create_a_task(monkeypatch):
    request = AsyncMock()
    monkeypatch.setattr(server, "_client", lambda: SimpleNamespace(request=request))
    result = asyncio.run(server.supoclip_create_clip_task(url="https://youtu.be/abcdefghijk", clip_length="custom"))
    assert "clip_length must be" in result
    request.assert_not_awaited()


def test_long_form_forwards_target_minutes_and_original_frame(monkeypatch):
    request = AsyncMock(return_value={"task_id": "task-1"})
    monkeypatch.setattr(server, "_client", lambda: SimpleNamespace(request=request))
    asyncio.run(server.supoclip_create_clip_task(
        url="https://youtu.be/abcdefghijk", clip_length="long_form", target_minutes=15,
    ))
    body = request.await_args.kwargs["json_body"]
    assert body["clip_length"] == "long_form"
    assert body["target_minutes"] == 15
    assert body["output_format"] == "original"
    assert "add_subtitles" not in body
    assert "cut_long_pauses" not in body
    assert "remove_filler_words" not in body


def test_podcast_alias_is_sent_as_long_form(monkeypatch):
    request = AsyncMock(return_value={"task_id": "task-1"})
    monkeypatch.setattr(server, "_client", lambda: SimpleNamespace(request=request))
    asyncio.run(server.supoclip_create_clip_task(
        url="https://youtu.be/abcdefghijk", clip_length="podcast", target_minutes=8,
    ))
    body = request.await_args.kwargs["json_body"]
    assert body["clip_length"] == "long_form"
    assert body["target_minutes"] == 8


def test_long_form_rejects_a_bad_target_and_a_series(monkeypatch):
    request = AsyncMock()
    monkeypatch.setattr(server, "_client", lambda: SimpleNamespace(request=request))
    too_long = asyncio.run(server.supoclip_create_clip_task(
        url="https://youtu.be/abcdefghijk", clip_length="long_form", target_minutes=21,
    ))
    assert "1 to 20" in too_long
    series = asyncio.run(server.supoclip_create_clip_task(
        url="https://youtu.be/abcdefghijk", clip_length="podcast", workflow="series",
    ))
    assert "highlights" in series
    request.assert_not_awaited()


def test_short_preset_still_rejects_target_minutes(monkeypatch):
    request = AsyncMock()
    monkeypatch.setattr(server, "_client", lambda: SimpleNamespace(request=request))
    result = asyncio.run(server.supoclip_create_clip_task(
        url="https://youtu.be/abcdefghijk", clip_length="long", target_minutes=10,
    ))
    assert "only used with clip_length long_form" in result
    request.assert_not_awaited()
