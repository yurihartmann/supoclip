"""Task-specific clip length presets shared by selection and rendering.

``auto``, ``short``, ``medium`` and ``long`` are the short-form presets. Their
windows are unchanged. ``long_form`` is a long horizontal cut: one self-contained
segment up to 20 minutes, aimed at ``target_minutes``. ``podcast`` is a
deprecated alias of ``long_form`` (an existing automation still sends it).
"""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ClipDuration:
    minimum: int
    maximum: int
    ideal_minimum: int
    ideal_maximum: int


CLIP_DURATIONS = {
    "auto": ClipDuration(15, 60, 25, 50),
    # Ideal maxima leave room for the sentence rewind/extension before the cap.
    "short": ClipDuration(15, 30, 18, 25),
    "medium": ClipDuration(30, 60, 35, 55),
    "long": ClipDuration(60, 120, 75, 110),
}

LONG_FORM_CLIP_LENGTH = "long_form"
# Accepted on input and on rows saved before the rename. Stored tasks use long_form.
PODCAST_CLIP_LENGTH_ALIAS = "podcast"
LONG_CUT_MIN_MINUTES = 1
LONG_CUT_MAX_MINUTES = 20
LONG_CUT_DEFAULT_MINUTES = 12
LONG_CUT_MAX_SECONDS = 20 * 60
# Original-frame encodes longer than this use the cheap CPU preset.
LONG_ORIGINAL_PRESET_SECONDS = 180


@dataclass(frozen=True)
class TaskClipRequest:
    """Clip length chosen on task create, after validation."""

    clip_length: str
    target_minutes: int | None

    @property
    def long_form(self) -> bool:
        return self.clip_length == LONG_FORM_CLIP_LENGTH


def is_long_form_length(value: Any) -> bool:
    """True for ``long_form`` and the deprecated ``podcast`` alias."""
    return value in (LONG_FORM_CLIP_LENGTH, PODCAST_CLIP_LENGTH_ALIAS)


def validate_clip_length(value: Any) -> str:
    """Short-form presets only. Workflow budgets keep calling this."""
    if not isinstance(value, str) or value not in CLIP_DURATIONS:
        raise ValueError("clip_length must be auto, short, medium, or long")
    return value


def normalize_clip_length(value: Any) -> str:
    """Stored task settings fall back to Auto instead of failing the job."""
    if is_long_form_length(value):
        return LONG_FORM_CLIP_LENGTH
    return value if isinstance(value, str) and value in CLIP_DURATIONS else "auto"


def parse_target_minutes(value: Any) -> int | None:
    """Whole minutes from 1 to 20, or None when the field was omitted.

    Raises ValueError for anything else, including booleans and fractions.
    """
    if value is None or value == "":
        return None
    if isinstance(value, bool) or isinstance(value, float):
        raise ValueError("target_minutes must be a whole number of minutes from 1 to 20")
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped.isdigit():
            raise ValueError("target_minutes must be a whole number of minutes from 1 to 20")
        minutes = int(stripped)
    elif isinstance(value, int):
        minutes = value
    else:
        raise ValueError("target_minutes must be a whole number of minutes from 1 to 20")
    if not LONG_CUT_MIN_MINUTES <= minutes <= LONG_CUT_MAX_MINUTES:
        raise ValueError("target_minutes must be a whole number of minutes from 1 to 20")
    return minutes


def parse_task_clip_request(data: dict) -> TaskClipRequest:
    """Read ``clip_length`` and ``target_minutes`` from a create body.

    Short presets reject ``target_minutes``. A long cut defaults to 12 minutes
    when the field is omitted. ``podcast`` is stored as ``long_form``.
    Raises ValueError.
    """
    raw_length = data.get("clip_length", "auto")
    if is_long_form_length(raw_length):
        minutes = parse_target_minutes(data.get("target_minutes"))
        return TaskClipRequest(LONG_FORM_CLIP_LENGTH, minutes or LONG_CUT_DEFAULT_MINUTES)
    try:
        length = validate_clip_length(raw_length)
    except ValueError:
        raise ValueError("clip_length must be auto, short, medium, long, or long_form") from None
    if data.get("target_minutes") is not None:
        raise ValueError("target_minutes is only used with clip_length long_form")
    return TaskClipRequest(length, None)


def long_form_output_format(requested: Any) -> str:
    """Long cuts keep the source frame. The historical vertical default becomes original.

    An explicit non-original layout (fit, pan, split) is rejected.
    """
    if requested in (None, "", "vertical", "original"):
        return "original"
    raise ValueError(
        "Long cuts keep the original 16:9 frame. Omit output_format or set it to original."
    )


def stored_target_minutes(clip_length: str, raw: Any) -> int | None:
    """Minutes saved on a task. Missing or unreadable long-cut rows use the default."""
    if not is_long_form_length(clip_length):
        return None
    try:
        parsed = parse_target_minutes(raw)
    except ValueError:
        return LONG_CUT_DEFAULT_MINUTES
    return parsed if parsed is not None else LONG_CUT_DEFAULT_MINUTES


def long_form_duration(target_minutes: int | None = None) -> ClipDuration:
    """Length window for one long cut aimed at ``target_minutes``.

    The ideal band sits on the requested length. ``maximum`` leaves a little
    room to finish the closing sentence and never passes 20 minutes.
    """
    minutes = LONG_CUT_DEFAULT_MINUTES if target_minutes is None else int(target_minutes)
    if not LONG_CUT_MIN_MINUTES <= minutes <= LONG_CUT_MAX_MINUTES:
        raise ValueError("target_minutes must be a whole number of minutes from 1 to 20")
    target = minutes * 60
    minimum = max(45, int(round(target * 0.75)))
    ideal_minimum = max(minimum, int(round(target * 0.90)))
    maximum = min(LONG_CUT_MAX_SECONDS, int(round(target * 1.15)))
    if maximum < target:
        maximum = min(LONG_CUT_MAX_SECONDS, target)
    slack = maximum - 15
    ideal_maximum = min(target, slack) if slack >= ideal_minimum else min(target, maximum)
    if ideal_maximum < ideal_minimum:
        ideal_minimum = minimum
        ideal_maximum = min(maximum, max(ideal_minimum, target))
    if maximum < ideal_maximum:
        maximum = ideal_maximum
    return ClipDuration(
        minimum=minimum,
        maximum=min(LONG_CUT_MAX_SECONDS, maximum),
        ideal_minimum=ideal_minimum,
        ideal_maximum=min(ideal_maximum, LONG_CUT_MAX_SECONDS),
    )


def clip_duration(value: str = "auto", target_minutes: int | None = None) -> ClipDuration:
    """Duration window for a preset. ``target_minutes`` applies only to a long cut."""
    if is_long_form_length(value):
        return long_form_duration(target_minutes)
    if target_minutes is not None:
        raise ValueError("target_minutes is only used with clip_length long_form")
    return CLIP_DURATIONS[validate_clip_length(value)]
