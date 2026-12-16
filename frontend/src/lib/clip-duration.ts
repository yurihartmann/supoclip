export const CLIP_LENGTHS = ["auto", "short", "medium", "long"] as const;
export type ClipLength = (typeof CLIP_LENGTHS)[number];

/** This generation only. It is not a saved account default: that column accepts the four presets above. */
export const LONG_FORM_CLIP_LENGTH = "long_form" as const;
/** Deprecated API value. Tasks saved before the rename still carry it. */
export const LONG_FORM_CLIP_LENGTH_ALIAS = "podcast" as const;
export type CreateClipLength = ClipLength | typeof LONG_FORM_CLIP_LENGTH;

export const LONG_CUT_MIN_MINUTES = 1;
export const LONG_CUT_MAX_MINUTES = 20;
export const LONG_CUT_DEFAULT_MINUTES = 12;

export function isClipLength(value: unknown): value is ClipLength {
  return typeof value === "string" && CLIP_LENGTHS.includes(value as ClipLength);
}

export function isLongFormClipLength(value: unknown): boolean {
  return value === LONG_FORM_CLIP_LENGTH || value === LONG_FORM_CLIP_LENGTH_ALIAS;
}

export function isCreateClipLength(value: unknown): value is CreateClipLength {
  return value === LONG_FORM_CLIP_LENGTH || isClipLength(value);
}

/** Whole minutes from 1 to 20, or null when the text is not one of those. */
export function parseTargetMinutes(value: string): number | null {
  const trimmed = value.trim();
  if (!/^\d+$/.test(trimmed)) return null;
  const minutes = Number(trimmed);
  if (minutes < LONG_CUT_MIN_MINUTES || minutes > LONG_CUT_MAX_MINUTES) return null;
  return minutes;
}
