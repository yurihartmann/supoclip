export const CLIP_LENGTHS = ["auto", "short", "medium", "long"] as const;
export type ClipLength = (typeof CLIP_LENGTHS)[number];

/** This generation only. It is not a saved account default: that column accepts the four presets above. */
export const PODCAST_CLIP_LENGTH = "podcast" as const;
export type CreateClipLength = ClipLength | typeof PODCAST_CLIP_LENGTH;

export const PODCAST_MIN_MINUTES = 1;
export const PODCAST_MAX_MINUTES = 20;
export const PODCAST_DEFAULT_MINUTES = 12;

export function isClipLength(value: unknown): value is ClipLength {
  return typeof value === "string" && CLIP_LENGTHS.includes(value as ClipLength);
}

export function isCreateClipLength(value: unknown): value is CreateClipLength {
  return value === PODCAST_CLIP_LENGTH || isClipLength(value);
}

/** Whole minutes from 1 to 20, or null when the text is not one of those. */
export function parseTargetMinutes(value: string): number | null {
  const trimmed = value.trim();
  if (!/^\d+$/.test(trimmed)) return null;
  const minutes = Number(trimmed);
  if (minutes < PODCAST_MIN_MINUTES || minutes > PODCAST_MAX_MINUTES) return null;
  return minutes;
}
