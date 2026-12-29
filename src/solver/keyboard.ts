import type { Finger, Hand, HandSpanProfile, HandUlnarProfile, SpanPreset } from "../domain/types";

const BLACK_SEMITONES = new Set([1, 3, 6, 8, 10]);

// Key positions within one octave of 7 white-key units (C = 0.5 .. B = 6.5)
const SEMITONE_TO_KEY_POS = [
  0.5,   // C
  0.928, // C# / Db
  1.5,   // D
  2.072, // D# / Eb
  2.5,   // E
  3.5,   // F
  3.916, // F# / Gb
  4.5,   // G
  5.0,   // G# / Ab
  5.5,   // A
  6.084, // A# / Bb
  6.5,   // B
];

const SEMITONE_TO_WHITE_INDEX = [0, 0, 1, 1, 2, 3, 3, 4, 4, 5, 5, 6];
const PITCH_NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"];

/**
 * Format a MIDI note number as a concise pitch label (e.g. 60 -> "C4").
 */
export function midiToPitchLabel(midi: number): string {
  const octave = Math.floor(midi / 12) - 1;
  return `${PITCH_NAMES[((midi % 12) + 12) % 12]}${octave}`;
}

export const MAX_OCTAVE_SPAN = 7.0;
export const MAX_OCTAVE_SEMITONES = 12;

export const SPAN_PRESET_SCALE: Record<SpanPreset, number> = {
  S: 0.82,
  M: 1.0,
  L: 1.18,
};

// Both orders of a finger pair have the same span. Expand each table once
// so every candidate transition can use the finger numbers as indices.
function spanTable(pairs: Record<string, number>, fallback: number) {
  return Array.from({ length: 6 }, (_, i) =>
    Array.from({ length: 6 }, (_, j) =>
      i === j ? 0 : pairs[`${Math.min(i, j)},${Math.max(i, j)}`] ?? fallback
    )
  );
}

// Base maximum white-key span for profile "M" (from SPEC 4.2)
const BASE_MAX_SPAN = spanTable({
  "1,2": 5.5,
  "1,3": 6.5,
  "1,4": 7.2,
  "1,5": 8.3,
  "2,3": 2.7,
  "2,4": 4.6,
  "2,5": 6.0,
  "3,4": 2.4,
  "3,5": 4.3,
  "4,5": 2.6,
}, 8.3);

// Anatomical hard ceilings across all presets (hard-capped at pure octave = 7.0)
const MAX_SPAN_CEILING = spanTable({
  "1,2": 6.5,
  "1,3": 6.8,
  "1,4": 7.0,
  "1,5": 7.0,
  "2,3": 3.5,
  "2,4": 5.5,
  "2,5": 6.5,
  "3,4": 3.0,
  "3,5": 5.2,
  "4,5": 3.2,
}, MAX_OCTAVE_SPAN);

const blackKey = (midi: number) => BLACK_SEMITONES.has(((midi % 12) + 12) % 12);
const keyCentre = (midi: number) =>
  (Math.floor(midi / 12) - 1) * 7 + SEMITONE_TO_KEY_POS[((midi % 12) + 12) % 12];
const IS_BLACK = Array.from({ length: 128 }, (_, midi) => blackKey(midi));
const POSITIONS = Array.from({ length: 128 }, (_, midi) => keyCentre(midi));

export function isBlackKey(midi: number): boolean {
  return IS_BLACK[midi] ?? blackKey(midi);
}

export function keyPos(midi: number): number {
  return POSITIONS[midi] ?? keyCentre(midi);
}

export function whiteKeyIndex(midi: number): number {
  const octave = Math.floor(midi / 12) - 1;
  const semitone = ((midi % 12) + 12) % 12;
  return octave * 7 + SEMITONE_TO_WHITE_INDEX[semitone];
}

const D4_KEY_POS = keyPos(62);

/**
 * Map a MIDI pitch into a unified Right-Hand coordinate frame (ascending pitch
 * corresponds to ascending finger 1 -> 5). Left-hand pitches mirror around D4.
 */
export function toHandFramePos(midi: number, hand: Hand): number {
  const pos = keyPos(midi);
  return hand === "RH" ? pos : 2 * D4_KEY_POS - pos;
}

export function getSpanScale(profile: HandSpanProfile): number {
  return SPAN_PRESET_SCALE[profile.preset];
}

export function getMaxSpan(fLow: Finger, fHigh: Finger, scale: number): number {
  return Math.min(BASE_MAX_SPAN[fLow][fHigh] * scale, MAX_SPAN_CEILING[fLow][fHigh]);
}

export function getComfortSpan(fLow: Finger, fHigh: Finger, scale: number): number {
  return BASE_MAX_SPAN[fLow][fHigh] * scale;
}

export interface EffectivePairSpans {
  /** Physiological hard reachable ceiling (pure-octave capped, independent of ulnar stiffness). */
  hardMaxSpan: number;
  /** Ulnar protective guardrail threshold; exceeding incurs steep soft quadratic penalty. */
  guardMaxSpan: number;
  /** Zero-guardrail comfort threshold for ulnar pairs (> 1.10 * scale to protect gentle finger 4). */
  ulnarComfortSpan: number;
  /** Effective pair stiffness in [0, 1] (`0` for non-ulnar pairs or standard profile). */
  pairStiffness: number;
}

/**
 * Three-tier decoupled span thresholds for any finger pair `(fA, fB)`:
 * - `hardMaxSpan`: preserves pure-octave `MAX_SPAN_CEILING` for `hasUnreachableSpan` & hard repair.
 * - `guardMaxSpan`: tightens `3-4`, `4-5`, and (mildly) series-coupled `3-5` without falsely
 *   blocking playable 4-note chords.
 * - `ulnarComfortSpan`: keeps adjacent white-key steps (`1.0` wk) inside the zero-guardrail zone.
 */
export function getEffectivePairSpans(
  fA: Finger,
  fB: Finger,
  scale: number,
  ulnar?: HandUlnarProfile
): EffectivePairSpans {
  const low = Math.min(fA, fB) as Finger;
  const high = Math.max(fA, fB) as Finger;
  const baseMax = BASE_MAX_SPAN[low][high];
  const hardMaxSpan = Math.min(baseMax * scale, MAX_SPAN_CEILING[low][high]);

  if (!ulnar || low === high) {
    return {
      hardMaxSpan,
      guardMaxSpan: hardMaxSpan,
      ulnarComfortSpan: baseMax * scale,
      pairStiffness: 0,
    };
  }

  const s34 = Math.max(0, Math.min(1, 1 - ulnar.flex34));
  const s45 = Math.max(0, Math.min(1, 1 - ulnar.flex45));

  if (s34 === 0 && s45 === 0) {
    return {
      hardMaxSpan,
      guardMaxSpan: hardMaxSpan,
      ulnarComfortSpan: baseMax * scale,
      pairStiffness: 0,
    };
  }

  if (low === 3 && high === 4) {
    return {
      hardMaxSpan,
      guardMaxSpan: Math.min(hardMaxSpan, (2.4 - 0.95 * s34) * scale),
      ulnarComfortSpan: Math.max(1.1, 1.65 - 0.55 * s34) * scale,
      pairStiffness: s34,
    };
  }

  if (low === 4 && high === 5) {
    return {
      hardMaxSpan,
      guardMaxSpan: Math.min(hardMaxSpan, (2.6 - 0.95 * s45) * scale),
      ulnarComfortSpan: Math.max(1.15, 1.8 - 0.6 * s45) * scale,
      pairStiffness: s45,
    };
  }

  if (low === 3 && high === 5) {
    const s35 = 0.6 * s34 + 0.4 * s45;
    const guardBase = Math.min(baseMax, Math.max(3.2, baseMax - 0.75 * s35));
    return {
      hardMaxSpan,
      guardMaxSpan: Math.min(hardMaxSpan, guardBase * scale),
      ulnarComfortSpan: Math.max(2.15, 3.2 - 0.65 * s35) * scale,
      pairStiffness: s35,
    };
  }

  return {
    hardMaxSpan,
    guardMaxSpan: hardMaxSpan,
    ulnarComfortSpan: baseMax * scale,
    pairStiffness: 0,
  };
}
