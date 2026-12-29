import type { Hand, HandUlnarProfile } from "../domain/types";
import { isBlackKey, toHandFramePos } from "./keyboard";

export type CalibrationPair = "3-4" | "4-5";

export interface CalibrationAnchorSpec {
  hand: Hand;
  pair: CalibrationPair;
  thumbAnchorMidi: number;
  baseFinger: 3 | 4;
  baseAnchorMidi: number;
  probeFinger: 4 | 5;
  directionLabel: "右侧" | "左侧";
  /** Recommended neighboring pair for the 3-second natural alternation burst. */
  altPitchA: number;
  altPitchB: number;
}

/**
 * Two-finger baseline anchors locking out ulnar wrist-twist compensation:
 * - RH 3-4: hold C4(60, finger 1) + E4(64, finger 3), probe right with finger 4.
 * - LH 3-4: hold C4(60, finger 1) + A3(57, finger 3), probe left with finger 4.
 * - RH 4-5: hold C4(60, finger 1) + F4(65, finger 4), probe right with finger 5.
 * - LH 4-5: hold C4(60, finger 1) + G3(55, finger 4), probe left with finger 5.
 */
export const CALIBRATION_ANCHORS: Record<Hand, Record<CalibrationPair, CalibrationAnchorSpec>> = {
  RH: {
    "3-4": {
      hand: "RH",
      pair: "3-4",
      thumbAnchorMidi: 60,
      baseFinger: 3,
      baseAnchorMidi: 64,
      probeFinger: 4,
      directionLabel: "右侧",
      altPitchA: 64, // E4
      altPitchB: 65, // F4
    },
    "4-5": {
      hand: "RH",
      pair: "4-5",
      thumbAnchorMidi: 60,
      baseFinger: 4,
      baseAnchorMidi: 65,
      probeFinger: 5,
      directionLabel: "右侧",
      altPitchA: 65, // F4
      altPitchB: 67, // G4
    },
  },
  LH: {
    "3-4": {
      hand: "LH",
      pair: "3-4",
      thumbAnchorMidi: 60,
      baseFinger: 3,
      baseAnchorMidi: 57,
      probeFinger: 4,
      directionLabel: "左侧",
      altPitchA: 57, // A3
      altPitchB: 55, // G3
    },
    "4-5": {
      hand: "LH",
      pair: "4-5",
      thumbAnchorMidi: 60,
      baseFinger: 4,
      baseAnchorMidi: 55,
      probeFinger: 5,
      directionLabel: "左侧",
      altPitchA: 55, // G3
      altPitchB: 53, // F3
    },
  },
};

export interface AnchoredSpanAttemptResult {
  valid: boolean;
  reason?: string;
  whiteKeySpan?: number;
  isBlackProbe?: boolean;
}

/**
 * Evaluate a static span probe while enforcing two-finger anchor hold so the user
 * cannot silently rotate/ulnar-deviate the wrist to inflate their measured span.
 */
export function evaluateAnchoredSpanAttempt(
  hand: Hand,
  pair: CalibrationPair,
  activeHeldMidis: ReadonlySet<number>,
  probeMidi: number
): AnchoredSpanAttemptResult {
  const spec = CALIBRATION_ANCHORS[hand][pair];
  if (!activeHeldMidis.has(spec.thumbAnchorMidi) || !activeHeldMidis.has(spec.baseAnchorMidi)) {
    return {
      valid: false,
      reason: `请保持 1 指与 ${spec.baseFinger} 指同时贴住基准键（防止手腕侧拧借力）`,
    };
  }
  if (probeMidi === spec.thumbAnchorMidi || probeMidi === spec.baseAnchorMidi) {
    return {
      valid: false,
      reason: `请用 ${spec.probeFinger} 指轻触 ${spec.baseFinger} 指${spec.directionLabel}的琴键`,
    };
  }

  const span = toHandFramePos(probeMidi, hand) - toHandFramePos(spec.baseAnchorMidi, hand);
  if (span <= 0.1) {
    return {
      valid: false,
      reason: `请用 ${spec.probeFinger} 指轻触 ${spec.baseFinger} 指${spec.directionLabel}的琴键`,
    };
  }
  if (span > 4.0) {
    return {
      valid: false,
      reason: "跨度超出正常单指范围，请确认未换手或误触远处琴键",
    };
  }

  return {
    valid: true,
    whiteKeySpan: Number(span.toFixed(3)),
    isBlackProbe: isBlackKey(probeMidi),
  };
}

/**
 * Map measured comfortable white-key span (and optional awkward white->black probe span)
 * to normalized flexibility in `[0, 1]`.
 */
export function computeCalibratedFlex(
  pair: CalibrationPair,
  whiteKeySpan: number,
  blackWhiteSpan?: number
): number {
  const effectiveBw = blackWhiteSpan ?? Math.max(0.9, whiteKeySpan - 0.25);
  const combined = 0.6 * whiteKeySpan + 0.4 * (effectiveBw + 0.25);
  const low = pair === "3-4" ? 1.35 : 1.5;
  const high = pair === "3-4" ? 2.35 : 2.5;
  const raw = (combined - low) / (high - low);
  return Number(Math.max(0, Math.min(1, raw)).toFixed(2));
}

export interface AlternationStrikeEvent {
  midi: number;
  timeMs: number;
}

export interface AlternationBurstSummary {
  validAlternations: number;
  totalStrikes: number;
  adjacentMisstrikes: number;
  adjacentMisstrikeRate: number;
  measuredAltHz: number;
}

/**
 * Summarize a 3-second natural finger alternation burst on `(pitchA, pitchB)`.
 * Counts true A <-> B alternations and flags accidental neighboring key touches within ±2 semitones.
 */
export function evaluateAlternationBurst(
  events: readonly AlternationStrikeEvent[],
  pitchA: number,
  pitchB: number,
  windowMs = 3000
): AlternationBurstSummary {
  if (events.length === 0) {
    return {
      validAlternations: 0,
      totalStrikes: 0,
      adjacentMisstrikes: 0,
      adjacentMisstrikeRate: 0,
      measuredAltHz: 0,
    };
  }

  const sorted = [...events].sort((a, b) => a.timeMs - b.timeMs);
  const startMs = sorted[0].timeMs;
  const inWindow = sorted.filter((e) => e.timeMs - startMs <= windowMs);

  let validAlternations = 0;
  let adjacentMisstrikes = 0;
  let lastValidPitch: number | null = null;
  let lastValidTimeMs = startMs;

  for (const ev of inWindow) {
    if (ev.midi === pitchA || ev.midi === pitchB) {
      if (lastValidPitch !== null && ev.midi !== lastValidPitch) {
        validAlternations++;
        lastValidTimeMs = ev.timeMs;
      }
      lastValidPitch = ev.midi;
    } else {
      const nearA = Math.abs(ev.midi - pitchA) <= 2;
      const nearB = Math.abs(ev.midi - pitchB) <= 2;
      if (nearA || nearB) {
        adjacentMisstrikes++;
      }
    }
  }

  const elapsedSec = Math.max(0.5, Math.min(windowMs, lastValidTimeMs - startMs) / 1000);
  const measuredAltHz =
    validAlternations >= 2
      ? Number((validAlternations / elapsedSec).toFixed(2))
      : 0;
  const totalStrikes = inWindow.length;
  const adjacentMisstrikeRate = totalStrikes > 0 ? adjacentMisstrikes / totalStrikes : 0;

  return {
    validAlternations,
    totalStrikes,
    adjacentMisstrikes,
    adjacentMisstrikeRate,
    measuredAltHz,
  };
}

export interface HandCalibrationMeasurements {
  whiteSpan34?: number;
  blackSpan34?: number;
  altHz34?: number;
  whiteSpan45?: number;
  blackSpan45?: number;
  altHz45?: number;
}

export function buildCalibratedHandUlnarProfile(
  m: HandCalibrationMeasurements,
  fallback: { flex34: number; flex45: number } = { flex34: 0.5, flex45: 0.6 },
  nowMs = Date.now()
): HandUlnarProfile {
  const flex34 =
    m.whiteSpan34 !== undefined
      ? computeCalibratedFlex("3-4", m.whiteSpan34, m.blackSpan34)
      : fallback.flex34;
  const flex45 =
    m.whiteSpan45 !== undefined
      ? computeCalibratedFlex("4-5", m.whiteSpan45, m.blackSpan45)
      : m.whiteSpan34 !== undefined
        ? Number(Math.min(1, flex34 + 0.1).toFixed(2))
        : fallback.flex45;

  return {
    flex34,
    flex45,
    ...(m.altHz34 && m.altHz34 > 0 ? { measuredAltHz34: m.altHz34 } : {}),
    ...(m.altHz45 && m.altHz45 > 0 ? { measuredAltHz45: m.altHz45 } : {}),
    source: "midi-calibrated",
    calibratedAt: nowMs,
  };
}
