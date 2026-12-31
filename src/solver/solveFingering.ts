import {
  DEFAULT_HAND_SPAN_PROFILE,
  resolveHandUlnarProfile,
  type EarlyReleaseReason,
  type Finger,
  type Hand,
  type HandPosition,
  type HandSpanProfile,
  type HandUlnarProfile,
  type HeldNoteRelease,
  type NoteEvent,
  type OnsetSlice,
  type PedalInterval,
  type PriorTable,
  type SlurSpan,
  type SolveOptions,
  type SolveResult,
  type TransitionCue,
} from "../domain/types";
import { buildPriorTableForSlices } from "../prior/lumikeyAdapter";
import {
  computeCandidatePriorCost,
  computeStructuredHeldCosts,
  computeStructuredSliceCosts,
  computeStructuredTransitionCosts,
  getStructuredErgonomicWeight,
  isStructuredPriorTable,
} from "../prior/types";
import {
  buildScoreLegatoContext,
  computeHandRoot,
  computeHorizontalCost,
  computeMicroLiftShiftMultiplier,
  evaluateDirectedNoteTransition,
  computeVerticalCost,
  generateSliceCandidates,
  resolveDepartureFingers,
  type ScoreLegatoContext,
} from "./costModel";
import { analyzeHandHeldNotes, applyEffectiveHeldNotes } from "./heldNotes";
import {
  getComfortSpan,
  getMaxSpan,
  getSpanScale,
  isBlackKey,
  keyPos,
  toHandFramePos,
  whiteKeyIndex,
} from "./keyboard";
import { analyzeScoreRepairSuggestions } from "./scoreRepair";
import { recurringRunFingers } from "./recurringRuns";
import { DEFAULT_COST_WEIGHTS } from "./weights";

export const BEAM_WIDTH = 28; // SPEC 4.1: BEAM = 24-32
export const ASTAR_MAX_EXPANSIONS_PER_SLICE = 64;
export const ASTAR_MIN_EXPANSION_BUDGET = 4000;
export const ROLL_RELEASE_COST = 1.8;
export const KINEMATIC_RELEASE_COST = 120.0;
const EMPTY_ROLL_UIDS = new Set<string>();
const EMPTY_HELD_MAP = new Map<Finger, number>();

export const MASK_3_TO_4 = 1 << 0; // 0b0001
export const MASK_4_TO_3 = 1 << 1; // 0b0010
export const MASK_4_TO_5 = 1 << 2; // 0b0100
export const MASK_5_TO_4 = 1 << 3; // 0b1000

export function reverseUlnarMask(mask: number): number {
  return ((mask & 0b0101) << 1) | ((mask & 0b1010) >> 1);
}

/**
 * Linear-time O(T) static ulnar-risk pre-scan with backward envelope propagation.
 * Detects outer ulnar compact/black-white chord intervals and rapid oscillatory/stepwise
 * pitch contours, propagating risk `lookaheadSteps` backward to soften sharp expert priors
 * and expand beam budget ahead of ulnar hazards.
 */
export function precomputeUlnarLookaheadRisk(
  slices: readonly OnsetSlice[],
  hand: Hand,
  lookaheadSteps = 6,
  decay = 0.82
): Float32Array {
  const T = slices.length;
  const raw = new Float32Array(T);

  for (let k = 0; k < T; k++) {
    let risk = 0;
    const notes = slices[k].notes;

    // Feature A: multi-note chord outer ulnar interval (2..4 semitones) with black/white mismatch
    if (notes.length >= 2) {
      const outerA = hand === "RH" ? notes[notes.length - 2] : notes[0];
      const outerB = hand === "RH" ? notes[notes.length - 1] : notes[1];
      const semi = Math.abs(outerB.midi - outerA.midi);
      const bwMismatch = isBlackKey(outerA.midi) !== isBlackKey(outerB.midi);
      if (semi >= 2 && semi <= 4) {
        risk = Math.max(risk, bwMismatch ? 0.85 : 0.5);
      }
    }

    // Feature B: rapid 2nd/minor-3rd oscillation / trill contour across (k-2, k-1, k)
    if (k >= 2 && slices[k].onsetSec - slices[k - 2].onsetSec < 0.7) {
      const n0 = slices[k - 2].notes;
      const n1 = slices[k - 1].notes;
      const n2 = slices[k].notes;
      if (n0.length > 0 && n1.length > 0 && n2.length > 0) {
        const p0 = hand === "RH" ? n0[n0.length - 1].midi : n0[0].midi;
        const p1 = hand === "RH" ? n1[n1.length - 1].midi : n1[0].midi;
        const p2 = hand === "RH" ? n2[n2.length - 1].midi : n2[0].midi;
        const step = Math.abs(p1 - p0);
        if (p0 === p2 && step >= 1 && step <= 3) {
          risk = Math.max(risk, 1.0);
        }
      }
    }

    // Feature C: rapid sequential mixed black/white step in outer voice (2..4 semitones)
    if (k >= 1 && slices[k].onsetSec - slices[k - 1].onsetSec < 0.35) {
      const prevNotes = slices[k - 1].notes;
      if (prevNotes.length > 0 && notes.length > 0) {
        const pPrev = hand === "RH" ? prevNotes[prevNotes.length - 1].midi : prevNotes[0].midi;
        const pCurr = hand === "RH" ? notes[notes.length - 1].midi : notes[0].midi;
        const semi = Math.abs(pCurr - pPrev);
        if (semi >= 2 && semi <= 4 && isBlackKey(pPrev) !== isBlackKey(pCurr)) {
          risk = Math.max(risk, 0.75);
        }
      }
    }

    raw[k] = risk;
  }

  const lookahead = new Float32Array(T);
  for (let k = 0; k < T; k++) {
    let maxR = 0;
    const maxM = Math.min(lookaheadSteps, T - 1 - k);
    let factor = 1.0;
    for (let m = 0; m <= maxM; m++) {
      const v = factor * raw[k + m];
      if (v > maxR) maxR = v;
      factor *= decay;
    }
    lookahead[k] = maxR;
  }
  return lookahead;
}

/**
 * Extract 4-bit voice-aligned ulnar transition bitmask between consecutive slices.
 * Prevents false pairing across independent polyphonic voices (e.g. a held high pinky
 * above a moving inner melody) by matching equal-size voices by rank or unequal-size
 * voices within a 5-semitone neighborhood while skipping still-held source notes.
 */
export function extractVoiceAlignedUlnarMask(
  prevNotes: readonly Pick<NoteEvent, "midi" | "noteUid">[],
  prevFingers: readonly Finger[],
  currNotes: readonly Pick<NoteEvent, "midi" | "noteUid">[],
  currFingers: readonly Finger[],
  dt: number,
  currHeldUids?: ReadonlySet<string>
): number {
  if (dt >= 0.45) return 0;

  let mask = 0;
  const recordPair = (f1: Finger, f2: Finger) => {
    if (f1 === 3 && f2 === 4) mask |= MASK_3_TO_4;
    else if (f1 === 4 && f2 === 3) mask |= MASK_4_TO_3;
    else if (f1 === 4 && f2 === 5) mask |= MASK_4_TO_5;
    else if (f1 === 5 && f2 === 4) mask |= MASK_5_TO_4;
  };

  if (prevNotes.length === currNotes.length) {
    for (let i = 0; i < currNotes.length; i++) {
      if (currHeldUids?.has(prevNotes[i].noteUid)) continue;
      recordPair(prevFingers[i], currFingers[i]);
    }
  } else {
    for (let j = 0; j < currNotes.length; j++) {
      let bestIdx = -1;
      let bestDist = 6;
      for (let i = 0; i < prevNotes.length; i++) {
        if (currHeldUids?.has(prevNotes[i].noteUid)) continue;
        const d = Math.abs(currNotes[j].midi - prevNotes[i].midi);
        if (d < bestDist) {
          bestDist = d;
          bestIdx = i;
        }
      }
      if (bestIdx >= 0) {
        recordPair(prevFingers[bestIdx], currFingers[j]);
      }
    }
  }

  return mask;
}

/**
 * 2nd-order ulnar oscillation (`3-4-3`, `4-3-4`, `4-5-4`, `5-4-5`) and extreme-speed
 * unidirectional ulnar roll (`3-4-5`, `5-4-3`) guardrail cost. Always non-negative (`>= 0`),
 * preserving strict A* admissibility against the 1st-order backward DP heuristic.
 */
export function computeTrigramUlnarOscillationCost(
  prevMask: number,
  stepMask: number,
  dtWindow: number,
  ulnar?: HandUlnarProfile
): number {
  if (!ulnar || prevMask === 0 || stepMask === 0 || dtWindow >= 0.7) return 0;

  const s34 = Math.max(0, Math.min(1, 1 - ulnar.flex34));
  const s45 = Math.max(0, Math.min(1, 1 - ulnar.flex45));
  if (s34 <= 0 && s45 <= 0) return 0;

  let cost = 0;
  const oscHits = prevMask & reverseUlnarMask(stepMask);
  if (oscHits !== 0) {
    const timeFactor = ((0.7 - dtWindow) / 0.7) * (1 / (dtWindow + 0.12));
    if ((oscHits & (MASK_3_TO_4 | MASK_4_TO_3)) !== 0) {
      cost += 2.6 * s34 * timeFactor;
    }
    if ((oscHits & (MASK_4_TO_5 | MASK_5_TO_4)) !== 0) {
      cost += 2.0 * s45 * timeFactor;
    }
  }

  if (dtWindow < 0.32) {
    const fastRollUp =
      (prevMask & MASK_3_TO_4) !== 0 && (stepMask & MASK_4_TO_5) !== 0;
    const fastRollDown =
      (prevMask & MASK_5_TO_4) !== 0 && (stepMask & MASK_4_TO_3) !== 0;
    if (fastRollUp || fastRollDown) {
      const s35 = 0.6 * s34 + 0.4 * s45;
      cost += 0.75 * s35 * ((0.32 - dtWindow) / 0.32);
    }
  }

  return cost;
}

export interface UlnarSolveContext {
  ulnar: HandUlnarProfile;
  maxStiff: number;
  lookaheadRisks: Float32Array;
  legatoCtx: ScoreLegatoContext;
}

function createUlnarSolveContext(
  slices: readonly OnsetSlice[],
  profile: HandSpanProfile,
  slurSpans?: readonly SlurSpan[],
  pedalIntervals?: readonly PedalInterval[]
): UlnarSolveContext | null {
  if (slices.length === 0) return null;
  const hand = slices[0].hand;
  const ulnar = resolveHandUlnarProfile(profile, hand);
  if (!ulnar) return null;
  const maxStiff = Math.max(0, 1 - ulnar.flex34, 1 - ulnar.flex45);
  if (maxStiff <= 0) return null;
  return {
    ulnar,
    maxStiff,
    lookaheadRisks: precomputeUlnarLookaheadRisk(slices, hand),
    legatoCtx: buildScoreLegatoContext(slices, slurSpans, pedalIntervals),
  };
}

export interface BeamNode {
  fingers: Finger[];
  candidateIndex?: number;
  totalCost: number;
  losses: number;
  rankScore: number;
  prevIdx: number;
  stateKey: string;
  releasedUids?: string[];
  ulnarMask?: number;
}

export interface HeldReleaseOption {
  heldFingers: Map<Finger, number>;
  releasedUids?: string[];
  releaseCost: number;
}

/** A newer inner voice can lift without also dropping the older bass.
 * Branch by occupied finger (at most five), even for malformed duplicate notes. */
export function buildHeldReleaseOptions(
  slice: OnsetSlice,
  heldFingerByUid: Map<string, Finger>,
  rollReleasableUids: Set<string> = EMPTY_ROLL_UIDS
): HeldReleaseOption[] {
  if (!slice.heldNotes.length || !heldFingerByUid.size) {
    return [{ heldFingers: EMPTY_HELD_MAP, releaseCost: 0 }];
  }
  const retained = slice.heldNotes.filter(h => heldFingerByUid.has(h.noteUid));
  const occupied = [...new Set(retained.map(h => heldFingerByUid.get(h.noteUid)!))];
  const options: HeldReleaseOption[] = [];
  for (let mask = 0; mask < 1 << occupied.length; mask++) {
    const heldFingers = new Map<Finger, number>();
    const released: string[] = [];
    let releaseCost = 0;
    for (const h of retained) {
      const finger = heldFingerByUid.get(h.noteUid)!;
      if (mask & (1 << occupied.indexOf(finger))) {
        released.push(h.noteUid);
        const lostFraction = (h.endTick - slice.onsetTick) / Math.max(1, h.endTick - (h.onsetTick ?? 0));
        releaseCost += (rollReleasableUids.has(h.noteUid) ? ROLL_RELEASE_COST : KINEMATIC_RELEASE_COST)
          + Math.max(0, lostFraction);
      } else heldFingers.set(finger, h.midi);
    }
    options.push({ heldFingers, releaseCost, releasedUids: released.length ? released : undefined });
  }
  return options;
}

/** A held note has to be explicitly released before its finger can be reused. */
function jointCost(
  slice: OnsetSlice,
  fingers: Finger[],
  held: Map<Finger, number>,
  profile: HandSpanProfile,
  ergoWeight = 1.0
) {
  for (let i = 0; i < fingers.length; i++) {
    const midi = held.get(fingers[i]);
    if (midi !== undefined && midi !== slice.notes[i].midi) return Infinity;
  }
  const evaluation = computeVerticalCost(slice, fingers, held, profile);
  if (held.size && evaluation.hasUnreachableSpan) return Infinity;
  return evaluation.hasUnreachableSpan
    ? evaluation.cost + evaluation.guardrailCost
    : ergoWeight * evaluation.cost + evaluation.guardrailCost;
}

export interface HeldReservation {
  finger: Finger;
  untilSliceIdx: number;
}

export function buildHeldFingerByUidFromBeam(
  slice: OnsetSlice,
  slices: OnsetSlice[],
  layers: BeamNode[][],
  t: number,
  pIdx: number,
  priorFingerByNoteUid?: Record<string, Finger>
): Map<string, Finger> {
  const heldFingerByUid = new Map<string, Finger>();
  if (slice.heldNotes.length === 0) {
    return heldFingerByUid;
  }
  const remaining = new Set<string>();
  for (const h of slice.heldNotes) {
    remaining.add(h.noteUid);
  }
  let cursor = pIdx;
  for (let back = t - 1; back >= 0 && remaining.size > 0 && cursor >= 0; back--) {
    const prevSlice = slices[back];
    const node = layers[back][cursor];
    if (node.releasedUids) {
      for (const relUid of node.releasedUids) {
        remaining.delete(relUid);
      }
    }
    for (let i = 0; i < prevSlice.notes.length; i++) {
      const uid = prevSlice.notes[i].noteUid;
      if (remaining.has(uid)) {
        heldFingerByUid.set(uid, node.fingers[i]);
        remaining.delete(uid);
      }
    }
    cursor = node.prevIdx;
  }
  if (priorFingerByNoteUid && remaining.size > 0) {
    for (const uid of remaining) {
      const priorF = priorFingerByNoteUid[uid];
      if (priorF) {
        heldFingerByUid.set(uid, priorF);
      }
    }
  }
  return heldFingerByUid;
}

export function buildHeldFingerMapFromBeam(
  slice: OnsetSlice,
  slices: OnsetSlice[],
  layers: BeamNode[][],
  t: number,
  pIdx: number,
  priorFingerByNoteUid?: Record<string, Finger>
): Map<Finger, number> {
  const heldMap = new Map<Finger, number>();
  if (slice.heldNotes.length === 0) {
    return heldMap;
  }
  const byUid = buildHeldFingerByUidFromBeam(
    slice,
    slices,
    layers,
    t,
    pIdx,
    priorFingerByNoteUid
  );
  for (const h of slice.heldNotes) {
    const f = byUid.get(h.noteUid);
    if (f !== undefined) {
      heldMap.set(f, h.midi);
    }
  }
  return heldMap;
}

export function resolveActiveNoteFingers(
  slice: OnsetSlice,
  cand: Finger[],
  slices: OnsetSlice[],
  layers: BeamNode[][],
  t: number,
  pIdx: number,
  neededUids: string[],
  releasedAtSlice?: string[]
): Map<string, Finger> {
  const result = new Map<string, Finger>();
  if (neededUids.length === 0) return result;
  const remaining = new Set(neededUids);
  if (releasedAtSlice) {
    for (const relUid of releasedAtSlice) {
      remaining.delete(relUid);
    }
  }

  for (let i = 0; i < slice.notes.length; i++) {
    const uid = slice.notes[i].noteUid;
    if (remaining.has(uid)) {
      result.set(uid, cand[i]);
      remaining.delete(uid);
    }
  }

  let cursor = pIdx;
  for (let back = t - 1; back >= 0 && remaining.size > 0; back--) {
    const prevSlice = slices[back];
    const node = layers[back][cursor];
    if (node.releasedUids) {
      for (const relUid of node.releasedUids) {
        remaining.delete(relUid);
      }
    }
    for (let i = 0; i < prevSlice.notes.length; i++) {
      const uid = prevSlice.notes[i].noteUid;
      if (remaining.has(uid)) {
        result.set(uid, node.fingers[i]);
        remaining.delete(uid);
      }
    }
    cursor = node.prevIdx;
  }
  return result;
}

export interface AnchorLookahead {
  priorCosts: number[][];
  hFuture: number[][];
  vertical: number[][];
  horizontal: number[][][];
  backward: number[][];
  bestNextChoice: number[][];
  reservationsByNoteUid: Map<string, HeldReservation[]>;
}

// Edits and strength changes often keep every physical move except the
// two sides of a lock. Key by the actual arguments of computeHorizontalCost,
// including substitutions, rather than object identity across worker messages.
interface CachedMotionEntry {
  cost: number;
  guardrailCost: number;
}
const motionCache = new Map<string, CachedMotionEntry[][]>();
const MAX_MOTION_TABLES = 2048;

function motionTable(
  prev: OnsetSlice, from: (Finger[] | null)[], next: OnsetSlice, to: (Finger[] | null)[],
  profile: HandSpanProfile, ignoreAnchors: boolean,
  prior?: PriorTable | null, ergoWeight = 1.0,
  shiftMultiplier = 1.0,
) {
  const exits = from.map(shape => shape && resolveDepartureFingers(prev, shape, ignoreAnchors));
  const ulnar = resolveHandUlnarProfile(profile, next.hand);
  const key = JSON.stringify([
    next.hand, profile.preset, profile.avoidThumbOnBlack, profile.preferStablePosition,
    ...(ulnar
      ? [
          ulnar.flex34,
          ulnar.flex45,
          ulnar.measuredAltHz34 ?? 0,
          ulnar.measuredAltHz45 ?? 0,
          Math.round(shiftMultiplier * 1000),
        ]
      : []),
    next.onsetSec - prev.onsetSec, prev.notes.map(n => [n.midi, n.durationSec]),
    next.notes.map(n => n.midi), exits, to,
  ]);
  let costs = motionCache.get(key);
  if (!costs) {
    costs = exits.map(f => to.map(g => {
      if (!f || !g) return { cost: Infinity, guardrailCost: 0 };
      const res = computeHorizontalCost(
        prev,
        f,
        next,
        g,
        profile,
        true,
        DEFAULT_COST_WEIGHTS,
        0,
        shiftMultiplier
      );
      return { cost: res.cost, guardrailCost: res.guardrailCost };
    }));
    if (motionCache.size >= MAX_MOTION_TABLES) motionCache.delete(motionCache.keys().next().value!);
    motionCache.set(key, costs);
  }
  const structuredTrans = prior && isStructuredPriorTable(prior)
    ? computeStructuredTransitionCosts(prev, exits, next, to, prior)
    : null;
  return costs.map((row, r) => row.map((entry, c) => {
    if (!Number.isFinite(entry.cost)) return Infinity;
    const extra = structuredTrans ? structuredTrans[r][c] : 0;
    return Number.isFinite(extra)
      ? ergoWeight * entry.cost + entry.guardrailCost + extra
      : Infinity;
  }));
}

export interface OtherHandZone {
  minPos: number;
  maxPos: number;
  centerPos: number;
}

const FINGER_CENTER_OFFSET = [0, -2.3, -1.1, -0.1, 0.85, 1.9];
const CROSS_HAND_MARGIN_SEC = 0.12;

/**
 * Summarize the active keyboard register of the opposite hand around each slice
 * so single-hand DP can prefer fingers that leave palm clearance when hands converge.
 */
export function buildOtherHandZones(onsetSlices: readonly OnsetSlice[]): Map<string, OtherHandZone> {
  const zones = new Map<string, OtherHandZone>();
  if (onsetSlices.length === 0) return zones;

  interface NoteInterval {
    start: number;
    end: number;
    pos: number;
  }
  const byHand: Record<Hand, NoteInterval[]> = { RH: [], LH: [] };
  const slicesByHand: Record<Hand, OnsetSlice[]> = { RH: [], LH: [] };
  for (const s of onsetSlices) {
    slicesByHand[s.hand].push(s);
    for (const n of s.notes) {
      byHand[s.hand].push({
        start: s.onsetSec - CROSS_HAND_MARGIN_SEC,
        end: s.onsetSec + Math.max(0, n.durationSec) + CROSS_HAND_MARGIN_SEC,
        pos: keyPos(n.midi),
      });
    }
  }
  if (byHand.RH.length === 0 || byHand.LH.length === 0) return zones;

  for (const hand of ["RH", "LH"] as const) {
    const other = byHand[hand === "RH" ? "LH" : "RH"].slice().sort((a, b) => a.start - b.start);
    const slices = slicesByHand[hand].slice().sort((a, b) => a.onsetSec - b.onsetSec);
    const active: NoteInterval[] = [];
    let cursor = 0;
    for (const s of slices) {
      let sEnd = s.onsetSec;
      for (const n of s.notes) sEnd = Math.max(sEnd, s.onsetSec + Math.max(0, n.durationSec));
      while (cursor < other.length && other[cursor].start <= sEnd) {
        if (other[cursor].end >= s.onsetSec) active.push(other[cursor]);
        cursor++;
      }
      for (let i = active.length - 1; i >= 0; i--) {
        if (active[i].end < s.onsetSec) active.splice(i, 1);
      }
      if (active.length === 0) continue;
      let minPos = Infinity;
      let maxPos = -Infinity;
      for (const iv of active) {
        if (iv.pos < minPos) minPos = iv.pos;
        if (iv.pos > maxPos) maxPos = iv.pos;
      }
      zones.set(s.sliceId, { minPos, maxPos, centerPos: (minPos + maxPos) * 0.5 });
    }
  }
  return zones;
}

export function computeCrossHandCrowdingCost(
  slice: OnsetSlice,
  fingers: readonly Finger[],
  zone: OtherHandZone | undefined,
  profile: HandSpanProfile
): number {
  if (!zone || slice.notes.length === 0) return 0;
  const scale = getSpanScale(profile);
  const dir = slice.hand === "RH" ? 1 : -1;
  let sum = 0;
  let count = 0;
  for (let i = 0; i < slice.notes.length; i++) {
    const f = fingers[i];
    if (!f) continue;
    sum += keyPos(slice.notes[i].midi) - dir * FINGER_CENTER_OFFSET[f] * scale;
    count++;
  }
  if (count === 0) return 0;
  const palmCenter = sum / count;
  const halfSpan = 2.2 * scale;
  const overlap = Math.max(
    0,
    Math.min(palmCenter + halfSpan, zone.maxPos) - Math.max(palmCenter - halfSpan, zone.minPos)
  );
  const excess = Math.max(0, overlap - 0.8);
  if (excess <= 0) return 0;
  const weight = slice.notes.length === 1 && slice.heldNotes.length === 0 ? 1.4 : 0.7;
  return weight * excess * excess;
}

export function computeAnchorLookahead(
  slices: OnsetSlice[],
  candidatesBySlice: Finger[][][],
  profile: HandSpanProfile,
  ignoreExistingFingerings = false,
  prior?: PriorTable | null,
  shared: ReadonlyMap<string, Finger> = recurringRunFingers(slices, profile),
  exitCost?: (last: Finger[]) => number,
  otherHandZones?: ReadonlyMap<string, OtherHandZone>,
  ulnarCtx?: UlnarSolveContext | null
): AnchorLookahead {
  const nSlices = slices.length;
  const emptyHeld = new Map<Finger, number>();

  // A repeated chord has the same unloaded hand geometry. Keep this cache
  // local to the phrase and profile. Held notes and priors are scored later.
  const shapes = new Map<string, ReturnType<typeof computeVerticalCost>[]>();
  const vertical = candidatesBySlice.map((cands, t) => {
    const slice = slices[t];
    const key = JSON.stringify([slice.hand, slice.notes.map(n => n.midi), cands]);
    let costs = shapes.get(key);
    if (!costs) {
      costs = cands.map(cand => computeVerticalCost(slice, cand, emptyHeld, profile));
      shapes.set(key, costs);
    }
    return costs;
  });
  const ergoWeight = getStructuredErgonomicWeight(prior);
  const structuredPrior = isStructuredPriorTable(prior);
  // Protect multi-note chords from severe ergonomic distortion when a structured
  // neural prior compresses base ergonomic costs (e.g. ergonomic=0.008 allowing a
  // cramped 1-2-3 sixth chord to beat a comfortable 4-2-1 / 5-3-1 by a tiny logit tie).
  // Only applies on unheld >=3-note chords so A* heuristics remain strictly admissible.
  const CHORD_EXCESS_GUARD_FLOOR = 0.25;
  const CHORD_EXCESS_COMFORT_CAP = 6.0;
  const CHORD_EXCESS_THRESHOLD = 10.0;
  // Share the same finite preferences across backward DP, A* and local edits.
  const priorCosts = candidatesBySlice.map((cands, t) => {
    const slice = slices[t];
    const preferred = shared.get(slice.sliceId);
    const zone = otherHandZones?.get(slice.sliceId);
    const unaryTemp = ulnarCtx
      ? 1.0 + 0.6 * ulnarCtx.maxStiff * ulnarCtx.lookaheadRisks[t]
      : 1.0;
    const structuredSlice = structuredPrior && prior
      ? computeStructuredSliceCosts(slice, cands, prior, unaryTemp)
      : null;
    const scores = vertical[t];
    let minFeasibleVert = Infinity;
    if (
      structuredPrior &&
      ergoWeight < CHORD_EXCESS_GUARD_FLOOR &&
      slice.notes.length >= 3 &&
      slice.heldNotes.length === 0
    ) {
      for (const s of scores) {
        if (!s.hasUnreachableSpan && s.cost < minFeasibleVert) {
          minFeasibleVert = s.cost;
        }
      }
    }
    const guardSlope =
      minFeasibleVert < CHORD_EXCESS_COMFORT_CAP
        ? CHORD_EXCESS_GUARD_FLOOR - ergoWeight
        : 0;
    return cands.map((cand, idx) => {
      const score = scores[idx];
      const excessGuard =
        guardSlope > 0 && !score.hasUnreachableSpan
          ? Math.max(0, score.cost - minFeasibleVert - CHORD_EXCESS_THRESHOLD) * guardSlope
          : 0;
      return (
        (structuredSlice
          ? structuredSlice[idx]
          : computeCandidatePriorCost(slice, cand, prior, preferred, unaryTemp)) +
        excessGuard +
        ergoWeight * (
          (preferred && cand[0] !== preferred ? DEFAULT_COST_WEIGHTS.vertical.repeatDeviation : 0) +
          computeCrossHandCrowdingCost(slice, cand, zone, profile)
        )
      );
    });
  });
  // The prior and neighbouring notes may only rank reachable shapes. Preserve
  // the original diagnostic path when the score itself has no feasible shape.
  const baseVertCosts = vertical.map((scores, t) => {
    const anyFeasible = scores.some(score => !score.hasUnreachableSpan);
    return scores.map((score, i) => anyFeasible && score.hasUnreachableSpan
      ? Infinity
      : (score.hasUnreachableSpan
          ? score.cost + score.guardrailCost
          : ergoWeight * score.cost + score.guardrailCost) + priorCosts[t][i]);
  });
  // Leave indices intact for traceback but skip both incident edges of
  // a discarded shape. An all-infeasible slice retains its diagnostic costs.
  const reachable = candidatesBySlice.map((shapes, t) =>
    shapes.map((shape, i) => baseVertCosts[t][i] === Infinity ? null : shape)
  );
  const horizontal: number[][][] = Array.from({length:nSlices}, () => []);

  const backward: number[][] = Array.from({ length: nSlices }, () => []);
  const hFuture: number[][] = Array.from({ length: nSlices }, () => []);
  const bestNextChoice: number[][] = Array.from({ length: nSlices }, () => []);

  const last = nSlices - 1;
  for (let c = 0; c < candidatesBySlice[last].length; c++) {
    hFuture[last][c] = exitCost?.(candidatesBySlice[last][c]) ?? 0;
    backward[last][c] = baseVertCosts[last][c] + hFuture[last][c];
    bestNextChoice[last][c] = -1;
  }

  for (let t = nSlices - 2; t >= 0; t--) {
    const currCands = candidatesBySlice[t];
    const nextCands = candidatesBySlice[t + 1];
    const shiftMult = ulnarCtx
      ? computeMicroLiftShiftMultiplier(
          t + 1,
          ulnarCtx.legatoCtx,
          ulnarCtx.lookaheadRisks[t + 1],
          ulnarCtx.ulnar
        )
      : 1.0;
    horizontal[t] = motionTable(
      slices[t],
      reachable[t],
      slices[t + 1],
      reachable[t + 1],
      profile,
      ignoreExistingFingerings,
      prior,
      ergoWeight,
      shiftMult
    );
    for (let c = 0; c < currCands.length; c++) {
      const transitions = horizontal[t][c];
      let bestNext = Infinity;
      let bestNc = 0;
      for (let nc = 0; nc < nextCands.length; nc++) {
        const total = transitions[nc] + backward[t + 1][nc];
        if (total < bestNext) {
          bestNext = total;
          bestNc = nc;
        }
      }
      hFuture[t][c] = bestNext;
      backward[t][c] = baseVertCosts[t][c] + bestNext;
      bestNextChoice[t][c] = bestNc;
    }
  }

  // Reserve fingers required by future anchored notes while earlier notes are held
  const reservationsByNoteUid = new Map<string, HeldReservation[]>();
  if (!ignoreExistingFingerings) {
    for (let u = 0; u < nSlices; u++) {
      const slice = slices[u];
      const cands = candidatesBySlice[u];
      if (cands.length === 0 || slice.heldNotes.length === 0) continue;

      for (let i = 0; i < slice.notes.length; i++) {
        const note = slice.notes[i];
        if (note.anchorFinger === undefined) continue;
        // Only reserve if all surviving candidates at slice u commit this note to the same finger
        const f0 = cands[0][i];
        if (!cands.every((c) => c[i] === f0)) continue;

        for (const held of slice.heldNotes) {
          if (held.midi === note.midi) continue;
          let list = reservationsByNoteUid.get(held.noteUid);
          if (!list) {
            list = [];
            reservationsByNoteUid.set(held.noteUid, list);
          }
          list.push({ finger: f0, untilSliceIdx: u });
        }
      }
    }
  }

  return { hFuture, backward, bestNextChoice, reservationsByNoteUid, vertical: baseVertCosts, horizontal, priorCosts };
}

export function resolveCrossSliceAnchorConflicts(
  slices: OnsetSlice[],
  candidatesBySlice: Finger[][][],
  profile: HandSpanProfile,
  anchorConflictSliceIds: Set<string>
): void {
  const scale = getSpanScale(profile);
  const committedByUid = new Map<string, { midi: number; finger: Finger }>();

  for (let t = 0; t < slices.length; t++) {
    const slice = slices[t];
    const cands = candidatesBySlice[t];
    if (slice.heldNotes.length > 0 && cands.length > 0) {
      const conflictedNoteUids = new Set<string>();
      for (let i = 0; i < slice.notes.length; i++) {
        const sNote = slice.notes[i];
        if (sNote.anchorFinger === undefined) continue;
        const fS = cands[0][i];
        if (!cands.every((c) => c[i] === fS)) continue;

        const posS = toHandFramePos(sNote.midi, slice.hand);
        for (const held of slice.heldNotes) {
          const hCommitted = committedByUid.get(held.noteUid);
          if (!hCommitted) continue;

          if (hCommitted.finger === fS && hCommitted.midi !== sNote.midi) {
            conflictedNoteUids.add(sNote.noteUid);
            break;
          }
          const dist = Math.abs(posS - toHandFramePos(hCommitted.midi, slice.hand));
          const maxSpan = getMaxSpan(hCommitted.finger, fS, scale);
          if (dist > maxSpan + 1e-6) {
            const allFingers: Finger[] = [1, 2, 3, 4, 5];
            const canImprove = allFingers.some(
              (fAlt) =>
                fAlt !== hCommitted.finger && getMaxSpan(hCommitted.finger, fAlt, scale) + 1e-6 >= dist
            );
            if (canImprove) {
              conflictedNoteUids.add(sNote.noteUid);
              break;
            }
          }
        }
      }

      if (conflictedNoteUids.size > 0) {
        anchorConflictSliceIds.add(slice.sliceId);
        candidatesBySlice[t] = generateSliceCandidates(
          slice,
          false,
          profile,
          conflictedNoteUids
        ).candidates;
      }
    }

    const updatedCands = candidatesBySlice[t];
    if (updatedCands.length > 0) {
      for (let i = 0; i < slice.notes.length; i++) {
        const note = slice.notes[i];
        if (note.anchorFinger === undefined) continue;
        const f0 = updatedCands[0][i];
        if (updatedCands.every((c) => c[i] === f0)) {
          committedByUid.set(note.noteUid, { midi: note.midi, finger: f0 });
        }
      }
    }
  }
}

export function buildStateKeyAndLookaheadPenalty(
  slice: OnsetSlice,
  cand: Finger[],
  slices: OnsetSlice[],
  layers: BeamNode[][],
  t: number,
  pIdx: number,
  cIdx: number,
  nextSliceHeldUids: string[],
  lookahead: { hFuture: number[][]; reservationsByNoteUid: Map<string, HeldReservation[]> } | null,
  releasedAtSlice?: string[]
): { stateKey: string; penalty: number } {
  let penalty = lookahead ? lookahead.hFuture[t][cIdx] : 0;
  let stateKey = cand.join("");
  if (nextSliceHeldUids.length > 0) {
    const carried = resolveActiveNoteFingers(
      slice,
      cand,
      slices,
      layers,
      t,
      pIdx,
      nextSliceHeldUids,
      releasedAtSlice
    );
    stateKey += `|${nextSliceHeldUids.map((uid) => carried.get(uid) ?? 0).join("")}`;
    if (lookahead) {
      const stealPenalty = DEFAULT_COST_WEIGHTS.vertical.heldStealPenalty;
      for (const [uid, f] of carried.entries()) {
        const resList = lookahead.reservationsByNoteUid.get(uid);
        if (resList && resList.some((r) => r.untilSliceIdx > t && r.finger === f)) {
          penalty += stealPenalty;
        }
      }
    }
  }
  return { stateKey, penalty };
}

export interface SegmentBeamContext {
  candidatesBySlice: Finger[][][];
  lookahead: AnchorLookahead | null;
}

/**
 * Generates slice candidates, resolves cross-slice anchor conflicts, and computes
 * unconditional backward 1st-order DP lookahead bounds & anchor reservations.
 */
export function prepareSegmentBeamContext(
  slices: OnsetSlice[],
  profile: HandSpanProfile,
  anchorConflictSliceIds: Set<string>,
  ignoreExistingFingerings = false,
  prior?: PriorTable | null,
  shared?: ReadonlyMap<string, Finger>,
  exitCost?: (last: Finger[]) => number,
  otherHandZones?: ReadonlyMap<string, OtherHandZone>,
  ulnarCtx?: UlnarSolveContext | null
): SegmentBeamContext {
  const candidatesBySlice: Finger[][][] = [];
  let hasAnyAnchors = false;

  for (let t = 0; t < slices.length; t++) {
    const slice = slices[t];
    if (!ignoreExistingFingerings && slice.notes.some((n) => n.anchorFinger !== undefined)) {
      hasAnyAnchors = true;
    }
    const { candidates, hadAnchorConflict } = generateSliceCandidates(
      slice,
      ignoreExistingFingerings,
      profile
    );
    if (hadAnchorConflict) {
      anchorConflictSliceIds.add(slice.sliceId);
    }
    candidatesBySlice.push(candidates);
  }

  if (hasAnyAnchors) {
    resolveCrossSliceAnchorConflicts(slices, candidatesBySlice, profile, anchorConflictSliceIds);
  }

  const lookahead =
    slices.length > 0
      ? computeAnchorLookahead(
          slices,
          candidatesBySlice,
          profile,
          ignoreExistingFingerings,
          prior,
          shared,
          exitCost,
          otherHandZones,
          ulnarCtx
        )
      : null;

  return { candidatesBySlice, lookahead };
}

export interface AdvanceBeamLayerOptions {
  slices: OnsetSlice[];
  layers: BeamNode[][];
  t: number;
  candidates: Finger[][];
  nextSliceHeldUids: string[];
  lookahead: SegmentBeamContext["lookahead"];
  profile: HandSpanProfile;
  ignoreExistingFingerings?: boolean;
  priorFingerByNoteUid?: Record<string, Finger>;
  prevPrefixSlice?: OnsetSlice | null;
  prevPrefixFingers?: Finger[] | null;
  rollReleasableUids?: Set<string>;
  prior?: PriorTable | null;
  ulnarCtx?: UlnarSolveContext | null;
}

/**
 * Expands and prunes one Beam Search DP layer (`BEAM_WIDTH`, adaptively expanded on
 * high-risk ulnar windows) for slice index `t`.
 */
export function advanceBeamLayer(opts: AdvanceBeamLayerOptions): BeamNode[] {
  const {
    slices,
    layers,
    t,
    candidates,
    nextSliceHeldUids,
    lookahead,
    profile,
    ignoreExistingFingerings = false,
    priorFingerByNoteUid,
    prevPrefixSlice,
    prevPrefixFingers,
    rollReleasableUids = EMPTY_ROLL_UIDS,
    prior,
    ulnarCtx,
  } = opts;

  const slice = slices[t];
  const nextBeam: BeamNode[] = [];
  const ergoWeight = getStructuredErgonomicWeight(prior);
  const unaryTemp = ulnarCtx
    ? 1.0 + 0.6 * ulnarCtx.maxStiff * ulnarCtx.lookaheadRisks[t]
    : 1.0;
  const cachedPriorCosts = lookahead?.priorCosts[t] ?? (prior
    ? (isStructuredPriorTable(prior)
        ? computeStructuredSliceCosts(slice, candidates, prior, unaryTemp)
        : candidates.map((cand) => computeCandidatePriorCost(slice, cand, prior, undefined, unaryTemp)))
    : null);
  const activeBeamWidth = ulnarCtx
    ? Math.round(BEAM_WIDTH * (1 + 1.5 * ulnarCtx.maxStiff * ulnarCtx.lookaheadRisks[t]))
    : BEAM_WIDTH;

  if (t === 0) {
    const heldFingerByUid = buildHeldFingerByUidFromBeam(
      slice,
      slices,
      layers,
      0,
      -1,
      priorFingerByNoteUid
    );
    const releaseOptions = buildHeldReleaseOptions(slice, heldFingerByUid, rollReleasableUids);
    for (const relOpt of releaseOptions) {
      for (let cIdx = 0; cIdx < candidates.length; cIdx++) {
        const cand = candidates[cIdx];
        const vertCost = jointCost(slice, cand, relOpt.heldFingers, profile, ergoWeight);
        const priorCost = cachedPriorCosts !== null ? cachedPriorCosts[cIdx] : 0;
        const heldPriorCost = relOpt.heldFingers.size > 0
          ? computeStructuredHeldCosts(slice, cand, heldFingerByUid, relOpt.releasedUids, prior)
          : 0;
        let horizCost = 0;
        if (prevPrefixSlice && prevPrefixFingers) {
          const hRes = computeHorizontalCost(
            prevPrefixSlice,
            prevPrefixFingers,
            slice,
            cand,
            profile,
            ignoreExistingFingerings
          );
          horizCost = ergoWeight * hRes.cost + hRes.guardrailCost;
        }
        if (!Number.isFinite(vertCost) || lookahead?.vertical[t][cIdx] === Infinity) continue;
        const totalCost = vertCost + priorCost + heldPriorCost + horizCost + relOpt.releaseCost;
        const { stateKey, penalty } = buildStateKeyAndLookaheadPenalty(
          slice,
          cand,
          slices,
          layers,
          t,
          -1,
          cIdx,
          nextSliceHeldUids,
          lookahead,
          relOpt.releasedUids
        );
        nextBeam.push({
          fingers: cand,
          candidateIndex: cIdx,
          totalCost,
          losses: relOpt.releasedUids?.length ?? 0,
          rankScore: totalCost + penalty,
          prevIdx: -1,
          stateKey,
          releasedUids: relOpt.releasedUids,
          ulnarMask: 0,
        });
      }
    }
  } else {
    const prevBeam = layers[t - 1];
    const prevSlice = slices[t - 1];
    const dt = Math.max(0.05, slice.onsetSec - prevSlice.onsetSec);
    const dtWindow =
      t >= 2 ? Math.max(0.05, slice.onsetSec - slices[t - 2].onsetSec) : Infinity;
    const currHeldUids =
      ulnarCtx && slice.heldNotes.length > 0
        ? new Set(slice.heldNotes.map((h) => h.noteUid))
        : undefined;
    const shiftMult = ulnarCtx
      ? computeMicroLiftShiftMultiplier(
          t,
          ulnarCtx.legatoCtx,
          ulnarCtx.lookaheadRisks[t],
          ulnarCtx.ulnar
        )
      : 1.0;
    const cachedVertCosts =
      slice.heldNotes.length === 0
        ? candidates.map((cand) => {
            const ev = computeVerticalCost(slice, cand, EMPTY_HELD_MAP, profile);
            return ev.hasUnreachableSpan
              ? ev.cost + ev.guardrailCost
              : ergoWeight * ev.cost + ev.guardrailCost;
          })
        : null;

    for (let pIdx = 0; pIdx < prevBeam.length; pIdx++) {
      const prevNode = prevBeam[pIdx];
      const transitions = prevNode.candidateIndex !== undefined
        ? lookahead?.horizontal[t - 1][prevNode.candidateIndex] : undefined;
      const prevExitFingers = ulnarCtx
        ? resolveDepartureFingers(prevSlice, prevNode.fingers, ignoreExistingFingerings)
        : prevNode.fingers;
      const heldFingerByUid =
        slice.heldNotes.length > 0
          ? buildHeldFingerByUidFromBeam(
              slice,
              slices,
              layers,
              t,
              pIdx,
              priorFingerByNoteUid
            )
          : null;
      const releaseOptions =
        heldFingerByUid !== null
          ? buildHeldReleaseOptions(slice, heldFingerByUid, rollReleasableUids)
          : [{ heldFingers: EMPTY_HELD_MAP, releaseCost: 0 } as HeldReleaseOption];

      for (const relOpt of releaseOptions) {
        for (let cIdx = 0; cIdx < candidates.length; cIdx++) {
          const cand = candidates[cIdx];
          const vertCost =
            cachedVertCosts !== null
              ? cachedVertCosts[cIdx]
              : jointCost(slice, cand, relOpt.heldFingers, profile, ergoWeight);
          const priorCost = cachedPriorCosts !== null ? cachedPriorCosts[cIdx] : 0;
          const heldPriorCost =
            heldFingerByUid !== null && relOpt.heldFingers.size > 0
              ? computeStructuredHeldCosts(slice, cand, heldFingerByUid, relOpt.releasedUids, prior)
              : 0;
          if (!Number.isFinite(vertCost) || lookahead?.vertical[t][cIdx] === Infinity) continue;
          let horiz: number;
          if (transitions !== undefined) {
            horiz = transitions[cIdx];
          } else {
            const hRes = computeHorizontalCost(
              prevSlice,
              prevNode.fingers,
              slice,
              cand,
              profile,
              ignoreExistingFingerings,
              DEFAULT_COST_WEIGHTS,
              0,
              shiftMult
            );
            horiz = ergoWeight * hRes.cost + hRes.guardrailCost;
          }
          let stepMask = 0;
          let oscCost = 0;
          if (ulnarCtx) {
            stepMask = extractVoiceAlignedUlnarMask(
              prevSlice.notes,
              prevExitFingers,
              slice.notes,
              cand,
              dt,
              currHeldUids
            );
            if (t >= 2) {
              oscCost = computeTrigramUlnarOscillationCost(
                prevNode.ulnarMask ?? 0,
                stepMask,
                dtWindow,
                ulnarCtx.ulnar
              );
            }
          }
          const totalCost =
            prevNode.totalCost + vertCost + priorCost + heldPriorCost + horiz + oscCost + relOpt.releaseCost;
          const { stateKey, penalty } = buildStateKeyAndLookaheadPenalty(
            slice,
            cand,
            slices,
            layers,
            t,
            pIdx,
            cIdx,
            nextSliceHeldUids,
            lookahead,
            relOpt.releasedUids
          );
          const fullStateKey = stepMask !== 0 ? `${stateKey}|u:${stepMask}` : stateKey;
          nextBeam.push({
            fingers: cand,
            candidateIndex: cIdx,
            totalCost,
            losses: prevNode.losses + (relOpt.releasedUids?.length ?? 0),
            rankScore: totalCost + penalty,
            prevIdx: pIdx,
            stateKey: fullStateKey,
            releasedUids: relOpt.releasedUids,
            ulnarMask: stepMask,
          });
        }
      }
    }
  }

  // Deduplicate dominated Markov states before pruning to activeBeamWidth
  nextBeam.sort((a, b) => a.losses - b.losses || a.rankScore - b.rankScore || a.totalCost - b.totalCost);
  const deduped: BeamNode[] = [];
  const seenStates = new Set<string>();
  for (const node of nextBeam) {
    if (seenStates.has(node.stateKey)) continue;
    seenStates.add(node.stateKey);
    deduped.push(node);
    if (deduped.length >= activeBeamWidth) break;
  }
  return deduped;
}

interface AStarNode {
  losses: number;
  t: number;
  cIdx: number;
  g: number;
  f: number;
  parentIdx: number;
  nextHeldByUid: Map<string, Finger>;
  stateKey: string;
  releasedUids?: string[];
  ulnarMask: number;
}

class MinNodeHeap {
  private readonly heap: number[] = [];

  constructor(private readonly nodes: AStarNode[]) {}

  get size(): number {
    return this.heap.length;
  }

  push(nodeIdx: number): void {
    this.heap.push(nodeIdx);
    this.siftUp(this.heap.length - 1);
  }

  pop(): number {
    const top = this.heap[0];
    const last = this.heap.pop()!;
    if (this.heap.length > 0) {
      this.heap[0] = last;
      this.siftDown(0);
    }
    return top;
  }

  private isLess(aIdx: number, bIdx: number): boolean {
    const a = this.nodes[aIdx];
    const b = this.nodes[bIdx];
    if (a.losses !== b.losses) return a.losses < b.losses;
    if (a.f !== b.f) return a.f < b.f;
    if (a.t !== b.t) return a.t > b.t; // prefer deeper slices on exact f ties
    return a.g < b.g;
  }

  private siftUp(idx: number): void {
    let i = idx;
    while (i > 0) {
      const parent = (i - 1) >> 1;
      if (this.isLess(this.heap[i], this.heap[parent])) {
        const tmp = this.heap[i];
        this.heap[i] = this.heap[parent];
        this.heap[parent] = tmp;
        i = parent;
      } else {
        break;
      }
    }
  }

  private siftDown(idx: number): void {
    let i = idx;
    const n = this.heap.length;
    while (true) {
      let best = i;
      const left = 2 * i + 1;
      const right = left + 1;
      if (left < n && this.isLess(this.heap[left], this.heap[best])) {
        best = left;
      }
      if (right < n && this.isLess(this.heap[right], this.heap[best])) {
        best = right;
      }
      if (best === i) break;
      const tmp = this.heap[i];
      this.heap[i] = this.heap[best];
      this.heap[best] = tmp;
      i = best;
    }
  }
}

function recordSolvedPath(
  slices: OnsetSlice[],
  chosenFingersBySlice: Finger[][],
  fingerByNoteUid: Record<string, Finger>,
  repairedAnchorUids: string[],
  ignoreExistingFingerings: boolean
): void {
  for (let t = 0; t < slices.length; t++) {
    const slice = slices[t];
    const fingers = chosenFingersBySlice[t];
    for (let i = 0; i < slice.notes.length; i++) {
      const note = slice.notes[i];
      fingerByNoteUid[note.noteUid] = fingers[i];
      if (
        !ignoreExistingFingerings &&
        note.anchorFinger !== undefined &&
        fingers[i] !== note.anchorFinger
      ) {
        repairedAnchorUids.push(note.noteUid);
      }
    }
  }
}

interface SegmentSolveOutput {
  chosen: Finger[][];
  releasesBySlice: Array<string[] | undefined>;
  totalCost: number;
}

/** With no held notes, the backward pass already priced every continuation. */
export function traceUnheldPath(
  candidates: Finger[][][],
  lookahead: AnchorLookahead,
  entryCost?: (first: Finger[]) => number
): SegmentSolveOutput {
  let index = 0;
  let totalCost = Infinity;
  for (let i = 0; i < candidates[0].length; i++) {
    const cost = lookahead.backward[0][i] + (entryCost?.(candidates[0][i]) ?? 0);
    if (cost < totalCost) {
      totalCost = cost;
      index = i;
    }
  }
  const chosen = candidates.map((shapes, t) => {
    const shape = shapes[index];
    index = lookahead.bestNextChoice[t][index];
    return shape;
  });
  return { chosen, releasesBySlice: new Array(chosen.length), totalCost };
}

/**
 * Sparse exact 2nd-order forward DP for unheld segments when beginner ulnar guardrails
 * are active. Tracks `(cIdx, ulnarMask)` so rapid monophonic `3-4-3` / `4-5-4` trills
 * and parallel double-note oscillations never bypass 2nd-order oscillation penalties.
 */
export function solveUnheldSegmentSecondOrderDP(
  slices: OnsetSlice[],
  candidatesBySlice: Finger[][][],
  lookahead: AnchorLookahead,
  ulnarCtx: UlnarSolveContext,
  ignoreExistingFingerings = false,
  entryCost?: (first: Finger[]) => number,
  exitCost?: (last: Finger[]) => number
): SegmentSolveOutput {
  const nSlices = slices.length;
  interface DpCell {
    g: number;
    prevKey: number;
    cIdx: number;
    mask: number;
  }

  const exitsBySlice: Finger[][][] = slices.map((slice, t) =>
    candidatesBySlice[t].map((cand) =>
      resolveDepartureFingers(slice, cand, ignoreExistingFingerings)
    )
  );

  const layers: Array<Map<number, DpCell>> = Array.from(
    { length: nSlices },
    () => new Map<number, DpCell>()
  );

  for (let cIdx = 0; cIdx < candidatesBySlice[0].length; cIdx++) {
    const base = lookahead.vertical[0][cIdx];
    if (!Number.isFinite(base)) continue;
    const g = base + (entryCost?.(candidatesBySlice[0][cIdx]) ?? 0);
    if (!Number.isFinite(g)) continue;
    layers[0].set(cIdx << 4, { g, prevKey: -1, cIdx, mask: 0 });
  }

  for (let t = 1; t < nSlices; t++) {
    const prevLayer = layers[t - 1];
    const currLayer = layers[t];
    const prevSlice = slices[t - 1];
    const currSlice = slices[t];
    const currCands = candidatesBySlice[t];
    const dt = Math.max(0.05, currSlice.onsetSec - prevSlice.onsetSec);
    const dtWindow =
      t >= 2 ? Math.max(0.05, currSlice.onsetSec - slices[t - 2].onsetSec) : Infinity;

    for (const [prevKey, prevCell] of prevLayer.entries()) {
      const transitions = lookahead.horizontal[t - 1][prevCell.cIdx];
      const prevExit = exitsBySlice[t - 1][prevCell.cIdx];
      for (let cIdx = 0; cIdx < currCands.length; cIdx++) {
        const vert = lookahead.vertical[t][cIdx];
        const trans = transitions[cIdx];
        if (!Number.isFinite(vert) || !Number.isFinite(trans)) continue;

        const stepMask = extractVoiceAlignedUlnarMask(
          prevSlice.notes,
          prevExit,
          currSlice.notes,
          currCands[cIdx],
          dt
        );
        const oscCost =
          t >= 2
            ? computeTrigramUlnarOscillationCost(
                prevCell.mask,
                stepMask,
                dtWindow,
                ulnarCtx.ulnar
              )
            : 0;

        const g = prevCell.g + vert + trans + oscCost;
        const key = (cIdx << 4) | stepMask;
        const existing = currLayer.get(key);
        if (!existing || g < existing.g) {
          currLayer.set(key, { g, prevKey, cIdx, mask: stepMask });
        }
      }
    }
  }

  const last = nSlices - 1;
  let bestKey = -1;
  let bestTotal = Infinity;
  for (const [key, cell] of layers[last].entries()) {
    const total = cell.g + (exitCost?.(candidatesBySlice[last][cell.cIdx]) ?? 0);
    if (total < bestTotal) {
      bestTotal = total;
      bestKey = key;
    }
  }

  if (bestKey < 0) {
    return traceUnheldPath(candidatesBySlice, lookahead, entryCost);
  }

  const chosen: Finger[][] = new Array(nSlices);
  let cursor = bestKey;
  for (let t = last; t >= 0; t--) {
    const cell = layers[t].get(cursor)!;
    chosen[t] = candidatesBySlice[t][cell.cIdx];
    cursor = cell.prevKey;
  }

  return { chosen, releasesBySlice: new Array(nSlices), totalCost: bestTotal };
}

function solvePhraseSegmentBeamFallback(
  slices: OnsetSlice[],
  candidatesBySlice: Finger[][][],
  lookahead: AnchorLookahead | null,
  profile: HandSpanProfile,
  ignoreExistingFingerings: boolean,
  rollReleasableUids: Set<string> = EMPTY_ROLL_UIDS,
  prior?: PriorTable | null,
  ulnarCtx?: UlnarSolveContext | null
): SegmentSolveOutput {
  const layers: BeamNode[][] = [];

  for (let t = 0; t < slices.length; t++) {
    const nextSliceHeldUids =
      t + 1 < slices.length ? slices[t + 1].heldNotes.map((h) => h.noteUid) : [];
    layers.push(
      advanceBeamLayer({
        slices,
        layers,
        t,
        candidates: candidatesBySlice[t],
        nextSliceHeldUids,
        lookahead,
        profile,
        ignoreExistingFingerings,
        rollReleasableUids,
        prior,
        ulnarCtx,
      })
    );
  }

  const lastLayer = layers[layers.length - 1];
  let bestIdx = 0;
  for (let i = 1; i < lastLayer.length; i++) {
    if (lastLayer[i].losses === lastLayer[bestIdx].losses && lastLayer[i].totalCost < lastLayer[bestIdx].totalCost) {
      bestIdx = i;
    }
  }

  const totalCost = lastLayer[bestIdx]?.totalCost ?? 0;
  const chosen: Finger[][] = new Array(slices.length);
  const releasesBySlice: Array<string[] | undefined> = new Array(slices.length);
  let cursor = bestIdx;
  for (let t = slices.length - 1; t >= 0; t--) {
    const node = layers[t][cursor];
    chosen[t] = node.fingers;
    releasesBySlice[t] = node.releasedUids;
    cursor = node.prevIdx;
  }
  return { chosen, releasesBySlice, totalCost };
}

function buildNextHeldState(
  slice: OnsetSlice,
  cand: Finger[],
  prevHeldByUid: Map<string, Finger> | null,
  nextSliceHeldUids: string[],
  lookahead: AnchorLookahead | null,
  t: number,
  cIdx: number,
  releasedAtSlice?: string[]
): { nextHeldByUid: Map<string, Finger>; stateKey: string; heuristic: number } {
  let heuristic = lookahead ? lookahead.hFuture[t][cIdx] : 0;
  let stateKey = String(cIdx);
  const nextHeldByUid = new Map<string, Finger>();

  if (nextSliceHeldUids.length > 0) {
    const stealPenalty = DEFAULT_COST_WEIGHTS.vertical.heldStealPenalty;
    const suffixParts: number[] = [];
    const releasedSet = releasedAtSlice ? new Set(releasedAtSlice) : null;

    for (const uid of nextSliceHeldUids) {
      let f: Finger | undefined;
      if (!releasedSet || !releasedSet.has(uid)) {
        for (let i = 0; i < slice.notes.length; i++) {
          if (slice.notes[i].noteUid === uid) {
            f = cand[i];
            break;
          }
        }
        if (f === undefined && prevHeldByUid) {
          f = prevHeldByUid.get(uid);
        }
      }
      if (f !== undefined) {
        nextHeldByUid.set(uid, f);
        if (lookahead) {
          const resList = lookahead.reservationsByNoteUid.get(uid);
          if (resList && resList.some((r) => r.untilSliceIdx > t && r.finger === f)) {
            heuristic += stealPenalty;
          }
        }
      }
      suffixParts.push(f ?? 0);
    }
    stateKey += `|${suffixParts.join("")}`;
  }

  return { nextHeldByUid, stateKey, heuristic };
}

function solvePhraseSegmentAStar(
  slices: OnsetSlice[],
  candidatesBySlice: Finger[][][],
  lookahead: AnchorLookahead,
  profile: HandSpanProfile,
  rollReleasableUids: Set<string> = EMPTY_ROLL_UIDS,
  ergoWeight = 1.0,
  ulnarCtx?: UlnarSolveContext | null,
  ignoreExistingFingerings = false,
  prior?: PriorTable | null
): SegmentSolveOutput | null {
  const nSlices = slices.length;
  let expansionPerSlice = ASTAR_MAX_EXPANSIONS_PER_SLICE;
  if (ulnarCtx) {
    let maxRisk = 0;
    for (let i = 0; i < ulnarCtx.lookaheadRisks.length; i++) {
      if (ulnarCtx.lookaheadRisks[i] > maxRisk) maxRisk = ulnarCtx.lookaheadRisks[i];
    }
    if (maxRisk > 0) {
      expansionPerSlice = Math.round(
        ASTAR_MAX_EXPANSIONS_PER_SLICE * (1 + ulnarCtx.maxStiff * maxRisk)
      );
    }
  }
  const maxExpansions = Math.max(
    ASTAR_MIN_EXPANSION_BUDGET,
    nSlices * expansionPerSlice
  );
  const emptyHeld = EMPTY_HELD_MAP;

  const nextHeldUidsBySlice: string[][] = slices.map((_, t) =>
    t + 1 < nSlices ? slices[t + 1].heldNotes.map((h) => h.noteUid) : []
  );
  const heldUidSetBySlice: Array<Set<string> | undefined> = ulnarCtx
    ? slices.map((s) =>
        s.heldNotes.length > 0 ? new Set(s.heldNotes.map((h) => h.noteUid)) : undefined
      )
    : [];

  const nodes: AStarNode[] = [];
  const heap = new MinNodeHeap(nodes);
  const bestNodeByLayer: Array<Map<string, number>> = Array.from(
    { length: nSlices },
    () => new Map<string, number>()
  );

  // Seed t = 0
  const slice0 = slices[0];
  const cands0 = candidatesBySlice[0];
  for (let cIdx = 0; cIdx < cands0.length; cIdx++) {
    const cand = cands0[cIdx];
    const g = lookahead.vertical[0][cIdx];
    if (!Number.isFinite(g)) continue;
    const { nextHeldByUid, stateKey, heuristic } = buildNextHeldState(
      slice0,
      cand,
      null,
      nextHeldUidsBySlice[0],
      lookahead,
      0,
      cIdx
    );
    const prevBest = bestNodeByLayer[0].get(stateKey);
    if (prevBest !== undefined && nodes[prevBest].g <= g) continue;
    bestNodeByLayer[0].set(stateKey, nodes.length);
    const nodeIdx = nodes.length;
    nodes.push({
      t: 0,
      losses: 0,
      cIdx,
      g,
      f: g + heuristic,
      parentIdx: -1,
      nextHeldByUid,
      stateKey,
      ulnarMask: 0,
    });
    heap.push(nodeIdx);
  }

  let expansions = 0;
  while (heap.size > 0) {
    const nodeIdx = heap.pop();
    const node = nodes[nodeIdx];
    if (bestNodeByLayer[node.t].get(node.stateKey) !== nodeIdx) {
      continue;
    }

    if (node.t === nSlices - 1) {
      const totalCost = node.g;
      const chosen: Finger[][] = new Array(nSlices);
      const releasesBySlice: Array<string[] | undefined> = new Array(nSlices);
      let cursor = nodeIdx;
      while (cursor >= 0) {
        const cur = nodes[cursor];
        chosen[cur.t] = candidatesBySlice[cur.t][cur.cIdx];
        releasesBySlice[cur.t] = cur.releasedUids;
        cursor = cur.parentIdx;
      }
      return { chosen, releasesBySlice, totalCost };
    }

    expansions++;
    if (expansions > maxExpansions) {
      return null;
    }

    const nextT = node.t + 1;
    const transitions = lookahead.horizontal[node.t][node.cIdx];
    const prevSlice = slices[node.t];
    const currSlice = slices[nextT];
    const currCands = candidatesBySlice[nextT];
    const dt = ulnarCtx ? Math.max(0.05, currSlice.onsetSec - prevSlice.onsetSec) : 0;
    const dtWindow =
      ulnarCtx && nextT >= 2
        ? Math.max(0.05, currSlice.onsetSec - slices[nextT - 2].onsetSec)
        : Infinity;
    const prevExitFingers = ulnarCtx
      ? resolveDepartureFingers(
          prevSlice,
          candidatesBySlice[node.t][node.cIdx],
          ignoreExistingFingerings
        )
      : candidatesBySlice[node.t][node.cIdx];

    const releaseOptions =
      currSlice.heldNotes.length > 0
        ? buildHeldReleaseOptions(currSlice, node.nextHeldByUid, rollReleasableUids)
        : [{ heldFingers: emptyHeld, releaseCost: 0 } as HeldReleaseOption];

    const cachedVert = lookahead.vertical[nextT];
    const cachedPrior = lookahead.priorCosts[nextT];
    const nextHeldUids = nextHeldUidsBySlice[nextT];
    const bestLayerMap = bestNodeByLayer[nextT];

    for (const relOpt of releaseOptions) {
      for (let cIdx = 0; cIdx < currCands.length; cIdx++) {
        const cand = currCands[cIdx];
        if (!Number.isFinite(cachedVert[cIdx])) continue;
        const vertical = relOpt.heldFingers.size
          ? jointCost(currSlice, cand, relOpt.heldFingers, profile, ergoWeight) + cachedPrior[cIdx]
          : cachedVert[cIdx];
        if (!Number.isFinite(vertical)) continue;

        let stepMask = 0;
        let oscCost = 0;
        if (ulnarCtx) {
          stepMask = extractVoiceAlignedUlnarMask(
            prevSlice.notes,
            prevExitFingers,
            currSlice.notes,
            cand,
            dt,
            heldUidSetBySlice[nextT]
          );
          if (nextT >= 2) {
            oscCost = computeTrigramUlnarOscillationCost(
              node.ulnarMask,
              stepMask,
              dtWindow,
              ulnarCtx.ulnar
            );
          }
        }

        const heldPriorCost = relOpt.heldFingers.size > 0
          ? computeStructuredHeldCosts(currSlice, cand, node.nextHeldByUid, relOpt.releasedUids, prior)
          : 0;
        const losses = node.losses + (relOpt.releasedUids?.length ?? 0);
        const g = node.g + vertical + heldPriorCost + transitions[cIdx] + oscCost + relOpt.releaseCost;

        const { nextHeldByUid, stateKey, heuristic } = buildNextHeldState(
          currSlice,
          cand,
          node.nextHeldByUid,
          nextHeldUids,
          lookahead,
          nextT,
          cIdx,
          relOpt.releasedUids
        );
        const fullStateKey = stepMask !== 0 ? `${stateKey}|u:${stepMask}` : stateKey;
        const prevBest = bestLayerMap.get(fullStateKey);
        if (prevBest !== undefined) {
          const best = nodes[prevBest];
          if (best.losses < losses || (best.losses === losses && best.g <= g)) continue;
        }
        bestLayerMap.set(fullStateKey, nodes.length);
        const childIdx = nodes.length;
        nodes.push({
          t: nextT,
          losses,
          cIdx,
          g,
          f: g + heuristic,
          parentIdx: nodeIdx,
          nextHeldByUid,
          stateKey: fullStateKey,
          releasedUids: relOpt.releasedUids,
          ulnarMask: stepMask,
        });
        heap.push(childIdx);
      }
    }
  }

  return null;
}

export function recordEarlyRelease(
  earlyReleasesByNoteUid: Record<string, HeldNoteRelease>,
  noteUid: string,
  releaseSec: number,
  releaseTick: number,
  reason: EarlyReleaseReason
): void {
  const existing = earlyReleasesByNoteUid[noteUid];
  if (!existing || releaseSec < existing.releaseSec) {
    earlyReleasesByNoteUid[noteUid] = { releaseSec, releaseTick, reason };
  }
}

export function recordSliceEarlyReleases(
  earlyReleasesByNoteUid: Record<string, HeldNoteRelease>,
  slice: OnsetSlice,
  relUids: readonly string[] | undefined,
  rollReleasableUids: ReadonlySet<string>
): void {
  if (!relUids || relUids.length === 0) return;
  for (const uid of relUids) {
    const reason: EarlyReleaseReason = rollReleasableUids.has(uid)
      ? "roll"
      : "kinematic-release";
    recordEarlyRelease(earlyReleasesByNoteUid, uid, slice.onsetSec, slice.onsetTick, reason);
  }
}

/** Reconcile the final, fixed assignments at window boundaries and after pin-only edits.
 * Never revive a lifted finger, even if its next neighbour would have been reachable. */
export function completeReleases(
  slices: OnsetSlice[],
  fingers: Record<string, Finger>,
  profile: HandSpanProfile,
  releases: Record<string, HeldNoteRelease>
) {
  for (const hand of ["RH", "LH"] as const) {
    const part = slices.filter(s => s.hand === hand);
    const analysis = analyzeHandHeldNotes(part, profile);
    recordStaticHeldReleases(part, analysis.releasedHeldBySlice, releases);
    for (const [i, slice] of part.entries()) {
      if (!analysis.activeHeldBySlice[i].length) continue;
      const occupied = new Map<string, Finger>();
      for (const { noteUid } of analysis.activeHeldBySlice[i]) {
        if (fingers[noteUid] && !(releases[noteUid]?.releaseSec <= slice.onsetSec)) {
          occupied.set(noteUid, fingers[noteUid]);
        }
      }
      if (!occupied.size) continue;
      const struck = slice.notes.map(n => fingers[n.noteUid]);
      const options = buildHeldReleaseOptions(slice, occupied, analysis.rollReleasableUids);
      options.sort((a,b) => (a.releasedUids?.length ?? 0) - (b.releasedUids?.length ?? 0) ||
        a.releaseCost - b.releaseCost);
      const best = options.find(o => Number.isFinite(jointCost(slice, struck, o.heldFingers, profile)));
      recordSliceEarlyReleases(releases, slice, best?.releasedUids, analysis.rollReleasableUids);
    }
  }
  return releases;
}

export function recordStaticHeldReleases(
  slices: OnsetSlice[],
  releasedHeldBySlice: ReturnType<typeof analyzeHandHeldNotes>["releasedHeldBySlice"],
  earlyReleasesByNoteUid: Record<string, HeldNoteRelease>
): void {
  for (let t = 0; t < slices.length; t++) {
    const rels = releasedHeldBySlice[t];
    if (!rels || rels.length === 0) continue;
    const slice = slices[t];
    for (const rel of rels) {
      const reason: EarlyReleaseReason =
        rel.reason === "pedal"
          ? "pedal"
          : rel.reason === "unreachable"
            ? "unreachable"
            : "kinematic-release";
      recordEarlyRelease(earlyReleasesByNoteUid, rel.noteUid, slice.onsetSec, slice.onsetTick, reason);
    }
  }
}

// The optional fingering model can refine the same phrase more than once. Only the
// per-note likelihoods change between passes, not ties, spans or recurrence.
function preparePhrase(slices: OnsetSlice[], profile: HandSpanProfile) {
  const heldAnalysis = analyzeHandHeldNotes(slices, profile);
  return {
    slices,
    heldAnalysis,
    effectiveSlices: applyEffectiveHeldNotes(slices, heldAnalysis),
    shared: recurringRunFingers(slices, profile),
  };
}

type Phrase = ReturnType<typeof preparePhrase>;

function solvePhraseSegment(
  { slices, effectiveSlices, heldAnalysis, shared }: Phrase,
  profile: HandSpanProfile,
  fingerByNoteUid: Record<string, Finger>,
  repairedAnchorUids: string[],
  anchorConflictSliceIds: Set<string>,
  earlyReleasesByNoteUid: Record<string, HeldNoteRelease>,
  ignoreExistingFingerings = false,
  prior?: PriorTable | null,
  otherHandZones?: ReadonlyMap<string, OtherHandZone>,
  slurSpans?: readonly SlurSpan[],
  pedalIntervals?: readonly PedalInterval[]
): number {
  if (slices.length === 0) return 0;

  recordStaticHeldReleases(slices, heldAnalysis.releasedHeldBySlice, earlyReleasesByNoteUid);

  const ulnarCtx = createUlnarSolveContext(
    effectiveSlices,
    profile,
    slurSpans,
    pedalIntervals
  );

  const { candidatesBySlice, lookahead } = prepareSegmentBeamContext(
    effectiveSlices,
    profile,
    anchorConflictSliceIds,
    ignoreExistingFingerings,
    prior,
    shared,
    undefined,
    otherHandZones,
    ulnarCtx
  );

  const hasHeldNotes = effectiveSlices.some((s) => s.heldNotes.length > 0);
  let output: SegmentSolveOutput | null = null;

  if (!hasHeldNotes && lookahead) {
    output =
      ulnarCtx && effectiveSlices.length >= 3
        ? solveUnheldSegmentSecondOrderDP(
            effectiveSlices,
            candidatesBySlice,
            lookahead,
            ulnarCtx,
            ignoreExistingFingerings
          )
        : traceUnheldPath(candidatesBySlice, lookahead);
  } else if (lookahead) {
    // Polyphonic / held-note segment: admissible A* with anytime Beam fallback
    output = solvePhraseSegmentAStar(
      effectiveSlices,
      candidatesBySlice,
      lookahead,
      profile,
      heldAnalysis.rollReleasableUids,
      getStructuredErgonomicWeight(prior),
      ulnarCtx,
      ignoreExistingFingerings,
      prior
    );
  }

  if (!output) {
    output = solvePhraseSegmentBeamFallback(
      effectiveSlices,
      candidatesBySlice,
      lookahead,
      profile,
      ignoreExistingFingerings,
      heldAnalysis.rollReleasableUids,
      prior,
      ulnarCtx
    );
  }

  for (let t = 0; t < slices.length; t++) {
    recordSliceEarlyReleases(
      earlyReleasesByNoteUid,
      slices[t],
      output.releasesBySlice[t],
      heldAnalysis.rollReleasableUids
    );
  }

  recordSolvedPath(
    slices,
    output.chosen,
    fingerByNoteUid,
    repairedAnchorUids,
    ignoreExistingFingerings
  );

  return output.totalCost;
}

function sliceHandBounds(
  slice: OnsetSlice,
  fingers: Finger[]
): { thumbKey: number; pinkyKey: number; minMidi: number; maxMidi: number } {
  const thumbEstimates: number[] = [];
  let minMidi = Infinity;
  let maxMidi = -Infinity;
  let minWhite = Infinity;
  let maxWhite = -Infinity;

  for (let i = 0; i < slice.notes.length; i++) {
    const midi = slice.notes[i].midi;
    const f = fingers[i];
    const w = whiteKeyIndex(midi);
    if (midi < minMidi) minMidi = midi;
    if (midi > maxMidi) maxMidi = midi;
    if (w < minWhite) minWhite = w;
    if (w > maxWhite) maxWhite = w;

    if (slice.hand === "RH") {
      thumbEstimates.push(w - (f - 1));
    } else {
      thumbEstimates.push(w + (f - 1));
    }
  }

  thumbEstimates.sort((a, b) => a - b);
  const medianThumb = thumbEstimates[Math.floor(thumbEstimates.length / 2)];
  let thumbKey = medianThumb;
  let pinkyKey = slice.hand === "RH" ? thumbKey + 4 : thumbKey - 4;

  if (slice.hand === "RH") {
    thumbKey = Math.min(thumbKey, minWhite);
    pinkyKey = Math.max(pinkyKey, maxWhite);
  } else {
    thumbKey = Math.max(thumbKey, maxWhite);
    pinkyKey = Math.min(pinkyKey, minWhite);
  }

  return { thumbKey, pinkyKey, minMidi, maxMidi };
}

export function derivePositionsAndCues(
  slices: OnsetSlice[],
  fingerByNoteUid: Record<string, Finger>,
  profile: HandSpanProfile,
  anchorConflictSliceIds: Set<string>,
  ignoreExistingFingerings = false,
  releases = completeReleases(slices, fingerByNoteUid, profile, {})
): { handPositions: HandPosition[]; transitionCues: TransitionCue[] } {
  const handPositions: HandPosition[] = [];
  const transitionCues: TransitionCue[] = [];
  const scale = getSpanScale(profile);

  // Process per hand in chronological slice order
  for (const hand of ["RH", "LH"] as Hand[]) {
    const handSlices = slices.filter((s) => s.hand === hand);
    if (handSlices.length === 0) continue;
    const handUlnar = resolveHandUlnarProfile(profile, hand);

    let currentPos: HandPosition | null = null;
    let anchorThumbKey = 0;
    let prevBounds: { thumbKey: number; pinkyKey: number; minMidi: number; maxMidi: number } | null =
      null;

    for (let idx = 0; idx < handSlices.length; idx++) {
      const slice = handSlices[idx];
      const fingers = slice.notes.map((n) => fingerByNoteUid[n.noteUid]);
      const bounds = sliceHandBounds(slice, fingers);

      if (anchorConflictSliceIds.has(slice.sliceId)) {
        transitionCues.push({
          sliceId: slice.sliceId,
          hand,
          measureIndex: slice.measureIndex,
          type: "anchor-conflict",
          severity: "danger",
          cost: 100,
          label: "Anchor conflict",
        });
      }

      const activeHeld = slice.heldNotes.filter(h => !(releases[h.noteUid]?.releaseSec <= slice.onsetSec));
      // Check vertical chord & active held+struck span warnings
      let emittedChordExceeds5 = false;
      const allNotesArpeggiated =
        slice.notes.length >= 2 && slice.notes.every((n) => Boolean(n.isArpeggiated));
      for (let i = 0; i < slice.notes.length; i++) {
        const posI = toHandFramePos(slice.notes[i].midi, hand);
        for (let j = i + 1; j < slice.notes.length; j++) {
          const dist = Math.abs(toHandFramePos(slice.notes[j].midi, hand) - posI);
          const semitoneDiff = Math.abs(slice.notes[j].midi - slice.notes[i].midi);
          const pairArpeggiated =
            Boolean(slice.notes[i].isArpeggiated) && Boolean(slice.notes[j].isArpeggiated);
          if (fingers[i] === fingers[j]) {
            const isValidDouble =
              (fingers[i] === 1 || fingers[i] === 5) && semitoneDiff <= 2 && dist <= 1.5;
            if (!isValidDouble && !emittedChordExceeds5) {
              emittedChordExceeds5 = true;
              transitionCues.push({
                sliceId: slice.sliceId,
                hand,
                measureIndex: slice.measureIndex,
                type: allNotesArpeggiated ? "wide-stretch" : "unreachable-span",
                severity: allNotesArpeggiated ? "info" : "danger",
                cost: dist + 10,
                label: allNotesArpeggiated
                  ? "Chord exceeds 5 fingers (arpeggiated)"
                  : "Chord exceeds 5 fingers (arpeggiate / split)",
              });
            }
            continue;
          }
          const maxSpan = getMaxSpan(fingers[i], fingers[j], scale);
          const comfortSpan = getComfortSpan(fingers[i], fingers[j], scale);
          if (dist > maxSpan + 1e-6) {
            transitionCues.push({
              sliceId: slice.sliceId,
              hand,
              measureIndex: slice.measureIndex,
              type: pairArpeggiated ? "wide-stretch" : "unreachable-span",
              severity: pairArpeggiated ? "info" : "danger",
              cost: dist - maxSpan,
              label: pairArpeggiated ? "Arpeggiated span" : "Unreachable span",
            });
          } else if (dist >= comfortSpan * DEFAULT_COST_WEIGHTS.vertical.wideStretchThreshold - 1e-6) {
            transitionCues.push({
              sliceId: slice.sliceId,
              hand,
              measureIndex: slice.measureIndex,
              type: "wide-stretch",
              severity: pairArpeggiated ? "info" : "warn",
              cost: dist / comfortSpan,
              label: pairArpeggiated ? "Arpeggiated span" : "Wide stretch",
            });
          }
        }

        for (const held of activeHeld) {
          const heldFinger = fingerByNoteUid[held.noteUid];
          if (!heldFinger || heldFinger === fingers[i]) continue;
          const dist = Math.abs(posI - toHandFramePos(held.midi, hand));
          const maxSpan = getMaxSpan(heldFinger, fingers[i], scale);
          const comfortSpan = getComfortSpan(heldFinger, fingers[i], scale);
          if (dist > maxSpan + 1e-6) {
            transitionCues.push({
              sliceId: slice.sliceId,
              hand,
              measureIndex: slice.measureIndex,
              type: "unreachable-span",
              severity: "danger",
              cost: dist - maxSpan,
              label: "Unreachable span (held)",
              spanContext: "held",
            });
          } else if (dist >= comfortSpan * DEFAULT_COST_WEIGHTS.vertical.wideStretchThreshold - 1e-6) {
            transitionCues.push({
              sliceId: slice.sliceId,
              hand,
              measureIndex: slice.measureIndex,
              type: "wide-stretch",
              severity: "warn",
              cost: dist / comfortSpan,
              label: "Wide stretch (held)",
              spanContext: "held",
            });
          }
        }
      }

      for (const h of slice.heldNotes) {
        const release = releases[h.noteUid];
        if (release?.releaseSec !== slice.onsetSec || release.reason === "pedal") continue;
        const pitch = ["C","C♯","D","E♭","E","F","F♯","G","A♭","A","B♭","B"][h.midi % 12]
          + (Math.floor(h.midi / 12) - 1);
        const reason = release.reason === "roll" ? "滚奏" :
          release.reason === "unreachable" ? "跨度超限" : "指位冲突";
        transitionCues.push({
          sliceId: slice.sliceId, hand, measureIndex: slice.measureIndex,
          type: "unreachable-span", severity: release.reason === "roll" ? "info" : "danger",
          spanContext: "release",
          cost: h.endTick - slice.onsetTick,
          label: `${pitch} · ${fingerByNoteUid[h.noteUid]} 指提前松键（${reason}）`,
        });
      }

      if (handUlnar && (slice.notes.length >= 2 || activeHeld.length > 0)) {
        const heldMap = new Map<Finger, number>();
        for (const h of activeHeld) {
          const hf = fingerByNoteUid[h.noteUid];
          if (hf) heldMap.set(hf, h.midi);
        }
        const vertEval = computeVerticalCost(slice, fingers, heldMap, profile);
        const alreadyUnreachable = transitionCues.some(
          (c) => c.sliceId === slice.sliceId && c.type === "unreachable-span"
        );
        if (vertEval.ulnarStrainSeverity >= 0.85 && !alreadyUnreachable) {
          transitionCues.push({
            sliceId: slice.sliceId,
            hand,
            measureIndex: slice.measureIndex,
            type: "ulnar-strain",
            severity: "warn",
            cost: vertEval.guardrailCost,
            label: "Ulnar coupling strain (3-4 / 4-5)",
            spanContext: heldMap.size > 0 ? "held" : undefined,
          });
        }
      }

      let hadCrossingOrShift = false;

      if (idx > 0 && handSlices[idx - 1].phraseId === slice.phraseId) {
        const prev = handSlices[idx - 1];
        const prevFingers = resolveDepartureFingers(
          prev,
          prev.notes.map((n) => fingerByNoteUid[n.noteUid]),
          ignoreExistingFingerings
        );
        const dt = Math.max(0.05, slice.onsetSec - prev.onsetSec);

        if (prev.notes.length === 1 && slice.notes.length === 1) {
          // Use the solver's contact geometry, including key-edge reach for
          // successive attacks. Chords and held notes use simultaneous spans.
          const from = prev.notes[0].midi;
          const to = slice.notes[0].midi;
          const fPrev = prevFingers[0];
          const fCurr = fingers[0];
          const motion = evaluateDirectedNoteTransition(
            from, fPrev, to, fCurr, hand, scale, dt, profile, DEFAULT_COST_WEIGHTS, true, false,
            prev.notes[0].durationSec
          );
          if (motion.isThumbUnder || motion.isCrossOver) {
            hadCrossingOrShift = true;
            transitionCues.push({
              sliceId: slice.sliceId,
              hand,
              measureIndex: slice.measureIndex,
              type: motion.isThumbUnder ? "thumb-under" : "cross-over",
              severity: "info",
              cost: 1.5,
              label: `${motion.isThumbUnder ? "Thumb-under" : "Cross-over"} (${fPrev}→${fCurr})`,
            });
          } else if (motion.hasUnreachableSpan || motion.hasWideStretch) {
            const over = motion.hasUnreachableSpan;
            const dist = Math.abs(toHandFramePos(to, hand) - toHandFramePos(from, hand));
            transitionCues.push({
              sliceId: slice.sliceId,
              hand,
              measureIndex: slice.measureIndex,
              type: over ? "unreachable-span" : "wide-stretch",
              severity: over ? "danger" : "warn",
              cost: over ? dist - getMaxSpan(fPrev, fCurr, scale) : dist / getComfortSpan(fPrev, fCurr, scale),
              label: over ? "Unreachable span" : "Wide stretch",
              spanContext: "successive",
            });
          }
        }

        const prevRoot = computeHandRoot(prev.notes, prevFingers, hand);
        const currRoot = computeHandRoot(slice.notes, fingers, hand);
        const rootShift = Math.abs(currRoot - prevRoot);
        const noOverlap =
          prevBounds !== null &&
          (hand === "RH"
            ? bounds.thumbKey > prevBounds.pinkyKey || bounds.pinkyKey < prevBounds.thumbKey
            : bounds.pinkyKey > prevBounds.thumbKey || bounds.thumbKey < prevBounds.pinkyKey);

        if (!hadCrossingOrShift && (rootShift >= 2.0 || noOverlap)) {
          hadCrossingOrShift = true;
          const velocity = rootShift / dt;
          const isSameFingerJump =
            prev.notes.length === 1 &&
            slice.notes.length === 1 &&
            prevFingers[0] === fingers[0] &&
            prev.notes[0].midi !== slice.notes[0].midi &&
            (rootShift >= 2.5 && dt <= 0.3 || velocity > 18.0);
          const isDangerLeap =
            (velocity >= 35.0 && rootShift >= 7.0) || (rootShift >= 10.0 && dt <= 0.25);
          const isWarnLeap =
            isSameFingerJump ||
            (velocity >= 22.0 && rootShift >= 4.0) ||
            (rootShift >= 7.0 && dt <= 0.3);

          const severity: TransitionCue["severity"] = isDangerLeap
            ? "danger"
            : isWarnLeap
              ? "warn"
              : "info";
          const label = isDangerLeap
            ? "Extreme position leap"
            : isSameFingerJump
              ? "Awkward jump"
              : isWarnLeap
                ? "Fast position shift"
                : "Position shift";

          transitionCues.push({
            sliceId: slice.sliceId,
            hand,
            measureIndex: slice.measureIndex,
            type: "position-shift",
            severity,
            cost: rootShift,
            label,
          });
        }
      }

      const mergedThumb =
        hand === "RH"
          ? Math.min(currentPos?.thumbKey ?? bounds.thumbKey, bounds.thumbKey)
          : Math.max(currentPos?.thumbKey ?? bounds.thumbKey, bounds.thumbKey);
      const mergedPinky =
        hand === "RH"
          ? Math.max(currentPos?.pinkyKey ?? bounds.pinkyKey, bounds.pinkyKey)
          : Math.min(currentPos?.pinkyKey ?? bounds.pinkyKey, bounds.pinkyKey);
      const withinSingleHandSpan =
        currentPos !== null &&
        Math.abs(mergedPinky - mergedThumb) <= 7 &&
        Math.abs(bounds.pinkyKey - currentPos.pinkyKey) <= 2;

      if (
        currentPos &&
        !hadCrossingOrShift &&
        handSlices[idx - 1].phraseId === slice.phraseId &&
        Math.abs(bounds.thumbKey - anchorThumbKey) <= 1 &&
        withinSingleHandSpan
      ) {
        currentPos.endSliceId = slice.sliceId;
        currentPos.minMidi = Math.min(currentPos.minMidi, bounds.minMidi);
        currentPos.maxMidi = Math.max(currentPos.maxMidi, bounds.maxMidi);
        currentPos.thumbKey = mergedThumb;
        currentPos.pinkyKey = mergedPinky;
      } else {
        if (currentPos) {
          handPositions.push(currentPos);
        }
        anchorThumbKey = bounds.thumbKey;
        currentPos = {
          hand,
          startSliceId: slice.sliceId,
          endSliceId: slice.sliceId,
          thumbKey: bounds.thumbKey,
          pinkyKey: bounds.pinkyKey,
          minMidi: bounds.minMidi,
          maxMidi: bounds.maxMidi,
        };
      }
      prevBounds = bounds;
    }

    if (currentPos) {
      handPositions.push(currentPos);
    }
  }

  return { handPositions, transitionCues };
}

interface SinglePassSolveState {
  fingerByNoteUid: Record<string, Finger>;
  repairedAnchorUids: string[];
  anchorConflictSliceIds: Set<string>;
  earlyReleasesByNoteUid: Record<string, HeldNoteRelease>;
  totalCost: number;
}

function fingerMapsEqual(
  a: Readonly<Record<string, Finger>>,
  b: Readonly<Record<string, Finger>>
): boolean {
  const keysA = Object.keys(a);
  const keysB = Object.keys(b);
  if (keysA.length !== keysB.length) return false;
  for (let i = 0; i < keysA.length; i++) {
    const k = keysA[i];
    if (a[k] !== b[k]) return false;
  }
  return true;
}

function runSinglePassSegments(
  phrases: Phrase[],
  profile: HandSpanProfile,
  ignoreExistingFingerings: boolean,
  prior?: PriorTable | null,
  otherHandZones?: ReadonlyMap<string, OtherHandZone>,
  slurSpans?: readonly SlurSpan[],
  pedalIntervals?: readonly PedalInterval[]
): SinglePassSolveState {
  const fingerByNoteUid: Record<string, Finger> = {};
  const repairedAnchorUids: string[] = [];
  const anchorConflictSliceIds = new Set<string>();
  const earlyReleasesByNoteUid: Record<string, HeldNoteRelease> = {};
  let totalCost = 0;

  for (const segment of phrases) {
    totalCost += solvePhraseSegment(
      segment,
      profile,
      fingerByNoteUid,
      repairedAnchorUids,
      anchorConflictSliceIds,
      earlyReleasesByNoteUid,
      ignoreExistingFingerings,
      prior,
      otherHandZones,
      slurSpans,
      pedalIntervals
    );
  }

  return {
    fingerByNoteUid,
    repairedAnchorUids,
    anchorConflictSliceIds,
    earlyReleasesByNoteUid,
    totalCost,
  };
}

/**
 * Solve each hand and phrase using dynamic programming, with A* or bounded
 * beam search for held-note dependencies. Score-only priors run once. History-
 * conditioned models can refine a playable first pass. Report model failures
 * alongside a solution computed without the prior.
 */
export function solveFingering(
  onsetSlices: OnsetSlice[],
  profile: HandSpanProfile = DEFAULT_HAND_SPAN_PROFILE,
  options?: SolveOptions
): SolveResult {
  const ignoreExistingFingerings = Boolean(options?.ignoreExistingFingerings);
  const start = typeof performance !== "undefined" ? performance.now() : Date.now();

  // Group slices into independent (hand, phraseId) segments
  const segmentMap = new Map<string, OnsetSlice[]>();

  for (const slice of onsetSlices) {
    const key = `${slice.hand}:${slice.phraseId}`;
    let seg = segmentMap.get(key);
    if (!seg) {
      seg = [];
      segmentMap.set(key, seg);
    }
    seg.push(slice);
  }

  const phrases = Array.from(segmentMap.values(), slices => preparePhrase(slices, profile));
  const otherHandZones = buildOtherHandZones(onsetSlices);
  const solvePass = (prior: PriorTable | null) =>
    runSinglePassSegments(
      phrases,
      profile,
      ignoreExistingFingerings,
      prior,
      otherHandZones,
      options?.slurSpans,
      options?.pedalIntervals
    );

  let chosenPass: SinglePassSolveState | null = null;
  let priorUsed = false;
  let priorFallbackReason: string | undefined;

  const priorLambda = options?.priorLambda;
  const priorPerNoteCap = options?.priorPerNoteCap;

  if (options?.prior && options.prior.lambda > 0) {
    chosenPass = solvePass(options.prior);
    priorUsed = true;
  } else if (options?.priorModel?.scoreOnly && (priorLambda === undefined || priorLambda > 0)) {
    try {
      const table = buildPriorTableForSlices(onsetSlices, options.priorModel, {
        ignoreExistingFingerings,
        lambda: priorLambda,
        perNoteCap: priorPerNoteCap,
      });
      chosenPass = solvePass(table);
      priorUsed = true;
    } catch (err) {
      priorFallbackReason = err instanceof Error ? err.message : String(err);
    }
  } else if (options?.priorModel && (priorLambda === undefined || priorLambda > 0)) {
    try {
      // Round 0 supplies a playable history even when the model is unavailable.
      const heuristicPass = solvePass(null);
      chosenPass = heuristicPass;

      // Round 1: single teacher-forced forward pass conditioned on heuristicPass.fingerByNoteUid
      const priorTable1 = buildPriorTableForSlices(onsetSlices, options.priorModel, {
        ignoreExistingFingerings,
        history: heuristicPass.fingerByNoteUid,
        lambda: priorLambda,
        perNoteCap: priorPerNoteCap,
      });

      const pass1 = solvePass(priorTable1);

      if (
        fingerMapsEqual(heuristicPass.fingerByNoteUid, pass1.fingerByNoteUid) ||
        onsetSlices.length > 160
      ) {
        chosenPass = pass1;
      } else {
        // Round 2: refine history with pass1.fingerByNoteUid on compact scores; take lower totalCost
        const priorTable2 = buildPriorTableForSlices(onsetSlices, options.priorModel, {
          ignoreExistingFingerings,
          history: pass1.fingerByNoteUid,
          lambda: priorLambda,
          perNoteCap: priorPerNoteCap,
        });
        const pass2 = solvePass(priorTable2);
        chosenPass = pass2.totalCost <= pass1.totalCost ? pass2 : pass1;
      }
      priorUsed = true;
    } catch (err) {
      priorFallbackReason = err instanceof Error ? err.message : String(err);
      priorUsed = false;
    }
  }

  if (!chosenPass) {
    chosenPass = solvePass(null);
  }

  const {
    fingerByNoteUid,
    repairedAnchorUids,
    anchorConflictSliceIds,
    earlyReleasesByNoteUid,
  } = chosenPass;

  completeReleases(onsetSlices, fingerByNoteUid, profile, earlyReleasesByNoteUid);
  const { handPositions, transitionCues } = derivePositionsAndCues(
    onsetSlices,
    fingerByNoteUid,
    profile,
    anchorConflictSliceIds,
    ignoreExistingFingerings,
    earlyReleasesByNoteUid
  );

  const warnings = transitionCues.filter(
    (c) => c.severity === "warn" || c.severity === "danger"
  );
  const repairSuggestions = analyzeScoreRepairSuggestions(
    onsetSlices,
    profile,
    fingerByNoteUid
  );
  const end = typeof performance !== "undefined" ? performance.now() : Date.now();

  return {
    fingerByNoteUid,
    handPositions,
    transitionCues,
    warnings,
    repairedAnchorUids,
    solveTimeMs: end - start,
    repairSuggestions,
    earlyReleasesByNoteUid,
    ...(priorUsed ? { priorUsed: true } : {}),
    ...(priorFallbackReason ? { priorFallbackReason } : {}),
  };
}
