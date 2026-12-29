import {
  DEFAULT_HAND_SPAN_PROFILE,
  resolveHandUlnarProfile,
  type Finger,
  type Hand,
  type HandSpanProfile,
  type HandUlnarProfile,
  type NoteEvent,
  type OnsetSlice,
  type PedalInterval,
  type ScoreCoord,
  type SlurSpan,
} from "../domain/types";
import {
  contactInsetMm,
  evaluateHandKinematics2D,
  REAL_WHITE_KEY_WIDTH_MM,
  type KinematicContact,
} from "./handKinematics";
import {
  MAX_OCTAVE_SPAN,
  getComfortSpan,
  getEffectivePairSpans,
  getMaxSpan,
  getSpanScale,
  isBlackKey,
  toHandFramePos,
} from "./keyboard";
import { DEFAULT_COST_WEIGHTS, type CostWeights } from "./weights";

export const IMPOSSIBLE_COST = 1e6;

export const ULNAR_GUARD_WEIGHTS = {
  softStretch: 2.2,
  hardGuardrail: 14.0,
  ulnarCross: 12.0,
  held34: 5.5,
  held45: 4.2,
  alt1Base: 0.85,
  shearNatural: 0.15,
  shearAwkward34: 0.55,
  shearAwkward45: 0.75,
  shearAwkward35: 0.45,
} as const;

export interface PairUlnarGuardResult {
  guardrailCost: number;
  effDist: number;
  guardMaxSpan: number;
  hardUnreachable: boolean;
  ulnarStrainSeverity: number;
}

export interface ScoreLegatoContext {
  slurCoverage: number;
  hasReliableSlurMarkup: boolean;
  /** `canMicroLiftAt[k]` indicates whether transition `k-1 -> k` allows a breath micro-lift. */
  canMicroLiftAt: boolean[];
}

/**
 * Signed black/white depth shear derived from anatomical ulnar finger lengths (`L3 > L4 > L5`).
 * `db = bHigh - bLow`: `+1` means longer finger on white key & shorter finger on black key
 * (awkward ulnar wrist twist); `-1` means longer on black & shorter on white (natural arch).
 */
export function computeDirectionalShear(
  fLow: Finger,
  fHigh: Finger,
  bLow: number,
  bHigh: number
): number {
  const db = bHigh - bLow;
  if (db === 0) return 0;
  if (db < 0) return ULNAR_GUARD_WEIGHTS.shearNatural;
  if (fLow === 3 && fHigh === 4) return ULNAR_GUARD_WEIGHTS.shearAwkward34;
  if (fLow === 4 && fHigh === 5) return ULNAR_GUARD_WEIGHTS.shearAwkward45;
  return ULNAR_GUARD_WEIGHTS.shearAwkward35;
}

export function computePairUlnarSpanGuardrail(
  midiA: number,
  fA: Finger,
  midiB: number,
  fB: Finger,
  hand: Hand,
  scale: number,
  ulnar?: HandUlnarProfile
): PairUlnarGuardResult {
  const [lowMidi, fLow, highMidi, fHigh] =
    fA < fB ? [midiA, fA, midiB, fB] : [midiB, fB, midiA, fA];
  const spans = getEffectivePairSpans(fLow, fHigh, scale, ulnar);
  const dx = toHandFramePos(highMidi, hand) - toHandFramePos(lowMidi, hand);
  const hardUnreachable = Math.abs(dx) > spans.hardMaxSpan + 1e-6;

  if (spans.pairStiffness <= 0 || fLow === fHigh) {
    return {
      guardrailCost: 0,
      effDist: Math.max(0, dx),
      guardMaxSpan: spans.guardMaxSpan,
      hardUnreachable,
      ulnarStrainSeverity: 0,
    };
  }

  let guardrailCost = 0;
  if (dx < 0) {
    guardrailCost +=
      spans.pairStiffness * ULNAR_GUARD_WEIGHTS.ulnarCross * (-dx + 0.35) ** 2;
  }

  const shear = computeDirectionalShear(
    fLow,
    fHigh,
    isBlackKey(lowMidi) ? 1 : 0,
    isBlackKey(highMidi) ? 1 : 0
  );
  const effDist = Math.max(0, dx) + spans.pairStiffness * shear;

  const overComf = Math.max(0, effDist - spans.ulnarComfortSpan);
  const overGuard = Math.max(0, effDist - spans.guardMaxSpan);

  guardrailCost +=
    spans.pairStiffness *
    (ULNAR_GUARD_WEIGHTS.softStretch * overComf * overComf +
      ULNAR_GUARD_WEIGHTS.hardGuardrail * overGuard * overGuard);

  const ulnarStrainSeverity =
    overGuard > 0
      ? Math.min(1.0, 0.5 + overGuard / Math.max(0.4, spans.guardMaxSpan * 0.35))
      : overComf > 0
        ? Math.min(
            0.49,
            (0.5 * overComf) / Math.max(0.25, spans.guardMaxSpan - spans.ulnarComfortSpan)
          )
        : 0;

  return {
    guardrailCost,
    effDist,
    guardMaxSpan: spans.guardMaxSpan,
    hardUnreachable,
    ulnarStrainSeverity,
  };
}

export function computeHeldUlnarCouplingCost(
  heldMidi: number,
  fHeld: Finger,
  activeMidi: number,
  fActive: Finger,
  dt: number,
  hand: Hand,
  scale: number,
  ulnar?: HandUlnarProfile,
  heldShapeWeight = 0.6
): { guardrailCost: number; ulnarStrainSeverity: number } {
  if (!ulnar || fHeld === fActive) {
    return { guardrailCost: 0, ulnarStrainSeverity: 0 };
  }
  const low = Math.min(fHeld, fActive);
  const high = Math.max(fHeld, fActive);
  const pairEval = computePairUlnarSpanGuardrail(
    heldMidi,
    fHeld,
    activeMidi,
    fActive,
    hand,
    scale,
    ulnar
  );

  if (low === 3 && high === 5) {
    return {
      guardrailCost: pairEval.guardrailCost * heldShapeWeight,
      ulnarStrainSeverity: pairEval.ulnarStrainSeverity,
    };
  }
  if (!((low === 3 && high === 4) || (low === 4 && high === 5))) {
    return { guardrailCost: 0, ulnarStrainSeverity: 0 };
  }

  const is34 = low === 3 && high === 4;
  const stiff = is34
    ? Math.max(0, Math.min(1, 1 - ulnar.flex34))
    : Math.max(0, Math.min(1, 1 - ulnar.flex45));
  if (stiff <= 0) {
    return { guardrailCost: 0, ulnarStrainSeverity: 0 };
  }

  const baseW = is34 ? ULNAR_GUARD_WEIGHTS.held34 : ULNAR_GUARD_WEIGHTS.held45;
  const distFactor = 1 + 0.5 * (pairEval.effDist / Math.max(0.8, pairEval.guardMaxSpan));
  const speedFactor = 1 + 0.12 / (Math.max(0, dt) + 0.08);
  const heldSeverity = Math.min(1.0, Math.max(pairEval.ulnarStrainSeverity, 0.35 * stiff));

  return {
    guardrailCost: baseW * stiff * distFactor * speedFactor + pairEval.guardrailCost,
    ulnarStrainSeverity: heldSeverity,
  };
}

export function computeFastUlnarAlternationCost(
  fPrev: Finger,
  fCurr: Finger,
  dt: number,
  ulnar?: HandUlnarProfile
): number {
  if (!ulnar || fPrev === fCurr) return 0;
  const low = Math.min(fPrev, fCurr);
  const high = Math.max(fPrev, fCurr);
  if (!((low === 3 && high === 4) || (low === 4 && high === 5))) return 0;

  const is34 = low === 3 && high === 4;
  const stiff = is34
    ? Math.max(0, Math.min(1, 1 - ulnar.flex34))
    : Math.max(0, Math.min(1, 1 - ulnar.flex45));
  if (stiff <= 0) return 0;

  const measuredHz = is34 ? ulnar.measuredAltHz34 : ulnar.measuredAltHz45;
  const dtThr =
    measuredHz && measuredHz > 0
      ? Math.max(0.18, Math.min(0.5, 1.15 / measuredHz))
      : 0.35;
  if (dt >= dtThr) return 0;

  const rateExcess = 1 / (Math.max(0, dt) + 0.08) - 1 / (dtThr + 0.08);
  return ULNAR_GUARD_WEIGHTS.alt1Base * stiff * rateExcess;
}

function compareScoreCoord(a: ScoreCoord, b: ScoreCoord): number {
  if (a.measureIndex !== b.measureIndex) return a.measureIndex - b.measureIndex;
  const beatDiff = a.beatNum / Math.max(1, a.beatDen) - b.beatNum / Math.max(1, b.beatDen);
  if (Math.abs(beatDiff) > 1e-9) return beatDiff;
  return (a.graceOrder ?? 0) - (b.graceOrder ?? 0);
}

function isNoteInsideSlur(note: NoteEvent, slur: SlurSpan): boolean {
  if (slur.hand !== note.hand) return false;
  if (slur.voice && note.voice && slur.voice !== note.voice) return false;
  if (note.scoreCoord) {
    return (
      compareScoreCoord(note.scoreCoord, slur.startCoord) >= 0 &&
      compareScoreCoord(note.scoreCoord, slur.endCoord) <= 0
    );
  }
  return (
    note.measureIndex >= slur.startCoord.measureIndex &&
    note.measureIndex <= slur.endCoord.measureIndex
  );
}

function sharesActiveSlur(
  prev: OnsetSlice,
  curr: OnsetSlice,
  handSlurs: readonly SlurSpan[]
): boolean {
  for (let i = 0; i < handSlurs.length; i++) {
    const slur = handSlurs[i];
    const prevIn = prev.notes.some((n) => isNoteInsideSlur(n, slur));
    if (!prevIn) continue;
    if (curr.notes.some((n) => isNoteInsideSlur(n, slur))) {
      return true;
    }
  }
  return false;
}

function isPedalActiveAt(onsetTick: number, pedals: readonly PedalInterval[]): boolean {
  for (let i = 0; i < pedals.length; i++) {
    const p = pedals[i];
    if (onsetTick >= p.startTick && onsetTick < p.endTick) return true;
  }
  return false;
}

/**
 * Build coverage-gated legato context for a single-hand phrase or score slice sequence.
 * Scores without reliable `<slur>` markup (`slurCoverage < minSlurCoverage`, e.g. Baroque
 * or simplified MusicXML) do NOT treat `!sharesActiveSlur` as a free micro-lift.
 */
export function buildScoreLegatoContext(
  slices: readonly OnsetSlice[],
  slurs: readonly SlurSpan[] = [],
  pedals: readonly PedalInterval[] = [],
  minSlurCoverage = 0.12
): ScoreLegatoContext {
  const hand = slices[0]?.hand;
  const handSlurs = hand ? slurs.filter((s) => s.hand === hand) : slurs;

  let totalNotes = 0;
  let slurredNotes = 0;
  for (let k = 0; k < slices.length; k++) {
    const notes = slices[k].notes;
    for (let i = 0; i < notes.length; i++) {
      totalNotes++;
      if (handSlurs.some((slur) => isNoteInsideSlur(notes[i], slur))) {
        slurredNotes++;
      }
    }
  }

  const slurCoverage = slurredNotes / Math.max(1, totalNotes);
  const hasReliableSlurMarkup = slurCoverage >= minSlurCoverage;

  const canMicroLiftAt = slices.map((curr, k) => {
    if (k === 0) return false;
    const prev = slices[k - 1];
    const pedalActive = pedals.length > 0 && isPedalActiveAt(curr.onsetTick, pedals);
    let prevMaxReleaseSec = prev.onsetSec;
    for (let i = 0; i < prev.notes.length; i++) {
      const endSec = prev.notes[i].onsetSec + prev.notes[i].durationSec;
      if (endSec > prevMaxReleaseSec) prevMaxReleaseSec = endSec;
    }
    const restGap = curr.onsetSec - prevMaxReleaseSec;
    const hasBreakOrGap = restGap > 0.08;
    const notSharingSlur =
      hasReliableSlurMarkup && !sharesActiveSlur(prev, curr, handSlurs);
    return pedalActive || hasBreakOrGap || notSharingSlur;
  });

  return { slurCoverage, hasReliableSlurMarkup, canMicroLiftAt };
}

export function computeMicroLiftShiftMultiplier(
  sliceIdx: number,
  legatoCtx: ScoreLegatoContext | null | undefined,
  lookaheadRisk: number,
  ulnar?: HandUlnarProfile,
  maxDiscount = 0.4
): number {
  if (!ulnar || !legatoCtx || !legatoCtx.canMicroLiftAt[sliceIdx] || lookaheadRisk <= 0) {
    return 1.0;
  }
  const maxStiff = Math.max(0, 1 - ulnar.flex34, 1 - ulnar.flex45);
  if (maxStiff <= 0) return 1.0;
  return 1.0 - maxDiscount * maxStiff * Math.min(1, lookaheadRisk);
}

const ALL_FINGERS: Finger[] = [1, 2, 3, 4, 5];

// The cost depends on how much reach is used. Crossing the threshold
// for displaying a warning should not change the optimum discontinuously.
function reachLoad(distance: number, comfort: number): number {
  return Math.min(1, distance / comfort) ** 8;
}

function generateMonotonicTuples(
  count: number,
  startIdx: number,
  current: Finger[],
  out: Finger[][]
): void {
  if (current.length === count) {
    out.push([...current]);
    return;
  }
  for (let i = startIdx; i < ALL_FINGERS.length; i++) {
    current.push(ALL_FINGERS[i]);
    generateMonotonicTuples(count, i + 1, current, out);
    current.pop();
  }
}

const MONOTONIC_TUPLES_BY_K: Record<number, Finger[][]> = {
  1: [[1], [2], [3], [4], [5]],
  2: [],
  3: [],
  4: [],
  5: [],
};
for (let k = 2; k <= 5; k++) {
  generateMonotonicTuples(k, 0, [], MONOTONIC_TUPLES_BY_K[k]);
}

function hasAnchoredImpossibleSpan(
  notes: NoteEvent[],
  tuple: Finger[],
  hand: Hand,
  scale: number,
  allCandidates: Finger[][],
  keptAnchorSet: Set<number>
): boolean {
  const indices = Array.from(keptAnchorSet);
  for (let a = 0; a < indices.length; a++) {
    const i = indices[a];
    const posI = toHandFramePos(notes[i].midi, hand);
    for (let b = a + 1; b < indices.length; b++) {
      const j = indices[b];
      const dist = Math.abs(toHandFramePos(notes[j].midi, hand) - posI);
      const maxSpan = getMaxSpan(tuple[i], tuple[j], scale);
      if (dist <= maxSpan + 1e-6) continue;

      const canImprove = allCandidates.some((alt) => {
        const altSpan = getMaxSpan(alt[i], alt[j], scale);
        return altSpan + 1e-6 >= dist || (notes.length === 2 && altSpan > maxSpan);
      });
      if (canImprove) {
        return true;
      }
    }
  }
  return false;
}

function collectAnchoredSubsets(
  anchoredIndices: number[],
  keepCount: number,
  startPos: number,
  current: number[],
  out: Set<number>[]
): void {
  if (current.length === keepCount) {
    out.push(new Set(current));
    return;
  }
  for (let i = startPos; i < anchoredIndices.length; i++) {
    current.push(anchoredIndices[i]);
    collectAnchoredSubsets(anchoredIndices, keepCount, i + 1, current, out);
    current.pop();
  }
}

function buildOuterPriorityChordTuple(count: number): Finger[] {
  const tuple = new Array<Finger>(count);
  tuple[0] = 1;
  tuple[count - 1] = 5;
  const innerCount = count - 2;
  for (let i = 0; i < innerCount; i++) {
    tuple[i + 1] = (2 + Math.floor((i * 3) / innerCount)) as Finger;
  }
  return tuple;
}

/**
 * Returns candidate finger tuples aligned to `slice.notes` (which are sorted by
 * midi ascending). In LH frame, fingers run descending (thumb=1 on highest note).
 * Keep all ordered shapes until both neighbouring transitions and actual held fingers are known.
 * Minimally drops conflicting anchors when simultaneous anchors cannot be satisfied.
 */
export function generateSliceCandidates(
  slice: OnsetSlice,
  ignoreAnchors = false,
  profile: HandSpanProfile = DEFAULT_HAND_SPAN_PROFILE,
  ignoredNoteUids?: Set<string>
): { candidates: Finger[][]; hadAnchorConflict: boolean } {
  const notes = slice.notes;
  const k = notes.length;

  // Map notes into hand-frame ascending order (RH: low->high, LH: high->low)
  const orderedIndices = notes.map((_, idx) => idx);
  if (slice.hand === "LH") {
    orderedIndices.reverse();
  }

  let baseTuples: Finger[][];
  if (k <= 5) {
    baseTuples = MONOTONIC_TUPLES_BY_K[k] ?? [[1]];
  } else if (k === 6) {
    const lowPairAdjacent =
      Math.abs(notes[orderedIndices[1]].midi - notes[orderedIndices[0]].midi) <= 2;
    const highPairAdjacent =
      Math.abs(notes[orderedIndices[5]].midi - notes[orderedIndices[4]].midi) <= 2;
    baseTuples = [];
    if (lowPairAdjacent) {
      baseTuples.push([1, 1, 2, 3, 4, 5]);
    }
    if (highPairAdjacent) {
      baseTuples.push([1, 2, 3, 4, 5, 5]);
    }
    if (baseTuples.length === 0) {
      // >5-note chord without adjacent 2nds: prioritize outer 1/5 voices and distribute inner notes across 2..4
      baseTuples = [buildOuterPriorityChordTuple(k)];
    }
  } else {
    // 7+ note fallback: prioritize outer 1/5 voices and distribute inner notes across 2..4 for arpeggiation/splitting
    baseTuples = [buildOuterPriorityChordTuple(k)];
  }

  const toSliceOrder = (handFrameTuple: Finger[]): Finger[] => {
    const assigned = new Array<Finger>(k);
    for (let pos = 0; pos < k; pos++) {
      assigned[orderedIndices[pos]] = handFrameTuple[pos];
    }
    return assigned;
  };

  const allCandidates = baseTuples.map(toSliceOrder);
  if (ignoreAnchors) return { candidates: allCandidates, hadAnchorConflict: false };

  const anchoredIndices: number[] = [];
  for (let i = 0; i < notes.length; i++) {
    const n = notes[i];
    if (n.anchorFinger !== undefined && !ignoredNoteUids?.has(n.noteUid)) {
      anchoredIndices.push(i);
    }
  }

  if (anchoredIndices.length === 0) {
    return {
      candidates: allCandidates,
      hadAnchorConflict: false,
    };
  }

  const scale = getSpanScale(profile);

  // Try keeping all anchors first, then minimally drop 1, 2, ... anchors if physically conflicting
  for (let dropCount = 0; dropCount <= anchoredIndices.length; dropCount++) {
    const keepCount = anchoredIndices.length - dropCount;
    const subsets: Set<number>[] = [];
    collectAnchoredSubsets(anchoredIndices, keepCount, 0, [], subsets);

    const matched: Finger[][] = [];
    const seenTuples = new Set<string>();

    for (const keptSet of subsets) {
      for (const tuple of allCandidates) {
        let matchesKept = true;
        for (const idx of keptSet) {
          if (tuple[idx] !== notes[idx].anchorFinger) {
            matchesKept = false;
            break;
          }
        }
        if (!matchesKept) continue;
        if (hasAnchoredImpossibleSpan(notes, tuple, slice.hand, scale, allCandidates, keptSet)) {
          continue;
        }
        const key = tuple.join(",");
        if (!seenTuples.has(key)) {
          seenTuples.add(key);
          matched.push(tuple);
        }
      }
    }

    if (matched.length > 0) {
      return { candidates: matched, hadAnchorConflict: dropCount > 0 };
    }
  }

  return { candidates: allCandidates, hadAnchorConflict: true };
}

export function computeHandRoot(
  notes: NoteEvent[],
  fingers: Finger[],
  hand: Hand
): number {
  let sum = 0;
  for (let i = 0; i < notes.length; i++) {
    sum += toHandFramePos(notes[i].midi, hand) - (fingers[i] - 1);
  }
  return sum / Math.max(1, notes.length);
}

export function computePairwiseSpanCost(
  fA: Finger,
  posA: number,
  fB: Finger,
  posB: number,
  scale: number,
  shapeWeight = 1.0,
  preset: HandSpanProfile["preset"] = "M",
  semitoneDiff = Infinity,
  weights: CostWeights = DEFAULT_COST_WEIGHTS
): { cost: number; hasUnreachableSpan: boolean; hasWideStretch: boolean } {
  const vw = weights.vertical;
  const dist = Math.abs(posB - posA);
  const maxSpan = getMaxSpan(fA, fB, scale);
  const comfortSpan = getComfortSpan(fA, fB, scale);
  const stretchBias = preset === "L" ? 0.75 : preset === "S" ? 1.25 : 1.0;
  let cost = 0;
  let hasUnreachableSpan = false;
  let hasWideStretch = false;

  if (fA === fB) {
    if ((fA === 1 || fA === 5) && semitoneDiff <= 2 && dist <= 1.5) {
      cost += vw.doubleStopBase;
    } else {
      cost += IMPOSSIBLE_COST + dist;
      hasUnreachableSpan = true;
    }
    return { cost, hasUnreachableSpan, hasWideStretch };
  }

  if (dist > MAX_OCTAVE_SPAN + 1e-6) {
    const over = dist - MAX_OCTAVE_SPAN;
    cost += IMPOSSIBLE_COST + over * 1000 + (5 - Math.abs(fB - fA)) * 100;
    hasUnreachableSpan = true;
    return { cost, hasUnreachableSpan, hasWideStretch };
  }

  if (dist > maxSpan + 1e-6) {
    const over = dist - maxSpan;
    cost +=
      Math.max(vw.overSpanBase, vw.heldStealPenalty * 2) +
      over * vw.overSpanSlope +
      vw.overSpanTiebreaker * over;
    hasUnreachableSpan = true;
  } else {
    hasWideStretch = dist >= comfortSpan * vw.wideStretchThreshold - 1e-6;
  }

  const lowF = Math.min(fA, fB);
  const highF = Math.max(fA, fB);
  // Smooth convex guard for S/M hands stretching 1-4 across wide 7th/octave spans
  if (lowF === 1 && highF === 4 && dist > 5.8 && preset !== "L") {
    const t = Math.min(1, (dist - 5.8) / 1.2);
    const penalty14 = preset === "S" ? vw.octave14SmallPenalty : vw.octave14MediumPenalty;
    cost += penalty14 * (t * t * t) * shapeWeight;
  }
  // Load rises smoothly as the pair uses up its reach. The warning threshold
  // is a display choice and does not introduce a step in the objective.
  const weight = lowF > 1 ? vw.nonThumbLoad : vw.thumbLoad;
  // An eighth-power curve keeps ordinary reaches inexpensive and makes
  // using the final 10% of reach about twice as costly as using 90%.
  cost += weight * reachLoad(dist, comfortSpan) * shapeWeight * stretchBias;

  // Adjacent non-thumb finger spread penalty (2-3, 3-4, 4-5) from PIG-calibrated chord_stretch_adj
  const spreadRatio = dist / scale;
  if (highF - lowF === 1 && lowF >= 2 && spreadRatio > vw.chordAdjThreshold) {
    cost += vw.chordStretchAdj * (spreadRatio - vw.chordAdjThreshold) * shapeWeight * stretchBias;
  }

  const natDist = Math.abs(fB - fA) * scale;
  const diff = dist - natDist;
  if (diff > vw.chordNaturalThreshold) {
    cost +=
      vw.chordStretch *
      (diff - vw.chordNaturalThreshold) *
      shapeWeight *
      stretchBias;
  } else if (diff < -vw.chordCrampThreshold) {
    cost += vw.chordCramp * (-vw.chordCrampThreshold - diff) * shapeWeight;
  }

  return { cost, hasUnreachableSpan, hasWideStretch };
}

function evaluateHeldInversionCost(
  fA: Finger,
  posA: number,
  fB: Finger,
  posB: number,
  scale: number,
  weights: CostWeights
): { cost: number; hasUnreachableSpan: boolean } {
  if (!((fA > fB && posA < posB - 0.5) || (fA < fB && posA > posB + 0.5))) {
    return { cost: 0, hasUnreachableSpan: false };
  }
  const invDist = Math.abs(posA - posB);
  const involvesThumb = fA === 1 || fB === 1;
  const involvesPinky = fA === 5 || fB === 5;
  // Non-thumb held inversions and wide/thumb-pinky inversions are anatomically impossible;
  // preserve soft crossing cost only for thumb-involving crossings within crossMax * scale.
  if (!involvesThumb || involvesPinky || invDist > weights.horizontal.crossMax * scale) {
    return { cost: IMPOSSIBLE_COST + invDist, hasUnreachableSpan: true };
  }
  return { cost: weights.vertical.heldInversionThumb, hasUnreachableSpan: false };
}

function matchesTuple(fingers: readonly Finger[], target: readonly Finger[]): boolean {
  if (fingers.length !== target.length) return false;
  for (let i = 0; i < target.length; i++) {
    if (fingers[i] !== target[i]) return false;
  }
  return true;
}

/**
 * Soft voicing geometry prior in unified thumb-to-pinky hand-frame order.
 * Covers close triads (all inversions), open 3-note voicings & shell 7ths,
 * 4-note octave triads, and 4-note 7th chords across all 4 inversions.
 * Attenuated whenever active held notes require voice-leading flexibility.
 */
export function computeChordVoicingPrior(
  slice: OnsetSlice,
  fingers: readonly Finger[],
  heldFingers: ReadonlyMap<Finger, number>,
  weights: CostWeights = DEFAULT_COST_WEIGHTS
): number {
  const vw = weights.vertical;
  const k = slice.notes.length;
  if ((k !== 2 && k !== 3 && k !== 4) || vw.chordVoicingScale <= 0) return 0;

  const isRH = slice.hand === "RH";
  const orderedNotes = isRH ? slice.notes : [...slice.notes].reverse();
  const orderedFingers = isRH ? fingers : [...fingers].reverse();
  const outerSemitones = Math.abs(orderedNotes[k - 1].midi - orderedNotes[0].midi);

  const scale = vw.chordVoicingScale * (heldFingers.size > 0 ? vw.chordHeldAttenuation : 1.0);
  const outerPen = vw.chordOuterFramePenalty;
  const innerPen = vw.chordInnerVoicingPenalty;
  const outerOk = orderedFingers[0] === 1 && orderedFingers[k - 1] === 5;

  if (k === 2) {
    // Avoid extreme 1-5 pinching on narrow 2nds/3rds unless forced by held notes
    if (outerSemitones <= 4 && outerOk) {
      return scale * outerPen;
    }
    return 0;
  }

  if (k === 3) {
    if (outerSemitones < 6 || outerSemitones > 12) return 0;
    const g0 = Math.abs(orderedNotes[1].midi - orderedNotes[0].midi);
    const g1 = Math.abs(orderedNotes[2].midi - orderedNotes[1].midi);

    // Close triads (6..9 semitones)
    if (outerSemitones <= 9) {
      if (g0 >= 3 && g0 <= 4 && g1 >= 3 && g1 <= 4) {
        // Root position (3rd + 3rd): thumb->pinky [1, 3, 5]
        return scale * (!outerOk ? outerPen : orderedFingers[1] !== 3 ? innerPen : 0);
      }
      if (g0 >= 3 && g0 <= 4 && g1 >= 5 && g1 <= 6) {
        // Pinky-side 4th (RH 1st inv / LH 2nd inv): thumb->pinky [1, 2, 5]
        if (matchesTuple(orderedFingers, [1, 2, 5])) return 0;
        return scale * (outerOk ? innerPen : innerPen + outerPen * 0.6);
      }
      if (g0 >= 5 && g0 <= 6 && g1 >= 3 && g1 <= 4) {
        // Thumb-side 4th (RH 2nd inv / LH 1st inv): thumb->pinky [1, 3, 5]
        // LH 1st inv with black bass & white upper two also accepts [5, 2, 1] -> [1, 2, 5]
        const lhBlackBottom =
          !isRH &&
          isBlackKey(orderedNotes[2].midi) &&
          !isBlackKey(orderedNotes[1].midi) &&
          !isBlackKey(orderedNotes[0].midi);
        if (
          matchesTuple(orderedFingers, [1, 3, 5]) ||
          (lhBlackBottom && matchesTuple(orderedFingers, [1, 2, 5]))
        ) {
          return 0;
        }
        return scale * (outerOk ? innerPen : innerPen + outerPen * 0.6);
      }
      return 0;
    }

    // Open 3-note voicings & shell 7ths (10..12 semitones)
    if (!outerOk) return scale * outerPen;
    const pThumb = toHandFramePos(orderedNotes[0].midi, slice.hand);
    const pMid = toHandFramePos(orderedNotes[1].midi, slice.hand);
    const pPinky = toHandFramePos(orderedNotes[2].midi, slice.hand);
    const ratio = (pMid - pThumb) / Math.max(1e-6, pPinky - pThumb);
    const midF = orderedFingers[1];
    if (ratio < 0.46) {
      return scale * (midF === 2 ? 0 : midF === 3 ? innerPen * 0.7 : innerPen);
    }
    if (ratio <= 0.68) {
      return scale * (midF === 3 ? 0 : midF === 2 ? innerPen * 0.45 : innerPen);
    }
    return scale * (midF === 4 ? 0 : midF === 3 ? innerPen * 0.6 : innerPen);
  }

  // 4-note chords (8..12 semitones): octave triads & 7th chords
  if (outerSemitones < 8 || outerSemitones > 12) return 0;
  let penalty = outerOk ? 0 : outerPen;
  const g0 = Math.abs(orderedNotes[1].midi - orderedNotes[0].midi);
  const g1 = Math.abs(orderedNotes[2].midi - orderedNotes[1].midi);
  const g2 = Math.abs(orderedNotes[3].midi - orderedNotes[2].midi);

  if (outerSemitones === 12 && Math.max(g0, g1, g2) >= 5) {
    // 4-note octave triad: align skipped finger with the 4th gap
    if (g2 >= 5 && g2 > g1 && g2 > g0) {
      if (!matchesTuple(orderedFingers, [1, 2, 3, 5])) penalty += innerPen;
    } else if (g1 >= 5 && g1 > g0 && g1 > g2) {
      if (!matchesTuple(orderedFingers, [1, 2, 4, 5])) penalty += innerPen;
    } else if (g0 >= 5 && g0 > g1 && g0 > g2) {
      if (isRH) {
        const ok =
          matchesTuple(orderedFingers, [1, 2, 4, 5]) ||
          (isBlackKey(orderedNotes[1].midi) && matchesTuple(orderedFingers, [1, 3, 4, 5]));
        if (!ok) penalty += innerPen;
      } else {
        const hasBlack = orderedNotes.some((n) => isBlackKey(n.midi));
        const ok =
          matchesTuple(orderedFingers, [1, 2, 3, 5]) ||
          (!hasBlack && matchesTuple(orderedFingers, [1, 2, 4, 5]));
        if (!ok) penalty += innerPen;
      }
    }
    return scale * penalty;
  }

  // 7th chords across all 4 inversions (8..11 semitones)
  if (g2 <= 2) {
    // Pinky-side 2nd (RH 1st inv / LH 3rd inv): 4-5 takes tight 2nd -> [1, 2, 4, 5]
    if (!matchesTuple(orderedFingers, [1, 2, 4, 5])) {
      penalty += matchesTuple(orderedFingers, [1, 2, 3, 5]) ? innerPen * 0.75 : innerPen;
    }
  } else if (g1 <= 2) {
    // Middle 2nd (RH & LH 2nd inv): 2-3 takes tight 2nd -> [1, 2, 3, 5]
    if (!matchesTuple(orderedFingers, [1, 2, 3, 5])) {
      penalty += matchesTuple(orderedFingers, [1, 2, 4, 5]) ? innerPen * 0.75 : innerPen;
    }
  } else if (g0 <= 2) {
    // Thumb-side 2nd (RH 3rd inv / LH 1st inv): 1-2 takes tight 2nd -> [1, 2, 3, 5]
    // LH 1st inv with wide middle 3rd (g1 >= 4, e.g., Maj7) also accepts [1, 2, 4, 5] (LH [5, 4, 2, 1])
    const allowSkip3 = !isRH && g1 >= 4;
    if (
      !matchesTuple(orderedFingers, [1, 2, 3, 5]) &&
      !(allowSkip3 && matchesTuple(orderedFingers, [1, 2, 4, 5]))
    ) {
      penalty += matchesTuple(orderedFingers, [1, 2, 4, 5]) ? innerPen * 0.65 : innerPen;
    }
  } else if (g0 >= 3 && g0 <= 4 && g1 >= 3 && g1 <= 4 && g2 >= 3 && g2 <= 4) {
    // Root-position 7ths & dim7: standard [1, 2, 3, 5]; [1, 2, 4, 5] mild fallback, [1, 3, 4, 5] penalized
    if (!matchesTuple(orderedFingers, [1, 2, 3, 5])) {
      penalty += matchesTuple(orderedFingers, [1, 2, 4, 5]) ? innerPen * 0.5 : innerPen;
    }
  }

  return scale * penalty;
}

export function computeVerticalCost(
  slice: OnsetSlice,
  fingers: Finger[],
  heldFingers: Map<Finger, number>,
  profile: HandSpanProfile,
  weights: CostWeights = DEFAULT_COST_WEIGHTS,
  softPriorBias = 0
): {
  cost: number;
  guardrailCost: number;
  hasUnreachableSpan: boolean;
  hasWideStretch: boolean;
  ulnarStrainSeverity: number;
} {
  const vw = weights.vertical;
  const scale = getSpanScale(profile);
  const ulnar = resolveHandUlnarProfile(profile, slice.hand);
  const weakMultiplier = profile.preferStablePosition ? 0.6 : 1.0;
  const thumbBlackCost = profile.avoidThumbOnBlack
    ? vw.thumbBlackAvoid
    : vw.thumbBlackLearned;
  let cost = 0;
  let guardrailCost = 0;
  let ulnarStrainSeverity = 0;
  let hasUnreachableSpan = false;
  let hasWideStretch = false;

  const notes = slice.notes;
  const k = notes.length;
  const outerSemitones = k >= 2 ? notes[k - 1].midi - notes[0].midi : 0;
  const isOuterChordFrame = k >= 3 && outerSemitones >= 5;
  const thumbSideIdx = slice.hand === "RH" ? 0 : k - 1;
  const pinkySideIdx = slice.hand === "RH" ? k - 1 : 0;
  // A wider grip can share a depth adjustment across the other contacts.
  // Minimizing (1 - support * tilt)^2 + tilt^2 yields this residual effort.
  // Static reach and crowding are still checked for every contact below.
  const support = (k - 1) * outerSemitones / vw.depthSpan;
  const depthEffort = 1 / (1 + support * support);
  const contacts: KinematicContact[] = [];
  const activeNoteMidisByFinger = heldFingers.size > 0 ? new Map<Finger, number>() : undefined;
  for (let i = 0; i < notes.length; i++) {
    const n = notes[i];
    const f = fingers[i];
    if (!f) continue;
    const posS = toHandFramePos(n.midi, slice.hand);
    contacts.push({
      finger: f,
      handFramePos: posS,
      isBlack: isBlackKey(n.midi),
      isHeld: false,
    });
    activeNoteMidisByFinger?.set(f, n.midi);

    // Held finger reuse ("steal") penalty & combined held+struck ergonomics
    const heldMidiSame = heldFingers.get(f);
    if (heldMidiSame !== undefined && heldMidiSame !== n.midi) {
      cost += vw.heldStealPenalty;
    }

    for (const [fH, heldMidi] of heldFingers.entries()) {
      if (fH === f) continue;
      const posH = toHandFramePos(heldMidi, slice.hand);
      const pair = computePairwiseSpanCost(
        fH,
        posH,
        f,
        posS,
        scale,
        vw.heldShapeWeight,
        profile.preset,
        Infinity,
        weights
      );
      cost += pair.cost;
      if (pair.hasUnreachableSpan) hasUnreachableSpan = true;
      if (pair.hasWideStretch) hasWideStretch = true;

      const inv = evaluateHeldInversionCost(f, posS, fH, posH, scale, weights);
      cost += inv.cost;
      if (inv.hasUnreachableSpan) hasUnreachableSpan = true;

      if (ulnar) {
        const heldGuard = computeHeldUlnarCouplingCost(
          heldMidi,
          fH,
          n.midi,
          f,
          0.25,
          slice.hand,
          scale,
          ulnar,
          vw.heldShapeWeight
        );
        guardrailCost += heldGuard.guardrailCost;
        if (heldGuard.ulnarStrainSeverity > ulnarStrainSeverity) {
          ulnarStrainSeverity = heldGuard.ulnarStrainSeverity;
        }
      }
    }

    // Weak fingers (4, 5) preference
    if (f === 4) cost += vw.finger4 * weakMultiplier;
    if (f === 5) cost += vw.finger5 * weakMultiplier;

    if (isBlackKey(n.midi)) {
      if (f === 1) {
        cost +=
          isOuterChordFrame && i === thumbSideIdx
            ? vw.thumbBlackLearned
            : vw.thumbBlackLearned + (thumbBlackCost - vw.thumbBlackLearned) * depthEffort;
      }
      if (f === 5) {
        cost +=
          isOuterChordFrame && i === pinkySideIdx
            ? vw.pinkyBlack * 0.15
            : vw.pinkyBlack * depthEffort;
      }
    }

    // Distribute the inner voices by finger spacing. The four long fingers
    // share a resting pitch, while the thumb can open independently. Use
    // semitones for nominal spacing. Physical spans and pose still use the
    // actual key centres and black-key depth.
    if (k >= 3 && k <= 4 && i > 0 && f > 1 && fingers[i - 1] > 1) {
      const gap = n.midi - notes[i - 1].midi;
      const naturalGap = Math.abs(f - fingers[i - 1]) * vw.fingerSpacing;
      const strain = gap - naturalGap;
      cost += vw.spacingWeight * strain * strain;
    }

    // Pairwise chord ergonomics
    for (let j = i + 1; j < notes.length; j++) {
      const posB = toHandFramePos(notes[j].midi, slice.hand);
      const semitoneDiff = Math.abs(notes[j].midi - n.midi);
      const pair = computePairwiseSpanCost(
        f,
        posS,
        fingers[j],
        posB,
        scale,
        1.0,
        profile.preset,
        semitoneDiff,
        weights
      );
      cost += pair.cost;
      if (pair.hasUnreachableSpan) hasUnreachableSpan = true;
      if (pair.hasWideStretch) hasWideStretch = true;

      if (ulnar) {
        const uGuard = computePairUlnarSpanGuardrail(
          n.midi,
          f,
          notes[j].midi,
          fingers[j],
          slice.hand,
          scale,
          ulnar
        );
        guardrailCost += uGuard.guardrailCost;
        if (uGuard.ulnarStrainSeverity > ulnarStrainSeverity) {
          ulnarStrainSeverity = uGuard.ulnarStrainSeverity;
        }
      }
    }
  }

  if (heldFingers.size >= 2) {
    const heldEntries = Array.from(heldFingers.entries());
    for (let a = 0; a < heldEntries.length; a++) {
      const [fA, midiA] = heldEntries[a];
      const posA = toHandFramePos(midiA, slice.hand);
      for (let b = a + 1; b < heldEntries.length; b++) {
        const [fB, midiB] = heldEntries[b];
        const posB = toHandFramePos(midiB, slice.hand);
        const pair = computePairwiseSpanCost(
          fA,
          posA,
          fB,
          posB,
          scale,
          vw.heldShapeWeight,
          profile.preset,
          Infinity,
          weights
        );
        cost += pair.cost;
        if (pair.hasUnreachableSpan) hasUnreachableSpan = true;
        if (pair.hasWideStretch) hasWideStretch = true;

        const inv = evaluateHeldInversionCost(fA, posA, fB, posB, scale, weights);
        cost += inv.cost;
        if (inv.hasUnreachableSpan) hasUnreachableSpan = true;

        if (ulnar) {
          const hGuard = computePairUlnarSpanGuardrail(
            midiA,
            fA,
            midiB,
            fB,
            slice.hand,
            scale,
            ulnar
          );
          guardrailCost += hGuard.guardrailCost * vw.heldShapeWeight;
          if (hGuard.ulnarStrainSeverity > ulnarStrainSeverity) {
            ulnarStrainSeverity = hGuard.ulnarStrainSeverity;
          }
        }
      }
    }
  }

  if (activeNoteMidisByFinger) {
    for (const [fH, midiH] of heldFingers.entries()) {
      if (activeNoteMidisByFinger.get(fH) === midiH) continue;
      contacts.push({
        finger: fH,
        handFramePos: toHandFramePos(midiH, slice.hand),
        isBlack: isBlackKey(midiH),
        isHeld: true,
      });
    }
  }

  const kin2d = evaluateHandKinematics2D(contacts, scale, weights.horizontal.crossMax);
  if (!kin2d.feasible) {
    cost += IMPOSSIBLE_COST + kin2d.infeasibilityExcess;
    hasUnreachableSpan = true;
  } else {
    const poseComfort = Math.max(0, kin2d.comfortEnergy - kin2d.crowdingEnergy);
    cost += kin2d.crowdingEnergy + poseComfort * 0.15;
  }

  cost += computeChordVoicingPrior(slice, fingers, heldFingers, weights);
  cost += softPriorBias;

  return { cost, guardrailCost, hasUnreachableSpan, hasWideStretch, ulnarStrainSeverity };
}

/**
 * Resolve effective departure fingers when transitioning out of a slice,
 * honoring hyphenated `anchorExitFinger` unless anchors are ignored or overridden.
 */
export function resolveDepartureFingers(
  slice: OnsetSlice,
  fingers: Finger[],
  ignoreAnchors = false
): Finger[] {
  if (ignoreAnchors) return fingers;
  let changed = false;
  const resolved = fingers.map((f, idx) => {
    const note = slice.notes[idx];
    if (
      note.anchorExitFinger !== undefined &&
      (note.anchorFinger === undefined || f === note.anchorFinger)
    ) {
      changed = true;
      return note.anchorExitFinger;
    }
    return f;
  });
  return changed ? resolved : fingers;
}

export function evaluateDirectedNoteTransition(
  prevMidi: number,
  prevFinger: Finger,
  currMidi: number,
  currFinger: Finger,
  hand: Hand,
  scale: number,
  dt: number,
  profile: HandSpanProfile,
  weights: CostWeights,
  monoPair: boolean,
  skipAirborneSameFinger = false,
  soundingSec = 0,
  shiftMultiplier = 1.0
): {
  cost: number;
  guardrailCost: number;
  isThumbUnder: boolean;
  isCrossOver: boolean;
  hasWideStretch: boolean;
  hasUnreachableSpan: boolean;
} {
  const hw = weights.horizontal;
  const ulnar = resolveHandUlnarProfile(profile, hand);
  const posPrev = toHandFramePos(prevMidi, hand);
  const posCurr = toHandFramePos(currMidi, hand);
  const d = posCurr - posPrev;
  const absD = Math.abs(d);
  const prevIsBlack = isBlackKey(prevMidi);
  const currIsBlack = isBlackKey(currMidi);
  // Estimate the free movement interval from the midpoint of the previous
  // contact to the next attack. A rest gives more time without retiming notes.
  const available = dt - 0.5 * Math.min(soundingSec, dt);

  // Successive notes can pivot with a moving wrist. Scale the effort below
  // without classifying the same move as a free leap for a smaller hand.
  // Simultaneous and held contacts still use the scaled reach limits.
  const withinPivot = absD <= hw.crossMax;
  const isThumbUnder =
    withinPivot && d > 0.2 && currFinger === 1 && prevFinger >= 2 && prevFinger <= 4;
  const isCrossOver =
    withinPivot && d < -0.2 && prevFinger === 1 && currFinger >= 2 && currFinger <= 4;

  let cost = 0;
  let guardrailCost = 0;
  let hasWideStretch = false;
  let hasUnreachableSpan = false;

  if (prevFinger === currFinger) {
    if (prevMidi !== currMidi) {
      if (!(skipAirborneSameFinger && absD > hw.crossMax)) {
        // Reusing a finger adds a lift and a new attack to lateral travel.
        const travel = absD + 1;
        const base = shiftMultiplier < 1 ? hw.sameFingerBase * shiftMultiplier : hw.sameFingerBase;
        cost += base + hw.sameFingerDist * absD + (travel / available) * hw.sameFingerVelocity;
      }
    } else if (dt < hw.sameKeyRepeatFastThreshold) {
      // Fast same-key repetition favors finger alternation
      cost += hw.sameKeyRepeatFast;
    }
    return { cost, guardrailCost, isThumbUnder, isCrossOver, hasWideStretch, hasUnreachableSpan };
  }

  if (monoPair && prevMidi === currMidi) {
    // Slow repeated note prefers staying on the same finger unless fast repeat calls for alternation
    if (dt >= hw.sameKeyRepeatFastThreshold) {
      cost += hw.sameKeyNewFingerSlowPenalty;
    }
  }

  if (isThumbUnder || isCrossOver) {
    // Moving under the palm consumes some reach. With a raised pivot a
    // longer crossing favours a finger closer to the thumb.
    const pivot = (isThumbUnder ? prevFinger : currFinger) - 3;
    const raised = isThumbUnder ? prevIsBlack : currIsBlack;
    const blackThumb = isThumbUnder ? currIsBlack : prevIsBlack;
    const clearance = Number(raised) - Number(blackThumb);
    const travel = absD + (isThumbUnder ? hw.underReach : 0);
    cost += hw.crossBase + hw.crossOffset * pivot * pivot
      - clearance * (hw.crossLift + hw.crossLeverage * pivot * (hw.pivotDistance - travel));
    if (absD > hw.crossWideThreshold * scale) {
      cost += (absD - hw.crossWideThreshold * scale) * hw.crossWideSlope;
    }
    if (isThumbUnder && clearance < 0) {
      cost += profile.avoidThumbOnBlack
        ? hw.crossThumbBlackAvoid
        : hw.crossThumbBlackLearned;
    }
  } else if (
    withinPivot &&
    ((d > 0.2 && currFinger < prevFinger) || (d < -0.2 && currFinger > prevFinger))
  ) {
    // Non-thumb crossing violation (IFR guard: 3<->4 reverse crossings carry extra prohibitive cost)
    const is34Crossing =
      (prevFinger === 3 && currFinger === 4) || (prevFinger === 4 && currFinger === 3);
    cost +=
      hw.awkwardCrossingBase +
      hw.awkwardCrossingDist * absD +
      (is34Crossing ? hw.awkward34Extra : 0);
  } else if (
    absD > 0.2 &&
    ((d > 0 && currFinger > prevFinger) || (d < 0 && currFinger < prevFinger))
  ) {
    // Same-direction stretch check (covers octave-scale spans without a 5.5 blind spot)
    const maxSpan = getMaxSpan(prevFinger, currFinger, scale);
    const comfortSpan = getComfortSpan(prevFinger, currFinger, scale);
    // Two successive single notes can use the near edges of their keys
    // when sharing a wrist position. Do not relax simultaneous spans.
    const width = absD * REAL_WHITE_KEY_WIDTH_MM;
    const inset = monoPair && Math.abs(currMidi - prevMidi) <= 12
      ? contactInsetMm(prevMidi, width, scale) + contactInsetMm(currMidi, width, scale)
      : 0;
    // Even at maximum opening the wrist must cover the remaining distance.
    // Acceleration scales with distance / time². Cap this term as the
    // wrist trajectory is already priced below. Warning thresholds do not
    // affect the path cost.
    const extra = Math.max(0, absD - inset / REAL_WHITE_KEY_WIDTH_MM - maxSpan);
    if (extra > 0 && dt < hw.repositionSec) {
      // Estimate the distance covered from rest at a constant acceleration,
      // reaching the comfortable velocity after one repositioning interval.
      const reach = 0.5 * hw.velocityThreshold * available ** 2 / hw.repositionSec;
      const urgency = 1 - (dt / hw.repositionSec) ** 2;
      cost += hw.fastOverSpanBase * urgency ** 2 * extra ** 2 / (extra ** 2 + reach ** 2);
    }
    if (extra > 1e-6 && dt < 0.2) {
      hasUnreachableSpan = true;
    } else if (absD >= comfortSpan * weights.vertical.wideStretchThreshold - 1e-6 && dt < 0.4) {
      hasWideStretch = true;
    }
    // Slowing down affords more time to reposition, even for a stretch
    // above the warning threshold. Only simultaneous contacts bear full load.
    cost += hw.fastWideStretch * reachLoad(absD, comfortSpan) / (1 + (dt / hw.repositionSec) ** 2);
    if (absD <= 4.0 * scale) {
      const expectedDist = Math.abs(currFinger - prevFinger) * scale;
      const rawDiff = absD - expectedDist;
      if (rawDiff > hw.stretchDeviationThreshold) {
        cost += (hw.stretchDeviation + hw.stretchLinear) * (rawDiff - hw.stretchDeviationThreshold);
      } else if (-rawDiff > hw.stretchDeviationThreshold) {
        cost += hw.crampLinear * (-rawDiff - hw.stretchDeviationThreshold);
      }
    }
  }

  if (ulnar && prevMidi !== currMidi) {
    const lowF = Math.min(prevFinger, currFinger);
    const highF = Math.max(prevFinger, currFinger);
    if ((lowF === 3 && highF === 4) || (lowF === 4 && highF === 5) || (lowF === 3 && highF === 5)) {
      guardrailCost += computeFastUlnarAlternationCost(prevFinger, currFinger, dt, ulnar);
      const seqPair = computePairUlnarSpanGuardrail(
        prevMidi,
        prevFinger,
        currMidi,
        currFinger,
        hand,
        scale,
        ulnar
      );
      if (seqPair.guardrailCost > 0) {
        const timeWeight = 1 / (1 + (dt / hw.repositionSec) ** 2);
        guardrailCost += seqPair.guardrailCost * timeWeight;
      }
    }
  }

  return { cost, guardrailCost, isThumbUnder, isCrossOver, hasWideStretch, hasUnreachableSpan };
}

export function computeHorizontalCost(
  prevSlice: OnsetSlice,
  prevFingers: Finger[],
  currSlice: OnsetSlice,
  currFingers: Finger[],
  profile: HandSpanProfile,
  ignoreAnchors = false,
  weights: CostWeights = DEFAULT_COST_WEIGHTS,
  softPriorBias = 0,
  shiftMultiplier = 1.0
): { cost: number; guardrailCost: number; hasWideStretch: boolean; hasUnreachableSpan: boolean } {
  const hw = weights.horizontal;
  const scale = getSpanScale(profile);
  const dt = Math.max(0.05, currSlice.onsetSec - prevSlice.onsetSec);
  const hand = currSlice.hand;
  const effectivePrevFingers = resolveDepartureFingers(prevSlice, prevFingers, ignoreAnchors);

  let cost = softPriorBias;
  let guardrailCost = 0;
  let hasWideStretch = false;
  let hasUnreachableSpan = false;
  let hasCrossing = false;

  const isMonoPair = prevSlice.notes.length === 1 && currSlice.notes.length === 1;

  if (isMonoPair) {
    const prevMidi = prevSlice.notes[0].midi;
    const currMidi = currSlice.notes[0].midi;
    const res = evaluateDirectedNoteTransition(
      prevMidi,
      effectivePrevFingers[0],
      currMidi,
      currFingers[0],
      hand,
      scale,
      dt,
      profile,
      weights,
      true,
      false,
      prevSlice.notes[0].durationSec,
      shiftMultiplier
    );
    cost += res.cost;
    guardrailCost += res.guardrailCost;
    hasCrossing = res.isThumbUnder || res.isCrossOver;
    if (res.hasWideStretch) hasWideStretch = true;
    if (res.hasUnreachableSpan) hasUnreachableSpan = true;
  } else {
    // Chord-involved transition: align voices on equal-size or disjoint chords; nearest pitch otherwise
    const prevLen = prevSlice.notes.length;
    const currLen = currSlice.notes.length;
    const bothChords = prevLen >= 2 && currLen >= 2;
    const disjointChordLeap =
      bothChords &&
      (currSlice.notes[currLen - 1].midi <= prevSlice.notes[0].midi ||
        currSlice.notes[0].midi >= prevSlice.notes[prevLen - 1].midi);
    const skipAirborneSameFinger = bothChords || dt >= 0.4;

    let pairedCostSum = 0;
    let pairedGuardrailSum = 0;
    for (let j = 0; j < currLen; j++) {
      const currNote = currSlice.notes[j];
      const currF = currFingers[j];
      let bestIdx = 0;
      if (bothChords && prevLen === currLen) {
        bestIdx = j;
      } else if (disjointChordLeap) {
        bestIdx = Math.round((j * (prevLen - 1)) / (currLen - 1));
      } else {
        let bestPitchDiff = Math.abs(prevSlice.notes[0].midi - currNote.midi);
        for (let i = 1; i < prevLen; i++) {
          const diff = Math.abs(prevSlice.notes[i].midi - currNote.midi);
          if (diff < bestPitchDiff) {
            bestPitchDiff = diff;
            bestIdx = i;
          }
        }
      }
      const res = evaluateDirectedNoteTransition(
        prevSlice.notes[bestIdx].midi,
        effectivePrevFingers[bestIdx],
        currNote.midi,
        currF,
        hand,
        scale,
        dt,
        profile,
        weights,
        false,
        skipAirborneSameFinger,
        prevSlice.notes[bestIdx].durationSec,
        shiftMultiplier
      );
      pairedCostSum += res.cost;
      pairedGuardrailSum += res.guardrailCost;
      if (!bothChords && (res.isThumbUnder || res.isCrossOver)) hasCrossing = true;
      if (res.hasWideStretch) hasWideStretch = true;
      if (res.hasUnreachableSpan) hasUnreachableSpan = true;
    }
    cost += (pairedCostSum / Math.max(1, currLen)) * hw.chordOuterTransitionWeight;
    guardrailCost += pairedGuardrailSum / Math.max(1, currLen);

    // Parallel chord shape transition preference (same finger shape on stepwise parallel chords)
    if (bothChords && prevLen === currLen) {
      const firstShift = currSlice.notes[0].midi - prevSlice.notes[0].midi;
      let isParallel = firstShift !== 0;
      let sameShape = true;
      for (let i = 0; i < currLen; i++) {
        if (currSlice.notes[i].midi - prevSlice.notes[i].midi !== firstShift) {
          isParallel = false;
        }
        if (effectivePrevFingers[i] !== currFingers[i]) {
          sameShape = false;
        }
      }
      if (isParallel) {
        cost += hw.parallelChordShapeShift;
        const outerSpan = currSlice.notes[currLen - 1].midi - currSlice.notes[0].midi;
        if (!sameShape && outerSpan < 7 && Math.abs(firstShift) <= 2) {
          cost += hw.parallelChordSameShape;
        }
      }
    }

    // Double-note (k === 2) idiomatic transitions: stepwise double 3rds alternation & legato black octaves
    if (prevLen === 2 && currLen === 2 && dt < 0.45 && hw.doubleNoteScale > 0) {
      const prevSpan = prevSlice.notes[1].midi - prevSlice.notes[0].midi;
      const currSpan = currSlice.notes[1].midi - currSlice.notes[0].midi;
      const step0 = currSlice.notes[0].midi - prevSlice.notes[0].midi;
      const step1 = currSlice.notes[1].midi - prevSlice.notes[1].midi;
      const stepwiseSameDir =
        step0 !== 0 &&
        step1 !== 0 &&
        Math.sign(step0) === Math.sign(step1) &&
        Math.abs(step0) <= 2 &&
        Math.abs(step1) <= 2;

      if (stepwiseSameDir && prevSpan >= 3 && prevSpan <= 4 && currSpan >= 3 && currSpan <= 4) {
        const noFingerReuse =
          effectivePrevFingers[0] !== currFingers[0] &&
          effectivePrevFingers[1] !== currFingers[1] &&
          effectivePrevFingers[0] !== currFingers[1] &&
          effectivePrevFingers[1] !== currFingers[0];
        if (!noFingerReuse) {
          cost += hw.doubleThirdReusePenalty * hw.doubleNoteScale;
        }
      } else if (stepwiseSameDir && prevSpan === 12 && currSpan === 12 && profile.preset !== "S") {
        const prevBlack = isBlackKey(prevSlice.notes[0].midi);
        const currBlack = isBlackKey(currSlice.notes[0].midi);
        if (prevBlack !== currBlack) {
          const outerIdx = hand === "RH" ? 1 : 0;
          const thumbIdx = hand === "RH" ? 0 : 1;
          const prevOk =
            effectivePrevFingers[thumbIdx] === 1 &&
            effectivePrevFingers[outerIdx] === (prevBlack ? 4 : 5);
          const currOk =
            currFingers[thumbIdx] === 1 && currFingers[outerIdx] === (currBlack ? 4 : 5);
          if (!(prevOk && currOk)) {
            cost += hw.doubleOctaveSameShapePenalty * hw.doubleNoteScale;
          }
        }
      }
    }

    // Discourage rapid reuse of same finger across different chord pitches
    if (dt < 0.5) {
      for (let i = 0; i < prevLen; i++) {
        for (let j = 0; j < currLen; j++) {
          if (
            effectivePrevFingers[i] === currFingers[j] &&
            prevSlice.notes[i].midi !== currSlice.notes[j].midi
          ) {
            const dist = Math.abs(
              toHandFramePos(currSlice.notes[j].midi, hand) -
                toHandFramePos(prevSlice.notes[i].midi, hand)
            );
            if (bothChords && dist > hw.crossMax) continue;
            if (bothChords && effectivePrevFingers[i] === 1) {
              cost += hw.chordSameFingerThumbBase + hw.chordSameFingerThumbDist * dist;
            } else {
              cost += hw.chordSameFingerOtherBase + hw.chordSameFingerOtherDist * dist;
            }
          }
        }
      }
    }
  }

  // Hand root shift & travel velocity
  const prevRoot = computeHandRoot(prevSlice.notes, effectivePrevFingers, hand);
  const currRoot = computeHandRoot(currSlice.notes, currFingers, hand);
  const rootShift = Math.abs(currRoot - prevRoot);

  // Rotation and opening the hand both reduce the lateral travel of the wrist.
  let freeShift = hasCrossing ? hw.shiftFreeCross : hw.shiftFreeBase;
  if (isMonoPair) {
    const gap = currFingers[0] - effectivePrevFingers[0];
    if (hasCrossing) {
      freeShift += Math.max(0, Math.abs(gap) - 2);
    } else if ((currRoot - prevRoot) * gap > 0) {
      const reach = getComfortSpan(effectivePrevFingers[0], currFingers[0], scale);
      freeShift += Math.min(1, hw.spanMobility * rootShift) * Math.max(0, reach - Math.abs(gap));
    }
  }
  const excessShift = Math.max(0, rootShift - freeShift);
  const effShiftCost = shiftMultiplier < 1 ? hw.shiftCost * shiftMultiplier : hw.shiftCost;
  cost += effShiftCost * excessShift;
  if (profile.preferStablePosition) {
    // Charge both distance and the initiation of a movement. The latter
    // approaches one smoothly, so splitting a leap into many small shifts
    // does not make travel free. Units are white-key widths.
    const initiation = 1 - Math.exp(-rootShift);
    cost += effShiftCost * (hw.shiftCostStableMultiplier - 1) * (excessShift + initiation);
  }

  // Ergonomic per-finger travel economy (weighted by finger strength & black-key ease)
  const prevAnchor =
    toHandFramePos(prevSlice.notes[0].midi, hand) -
    weights.relaxedOffset[effectivePrevFingers[0]];
  let fingerVelSum = 0;
  for (let i = 0; i < currSlice.notes.length; i++) {
    const note = currSlice.notes[i];
    const f = currFingers[i];
    const targetPos = prevAnchor + weights.relaxedOffset[f];
    const travel = Math.abs(toHandFramePos(note.midi, hand) - targetPos);
    let speed = travel / (dt + 0.1) / weights.fingerStrength[f];
    if (isBlackKey(note.midi)) {
      speed /= weights.blackEase[f];
    }
    fingerVelSum += speed;
  }
  cost += (hw.ergonomicVelocityWeight * fingerVelSum) / Math.max(1, currSlice.notes.length);

  // High-speed hand leap penalty (for crossings, only excess shift beyond freeShift counts as a leap)
  const leapShift = hasCrossing ? Math.max(0, rootShift - freeShift) : rootShift;
  const velocity = leapShift / (dt + 0.1);
  const excess = Math.max(0, velocity - hw.velocityThreshold);
  cost += hw.velocitySlope * excess;

  return { cost, guardrailCost, hasWideStretch, hasUnreachableSpan };
}
