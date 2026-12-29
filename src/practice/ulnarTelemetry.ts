import {
  resolveHandUlnarProfile,
  type Finger,
  type Hand,
  type HandSpanProfile,
  type NoteEvent,
  type OnsetSlice,
} from "../domain/types";
import { computePairUlnarSpanGuardrail } from "../solver/costModel";
import { getSpanScale } from "../solver/keyboard";

export type UlnarFingerprintKind =
  | "adjacent-misstrike"
  | "held-early-release"
  | "alternation-hesitation";

export interface UlnarMeasureTelemetry {
  measureIndex: number;
  hand: Hand;
  adjacentMisstrikes: number;
  heldEarlyReleases: number;
  alternationHesitations: number;
  totalAttempts: number;
}

export interface UlnarTelemetryState {
  byMeasureHand: Record<string, UlnarMeasureTelemetry>;
  /** Only clean passes on genuinely challenging 3-4 / 4-5 steps count toward upgrade readiness. */
  challengingCleanPasses: Record<Hand, { p34: number; p45: number }>;
  challengingTotalAttempts: Record<Hand, { p34: number; p45: number }>;
  challengingMisstrikes: Record<Hand, { p34: number; p45: number }>;
}

export function createUlnarTelemetryState(): UlnarTelemetryState {
  return {
    byMeasureHand: {},
    challengingCleanPasses: { LH: { p34: 0, p45: 0 }, RH: { p34: 0, p45: 0 } },
    challengingTotalAttempts: { LH: { p34: 0, p45: 0 }, RH: { p34: 0, p45: 0 } },
    challengingMisstrikes: { LH: { p34: 0, p45: 0 }, RH: { p34: 0, p45: 0 } },
  };
}

export interface UlnarStepObservation {
  slice: OnsetSlice;
  prevSlice?: OnsetSlice | null;
  fingerByNoteUid: Readonly<Record<string, Finger>>;
  profile: HandSpanProfile;
  /** Extra unexpected MIDI NoteOn pitches arriving within ±80 ms of the step strike. */
  extraMidisWithin80ms?: readonly number[];
  /** True if an early-release fault occurred on a held note during this step. */
  hadHeldEarlyRelease?: boolean;
  /** Extra onset hesitation beyond expected gap (in seconds). */
  extraDelaySec?: number;
  /** Piece-level baseline hesitation delay (in seconds, default 0.15 s). */
  baselineDelaySec?: number;
}

function classifyUlnarChallenge(
  slice: OnsetSlice,
  prevSlice: OnsetSlice | null | undefined,
  fingerByNoteUid: Readonly<Record<string, Finger>>,
  profile: HandSpanProfile
): { involves34: boolean; involves45: boolean; isChallenging34: boolean; isChallenging45: boolean } {
  let involves34 = false;
  let involves45 = false;
  let isChallenging34 = false;
  let isChallenging45 = false;

  const scale = getSpanScale(profile);
  const ulnar = resolveHandUlnarProfile(profile, slice.hand) ?? {
    flex34: 0.5,
    flex45: 0.6,
    source: "preset" as const,
  };

  const checkPair = (nA: NoteEvent, fA: Finger, nB: NoteEvent, fB: Finger, dt?: number) => {
    const low = Math.min(fA, fB);
    const high = Math.max(fA, fB);
    if (low === 3 && high === 4) {
      involves34 = true;
      const g = computePairUlnarSpanGuardrail(nA.midi, fA, nB.midi, fB, slice.hand, scale, ulnar);
      if (g.guardrailCost > 0 || (dt !== undefined && dt < 0.42)) {
        isChallenging34 = true;
      }
    } else if (low === 4 && high === 5) {
      involves45 = true;
      const g = computePairUlnarSpanGuardrail(nA.midi, fA, nB.midi, fB, slice.hand, scale, ulnar);
      if (g.guardrailCost > 0 || (dt !== undefined && dt < 0.42)) {
        isChallenging45 = true;
      }
    }
  };

  // Intra-chord pairs
  for (let i = 0; i < slice.notes.length; i++) {
    const fA = fingerByNoteUid[slice.notes[i].noteUid];
    if (!fA) continue;
    for (let j = i + 1; j < slice.notes.length; j++) {
      const fB = fingerByNoteUid[slice.notes[j].noteUid];
      if (!fB) continue;
      checkPair(slice.notes[i], fA, slice.notes[j], fB);
    }
  }

  // Held-vs-struck pairs
  for (const held of slice.heldNotes) {
    const fH = fingerByNoteUid[held.noteUid];
    if (!fH) continue;
    for (const n of slice.notes) {
      const fN = fingerByNoteUid[n.noteUid];
      if (!fN) continue;
      const low = Math.min(fH, fN);
      const high = Math.max(fH, fN);
      if (low === 3 && high === 4) {
        involves34 = true;
        isChallenging34 = true;
      } else if (low === 4 && high === 5) {
        involves45 = true;
        isChallenging45 = true;
      }
    }
  }

  // Sequential transition from previous slice of same hand
  if (prevSlice && prevSlice.hand === slice.hand && prevSlice.phraseId === slice.phraseId) {
    const dt = Math.max(0.05, slice.onsetSec - prevSlice.onsetSec);
    for (const currN of slice.notes) {
      const fC = fingerByNoteUid[currN.noteUid];
      if (!fC) continue;
      let bestPrev = prevSlice.notes[0];
      let bestDist = Infinity;
      for (const pn of prevSlice.notes) {
        const d = Math.abs(currN.midi - pn.midi);
        if (d < bestDist) {
          bestDist = d;
          bestPrev = pn;
        }
      }
      if (bestPrev && bestDist <= 5) {
        const fP = fingerByNoteUid[bestPrev.noteUid];
        if (fP) checkPair(bestPrev, fP, currN, fC, dt);
      }
    }
  }

  return { involves34, involves45, isChallenging34, isChallenging45 };
}

/**
 * Pure reducer recording one practice step observation into ulnar telemetry state.
 * Detects adjacent ulnar misstrikes, held 3-4/4-5 early releases, alternation hesitations,
 * and clean passes on genuinely challenging ulnar passages.
 */
export function recordUlnarPracticeObservation(
  state: UlnarTelemetryState,
  obs: UlnarStepObservation
): UlnarTelemetryState {
  const { slice, prevSlice, fingerByNoteUid, profile } = obs;
  const hand = slice.hand;
  const cls = classifyUlnarChallenge(slice, prevSlice, fingerByNoteUid, profile);

  const hasAnyUlnarFinger = slice.notes.some((n) => {
    const f = fingerByNoteUid[n.noteUid];
    return f === 3 || f === 4 || f === 5;
  });
  if (!hasAnyUlnarFinger && !cls.involves34 && !cls.involves45) {
    return state;
  }

  const ulnarMidis = slice.notes
    .filter((n) => {
      const f = fingerByNoteUid[n.noteUid];
      return f === 3 || f === 4 || f === 5;
    })
    .map((n) => n.midi);
  const targetMidiSet = new Set(slice.notes.map((n) => n.midi));

  const extraMidis = obs.extraMidisWithin80ms ?? [];
  const hasAdjacentMisstrike = extraMidis.some(
    (m) => !targetMidiSet.has(m) && ulnarMidis.some((um) => Math.abs(m - um) <= 2)
  );

  const hasHeldUlnarRelease =
    Boolean(obs.hadHeldEarlyRelease) &&
    slice.heldNotes.some((h) => {
      const fH = fingerByNoteUid[h.noteUid];
      return fH === 3 || fH === 4 || fH === 5;
    });

  const baselineDelay = obs.baselineDelaySec ?? 0.15;
  const hasAlternationHesitation =
    (cls.involves34 || cls.involves45) &&
    (obs.extraDelaySec ?? 0) >= Math.max(0.25, baselineDelay * 1.8);

  const key = `${hand}:${slice.measureIndex}`;
  const prevEntry: UlnarMeasureTelemetry = state.byMeasureHand[key] ?? {
    measureIndex: slice.measureIndex,
    hand,
    adjacentMisstrikes: 0,
    heldEarlyReleases: 0,
    alternationHesitations: 0,
    totalAttempts: 0,
  };

  const nextEntry: UlnarMeasureTelemetry = {
    ...prevEntry,
    adjacentMisstrikes: prevEntry.adjacentMisstrikes + (hasAdjacentMisstrike ? 1 : 0),
    heldEarlyReleases: prevEntry.heldEarlyReleases + (hasHeldUlnarRelease ? 1 : 0),
    alternationHesitations: prevEntry.alternationHesitations + (hasAlternationHesitation ? 1 : 0),
    totalAttempts: prevEntry.totalAttempts + 1,
  };

  const hadAnyFault = hasAdjacentMisstrike || hasHeldUlnarRelease || hasAlternationHesitation;

  const nextClean = {
    LH: { ...state.challengingCleanPasses.LH },
    RH: { ...state.challengingCleanPasses.RH },
  };
  const nextTotal = {
    LH: { ...state.challengingTotalAttempts.LH },
    RH: { ...state.challengingTotalAttempts.RH },
  };
  const nextMiss = {
    LH: { ...state.challengingMisstrikes.LH },
    RH: { ...state.challengingMisstrikes.RH },
  };

  if (cls.isChallenging34) {
    nextTotal[hand].p34 += 1;
    if (hasAdjacentMisstrike) nextMiss[hand].p34 += 1;
    if (!hadAnyFault) nextClean[hand].p34 += 1;
  }
  if (cls.isChallenging45) {
    nextTotal[hand].p45 += 1;
    if (hasAdjacentMisstrike) nextMiss[hand].p45 += 1;
    if (!hadAnyFault) nextClean[hand].p45 += 1;
  }

  return {
    byMeasureHand: {
      ...state.byMeasureHand,
      [key]: nextEntry,
    },
    challengingCleanPasses: nextClean,
    challengingTotalAttempts: nextTotal,
    challengingMisstrikes: nextMiss,
  };
}

export interface UlnarTighteningSuggestion {
  hand: Hand;
  startMeasure: number;
  endMeasure: number;
  faultCount: number;
  primaryReason: UlnarFingerprintKind;
  message: string;
}

/**
 * Detect measure clusters with repeated 3-4 / 4-5 coupling friction and surface a
 * confirmable, non-destructive suggestion to preview beginner-guarded fingerings.
 */
export function proposeUlnarTighteningSuggestion(
  state: UlnarTelemetryState,
  minFaults = 3
): UlnarTighteningSuggestion | null {
  let worst: UlnarMeasureTelemetry | null = null;
  let worstScore = 0;

  for (const entry of Object.values(state.byMeasureHand)) {
    const totalFaults =
      entry.adjacentMisstrikes + entry.heldEarlyReleases + entry.alternationHesitations;
    if (totalFaults >= minFaults && totalFaults > worstScore) {
      worstScore = totalFaults;
      worst = entry;
    }
  }
  if (!worst) return null;

  const primaryReason: UlnarFingerprintKind =
    worst.adjacentMisstrikes >= worst.heldEarlyReleases &&
    worst.adjacentMisstrikes >= worst.alternationHesitations
      ? "adjacent-misstrike"
      : worst.heldEarlyReleases >= worst.alternationHesitations
        ? "held-early-release"
        : "alternation-hesitation";

  const handLabel = worst.hand === "RH" ? "右手" : "左手";
  const reasonText =
    primaryReason === "adjacent-misstrike"
      ? "相邻键连带误触"
      : primaryReason === "held-early-release"
        ? "持音提前松键"
        : "尺侧交替卡顿";

  return {
    hand: worst.hand,
    startMeasure: worst.measureIndex,
    endMeasure: worst.measureIndex,
    faultCount: worstScore,
    primaryReason,
    message: `检测到第 ${worst.measureIndex + 1} 小节${handLabel}在 3–4/4–5 指反复出现${reasonText}（${worstScore} 次），可预览初学护手替代指法（不会自动改动当前曲目）。`,
  };
}

export interface UlnarFlexUpgradeProposal {
  shouldPrompt: boolean;
  suggestedFlex: number;
  recommendQuickRecalibration: boolean;
  message?: string;
}

/**
 * Anti-survivorship-bias progressive upgrade gate:
 * Requires >= 18 clean passes on genuinely challenging ulnar passages (NOT zero-stretch slow steps),
 * adjacent misstrike rate < 2%, caps step size at +0.08, and recommends a 10s MIDI recalibration.
 */
export function proposeNonDestructiveFlexUpgrade(
  currentFlex: number,
  challengingPassCount: number,
  adjacentMisstrikeRate: number
): UlnarFlexUpgradeProposal {
  if (challengingPassCount < 18 || adjacentMisstrikeRate >= 0.02 || currentFlex >= 0.95) {
    return {
      shouldPrompt: false,
      suggestedFlex: currentFlex,
      recommendQuickRecalibration: false,
    };
  }
  const suggestedFlex = Math.min(1.0, Number((currentFlex + 0.08).toFixed(2)));
  return {
    shouldPrompt: true,
    suggestedFlex,
    recommendQuickRecalibration: true,
    message: `你在中高难度 3–4/4–5 乐句已连续稳定通关 ${challengingPassCount} 次，建议将后续新曲目的尺侧灵活度微调至 ${suggestedFlex.toFixed(2)}（或做 10 秒 MIDI 复测确认）。`,
  };
}
