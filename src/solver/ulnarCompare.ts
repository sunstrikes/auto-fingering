import {
  resolveHandUlnarProfile,
  type Finger,
  type HandSpanProfile,
  type OnsetSlice,
  type SolveOptions,
  type SolveResult,
  type TransitionCue,
} from "../domain/types";
import { computeVerticalCost } from "./costModel";
import {
  MASK_3_TO_4,
  MASK_4_TO_3,
  MASK_4_TO_5,
  MASK_5_TO_4,
  extractVoiceAlignedUlnarMask,
  reverseUlnarMask,
  solveFingering,
} from "./solveFingering";

export interface UlnarAdaptationInfo {
  noteUid: string;
  sliceId: string;
  measureIndex: number;
  standardFinger: Finger;
  guardedFinger: Finger;
  reason: string;
}

export interface StandardVsGuardedComparison {
  standardResult: SolveResult;
  adaptedByNoteUid: Record<string, UlnarAdaptationInfo>;
  adaptedCues: TransitionCue[];
  changedNoteCount: number;
}

export function stripUlnarProfile(profile: HandSpanProfile): HandSpanProfile {
  return {
    preset: profile.preset,
    avoidThumbOnBlack: profile.avoidThumbOnBlack,
    preferStablePosition: profile.preferStablePosition,
    ulnarPreset: "standard",
  };
}

function classifyAdaptationReason(
  slices: readonly OnsetSlice[],
  idx: number,
  standardFingersBySlice: readonly Finger[][],
  profile: HandSpanProfile
): string {
  const slice = slices[idx];
  const stdF = standardFingersBySlice[idx];

  // Check if the standard solution had high vertical ulnar guardrail cost (span / directional shear / held)
  const heldMap = new Map<Finger, number>();
  const vertEval = computeVerticalCost(slice, stdF, heldMap, profile);
  if (vertEval.guardrailCost > 0.5) {
    return "避开 3–4/4–5 跨度或黑白键深度剪力拉伸";
  }

  // Check if standard solution had rapid 3-4 / 4-5 oscillation across (idx-2, idx-1, idx)
  if (idx >= 2 && slices[idx - 2].hand === slice.hand && slices[idx - 2].phraseId === slice.phraseId) {
    const dt1 = Math.max(0.05, slices[idx - 1].onsetSec - slices[idx - 2].onsetSec);
    const dt2 = Math.max(0.05, slice.onsetSec - slices[idx - 1].onsetSec);
    const dtWin = slice.onsetSec - slices[idx - 2].onsetSec;
    if (dtWin < 0.7) {
      const m1 = extractVoiceAlignedUlnarMask(
        slices[idx - 2].notes,
        standardFingersBySlice[idx - 2],
        slices[idx - 1].notes,
        standardFingersBySlice[idx - 1],
        dt1
      );
      const m2 = extractVoiceAlignedUlnarMask(
        slices[idx - 1].notes,
        standardFingersBySlice[idx - 1],
        slice.notes,
        stdF,
        dt2
      );
      if ((m1 & reverseUlnarMask(m2)) !== 0) {
        const is34 = ((m1 & (MASK_3_TO_4 | MASK_4_TO_3)) !== 0);
        return is34 ? "避开高速 3–4 往复交替耦合" : "避开高速 4–5 往复交替耦合";
      }
      if ((m1 & MASK_3_TO_4) !== 0 && (m2 & MASK_4_TO_5) !== 0) {
        return "避开极高速 3–4–5 尺侧连滚";
      }
      if ((m1 & MASK_5_TO_4) !== 0 && (m2 & MASK_4_TO_3) !== 0) {
        return "避开极高速 5–4–3 尺侧连滚";
      }
    }
  }

  // Check if standard solution had fast 1st-order 3-4 / 4-5 alternation
  if (idx >= 1 && slices[idx - 1].hand === slice.hand && slices[idx - 1].phraseId === slice.phraseId) {
    const dt = Math.max(0.05, slice.onsetSec - slices[idx - 1].onsetSec);
    const mask = extractVoiceAlignedUlnarMask(
      slices[idx - 1].notes,
      standardFingersBySlice[idx - 1],
      slice.notes,
      stdF,
      dt
    );
    if (mask !== 0 && dt < 0.35) {
      return "避开快速 3–4/4–5 尺侧交替";
    }
  }

  return "提前调整手位以避开后续 3–4/4–5 尺侧压力";
}

/**
 * Compute or accept a standard (`flex = 1.0`) baseline solution and diff it against
 * the active beginner-guarded solution, generating per-note explanations and
 * `"ulnar-guard-adapted"` transition cues.
 */
export function compareStandardVsGuarded(
  onsetSlices: OnsetSlice[],
  guardedResult: SolveResult,
  profile: HandSpanProfile,
  options?: SolveOptions,
  cachedStandardResult?: SolveResult | null
): StandardVsGuardedComparison {
  const hasAnyUlnar =
    Boolean(resolveHandUlnarProfile(profile, "RH")) ||
    Boolean(resolveHandUlnarProfile(profile, "LH"));
  if (!hasAnyUlnar) {
    return {
      standardResult: guardedResult,
      adaptedByNoteUid: {},
      adaptedCues: [],
      changedNoteCount: 0,
    };
  }

  const standardResult =
    cachedStandardResult ??
    solveFingering(onsetSlices, stripUlnarProfile(profile), options);

  const adaptedByNoteUid: Record<string, UlnarAdaptationInfo> = {};
  const adaptedCues: TransitionCue[] = [];
  let changedNoteCount = 0;

  for (const hand of ["RH", "LH"] as const) {
    const handSlices = onsetSlices.filter((s) => s.hand === hand);
    if (handSlices.length === 0) continue;
    const stdBySlice = handSlices.map((s) =>
      s.notes.map((n) => standardResult.fingerByNoteUid[n.noteUid] ?? 1)
    );

    for (let idx = 0; idx < handSlices.length; idx++) {
      const slice = handSlices[idx];
      let sliceChanged = false;
      let sliceReason = "";

      for (let i = 0; i < slice.notes.length; i++) {
        const note = slice.notes[i];
        const stdF = standardResult.fingerByNoteUid[note.noteUid];
        const grdF = guardedResult.fingerByNoteUid[note.noteUid];
        if (stdF !== undefined && grdF !== undefined && stdF !== grdF) {
          if (!sliceChanged) {
            sliceReason = classifyAdaptationReason(handSlices, idx, stdBySlice, profile);
            sliceChanged = true;
          }
          adaptedByNoteUid[note.noteUid] = {
            noteUid: note.noteUid,
            sliceId: slice.sliceId,
            measureIndex: slice.measureIndex,
            standardFinger: stdF,
            guardedFinger: grdF,
            reason: sliceReason,
          };
          changedNoteCount++;
        }
      }

      if (sliceChanged) {
        adaptedCues.push({
          sliceId: slice.sliceId,
          hand,
          measureIndex: slice.measureIndex,
          type: "ulnar-guard-adapted",
          severity: "info",
          cost: 0,
          label: sliceReason,
        });
      }
    }
  }

  return {
    standardResult,
    adaptedByNoteUid,
    adaptedCues,
    changedNoteCount,
  };
}
