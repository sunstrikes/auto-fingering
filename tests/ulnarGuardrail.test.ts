import { describe, expect, it } from "vitest";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { JSDOM } from "jsdom";
import { parseMusicXml } from "../src/musicxml/parser";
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
  type PriorTable,
  type SlurSpan,
} from "../src/domain/types";
import { getEffectivePairSpans, getMaxSpan, getSpanScale } from "../src/solver/keyboard";
import {
  buildScoreLegatoContext,
  computeFastUlnarAlternationCost,
  computeHeldUlnarCouplingCost,
  computeHorizontalCost,
  computeMicroLiftShiftMultiplier,
  computePairUlnarSpanGuardrail,
  computeVerticalCost,
  generateSliceCandidates,
} from "../src/solver/costModel";
import {
  MASK_3_TO_4,
  MASK_4_TO_3,
  MASK_4_TO_5,
  MASK_5_TO_4,
  computeTrigramUlnarOscillationCost,
  extractVoiceAlignedUlnarMask,
  precomputeUlnarLookaheadRisk,
  reverseUlnarMask,
  solveFingering,
} from "../src/solver/solveFingering";

function makeNote(
  uid: string,
  midi: number,
  onsetSec: number,
  durationSec: number,
  hand: Hand = "RH",
  extra: Partial<NoteEvent> = {}
): NoteEvent {
  const onsetTick = extra.onsetTick ?? Math.round(onsetSec * 960);
  const durationTick = extra.durationTick ?? Math.round(durationSec * 960);
  return {
    noteUid: uid,
    measureIndex: extra.measureIndex ?? Math.floor(onsetTick / 3840),
    onsetTick,
    durationTick,
    onsetSec,
    durationSec,
    midi,
    hand,
    voice: extra.voice ?? "1",
    staff: hand === "RH" ? 1 : 2,
    isGrace: false,
    isTieStop: false,
    isTieStart: false,
    ...extra,
  };
}

function makeSlice(
  sliceId: string,
  notes: NoteEvent[],
  heldNotes: OnsetSlice["heldNotes"] = [],
  phraseId = 0
): OnsetSlice {
  const sorted = [...notes].sort((a, b) => a.midi - b.midi);
  return {
    sliceId,
    hand: sorted[0].hand,
    measureIndex: sorted[0].measureIndex,
    onsetTick: sorted[0].onsetTick,
    onsetSec: sorted[0].onsetSec,
    isGrace: false,
    phraseId,
    notes: sorted,
    heldNotes,
  };
}

const BEGINNER_PROFILE: HandSpanProfile = {
  ...DEFAULT_HAND_SPAN_PROFILE,
  ulnarPreset: "beginner",
};

const STANDARD_EXPLICIT_PROFILE: HandSpanProfile = {
  ...DEFAULT_HAND_SPAN_PROFILE,
  ulnarPreset: "standard",
};

const STANDARD_MANUAL_PROFILE: HandSpanProfile = {
  ...DEFAULT_HAND_SPAN_PROFILE,
  ulnarPreset: "custom",
  ulnarByHand: {
    LH: { flex34: 1.0, flex45: 1.0, source: "manual" },
    RH: { flex34: 1.0, flex45: 1.0, source: "manual" },
  },
};

describe("Phase 1A ulnar coupling guardrails & 2nd-order solver", () => {
  it("1. guarantees bitwise zero-drift equivalence under standard ulnar profile", () => {
    const { DOMParser } = new JSDOM("").window;
    const files = [
      "../test-corpus/01-single-staff-melody.musicxml",
      "../test-corpus/02-grand-staff-arpeggio-chord.musicxml",
      "../test-corpus/03-partial-fingering-hanon.musicxml",
      "../test-corpus/05-realworld-wuchang.musicxml",
    ];

    for (const rel of files) {
      const xml = readFileSync(resolve(__dirname, rel), "utf-8");
      const doc = parseMusicXml(xml, { DOMParser });

      const base = solveFingering(doc.onsetSlices, DEFAULT_HAND_SPAN_PROFILE);
      const stdPreset = solveFingering(doc.onsetSlices, STANDARD_EXPLICIT_PROFILE, {
        slurSpans: doc.slurSpans,
        pedalIntervals: doc.pedalIntervals,
      });
      const stdManual = solveFingering(doc.onsetSlices, STANDARD_MANUAL_PROFILE, {
        slurSpans: doc.slurSpans,
        pedalIntervals: doc.pedalIntervals,
      });

      expect(resolveHandUlnarProfile(STANDARD_EXPLICIT_PROFILE, "RH")).toBeUndefined();
      expect(resolveHandUlnarProfile(STANDARD_MANUAL_PROFILE, "LH")).toBeUndefined();
      expect(stdPreset.fingerByNoteUid).toEqual(base.fingerByNoteUid);
      expect(stdManual.fingerByNoteUid).toEqual(base.fingerByNoteUid);
      expect(stdPreset.transitionCues).toEqual(base.transitionCues);
      expect(stdManual.transitionCues).toEqual(base.transitionCues);
      expect(stdPreset.repairSuggestions).toEqual(base.repairSuggestions);
    }

    // Verify zero guardrail cost on vertical & horizontal evaluations under standard profile
    const s0 = makeSlice("s0", [makeNote("n0", 65, 0.0, 0.2), makeNote("n1", 68, 0.0, 0.2)]);
    const s1 = makeSlice("s1", [makeNote("n2", 67, 0.2, 0.2)]);
    const vStd = computeVerticalCost(s0, [3, 4], new Map(), STANDARD_EXPLICIT_PROFILE);
    const hStd = computeHorizontalCost(s0, [3, 4], s1, [3], STANDARD_EXPLICIT_PROFILE);
    expect(vStd.guardrailCost).toBe(0);
    expect(vStd.ulnarStrainSeverity).toBe(0);
    expect(hStd.guardrailCost).toBe(0);
  });

  it("2. enforces directional black/white depth shear asymmetry for both RH and LH", () => {
    const ulnar: HandUlnarProfile = { flex34: 0.2, flex45: 0.2, source: "manual" };

    // RH 3-4: awkward (3=F4 white, 4=G#4 black, dx=1.50) vs natural (3=F#4 black, 4=G4 white)
    // and vs wider raw span natural (3=F#4 black, 4=A4 white, dx=1.584)
    const rhAwk34 = computePairUlnarSpanGuardrail(65, 3, 68, 4, "RH", 1.0, ulnar);
    const rhNat34 = computePairUlnarSpanGuardrail(66, 3, 67, 4, "RH", 1.0, ulnar);
    const rhNatWide34 = computePairUlnarSpanGuardrail(66, 3, 69, 4, "RH", 1.0, ulnar);
    expect(rhAwk34.guardrailCost).toBeGreaterThan(rhNat34.guardrailCost);
    expect(rhAwk34.effDist).toBeGreaterThan(rhNatWide34.effDist);
    expect(rhAwk34.guardrailCost).toBeGreaterThan(rhNatWide34.guardrailCost);

    // LH mirror 3-4: awkward (3=B3=59 white, 4=G#3=56 black) vs natural (3=Bb3=58 black, 4=A3=57 white)
    // and vs wider raw span natural (3=Bb3=58 black, 4=G3=55 white)
    const lhAwk34 = computePairUlnarSpanGuardrail(59, 3, 56, 4, "LH", 1.0, ulnar);
    const lhNat34 = computePairUlnarSpanGuardrail(58, 3, 57, 4, "LH", 1.0, ulnar);
    const lhNatWide34 = computePairUlnarSpanGuardrail(58, 3, 55, 4, "LH", 1.0, ulnar);
    expect(lhAwk34.guardrailCost).toBeGreaterThan(lhNat34.guardrailCost);
    expect(lhAwk34.effDist).toBeGreaterThan(lhNatWide34.effDist);
    expect(lhAwk34.guardrailCost).toBeGreaterThan(lhNatWide34.guardrailCost);

    // RH 4-5: awkward (4=G4=67 white, 5=Bb4=70 black) vs natural (4=G#4=68 black, 5=A4=69 white)
    const rhAwk45 = computePairUlnarSpanGuardrail(67, 4, 70, 5, "RH", 1.0, ulnar);
    const rhNat45 = computePairUlnarSpanGuardrail(68, 4, 69, 5, "RH", 1.0, ulnar);
    expect(rhAwk45.guardrailCost).toBeGreaterThan(rhNat45.guardrailCost);

    // Gentle adjacent white-key 3-4 step (E4=64 -> F4=65, dx=1.0 wk) stays in zero-guardrail zone
    const gentleWhite34 = computePairUlnarSpanGuardrail(64, 3, 65, 4, "RH", 1.0, ulnar);
    expect(gentleWhite34.guardrailCost).toBe(0);
    expect(gentleWhite34.ulnarStrainSeverity).toBe(0);
  });

  it("3. gates micro-lift discount by score slur coverage and local ulnar risk (slur-less Baroque stability)", () => {
    // Slur-less, pedal-less contiguous Baroque 1-2-3 melody (C4-D4-E4-D4-C4-D4-E4-D4)
    const pitches = [60, 62, 64, 62, 60, 62, 64, 62];
    const slices = pitches.map((m, i) =>
      makeSlice(`b${i}`, [
        makeNote(`bn${i}`, m, i * 0.25, 0.25, "RH", {
          measureIndex: 0,
          scoreCoord: { measureIndex: 0, beatNum: i, beatDen: 2 },
        }),
      ])
    );
    const ulnar = resolveHandUlnarProfile(BEGINNER_PROFILE, "RH")!;

    const slurLessCtx = buildScoreLegatoContext(slices, [], []);
    expect(slurLessCtx.hasReliableSlurMarkup).toBe(false);
    expect(slurLessCtx.slurCoverage).toBe(0);
    for (let k = 0; k < slices.length; k++) {
      expect(slurLessCtx.canMicroLiftAt[k]).toBe(false);
      // Even if a synthetic risk were passed, slur-less contiguous legato does not discount shiftCost
      expect(computeMicroLiftShiftMultiplier(k, slurLessCtx, 1.0, ulnar)).toBe(1.0);
    }

    // Reliable slur markup: slurs cover beats 0..3 and 4..7 -> boundary at slice 4 allows micro-lift ONLY when risk > 0
    const slurs: SlurSpan[] = [
      {
        hand: "RH",
        voice: "1",
        startCoord: { measureIndex: 0, beatNum: 0, beatDen: 2 },
        endCoord: { measureIndex: 0, beatNum: 3, beatDen: 2 },
        crossesBarline: false,
      },
      {
        hand: "RH",
        voice: "1",
        startCoord: { measureIndex: 0, beatNum: 4, beatDen: 2 },
        endCoord: { measureIndex: 0, beatNum: 7, beatDen: 2 },
        crossesBarline: false,
      },
    ];
    const slurredCtx = buildScoreLegatoContext(slices, slurs, []);
    expect(slurredCtx.hasReliableSlurMarkup).toBe(true);
    expect(slurredCtx.canMicroLiftAt[2]).toBe(false); // inside first slur
    expect(slurredCtx.canMicroLiftAt[4]).toBe(true);  // across slur boundary
    expect(computeMicroLiftShiftMultiplier(2, slurredCtx, 0.9, ulnar)).toBe(1.0);
    expect(computeMicroLiftShiftMultiplier(4, slurredCtx, 0.0, ulnar)).toBe(1.0); // zero risk -> no discount
    expect(computeMicroLiftShiftMultiplier(4, slurredCtx, 0.9, ulnar)).toBeLessThan(1.0);

    // Pedal sustain allows micro-lift at risky slices even on slur-less score
    const pedals: PedalInterval[] = [{ startTick: 0, endTick: 4000, freshPress: true }];
    const pedalCtx = buildScoreLegatoContext(slices, [], pedals);
    expect(pedalCtx.canMicroLiftAt[3]).toBe(true);
    expect(computeMicroLiftShiftMultiplier(3, pedalCtx, 0.8, ulnar)).toBeLessThan(1.0);
    expect(computeMicroLiftShiftMultiplier(3, pedalCtx, 0.0, ulnar)).toBe(1.0);
  });

  it("4. avoids false unreachable / scoreRepair triggers on playable 4-note chords while preserving pure-octave hard ceiling and 3-5 series attenuation", () => {
    const beginnerUlnar = resolveHandUlnarProfile(BEGINNER_PROFILE, "RH")!;

    // Three-tier span checks: L-hand hard ceiling stays capped at pure octave (7.0 for 1-5, 6.5 for 2-5)
    const span15L = getEffectivePairSpans(1, 5, getSpanScale({ ...BEGINNER_PROFILE, preset: "L" }), beginnerUlnar);
    const span25L = getEffectivePairSpans(2, 5, getSpanScale({ ...BEGINNER_PROFILE, preset: "L" }), beginnerUlnar);
    expect(span15L.hardMaxSpan).toBe(7.0);
    expect(span25L.hardMaxSpan).toBe(6.5);
    expect(span15L.pairStiffness).toBe(0);

    // 3-5 series stiffness preserves <= 3.20 wk comfort/replacement corridor while tightening > 3.5 wk stretches
    const span35M = getEffectivePairSpans(3, 5, 1.0, beginnerUlnar);
    expect(span35M.guardMaxSpan).toBeGreaterThanOrEqual(3.2);
    expect(span35M.guardMaxSpan).toBeLessThan(getMaxSpan(3, 5, 1.0));
    expect(span35M.hardMaxSpan).toBe(getMaxSpan(3, 5, 1.0));

    // RH 4-note chord C4(60) - E4(64) - A4(69) - C5(72) with [1, 2, 4, 5] (4-5 is minor 3rd = 2.0 wk)
    const chordSlice = makeSlice("c0", [
      makeNote("c0_0", 60, 0.0, 0.5),
      makeNote("c0_1", 64, 0.0, 0.5),
      makeNote("c0_2", 69, 0.0, 0.5),
      makeNote("c0_3", 72, 0.0, 0.5),
    ]);
    const pair45 = computePairUlnarSpanGuardrail(69, 4, 72, 5, "RH", 1.0, beginnerUlnar);
    expect(pair45.hardUnreachable).toBe(false);
    expect(pair45.guardrailCost).toBeGreaterThan(0);

    const vert1245 = computeVerticalCost(chordSlice, [1, 2, 4, 5], new Map(), BEGINNER_PROFILE);
    expect(vert1245.hasUnreachableSpan).toBe(false);
    expect(vert1245.guardrailCost).toBeGreaterThan(0);

    const solved = solveFingering([chordSlice], BEGINNER_PROFILE);
    expect(solved.transitionCues.some((c) => c.type === "unreachable-span")).toBe(false);
    expect(solved.repairSuggestions ?? []).toHaveLength(0);
  });

  it("5. tracks 4-bit voice-aligned oscillations, routes unheld monophonic 3-4-3 trills through sparse 2nd-order DP, and resists pro ergonomic=0.4 override", () => {
    const ulnar = resolveHandUlnarProfile(BEGINNER_PROFILE, "RH")!;

    // (a) Continuous boundary check on 1st-order alternation cost (no step jump at dtThr)
    const dtThr = 0.35;
    expect(computeFastUlnarAlternationCost(3, 4, dtThr, ulnar)).toBe(0);
    expect(computeFastUlnarAlternationCost(3, 4, dtThr - 1e-4, ulnar)).toBeLessThan(0.01);
    expect(computeFastUlnarAlternationCost(3, 4, 0.14, ulnar)).toBeGreaterThan(1.0);
    // Custom MIDI-calibrated measuredAltHz34 dynamically adjusts dtThr
    const fastUserUlnar: HandUlnarProfile = {
      flex34: 0.4,
      flex45: 0.5,
      measuredAltHz34: 6.0, // dtThr = 1.15 / 6 = 0.1917 s
      source: "midi-calibrated",
    };
    expect(computeFastUlnarAlternationCost(3, 4, 0.25, fastUserUlnar)).toBe(0);
    expect(computeFastUlnarAlternationCost(3, 4, 0.15, fastUserUlnar)).toBeGreaterThan(0);

    // (b) Parallel double-3rd oscillation: (1,3) <-> (2,4) <-> (1,3) and (2,4) <-> (3,5) <-> (2,4)
    const pA = [makeNote("pa0", 60, 0.0, 0.18), makeNote("pa1", 64, 0.0, 0.18)];
    const pB = [makeNote("pb0", 62, 0.18, 0.18), makeNote("pb1", 65, 0.18, 0.18)];
    const pC = [makeNote("pc0", 60, 0.36, 0.18), makeNote("pc1", 64, 0.36, 0.18)];
    const m1 = extractVoiceAlignedUlnarMask(pA, [1, 3], pB, [2, 4], 0.18);
    const m2 = extractVoiceAlignedUlnarMask(pB, [2, 4], pC, [1, 3], 0.18);
    expect(m1).toBe(MASK_3_TO_4);
    expect(m2).toBe(MASK_4_TO_3);
    expect(reverseUlnarMask(m2)).toBe(MASK_3_TO_4);
    expect(computeTrigramUlnarOscillationCost(m1, m2, 0.36, ulnar)).toBeGreaterThan(0);

    const m3 = extractVoiceAlignedUlnarMask(pA, [2, 4], pB, [3, 5], 0.18);
    const m4 = extractVoiceAlignedUlnarMask(pB, [3, 5], pC, [2, 4], 0.18);
    expect(m3).toBe(MASK_4_TO_5);
    expect(m4).toBe(MASK_5_TO_4);
    expect(computeTrigramUlnarOscillationCost(m3, m4, 0.36, ulnar)).toBeGreaterThan(0);

    // (c) Polyphonic held high pinky (5 on C5=72) + moving inner voice (1-2-3 on C4-D4-E4): zero false 4<->5 mask
    const polyPrev = [makeNote("hp5", 72, 0.0, 1.0), makeNote("in0", 60, 0.0, 0.2)];
    const polyCurr = [makeNote("in1", 62, 0.2, 0.2)];
    const heldSet = new Set(["hp5"]);
    expect(extractVoiceAlignedUlnarMask(polyPrev, [1, 5], polyCurr, [2], 0.2, heldSet)).toBe(0);
    // Even if inner voice used finger 4 near C5 while hp5 is still held, currHeldUids blocks false 5->4 pairing
    const nearCurr = [makeNote("inNear", 71, 0.2, 0.2)];
    expect(extractVoiceAlignedUlnarMask(polyPrev, [1, 5], nearCurr, [4], 0.2, heldSet)).toBe(0);

    // (d) Unheld monophonic rapid trill E4-F4-G4-A4-G4-A4-G4-A4 with a pro structured prior
    // strongly pushing 1-2-3-4-3-4-3-4 (ergonomic = 0.4). Beginner guardrail MUST override it!
    const trillMidis = [64, 65, 67, 69, 67, 69, 67, 69];
    const trillSlices = trillMidis.map((m, i) =>
      makeSlice(`tr${i}`, [makeNote(`trn${i}`, m, i * 0.14, 0.14)])
    );
    const risks = precomputeUlnarLookaheadRisk(trillSlices, "RH");
    expect(risks[2]).toBeGreaterThan(0.5); // risk propagates ahead of the G4-A4-G4 trill

    const proTarget: Finger[] = [1, 2, 3, 4, 3, 4, 3, 4];
    const unaryLogitsByUid: Record<string, Float32Array> = {};
    const noteLogProbsByUid: Record<string, Float32Array> = {};
    trillSlices.forEach((sl, idx) => {
      const uid = sl.notes[0].noteUid;
      const logits = new Float32Array([-2, -2, -2, -2, -2]);
      logits[proTarget[idx] - 1] = 2.6;
      unaryLogitsByUid[uid] = logits;
      noteLogProbsByUid[uid] = new Float32Array([-3, -3, -3, -3, -3]);
      noteLogProbsByUid[uid][proTarget[idx] - 1] = -0.05;
    });
    const proPrior: PriorTable = {
      noteLogProbsByUid,
      unaryLogitsByUid,
      lambda: 1.0,
      perNoteCap: 6.0,
      structuredWeights: {
        unary: 1.0,
        transition: 0.0,
        intraChord: 0.0,
        chordTuple: 0.0,
        ergonomic: 0.4,
      },
    };

    const stdRes = solveFingering(trillSlices, DEFAULT_HAND_SPAN_PROFILE, { prior: proPrior });
    const begRes = solveFingering(trillSlices, BEGINNER_PROFILE, { prior: proPrior });

    const stdSeq = trillSlices.map((s) => stdRes.fingerByNoteUid[s.notes[0].noteUid]);
    const begSeq = trillSlices.map((s) => begRes.fingerByNoteUid[s.notes[0].noteUid]);
    const count34Osc = (seq: Finger[]) => {
      let n = 0;
      for (let i = 2; i < seq.length; i++) {
        if (
          (seq[i - 2] === 3 && seq[i - 1] === 4 && seq[i] === 3) ||
          (seq[i - 2] === 4 && seq[i - 1] === 3 && seq[i] === 4)
        ) {
          n++;
        }
      }
      return n;
    };

    expect(count34Osc(stdSeq)).toBeGreaterThanOrEqual(3);
    expect(count34Osc(begSeq)).toBe(0);
  });

  it("6. preserves strict A* admissibility with 2nd-order ulnar oscillation costs and penalizes held 3-4 tendon coupling", () => {
    const ulnar = resolveHandUlnarProfile(BEGINNER_PROFILE, "RH")!;

    // Held finger 3 on E4(64) while striking finger 4 on G4(67) -> strong held extensor coupling cost
    const heldCoupling = computeHeldUlnarCouplingCost(64, 3, 67, 4, 0.2, "RH", 1.0, ulnar);
    expect(heldCoupling.guardrailCost).toBeGreaterThan(5.0);
    expect(computeHeldUlnarCouplingCost(64, 3, 67, 4, 0.2, "RH", 1.0, undefined).guardrailCost).toBe(0);

    // Small held-note polyphonic segment (5 slices): bass C4 held throughout slices 1..4 while
    // upper voice plays rapid G4-A4-G4-A4. Compare A* exact solve against brute-force enumeration.
    const bassNote = makeNote("h_bass", 60, 0.0, 1.0);
    const heldRef = [{ noteUid: "h_bass", midi: 60, endTick: bassNote.durationTick, onsetTick: 0 }];
    const slices: OnsetSlice[] = [
      makeSlice("a0", [bassNote, makeNote("u0", 67, 0.0, 0.15)]),
      makeSlice("a1", [makeNote("u1", 69, 0.15, 0.15)], heldRef),
      makeSlice("a2", [makeNote("u2", 67, 0.30, 0.15)], heldRef),
      makeSlice("a3", [makeNote("u3", 69, 0.45, 0.15)], heldRef),
      makeSlice("a4", [makeNote("u4", 67, 0.60, 0.15)], heldRef),
    ];

    const solved = solveFingering(slices, BEGINNER_PROFILE);
    const astarPath = slices.map((s) => s.notes.map((n) => solved.fingerByNoteUid[n.noteUid]));

    // Brute-force enumerate all valid non-releasing paths (bass held on its finger throughout)
    const cands = slices.map((s) => generateSliceCandidates(s, false).candidates);
    const evalPathCost = (path: Finger[][]): number => {
      const bassFinger = path[0][0];
      const heldMap = new Map<Finger, number>([[bassFinger, 60]]);
      const v0 = computeVerticalCost(slices[0], path[0], new Map(), BEGINNER_PROFILE);
      if (v0.hasUnreachableSpan) return Infinity;
      let total = v0.cost + v0.guardrailCost;
      let prevMask = 0;

      for (let t = 1; t < slices.length; t++) {
        if (path[t].includes(bassFinger)) return Infinity;
        const vt = computeVerticalCost(slices[t], path[t], heldMap, BEGINNER_PROFILE);
        if (vt.hasUnreachableSpan) return Infinity;
        const ht = computeHorizontalCost(
          slices[t - 1],
          path[t - 1],
          slices[t],
          path[t],
          BEGINNER_PROFILE,
          false
        );
        const dt = Math.max(0.05, slices[t].onsetSec - slices[t - 1].onsetSec);
        const stepMask = extractVoiceAlignedUlnarMask(
          slices[t - 1].notes,
          path[t - 1],
          slices[t].notes,
          path[t],
          dt,
          new Set(["h_bass"])
        );
        const osc =
          t >= 2
            ? computeTrigramUlnarOscillationCost(
                prevMask,
                stepMask,
                Math.max(0.05, slices[t].onsetSec - slices[t - 2].onsetSec),
                ulnar
              )
            : 0;
        total += vt.cost + vt.guardrailCost + ht.cost + ht.guardrailCost + osc;
        prevMask = stepMask;
      }
      return total;
    };

    let bruteBest = Infinity;
    const cur: Finger[][] = new Array(slices.length);
    const dfs = (t: number) => {
      if (t === slices.length) {
        const c = evalPathCost(cur);
        if (c < bruteBest) bruteBest = c;
        return;
      }
      for (const cand of cands[t]) {
        cur[t] = cand;
        dfs(t + 1);
      }
    };
    dfs(0);

    const astarExactCost = evalPathCost(astarPath);
    expect(Number.isFinite(astarExactCost)).toBe(true);
    expect(astarExactCost).toBeCloseTo(bruteBest, 5);
    // And verify the beginner solution avoids rapid 3-4-3-4 oscillation on the upper voice
    const upperSeq = astarPath.map((p, idx) => (idx === 0 ? p[1] : p[0]));
    const has34Osc = upperSeq.some(
      (_, i) =>
        i >= 2 &&
        ((upperSeq[i - 2] === 3 && upperSeq[i - 1] === 4 && upperSeq[i] === 3) ||
          (upperSeq[i - 2] === 4 && upperSeq[i - 1] === 3 && upperSeq[i] === 4))
    );
    expect(has34Osc).toBe(false);
  });
});
