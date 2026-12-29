// @vitest-environment jsdom
import { act, createElement } from "react";
import { createRoot } from "react-dom/client";
import { describe, expect, it, vi } from "vitest";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
import { NoteAnchorPopover } from "../src/components/NoteAnchorPopover";
import { PracticeSettingsModal } from "../src/components/PracticeSettingsModal";
import { UlnarCalibrationModal } from "../src/components/UlnarCalibrationModal";
import {
  DEFAULT_HAND_SPAN_PROFILE,
  type Finger,
  type Hand,
  type HandSpanProfile,
  type NoteEvent,
  type OnsetSlice,
  type PriorTable,
} from "../src/domain/types";
import { ThreeHandOverlay } from "../src/handSim/ThreeHandOverlayCanvas";
import {
  HAND_SIM_KEY_COUNT,
  HAND_SIM_PROTOCOL_VERSION,
  computeKeyContactsHash,
  createHandSimRequest,
  parseHandSimRequest,
  parseHandSimResponse,
  serializeHandSimRequest,
  type HandSimFrame,
  type HandSimHandState,
  type KeyContactInput,
} from "../src/handSim/protocol";
import { interpolateHandSimFrames } from "../src/handSim/streamingClient";
import {
  createPracticeBackup,
  importPracticeBackup,
} from "../src/persistence/backupMerge";
import { createInMemoryStorage } from "../src/persistence/inMemoryStorage";
import {
  createUlnarTelemetryState,
  proposeNonDestructiveFlexUpgrade,
  proposeUlnarTighteningSuggestion,
  recordUlnarPracticeObservation,
} from "../src/practice/ulnarTelemetry";
import { analyzeScoreRepairSuggestions } from "../src/solver/scoreRepair";
import { solveFingering } from "../src/solver/solveFingering";
import {
  buildCalibratedHandUlnarProfile,
  computeCalibratedFlex,
  evaluateAlternationBurst,
  evaluateAnchoredSpanAttempt,
} from "../src/solver/ulnarCalibration";
import { compareStandardVsGuarded } from "../src/solver/ulnarCompare";

function makeNote(
  uid: string,
  midi: number,
  onsetSec: number,
  durationSec: number,
  hand: Hand = "RH",
  measureIndex = 0
): NoteEvent {
  return {
    noteUid: uid,
    measureIndex,
    onsetTick: Math.round(onsetSec * 960),
    durationTick: Math.round(durationSec * 960),
    onsetSec,
    durationSec,
    midi,
    hand,
    voice: "1",
    staff: hand === "RH" ? 1 : 2,
    isGrace: false,
    isTieStop: false,
    isTieStart: false,
  };
}

function makeSlice(
  sliceId: string,
  notes: NoteEvent[],
  heldNotes: OnsetSlice["heldNotes"] = []
): OnsetSlice {
  const sorted = [...notes].sort((a, b) => a.midi - b.midi);
  return {
    sliceId,
    hand: sorted[0].hand,
    measureIndex: sorted[0].measureIndex,
    onsetTick: sorted[0].onsetTick,
    onsetSec: sorted[0].onsetSec,
    isGrace: false,
    phraseId: 0,
    notes: sorted,
    heldNotes,
  };
}

function makeDummyHandState(): HandSimHandState {
  const zeroVec: [number, number, number] = [0, 0, 0];
  return {
    jointAngles: new Array(28).fill(0),
    tipPositionsMm: [zeroVec, zeroVec, zeroVec, zeroVec, zeroVec],
    wristMm: [500, 220, 45],
    hidden: false,
    timingDeviation: false,
    unorderedArpeggio: false,
    reasons: [],
    maxOverlapMm: 0,
  };
}

describe("Phase 1B: calibration, telemetry, scoreRepair, comparison, 3D strain & UI", () => {
  it("enforces two-finger anchored MIDI calibration for both RH and mirrored LH", () => {
    // RH 3-4: must hold C4(60) + E4(64) and probe right
    const rhValid = evaluateAnchoredSpanAttempt("RH", "3-4", new Set([60, 64, 67]), 67);
    expect(rhValid.valid).toBe(true);
    expect(rhValid.whiteKeySpan).toBeCloseTo(2.0, 2);
    expect(rhValid.isBlackProbe).toBe(false);

    // Thumb lifted -> anti-wrist-twist rejection
    const rhThumbLifted = evaluateAnchoredSpanAttempt("RH", "3-4", new Set([64, 67]), 67);
    expect(rhThumbLifted.valid).toBe(false);
    expect(rhThumbLifted.reason).toContain("防止手腕侧拧借力");

    // LH mirror 3-4: must hold C4(60) + A3(57) and probe LEFT (< 57)
    const lhValid = evaluateAnchoredSpanAttempt("LH", "3-4", new Set([60, 57, 53]), 53);
    expect(lhValid.valid).toBe(true);
    expect(lhValid.whiteKeySpan).toBeCloseTo(2.0, 2);

    const lhWrongDir = evaluateAnchoredSpanAttempt("LH", "3-4", new Set([60, 57, 59]), 59);
    expect(lhWrongDir.valid).toBe(false);
    expect(lhWrongDir.reason).toContain("左侧");

    // RH & LH 4-5 anchors
    expect(evaluateAnchoredSpanAttempt("RH", "4-5", new Set([60, 65, 69]), 69).valid).toBe(true);
    expect(evaluateAnchoredSpanAttempt("LH", "4-5", new Set([60, 55, 52]), 52).valid).toBe(true);

    // Calibrated flex formula & alternation burst summary
    expect(computeCalibratedFlex("3-4", 1.5, 1.4)).toBeLessThan(0.35);
    expect(computeCalibratedFlex("3-4", 2.35, 2.15)).toBeGreaterThanOrEqual(0.95);

    const burst = evaluateAlternationBurst(
      [
        { midi: 64, timeMs: 0 },
        { midi: 65, timeMs: 250 },
        { midi: 64, timeMs: 500 },
        { midi: 65, timeMs: 750 },
        { midi: 66, timeMs: 800 }, // adjacent misstrike
        { midi: 64, timeMs: 1000 },
      ],
      64,
      65
    );
    expect(burst.validAlternations).toBe(4);
    expect(burst.adjacentMisstrikes).toBe(1);
    expect(burst.measuredAltHz).toBeCloseTo(4.0, 1);

    const prof = buildCalibratedHandUlnarProfile({
      whiteSpan34: 1.7,
      blackSpan34: 1.5,
      altHz34: 4.0,
      whiteSpan45: 1.9,
    });
    expect(prof.source).toBe("midi-calibrated");
    expect(prof.measuredAltHz34).toBe(4.0);
    expect(prof.flex34).toBeGreaterThan(0);
    expect(prof.flex34).toBeLessThan(0.6);
  });

  it("captures ulnar practice fingerprints and prevents survivorship-bias upgrades", () => {
    const beginner: HandSpanProfile = { ...DEFAULT_HAND_SPAN_PROFILE, ulnarPreset: "beginner" };
    let state = createUlnarTelemetryState();

    // Gentle slow adjacent white-key 3-4 step (E4 -> F4, dt=0.8s): NOT a challenging pass
    const gentlePrev = makeSlice("g0", [makeNote("gn0", 64, 0.0, 0.8)]);
    const gentleCurr = makeSlice("g1", [makeNote("gn1", 65, 0.8, 0.8)]);
    for (let i = 0; i < 25; i++) {
      state = recordUlnarPracticeObservation(state, {
        slice: gentleCurr,
        prevSlice: gentlePrev,
        fingerByNoteUid: { gn0: 3, gn1: 4 },
        profile: beginner,
      });
    }
    expect(state.challengingCleanPasses.RH.p34).toBe(0);
    expect(proposeNonDestructiveFlexUpgrade(0.2, state.challengingCleanPasses.RH.p34, 0).shouldPrompt).toBe(false);

    // Repeated adjacent misstrikes in measure 2 trigger a confirmable tightening suggestion
    const troubleSlice = makeSlice("t0", [makeNote("tn0", 65, 0.0, 0.2, "RH", 2)]);
    for (let i = 0; i < 3; i++) {
      state = recordUlnarPracticeObservation(state, {
        slice: troubleSlice,
        fingerByNoteUid: { tn0: 4 },
        profile: beginner,
        extraMidisWithin80ms: [64], // finger 3 dragged adjacent key
      });
    }
    const tighten = proposeUlnarTighteningSuggestion(state);
    expect(tighten).not.toBeNull();
    expect(tighten?.startMeasure).toBe(2);
    expect(tighten?.primaryReason).toBe("adjacent-misstrike");

    // 18+ clean challenging passes unlock micro-step upgrade (+0.08 max, NOT +0.25)
    const fastPrev = makeSlice("f0", [makeNote("fn0", 65, 0.0, 0.25)]);
    const fastCurr = makeSlice("f1", [makeNote("fn1", 68, 0.25, 0.25)]);
    for (let i = 0; i < 18; i++) {
      state = recordUlnarPracticeObservation(state, {
        slice: fastCurr,
        prevSlice: fastPrev,
        fingerByNoteUid: { fn0: 3, fn1: 4 },
        profile: beginner,
      });
    }
    expect(state.challengingCleanPasses.RH.p34).toBe(18);
    const upgrade = proposeNonDestructiveFlexUpgrade(0.2, state.challengingCleanPasses.RH.p34, 0.0);
    expect(upgrade.shouldPrompt).toBe(true);
    expect(upgrade.suggestedFlex).toBe(0.28);
    expect(upgrade.recommendQuickRecalibration).toBe(true);
  });

  it("triggers scoreRepair ulnar-coupling-strain ONLY when every feasible fingering exceeds extreme strain", () => {
    const beginner: HandSpanProfile = { ...DEFAULT_HAND_SPAN_PROFILE, ulnarPreset: "beginner" };

    // Playable 4-note chord C4-E4-A4-C5: must NOT falsely trigger repair
    const playableChord = makeSlice("ok", [
      makeNote("ok0", 60, 0, 0.5),
      makeNote("ok1", 64, 0, 0.5),
      makeNote("ok2", 69, 0, 0.5),
      makeNote("ok3", 72, 0, 0.5),
    ]);
    const okSolved = solveFingering([playableChord], beginner);
    expect(okSolved.repairSuggestions ?? []).toHaveLength(0);

    // Extreme unavoidable 5-note beginner chord C4-D4-F4-G#4-B4:
    // Playable for standard M hand (3=F4 -> 4=G#4 is 1.50 wk <= 2.40 hardMaxSpan),
    // but forces 3(white) -> 4(black) awkward directional shear >= 0.85 severity for beginners.
    // Paired with an idle LH slice so hand-redistribution is also offered!
    const extremeRh = makeSlice("ex", [
      makeNote("ex0", 60, 0, 0.5, "RH"),
      makeNote("ex1", 62, 0, 0.5, "RH"),
      makeNote("ex2", 65, 0, 0.5, "RH"),
      makeNote("ex3", 68, 0, 0.5, "RH"),
      makeNote("ex4", 71, 0, 0.5, "RH"),
    ]);
    const idleLh = makeSlice("lh0", [makeNote("lhn0", 48, 1.0, 0.5, "LH")]);
    const exSolved = solveFingering([extremeRh, idleLh], beginner);
    const ulnarRepairs = (exSolved.repairSuggestions ?? []).filter(
      (s) => s.issueKind === "ulnar-coupling-strain"
    );
    expect(ulnarRepairs).toHaveLength(1);
    expect(ulnarRepairs[0].options.map((o) => o.strategy)).toContain("hand-redistribution");
    expect(ulnarRepairs[0].options.map((o) => o.strategy)).toContain("arpeggiate");

    // Same chord under standard profile -> zero ulnar repair suggestions
    const stdRepairs = analyzeScoreRepairSuggestions([extremeRh, idleLh], DEFAULT_HAND_SPAN_PROFILE, exSolved.fingerByNoteUid);
    expect(stdRepairs.some((s) => s.issueKind === "ulnar-coupling-strain")).toBe(false);
  });

  it("produces per-note adaptation explanations when comparing standard vs guarded solutions", () => {
    const beginner: HandSpanProfile = { ...DEFAULT_HAND_SPAN_PROFILE, ulnarPreset: "beginner" };
    const trillMidis = [64, 65, 67, 69, 67, 69, 67, 69];
    const slices = trillMidis.map((m, i) =>
      makeSlice(`tr${i}`, [makeNote(`trn${i}`, m, i * 0.14, 0.14)])
    );
    const proTarget: Finger[] = [1, 2, 3, 4, 3, 4, 3, 4];
    const unaryLogitsByUid: Record<string, Float32Array> = {};
    const noteLogProbsByUid: Record<string, Float32Array> = {};
    slices.forEach((sl, idx) => {
      const uid = sl.notes[0].noteUid;
      const logits = new Float32Array([-2, -2, -2, -2, -2]);
      logits[proTarget[idx] - 1] = 2.6;
      unaryLogitsByUid[uid] = logits;
      noteLogProbsByUid[uid] = new Float32Array([-3, -3, -3, -3, -3]);
      noteLogProbsByUid[uid][proTarget[idx] - 1] = -0.05;
    });
    const prior: PriorTable = {
      noteLogProbsByUid,
      unaryLogitsByUid,
      lambda: 1.0,
      perNoteCap: 6.0,
      structuredWeights: { unary: 1.0, transition: 0, intraChord: 0, chordTuple: 0, ergonomic: 0.4 },
    };

    const guarded = solveFingering(slices, beginner, { prior });
    const cmp = compareStandardVsGuarded(slices, guarded, beginner, { prior });
    expect(cmp.changedNoteCount).toBeGreaterThan(0);
    expect(cmp.adaptedCues.length).toBeGreaterThan(0);
    expect(cmp.adaptedCues[0].type).toBe("ulnar-guard-adapted");
    const firstAdapted = Object.values(cmp.adaptedByNoteUid)[0];
    expect(firstAdapted.standardFinger).not.toBe(firstAdapted.guardedFinger);
    expect(firstAdapted.reason.length).toBeGreaterThan(4);
  });

  it("persists and validates custom HandUlnarProfile cleanly in backup payloads", async () => {
    const srcStorage = createInMemoryStorage();
    await srcStorage.commit({
      workspacePrefs: [
        {
          scopeKey: "default",
          updatedAtMs: 1_700_000_000_000,
          handSpanProfile: {
            preset: "M",
            avoidThumbOnBlack: true,
            preferStablePosition: false,
            ulnarPreset: "custom",
            ulnarByHand: {
              LH: {
                flex34: 0.25,
                flex45: 0.35,
                measuredAltHz34: 3.6,
                source: "midi-calibrated",
                calibratedAt: 1_700_000_000_000,
              },
              RH: {
                flex34: 0.4,
                flex45: 0.5,
                measuredAltHz34: 4.5,
                source: "midi-calibrated",
                calibratedAt: 1_700_000_000_000,
              },
            },
          },
        },
      ],
    });
    const backup = await createPracticeBackup(srcStorage);
    const dstStorage = createInMemoryStorage();
    await importPracticeBackup(dstStorage, backup.fullJson);
    const restored = await dstStorage.get("workspacePrefs", "default");
    expect(restored?.handSpanProfile?.ulnarPreset).toBe("custom");
    expect(restored?.handSpanProfile?.ulnarByHand?.LH.flex34).toBe(0.25);
    expect(restored?.handSpanProfile?.ulnarByHand?.RH.measuredAltHz34).toBe(4.5);

    // Cross-device merge: local has newer LH calibration, imported has newer RH calibration
    const localMerge = createInMemoryStorage();
    await localMerge.commit({
      workspacePrefs: [
        {
          scopeKey: "default",
          updatedAtMs: 1_700_000_010_000,
          handSpanProfile: {
            preset: "M",
            avoidThumbOnBlack: true,
            preferStablePosition: false,
            ulnarPreset: "custom",
            ulnarByHand: {
              LH: { flex34: 0.42, flex45: 0.52, source: "midi-calibrated", calibratedAt: 1_700_000_020_000 },
              RH: { flex34: 0.2, flex45: 0.3, source: "midi-calibrated", calibratedAt: 1_700_000_001_000 },
            },
          },
        },
      ],
    });
    const remoteMerge = createInMemoryStorage();
    await remoteMerge.commit({
      workspacePrefs: [
        {
          scopeKey: "default",
          updatedAtMs: 1_700_000_005_000,
          handSpanProfile: {
            preset: "M",
            avoidThumbOnBlack: true,
            preferStablePosition: false,
            ulnarPreset: "custom",
            ulnarByHand: {
              LH: { flex34: 0.15, flex45: 0.25, source: "midi-calibrated", calibratedAt: 1_700_000_002_000 },
              RH: { flex34: 0.65, flex45: 0.72, source: "midi-calibrated", calibratedAt: 1_700_000_030_000 },
            },
          },
        },
      ],
    });
    const remoteBackup = await createPracticeBackup(remoteMerge);
    await importPracticeBackup(localMerge, remoteBackup.fullJson);
    const mergedPrefs = await localMerge.get("workspacePrefs", "default");
    expect(mergedPrefs?.handSpanProfile?.ulnarPreset).toBe("custom");
    expect(mergedPrefs?.handSpanProfile?.ulnarByHand?.LH.flex34).toBe(0.42);
    expect(mergedPrefs?.handSpanProfile?.ulnarByHand?.RH.flex34).toBe(0.65);
  });

  it("round-trips 3D handSim ulnarProfile & ulnarStrain and preserves standard hash invariance", () => {
    const contacts: KeyContactInput[] = [
      { hand: "RH", finger: 3, midi: 65, startSec: 0, endSec: 0.4 },
      { hand: "RH", finger: 4, midi: 68, startSec: 0, endSec: 0.4 },
    ];
    const baseHash = computeKeyContactsHash(contacts);
    const stdHash = computeKeyContactsHash(contacts, {
      LH: { flex34: 1.0, flex45: 1.0 },
      RH: { flex34: 1.0, flex45: 1.0 },
    });
    const begHash = computeKeyContactsHash(contacts, {
      LH: { flex34: 0.2, flex45: 0.3 },
      RH: { flex34: 0.2, flex45: 0.3 },
    });
    expect(stdHash).toBe(baseHash);
    expect(begHash).not.toBe(baseHash);

    const req = createHandSimRequest(contacts, {
      ulnarProfile: { LH: { flex34: 0.2, flex45: 0.3 }, RH: { flex34: 0.2, flex45: 0.3 } },
    });
    const parsedReq = parseHandSimRequest(serializeHandSimRequest(req));
    expect(parsedReq.ulnarProfile?.RH.flex34).toBe(0.2);

    const frameA: HandSimFrame = {
      timeSec: 0,
      hands: { LH: makeDummyHandState(), RH: makeDummyHandState() },
      keyDepthsMm: new Array(HAND_SIM_KEY_COUNT).fill(0),
      ulnarStrain: { LH: [0, 0], RH: [0.4, 0.2] },
    };
    const frameB: HandSimFrame = {
      timeSec: 0.2,
      hands: { LH: makeDummyHandState(), RH: makeDummyHandState() },
      keyDepthsMm: new Array(HAND_SIM_KEY_COUNT).fill(0),
      ulnarStrain: { LH: [0, 0], RH: [0.8, 0.6] },
    };
    const mid = interpolateHandSimFrames(frameA, frameB, 0.1);
    expect(mid.ulnarStrain?.RH[0]).toBeCloseTo(0.6, 5);
    expect(mid.ulnarStrain?.RH[1]).toBeCloseTo(0.4, 5);

    const parsedResp = parseHandSimResponse({
      protocolVersion: HAND_SIM_PROTOCOL_VERSION,
      contactsHash: begHash,
      handModel: "M",
      sampleRateHz: 60,
      windowStartSec: 0,
      windowEndSec: 0.2,
      frames: [frameA, frameB],
      complete: true,
    });
    expect(parsedResp.frames[1].ulnarStrain?.RH).toEqual([0.8, 0.6]);

    // Verify ThreeHandOverlay exposes ulnar strain data attributes cleanly without WebGL
    const host = document.createElement("div");
    document.body.appendChild(host);
    const root = createRoot(host);
    const dummyPosture = {
      hand: "RH" as const,
      isResting: false,
      wristX: 500,
      wristY: 160,
      wristAngleDeg: 0,
      abductRatio: 0.2,
      fingers: {},
    } as never;
    act(() => {
      root.render(
        createElement(ThreeHandOverlay, {
          lhPosture: dummyPosture,
          rhPosture: dummyPosture,
          lhSim: frameB.hands.LH,
          rhSim: frameB.hands.RH,
          lhUlnarStrain: [0, 0],
          rhUlnarStrain: [0.82, 0.3],
          lhDimmed: false,
          rhDimmed: false,
          viewBoxTop: 0,
          viewBoxHeight: 244,
          simulationStatus: "ready",
        })
      );
    });
    const canvas = host.querySelector('[data-testid="three-hand-canvas"]');
    expect(canvas?.getAttribute("data-rh-ulnar-strain")).toBe("0.82,0.30");
    act(() => root.unmount());
    host.remove();
  });

  it("renders settings presets/sliders, native <dialog> calibration modal, and popover adaptation explanations", () => {
    const host = document.createElement("div");
    document.body.appendChild(host);
    const root = createRoot(host);

    // 1. PracticeSettingsModal ulnar preset & calibration launch
    const onChangeProfile = vi.fn();
    const onOpenCalib = vi.fn();
    act(() => {
      root.render(
        createElement(PracticeSettingsModal, {
          open: true,
          midiState: { status: "connected", devices: [], selectedDeviceId: null, errorMessage: null },
          midiLocalSound: false,
          speedMultiplier: 1.0,
          baseBpm: 120,
          countInEnabled: false,
          loopGapEnabled: false,
          metronomeVolume: 0.5,
          skipGraceNotes: true,
          handSpanProfile: DEFAULT_HAND_SPAN_PROFILE,
          onSelectDevice: vi.fn(),
          onToggleLocalSound: vi.fn(),
          onChangePianoTimbre: vi.fn(),
          onToggleCountIn: vi.fn(),
          onToggleLoopGap: vi.fn(),
          onChangeMetronomeVolume: vi.fn(),
          onToggleSkipGraceNotes: vi.fn(),
          onChangeHandSpanProfile: onChangeProfile,
          onOpenUlnarCalibration: onOpenCalib,
          onClose: vi.fn(),
        })
      );
    });

    const begBtn = host.querySelector('[data-testid="ulnar-preset-beginner"]') as HTMLButtonElement;
    expect(begBtn).not.toBeNull();
    act(() => begBtn.click());
    expect(onChangeProfile).toHaveBeenCalledWith(
      expect.objectContaining({
        ulnarPreset: "beginner",
        ulnarByHand: expect.objectContaining({
          RH: expect.objectContaining({ flex34: 0.2, flex45: 0.3 }),
        }),
      })
    );
    const openCalibBtn = host.querySelector('[data-testid="open-ulnar-calibration-btn"]') as HTMLButtonElement;
    act(() => openCalibBtn.click());
    expect(onOpenCalib).toHaveBeenCalledTimes(1);

    // 2. UlnarCalibrationModal uses native <dialog> without redundant role="dialog" / aria-modal
    const onApplyCalibration = vi.fn();
    act(() => {
      root.render(
        createElement(UlnarCalibrationModal, {
          open: true,
          pressedMidis: new Set<number>(),
          midiConnected: false,
          onApplyCalibration,
          onClose: vi.fn(),
        })
      );
    });
    const dialog = host.querySelector('[data-testid="ulnar-calibration-dialog"]') as HTMLDialogElement;
    expect(dialog.tagName).toBe("DIALOG");
    expect(dialog.getAttribute("role")).toBeNull();
    expect(dialog.getAttribute("aria-modal")).toBeNull();

    const probeG4 = host.querySelector('[data-testid="calib-probe-67"]') as HTMLButtonElement;
    act(() => probeG4.click());
    expect(host.querySelector('[data-testid="ulnar-calib-feedback"]')?.textContent).toContain("G4");

    const applyBtn = host.querySelector('[data-testid="ulnar-calib-apply-btn"]') as HTMLButtonElement;
    act(() => applyBtn.click());
    expect(onApplyCalibration).toHaveBeenCalledTimes(1);
    const applied = onApplyCalibration.mock.calls[0][0];
    expect(applied.RH.source).toBe("midi-calibrated");

    // 3. NoteAnchorPopover shows adaptation reason & allows adopting standard finger
    const onSetAnchor = vi.fn();
    const note = makeNote("n_ad", 68, 0.2, 0.2);
    act(() => {
      root.render(
        createElement(NoteAnchorPopover, {
          note,
          fingerByNoteUid: { n_ad: 3 },
          ignoreExistingFingerings: false,
          ulnarAdaptation: {
            noteUid: "n_ad",
            sliceId: "s0",
            measureIndex: 0,
            standardFinger: 4,
            guardedFinger: 3,
            reason: "避开 3–4/4–5 跨度或黑白键深度剪力拉伸",
          },
          onSetAnchor,
          onRemoveAnchor: vi.fn(),
          onClose: vi.fn(),
        })
      );
    });
    const badge = host.querySelector('[data-testid="popover-ulnar-adaptation"]');
    expect(badge?.textContent).toContain("护手避让");
    expect(badge?.textContent).toContain("4");
    const adoptBtn = host.querySelector('[data-testid="popover-adopt-standard-btn"]') as HTMLButtonElement;
    act(() => adoptBtn.click());
    expect(onSetAnchor).toHaveBeenCalledWith("n_ad", 4, "phrase");

    act(() => root.unmount());
    host.remove();
  });
});
