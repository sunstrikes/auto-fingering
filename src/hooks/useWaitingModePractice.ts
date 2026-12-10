import { useEffect, useMemo, useRef, useState } from "react";
import type { MetronomeBeatEvent, ScheduledMetronomeBeat } from "../audio/metronome";
import type { PianoAudioEngine } from "../audio/pianoAudio";
import {
  clampSpeedMultiplier,
  type PlaybackEngine,
  type PlaybackState,
  type SpeedMultiplier,
} from "../audio/playbackEngine";
import type { MeasureRiskSummary } from "../components/MarginRiskGutter";
import type { PopoverAnchorRect } from "../components/NoteAnchorPopover";
import type { AbPickStep } from "../components/ScoreViewer";
import {
  createDefaultAbLoopBounds,
  normalizeAbLoopBounds,
  type AbLoopBounds,
  type OnsetSlice,
  type PracticeMode,
  type PracticeStep,
  type ScoreDocument,
  type SolveResult,
  type WaitingModeState,
} from "../domain/types";
import type { createMidiSessionCapture } from "../midi/midiSessionCapture";
import type { SimulatedMidiHarness, SimulatedMidiStep } from "../midi/simulatedMidiHarness";
import {
  buildMeasureErrorSummaries,
  buildPracticeRepeatRecommendations,
  createPracticeAnalyticsState,
  evaluatePracticeProgression,
  recordPracticeStepCompleted,
  recordPracticeStepFault,
  resetCurrentPracticePass,
  type PracticeAnalyticsState,
  type PracticeRepeatRecommendation,
} from "../practice/practiceAnalytics";
import { useScreenWakeLock } from "../practice/useScreenWakeLock";
import {
  advanceWaitingHoldProgress,
  buildPracticeSteps,
  createWaitingModeState,
  doesNoteOnMatchPausedStep,
  findAbLoopStepRange,
  handleWaitingNoteOffWithResult,
  handleWaitingNoteOn,
  type WaitingStepAdvanceResult,
} from "../practice/waitingMode";
import { useGuidedSessionStore } from "../store/useGuidedSessionStore";
import { useStudioStore } from "../store/useStudioStore";

export interface UseWaitingModePracticeOptions {
  scoreDoc: ScoreDocument | null;
  solveResult: SolveResult | null;
  isSingleStaff: boolean;
  singleStaffHand: "RH" | "LH";
  onsetSlices: OnsetSlice[];
  noteEvents: ScoreDocument["noteEvents"];
  measureCount: number;
  measureRisks: MeasureRiskSummary[];
  selectedSliceId: string | null;
  selectedMeasureIndex: number | null;
  cursorMeasureIndex: number | undefined;
  playbackState: PlaybackState;
  updatePlaybackState: (state: PlaybackState) => void;
  playbackSpeed: SpeedMultiplier;
  setPlaybackSpeed: React.Dispatch<React.SetStateAction<SpeedMultiplier>>;
  metronomeEnabled: boolean;
  setMetronomeEnabled: React.Dispatch<React.SetStateAction<boolean>>;
  setActiveMetronomeBeat: React.Dispatch<React.SetStateAction<MetronomeBeatEvent | null>>;
  abLoop: AbLoopBounds;
  setAbLoop: React.Dispatch<React.SetStateAction<AbLoopBounds>>;
  setAbPickStep: React.Dispatch<React.SetStateAction<AbPickStep>>;
  setAbPickStartMeasure: React.Dispatch<React.SetStateAction<number | null>>;
  sustainPedalPressed: boolean;
  setMidiLocalSound: React.Dispatch<React.SetStateAction<boolean>>;
  audioEngineRef: React.RefObject<PianoAudioEngine | null>;
  playbackEngineRef: React.RefObject<PlaybackEngine | null>;
  midiCapture: ReturnType<typeof createMidiSessionCapture>;
  simulatedMidi: SimulatedMidiHarness | null;
  resetMidiCapture: () => void;
  scoreMetronomeBeats: ScheduledMetronomeBeat[];
  syncToPracticeStep: (step: PracticeStep | null, frameState: PlaybackState) => void;
  guidedControllerRef: React.RefObject<{
    studioMode: "free" | "guided";
    sessionPhase: string;
    handleStage0WrongNote: (midi: number) => void;
    handleStage0StepCompleted: (stepIdx: number) => void;
    activeChunkSteps: PracticeStep[];
  } | null>;
  waitingHandlersRef: React.MutableRefObject<{
    waitingModeEnabled: boolean;
    processWaitingNoteOn: (midi: number) => void;
    processWaitingNoteOff: (midi: number) => void;
  }>;
  setPopoverOpen: React.Dispatch<React.SetStateAction<boolean>>;
  setPopoverAnchorRect: React.Dispatch<React.SetStateAction<PopoverAnchorRect | null>>;
  requestAnimationFrame?: (cb: FrameRequestCallback) => number;
  cancelAnimationFrame?: (id: number) => void;
}

export function useWaitingModePractice({
  scoreDoc,
  solveResult,
  isSingleStaff,
  singleStaffHand,
  onsetSlices,
  noteEvents,
  measureCount,
  measureRisks,
  selectedSliceId,
  selectedMeasureIndex,
  cursorMeasureIndex,
  playbackState,
  updatePlaybackState,
  playbackSpeed,
  setPlaybackSpeed,
  metronomeEnabled,
  setMetronomeEnabled,
  setActiveMetronomeBeat,
  abLoop,
  setAbLoop,
  setAbPickStep,
  setAbPickStartMeasure,
  sustainPedalPressed,
  setMidiLocalSound,
  audioEngineRef,
  playbackEngineRef,
  midiCapture,
  simulatedMidi,
  resetMidiCapture,
  scoreMetronomeBeats,
  syncToPracticeStep,
  guidedControllerRef,
  waitingHandlersRef,
  setPopoverOpen,
  setPopoverAnchorRect,
  requestAnimationFrame: customRaf,
  cancelAnimationFrame: customCancelRaf,
}: UseWaitingModePracticeOptions) {
  const [practiceMode, setPracticeMode] = useState<PracticeMode>("both");
  const [waitingModeEnabled, setWaitingModeEnabled] = useState<boolean>(false);
  const setWaitingModeEnabledSync = (enabled: boolean) => {
    midiCapture.setMode(enabled ? "waiting" : "continuous");
    waitingHandlersRef.current.waitingModeEnabled = enabled;
    setWaitingModeEnabled(enabled);
  };
  useScreenWakeLock(playbackState === "playing" || waitingModeEnabled);

  const [skipGraceNotes, setSkipGraceNotes] = useState<boolean>(false);
  const [absoluteStrictnessEnabled, setAbsoluteStrictnessEnabled] = useState(false);
  const [strictHoldDurationEnabled, setStrictHoldDurationEnabled] = useState<boolean>(false);
  const [waitingState, setWaitingState] = useState<WaitingModeState>(() =>
    createWaitingModeState(0),
  );
  const waitingStateRef = useRef<WaitingModeState>(waitingState);
  const setWaitingStateSync = (next: WaitingModeState) => {
    waitingStateRef.current = next;
    setWaitingState(next);
  };
  const [flashedWrongMidis, setFlashedWrongMidis] = useState<Set<number>>(() => new Set());
  const wrongKeyFlashTimers = useRef(new Map<number, ReturnType<typeof setTimeout>>());
  useEffect(() => {
    const timers = wrongKeyFlashTimers.current;
    return () => {
      for (const timer of timers.values()) clearTimeout(timer);
      timers.clear();
    };
  }, []);

  const [practiceAnalytics, setPracticeAnalytics] = useState<PracticeAnalyticsState>(() =>
    createPracticeAnalyticsState(),
  );
  const [practiceReportOpen, setPracticeReportOpen] = useState<boolean>(false);
  const [handsRejoinSpeed, setHandsRejoinSpeed] = useState<{ from: number; to: number } | null>(
    null,
  );
  const waitingLoopGapActiveRef = useRef<boolean>(false);

  const effectivePracticeMode: PracticeMode = isSingleStaff
    ? singleStaffHand === "LH"
      ? "lh-only"
      : "rh-only"
    : practiceMode;

  const practiceSteps = useMemo(
    () =>
      scoreDoc ? buildPracticeSteps(scoreDoc, effectivePracticeMode, { skipGraceNotes }) : [],
    [scoreDoc, effectivePracticeMode, skipGraceNotes],
  );

  const measureErrorsByIndex = useMemo(
    () => buildMeasureErrorSummaries(practiceAnalytics, effectivePracticeMode),
    [practiceAnalytics, effectivePracticeMode],
  );

  const repeatRecommendations = useMemo(
    () =>
      buildPracticeRepeatRecommendations(practiceAnalytics, {
        measureCount,
        currentSpeed: playbackSpeed,
        currentPracticeMode: effectivePracticeMode,
        isSingleStaff,
        warnings: solveResult?.warnings ?? [],
      }),
    [
      practiceAnalytics,
      measureCount,
      playbackSpeed,
      effectivePracticeMode,
      isSingleStaff,
      solveResult?.warnings,
    ],
  );

  const totalPracticeFaults = useMemo(() => {
    let total = 0;
    for (const s of measureErrorsByIndex.values()) {
      total += s.totalErrors;
    }
    return total;
  }, [measureErrorsByIndex]);

  const practiceAccuracyPercent = useMemo(() => {
    if (practiceAnalytics.totalStepsCompleted === 0) return 100;
    return Math.round(
      (practiceAnalytics.firstTryCleanSteps / practiceAnalytics.totalStepsCompleted) * 100,
    );
  }, [practiceAnalytics.totalStepsCompleted, practiceAnalytics.firstTryCleanSteps]);

  const practiceProgression = useMemo(
    () =>
      evaluatePracticeProgression(practiceAnalytics, {
        measureCount,
        abLoop,
        activeMeasureIndex: cursorMeasureIndex ?? selectedMeasureIndex,
        currentSpeed: playbackSpeed,
        targetSpeed: 1.0,
        currentPracticeMode: effectivePracticeMode,
        isSingleStaff,
      }),
    [
      practiceAnalytics,
      measureCount,
      abLoop,
      cursorMeasureIndex,
      selectedMeasureIndex,
      playbackSpeed,
      effectivePracticeMode,
      isSingleStaff,
    ],
  );

  const resetPracticeProgress = () => {
    setPracticeAnalytics(createPracticeAnalyticsState());
    setHandsRejoinSpeed(null);
    setPracticeReportOpen(false);
  };

  const cancelWaitingLoopGapIfActive = (preservePlayingState: boolean) => {
    if (!waitingLoopGapActiveRef.current) return;
    waitingLoopGapActiveRef.current = false;
    playbackEngineRef.current?.stop();
    if (preservePlayingState) {
      updatePlaybackState("playing");
      playbackEngineRef.current?.setMetronomePaused(true);
    }
  };

  const playAccompanimentNotes = (step: PracticeStep) => {
    if (effectivePracticeMode === "both" || step.accompanimentNotes.length === 0) return;
    const audio = audioEngineRef.current;
    if (!audio) return;
    void audio.prepare().then(() => {
      const ctx = audio.getAudioContext();
      const now = ctx.currentTime;
      for (const note of step.accompanimentNotes) {
        audio.triggerNote({
          midi: note.midi,
          time: now,
          duration: Math.max(0.08, note.durationSec / playbackSpeed),
        });
      }
    });
  };

  const triggerStepAdvanceMetronome = (step: PracticeStep) => {
    if (!metronomeEnabled || !playbackEngineRef.current) return;
    const beat =
      scoreMetronomeBeats.find(
        (b) => b.measureIndex === step.measureIndex && Math.abs(b.tick - step.onsetTick) < 1e-4,
      ) ?? {
        measureIndex: step.measureIndex,
        beatIndex: 0,
        beatNumber: 1,
        totalBeats: scoreDoc?.measureTimelines[step.measureIndex]?.timeBeats ?? 4,
        isAccent: false,
        isCountIn: false,
      };
    playbackEngineRef.current.setMetronomePaused(false);
    playbackEngineRef.current.triggerMetronomeBeat({
      measureIndex: beat.measureIndex,
      beatIndex: beat.beatIndex,
      beatNumber: beat.beatNumber,
      totalBeats: beat.totalBeats,
      isAccent: beat.isAccent,
      isCountIn: false,
    });
    // Re-pause metronome immediately while waiting on the next step
    playbackEngineRef.current.setMetronomePaused(true);
  };

  const getWaitingClockSec = (): number => {
    const audio = audioEngineRef.current;
    if (audio) {
      try {
        return audio.getAudioContext().currentTime;
      } catch {
        // fallback below
      }
    }
    return (globalThis.performance?.now?.() ?? Date.now()) / 1000;
  };

  const applyWaitingAdvanceSideEffects = (result: WaitingStepAdvanceResult) => {
    if (!result.completedStep) return;

    const passCompleted = result.completedScore || result.loopWrapped;
    const nowSec = getWaitingClockSec();
    setPracticeAnalytics((prev) =>
      recordPracticeStepCompleted(prev, {
        completedStep: result.completedStep,
        passCompleted,
        nowSec,
        speedMultiplier: playbackSpeed,
        practiceMode: effectivePracticeMode,
      }),
    );

    playAccompanimentNotes(result.completedStep);
    if (result.loopWrapped && result.advancedToStep) {
      if (abLoop.loopGap && scoreDoc && playbackEngineRef.current) {
        waitingLoopGapActiveRef.current = true;
        const norm = normalizeAbLoopBounds(abLoop, scoreDoc.measureCount);
        syncToPracticeStep(result.advancedToStep, "playing");
        void playbackEngineRef.current.playCountIn(scoreDoc, norm.startMeasureIndex, () => {
          if (!waitingLoopGapActiveRef.current) return;
          waitingLoopGapActiveRef.current = false;
          playbackEngineRef.current?.setMetronomePaused(true);
        });
      } else {
        triggerStepAdvanceMetronome(result.advancedToStep);
        syncToPracticeStep(result.advancedToStep, "playing");
      }
    } else if (result.advancedToStep) {
      triggerStepAdvanceMetronome(result.advancedToStep);
      syncToPracticeStep(result.advancedToStep, "playing");
    } else if (result.completedScore) {
      updatePlaybackState("stopped");
      playbackEngineRef.current?.setMetronomePaused(false);
      setActiveMetronomeBeat(null);
      syncToPracticeStep(null, "stopped");
    }
  };

  const processWaitingNoteOn = (midi: number) => {
    const guided = guidedControllerRef.current;
    const isGuidedStage0 = guided?.studioMode === "guided" && guided.sessionPhase === "stage0";
    const activeSteps = isGuidedStage0 ? guided.activeChunkSteps : practiceSteps;
    if ((!waitingModeEnabled && !isGuidedStage0) || activeSteps.length === 0) return;
    if (!isGuidedStage0 && waitingLoopGapActiveRef.current) return;

    const currentWaiting = waitingStateRef.current;
    let isPlayingNow = isGuidedStage0 || playbackState === "playing";
    if (!isGuidedStage0 && playbackState === "paused") {
      const currentStep = activeSteps[currentWaiting.currentStepIndex];
      if (!doesNoteOnMatchPausedStep(currentStep, midi)) {
        return;
      }
      isPlayingNow = true;
      updatePlaybackState("playing");
      playbackEngineRef.current?.setMetronomePaused(true);
      syncToPracticeStep(currentStep, "playing");
    }

    if (!isPlayingNow) return;

    const activeStep = activeSteps[currentWaiting.currentStepIndex];
    const effectiveAbLoop = isGuidedStage0 ? createDefaultAbLoopBounds(0) : abLoop;
    const result = handleWaitingNoteOn(currentWaiting, activeSteps, midi, effectiveAbLoop, {
      absoluteStrictness: isGuidedStage0 ? false : absoluteStrictnessEnabled,
      enforceHoldDuration: isGuidedStage0 ? false : strictHoldDurationEnabled,
      nowSec: getWaitingClockSec(),
      speedMultiplier: playbackSpeed,
    });
    setWaitingStateSync(result.nextState);

    if (result.faultReason === "wrong-note") {
      if (isGuidedStage0 || !absoluteStrictnessEnabled) {
        // Keep quick grazes visible even if NoteOn and NoteOff render together.
        const timers = wrongKeyFlashTimers.current;
        clearTimeout(timers.get(midi));
        setFlashedWrongMidis((prev) => new Set(prev).add(midi));
        timers.set(
          midi,
          setTimeout(() => {
            timers.delete(midi);
            setFlashedWrongMidis((prev) => {
              const next = new Set(prev);
              next.delete(midi);
              return next;
            });
          }, 180),
        );
      }
      if (isGuidedStage0) {
        guided!.handleStage0WrongNote(midi);
      } else {
        setPracticeAnalytics((prev) =>
          recordPracticeStepFault(prev, activeStep, "wrong-note", midi),
        );
      }
    }

    if (isGuidedStage0) {
      if (result.completedStep) {
        playAccompanimentNotes(result.completedStep);
        guided!.handleStage0StepCompleted(currentWaiting.currentStepIndex);
        if (useGuidedSessionStore.getState().sessionPhase === "stage0") {
          if (result.advancedToStep) {
            triggerStepAdvanceMetronome(result.advancedToStep);
            syncToPracticeStep(result.advancedToStep, "playing");
          } else if (result.completedScore) {
            setWaitingStateSync(createWaitingModeState(0));
            syncToPracticeStep(activeSteps[0] ?? null, "playing");
          }
        }
      }
      return;
    }

    applyWaitingAdvanceSideEffects(result);
  };

  const processWaitingNoteOff = (midi: number) => {
    const guided = guidedControllerRef.current;
    const isGuidedStage0 = guided?.studioMode === "guided" && guided.sessionPhase === "stage0";
    const activeSteps = isGuidedStage0 ? guided.activeChunkSteps : practiceSteps;
    if ((!waitingModeEnabled && !isGuidedStage0) || activeSteps.length === 0) return;
    const currentWaiting = waitingStateRef.current;
    const activeStep = activeSteps[currentWaiting.currentStepIndex];
    const res = handleWaitingNoteOffWithResult(currentWaiting, midi, {
      absoluteStrictness: isGuidedStage0 ? false : absoluteStrictnessEnabled,
      enforceHoldDuration: isGuidedStage0 ? false : strictHoldDurationEnabled,
      sustainPedalPressed,
    });
    setWaitingStateSync(res.nextState);
    if (!isGuidedStage0 && res.faultReason === "early-release") {
      setPracticeAnalytics((prev) =>
        recordPracticeStepFault(prev, activeStep, "early-release", midi),
      );
    }
  };

  waitingHandlersRef.current = {
    waitingModeEnabled,
    processWaitingNoteOn,
    processWaitingNoteOff,
  };

  useEffect(() => {
    if (
      !waitingModeEnabled ||
      playbackState !== "playing" ||
      !waitingState.isHolding ||
      waitingState.tainted
    ) {
      return;
    }

    const reqRaf =
      customRaf ?? ((cb: FrameRequestCallback) => globalThis.requestAnimationFrame(cb));
    const cancelRaf =
      customCancelRaf ?? ((id: number) => globalThis.cancelAnimationFrame(id));

    let rafId = 0;
    let cancelled = false;

    const tick = () => {
      if (cancelled) return;
      const nowSec = getWaitingClockSec();
      const currentWaiting = waitingStateRef.current;
      const result = advanceWaitingHoldProgress(currentWaiting, practiceSteps, nowSec, abLoop);
      if (result.nextState !== currentWaiting) {
        setWaitingStateSync(result.nextState);
      }
      if (result.completedStep) {
        applyWaitingAdvanceSideEffects(result);
        return;
      }
      rafId = reqRaf(tick);
    };

    rafId = reqRaf(tick);
    return () => {
      cancelled = true;
      if (rafId) cancelRaf(rafId);
    };
  }, [
    waitingModeEnabled,
    playbackState,
    waitingState,
    practiceSteps,
    abLoop,
    customRaf,
    customCancelRaf,
  ]);

  const handleAdvanceProgressionMeasures = (
    startMeasureIndex: number,
    endMeasureIndex: number,
  ) => {
    if (!scoreDoc) return;
    const nextLoop = normalizeAbLoopBounds(
      {
        startMeasureIndex,
        endMeasureIndex,
        enabled: true,
        loopGap: abLoop.loopGap,
      },
      measureCount,
    );
    setAbLoop(nextLoop);
    setAbPickStep("idle");
    setAbPickStartMeasure(null);
    playbackEngineRef.current?.setAbLoop(nextLoop);

    const nextSteps = buildPracticeSteps(scoreDoc, effectivePracticeMode, { skipGraceNotes });
    const range = findAbLoopStepRange(nextSteps, nextLoop);
    const startIdx = range ? range.startStepIndex : 0;

    if (!waitingModeEnabled) {
      setWaitingModeEnabledSync(true);
      setMidiLocalSound(false);
    }
    cancelWaitingLoopGapIfActive(false);
    setWaitingStateSync(createWaitingModeState(startIdx));
    updatePlaybackState("playing");
    playbackEngineRef.current?.setMetronomePaused(true);
    syncToPracticeStep(nextSteps[startIdx] ?? null, "playing");
    setPracticeReportOpen(false);
  };

  const changePracticeMode = (mode: PracticeMode) => {
    if (isSingleStaff || mode === effectivePracticeMode) return;
    if (mode === "both") {
      const compensatedSpeed = clampSpeedMultiplier(playbackSpeed * 0.88);
      setPlaybackSpeed(compensatedSpeed);
      playbackEngineRef.current?.setSpeed(compensatedSpeed);
      setHandsRejoinSpeed({ from: playbackSpeed, to: compensatedSpeed });
    } else {
      setHandsRejoinSpeed(null);
    }
    setPracticeMode(mode);
    setPracticeAnalytics(resetCurrentPracticePass);
  };

  const handlePracticeModeChange = (mode: PracticeMode) => {
    if (mode === effectivePracticeMode || isSingleStaff) return;
    changePracticeMode(mode);
    if (!scoreDoc || !waitingModeEnabled) return;
    const nextSteps = buildPracticeSteps(scoreDoc, mode, { skipGraceNotes });
    const range = findAbLoopStepRange(nextSteps, abLoop);
    const measure = cursorMeasureIndex ?? selectedMeasureIndex ?? 0;
    const nextIndex =
      range?.startStepIndex ??
      Math.max(0, nextSteps.findIndex((step) => step.measureIndex >= measure));
    cancelWaitingLoopGapIfActive(playbackState === "playing");
    setWaitingStateSync(createWaitingModeState(nextIndex));
    if (playbackState !== "stopped") {
      syncToPracticeStep(nextSteps[nextIndex] ?? null, playbackState);
    }
  };

  const handleStepUpProgressionHand = () => {
    if (!scoreDoc) return;
    changePracticeMode("both");
    const nextSteps = buildPracticeSteps(scoreDoc, "both", { skipGraceNotes });
    const range = abLoop.enabled ? findAbLoopStepRange(nextSteps, abLoop) : null;
    const startIdx = range
      ? range.startStepIndex
      : Math.max(
          0,
          nextSteps.findIndex((s) => s.measureIndex >= practiceProgression.startMeasureIndex),
        );
    cancelWaitingLoopGapIfActive(false);
    setWaitingStateSync(createWaitingModeState(startIdx));
    updatePlaybackState("playing");
    playbackEngineRef.current?.setMetronomePaused(true);
    syncToPracticeStep(nextSteps[startIdx] ?? null, "playing");
    setPracticeReportOpen(false);
  };

  const handleStepUpProgressionSpeed = () => {
    if (!scoreDoc) return;
    const targetSpd = practiceProgression.recommendedNextSpeedMultiplier ?? 1.0;
    setPlaybackSpeed(targetSpd);
    playbackEngineRef.current?.setSpeed(targetSpd);
    setPracticeAnalytics(resetCurrentPracticePass);
    const range = abLoop.enabled ? findAbLoopStepRange(practiceSteps, abLoop) : null;
    const startIdx = range
      ? range.startStepIndex
      : Math.max(
          0,
          practiceSteps.findIndex((s) => s.measureIndex >= practiceProgression.startMeasureIndex),
        );
    cancelWaitingLoopGapIfActive(false);
    setWaitingStateSync(createWaitingModeState(startIdx));
    updatePlaybackState("playing");
    playbackEngineRef.current?.setMetronomePaused(true);
    syncToPracticeStep(practiceSteps[startIdx] ?? null, "playing");
    setPracticeReportOpen(false);
  };

  const handleApplyRepeatRecommendation = (
    rec: PracticeRepeatRecommendation,
    options: { applySpeedAndMode?: boolean } = {},
  ) => {
    if (!scoreDoc) return;
    const nextMode =
      options.applySpeedAndMode && rec.recommendedPracticeMode
        ? rec.recommendedPracticeMode
        : effectivePracticeMode;

    if (options.applySpeedAndMode && rec.recommendedPracticeMode && !isSingleStaff) {
      changePracticeMode(rec.recommendedPracticeMode);
    }
    if (options.applySpeedAndMode && rec.recommendedSpeedMultiplier !== null) {
      setPlaybackSpeed(rec.recommendedSpeedMultiplier);
      playbackEngineRef.current?.setSpeed(rec.recommendedSpeedMultiplier);
    }
    if (options.applySpeedAndMode && rec.recommendMetronome && !metronomeEnabled) {
      setMetronomeEnabled(true);
      playbackEngineRef.current?.setMetronomeEnabled(true);
    }

    const nextLoop = normalizeAbLoopBounds(
      {
        startMeasureIndex: rec.startMeasureIndex,
        endMeasureIndex: rec.endMeasureIndex,
        enabled: true,
        loopGap: abLoop.loopGap,
      },
      measureCount,
    );
    setAbLoop(nextLoop);
    setAbPickStep("idle");
    setAbPickStartMeasure(null);
    playbackEngineRef.current?.setAbLoop(nextLoop);

    const nextSteps = buildPracticeSteps(scoreDoc, nextMode, { skipGraceNotes });
    const range = findAbLoopStepRange(nextSteps, nextLoop);
    const startIdx = range ? range.startStepIndex : 0;

    if (!waitingModeEnabled) {
      setWaitingModeEnabledSync(true);
      setMidiLocalSound(false);
    }
    cancelWaitingLoopGapIfActive(false);
    setWaitingStateSync(createWaitingModeState(startIdx));
    updatePlaybackState("playing");
    playbackEngineRef.current?.setMetronomePaused(true);
    syncToPracticeStep(nextSteps[startIdx] ?? null, "playing");
    setPracticeReportOpen(false);
  };

  const handleResetPracticeAnalytics = () => {
    setPracticeAnalytics(createPracticeAnalyticsState());
    setHandsRejoinSpeed(null);
    setPracticeReportOpen(false);
  };

  const handleSelectMeasure = (measureIndex: number) => {
    const summary = measureRisks.find((m) => m.measureIndex === measureIndex);
    useStudioStore
      .getState()
      .selectMeasure(measureIndex, summary?.firstWarningSliceId ?? summary?.firstSliceId ?? null);
    setPopoverOpen(false);
    const currentPlaybackState = waitingModeEnabled
      ? playbackState
      : (playbackEngineRef.current?.getState() ?? playbackState);
    if (waitingModeEnabled && practiceSteps.length > 0) {
      cancelWaitingLoopGapIfActive(currentPlaybackState === "playing");
      const stepIdx = practiceSteps.findIndex((s) => s.measureIndex >= measureIndex);
      const targetIdx = stepIdx >= 0 ? stepIdx : 0;
      setWaitingStateSync(createWaitingModeState(targetIdx));
      if (currentPlaybackState !== "stopped") {
        syncToPracticeStep(practiceSteps[targetIdx] ?? null, currentPlaybackState);
      }
      return;
    }
    if (currentPlaybackState === "playing" && scoreDoc && playbackEngineRef.current) {
      const tl = scoreDoc.measureTimelines[measureIndex];
      if (tl) {
        void playbackEngineRef.current.play(scoreDoc, { fromScoreSec: tl.startSec });
      } else if (summary?.firstSliceId) {
        void playbackEngineRef.current.play(scoreDoc, { fromSliceId: summary.firstSliceId });
      }
    } else if (currentPlaybackState === "paused") {
      playbackEngineRef.current?.stop();
    }
  };

  const handleJumpToStart = () => {
    if (!scoreDoc) return;
    resetMidiCapture();
    setPopoverOpen(false);
    const firstSliceId = onsetSlices[0]?.sliceId ?? null;
    useStudioStore.getState().selectMeasure(0, firstSliceId);
    const currentPlaybackState = waitingModeEnabled
      ? playbackState
      : (playbackEngineRef.current?.getState() ?? playbackState);
    if (
      currentPlaybackState === "playing" ||
      (waitingModeEnabled && currentPlaybackState === "paused")
    ) {
      midiCapture.setTransport(currentPlaybackState, true);
    }
    if (waitingModeEnabled) {
      cancelWaitingLoopGapIfActive(currentPlaybackState === "playing");
      setWaitingStateSync(createWaitingModeState(0));
      if (currentPlaybackState !== "stopped") {
        syncToPracticeStep(practiceSteps[0] ?? null, currentPlaybackState);
      }
      return;
    }
    if (currentPlaybackState === "playing" && playbackEngineRef.current) {
      void playbackEngineRef.current.play(scoreDoc, { restart: true });
    } else if (currentPlaybackState === "paused") {
      playbackEngineRef.current?.stop();
    }
  };

  const handleSelectNote = (noteUid: string, anchorRect?: PopoverAnchorRect) => {
    const currentPlaybackState = waitingModeEnabled
      ? playbackState
      : (playbackEngineRef.current?.getState() ?? playbackState);
    if (currentPlaybackState !== "stopped" || waitingModeEnabled) {
      setPopoverOpen(false);
      const clickedNote = noteEvents.find((n) => n.noteUid === noteUid);
      const targetSlice =
        onsetSlices.find((s) => s.notes.some((n) => n.noteUid === noteUid)) ??
        (clickedNote
          ? onsetSlices.find(
              (s) =>
                s.measureIndex === clickedNote.measureIndex &&
                s.onsetTick === clickedNote.onsetTick,
            )
          : undefined);
      if (targetSlice) {
        useStudioStore.getState().selectSlice(targetSlice.sliceId);
        if (waitingModeEnabled && practiceSteps.length > 0) {
          cancelWaitingLoopGapIfActive(currentPlaybackState === "playing");
          const stepIdx = practiceSteps.findIndex(
            (s) =>
              s.primarySliceId === targetSlice.sliceId ||
              (s.measureIndex === targetSlice.measureIndex && s.onsetTick >= targetSlice.onsetTick),
          );
          const targetIdx = stepIdx >= 0 ? stepIdx : 0;
          setWaitingStateSync(createWaitingModeState(targetIdx));
          if (currentPlaybackState !== "stopped") {
            syncToPracticeStep(practiceSteps[targetIdx] ?? null, currentPlaybackState);
          }
          return;
        }
        if (currentPlaybackState === "playing" && scoreDoc && playbackEngineRef.current) {
          void playbackEngineRef.current.play(scoreDoc, { fromSliceId: targetSlice.sliceId });
        }
      }
      return;
    }
    useStudioStore.getState().selectNote(noteUid);
    setPopoverAnchorRect(anchorRect ?? null);
    setPopoverOpen(true);
  };

  const handlePlay = () => {
    if (!scoreDoc || !playbackEngineRef.current) return;
    setPopoverOpen(false);
    if (waitingModeEnabled) {
      if (practiceSteps.length === 0) return;
      cancelWaitingLoopGapIfActive(false);
      const loopRange = findAbLoopStepRange(practiceSteps, abLoop);
      let startIdx = 0;
      if (playbackState === "paused" && waitingState.currentStepIndex < practiceSteps.length) {
        startIdx = waitingState.currentStepIndex;
      } else if (loopRange) {
        startIdx = loopRange.startStepIndex;
      } else if (selectedMeasureIndex !== null && selectedMeasureIndex > 0) {
        const idx = practiceSteps.findIndex((s) => s.measureIndex >= selectedMeasureIndex);
        startIdx = idx >= 0 ? idx : 0;
      }
      setWaitingStateSync(createWaitingModeState(startIdx));
      updatePlaybackState("playing");
      playbackEngineRef.current.setMetronomePaused(true);
      syncToPracticeStep(practiceSteps[startIdx] ?? null, "playing");
      return;
    }
    const currentPlaybackState = playbackEngineRef.current.getState();
    if (
      currentPlaybackState === "stopped" &&
      selectedMeasureIndex !== null &&
      selectedMeasureIndex > 0
    ) {
      const tl = scoreDoc.measureTimelines[selectedMeasureIndex];
      if (tl) {
        void playbackEngineRef.current.play(scoreDoc, { fromScoreSec: tl.startSec });
        return;
      }
    }
    void playbackEngineRef.current.play(scoreDoc);
  };

  const handlePlayFromSlice = () => {
    if (!scoreDoc || !selectedSliceId || !playbackEngineRef.current) return;
    setPopoverOpen(false);
    if (waitingModeEnabled) {
      if (practiceSteps.length === 0) return;
      cancelWaitingLoopGapIfActive(false);
      const slice = onsetSlices.find((s) => s.sliceId === selectedSliceId);
      const idx = slice
        ? practiceSteps.findIndex(
            (s) =>
              s.primarySliceId === slice.sliceId ||
              (s.measureIndex === slice.measureIndex && s.onsetTick >= slice.onsetTick),
          )
        : 0;
      const startIdx = idx >= 0 ? idx : 0;
      setWaitingStateSync(createWaitingModeState(startIdx));
      updatePlaybackState("playing");
      playbackEngineRef.current.setMetronomePaused(true);
      syncToPracticeStep(practiceSteps[startIdx] ?? null, "playing");
      return;
    }
    void playbackEngineRef.current.play(scoreDoc, { fromSliceId: selectedSliceId });
  };

  const handlePause = () => {
    if (waitingModeEnabled) {
      if (playbackState !== "playing") return;
      updatePlaybackState("paused");
      playbackEngineRef.current?.setMetronomePaused(true);
      syncToPracticeStep(practiceSteps[waitingState.currentStepIndex] ?? null, "paused");
      return;
    }
    playbackEngineRef.current?.pause();
  };

  const togglePlayPause = () => {
    if (playbackState === "playing") {
      handlePause();
    } else {
      handlePlay();
    }
  };

  const handleStop = () => {
    waitingLoopGapActiveRef.current = false;
    setWaitingStateSync(createWaitingModeState(0));
    resetMidiCapture();
    playbackEngineRef.current?.stop();
    playbackEngineRef.current?.setMetronomePaused(false);
    if (waitingModeEnabled) {
      updatePlaybackState("stopped");
      syncToPracticeStep(null, "stopped");
      setActiveMetronomeBeat(null);
    }
  };

  const handleToggleWaitingMode = () => {
    const next = !waitingModeEnabled;
    setWaitingModeEnabledSync(next);
    if (next) {
      // Keep MIDI Local Sound off by default whenever Waiting Mode is enabled
      setMidiLocalSound(false);
      setPopoverOpen(false);
      if (playbackEngineRef.current?.getState() === "playing") {
        playbackEngineRef.current.stop();
        const currentIdx = selectedSliceId
          ? Math.max(
              0,
              practiceSteps.findIndex((s) => s.primarySliceId === selectedSliceId),
            )
          : 0;
        setWaitingStateSync(createWaitingModeState(currentIdx));
        updatePlaybackState("playing");
        playbackEngineRef.current.setMetronomePaused(true);
        syncToPracticeStep(practiceSteps[currentIdx] ?? null, "playing");
      }
    } else {
      setWaitingStateSync(createWaitingModeState(0));
      waitingLoopGapActiveRef.current = false;
      playbackEngineRef.current?.stop();
      playbackEngineRef.current?.setMetronomePaused(false);
      updatePlaybackState("stopped");
      syncToPracticeStep(null, "stopped");
      setActiveMetronomeBeat(null);
    }
  };

  const handleToggleSkipGraceNotes = () => {
    setSkipGraceNotes((prev) => !prev);
    setWaitingStateSync(createWaitingModeState(0));
  };

  const handleToggleAbsoluteStrictness = () => {
    setAbsoluteStrictnessEnabled((prev) => !prev);
    setWaitingStateSync(createWaitingModeState(waitingStateRef.current.currentStepIndex));
  };

  const handleToggleStrictHoldDuration = () => {
    setStrictHoldDurationEnabled((prev) => !prev);
    setWaitingStateSync(createWaitingModeState(waitingStateRef.current.currentStepIndex));
  };

  const handlePlaySimulatedMidi = () => {
    if (!simulatedMidi) return;
    const guided = guidedControllerRef.current;
    const sourceSteps =
      guided?.studioMode === "guided" && guided.activeChunkSteps.length > 0
        ? guided.activeChunkSteps
        : practiceSteps;
    if (sourceSteps.length === 0) {
      simulatedMidi.play(
        [60, 64, 67, 72].map((midi, stepIndex) => ({
          stepIndex,
          onsetMs: stepIndex * 300,
          notes: [
            { midi, hand: "RH" },
            { midi: 48, hand: "LH" },
          ],
        })),
      );
      return;
    }

    const waitingIndex = waitingStateRef.current.currentStepIndex;
    const useWaitingCursor =
      guided?.studioMode === "guided" ? guided.sessionPhase === "stage0" : waitingModeEnabled;
    const startIndex =
      useWaitingCursor && waitingIndex >= 0 && waitingIndex < sourceSteps.length
        ? waitingIndex
        : 0;
    const startSec = sourceSteps[startIndex].onsetSec;
    const steps: SimulatedMidiStep[] = sourceSteps.slice(startIndex).map((step) => ({
      stepIndex: step.stepIndex,
      onsetMs: (step.onsetSec - startSec) * 1000,
      notes: step.expectedNotes.map((note) => ({
        midi: note.midi,
        hand: note.hand,
        durationMs: Math.max(note.durationSec, step.expectedDurationSec) * 1000,
      })),
    }));
    simulatedMidi.play(steps, { speedMultiplier: playbackSpeed });
  };

  return {
    effectivePracticeMode,
    setPracticeMode,
    waitingModeEnabled,
    skipGraceNotes,
    absoluteStrictnessEnabled,
    setAbsoluteStrictnessEnabled,
    strictHoldDurationEnabled,
    setStrictHoldDurationEnabled,
    waitingState,
    flashedWrongMidis,
    practiceAnalytics,
    practiceReportOpen,
    setPracticeReportOpen,
    handsRejoinSpeed,
    practiceSteps,
    measureErrorsByIndex,
    repeatRecommendations,
    totalPracticeFaults,
    practiceAccuracyPercent,
    practiceProgression,
    resetPracticeProgress,
    getWaitingStep: () => practiceSteps[waitingStateRef.current.currentStepIndex],
    resetWaitingCursor: (stepIndex = 0) => setWaitingStateSync(createWaitingModeState(stepIndex)),
    handleAdvanceProgressionMeasures,
    handlePracticeModeChange,
    handleStepUpProgressionHand,
    handleStepUpProgressionSpeed,
    handleApplyRepeatRecommendation,
    handleResetPracticeAnalytics,
    handleSelectMeasure,
    handleJumpToStart,
    handleSelectNote,
    handlePlay,
    handlePlayFromSlice,
    handlePause,
    togglePlayPause,
    handleStop,
    handleToggleWaitingMode,
    handleToggleSkipGraceNotes,
    handleToggleAbsoluteStrictness,
    handleToggleStrictHoldDuration,
    handlePlaySimulatedMidi,
  };
}
